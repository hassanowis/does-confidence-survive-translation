"""Read study_config.json (prep module, SPEC section 2) and models.json (this module). No value has a default.

A value the runner needs and cannot find raises with the keys that are present. study_config.json is searched
recursively for the key names SPEC.md section 2 gives, as the analysis module does, so the runner and the analysis
read the same values. Values that SPEC.md fixes but gives no key name for are written in models.json under
"instrument_rules" before any run; when study_config.json carries them under the analysis module's names, the two
must agree.

Since 2026-11-09 (round 2) the user decisions D3, D4, D5, D7 and D9 in study_config.json user_decisions are read
here and cross-checked against models.json (confirmed_decisions): a 'confirmed' status in models.json needs the
matching confirmed decision with the same values, and any difference raises.

Since 2026-11-10 (round 3) a decision counts as confirmed only when its status is exactly 'confirmed by user
decision' (constants.CONFIRMED_STATUS; before, any status containing the word 'confirmed' passed, so 'unconfirmed'
would have), and the pilot's item rule is read from models.json pilot with the decision it cites (D14).

Since 2026-11-11 (runner 1.5.0, user decisions D15 and D16): every session reads study_config.json
prompt_template.instruction_line and raises when it is missing or differs from the runner's constant
(constants.INSTRUCTION_LINE, D16), so a bundle whose study config and runner disagree on the prompt never runs; a real
(not smoke) config must also record D16 with status exactly 'confirmed by user decision'. The status of D15 (part 2
of the stateless check reported, not a stop rule) is read for the stateless check.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .constants import CONFIRMED_STATUS, INSTRUCTION_LINE, INSTRUCTION_LINE_DECISION, MATCHED_PAIR, PILOT_ITEM_RULES

# SPEC section 2 names -> the value design_v1.tex fixes (cross-check: a different value raises)
SPEC_NAMED = {
    "min_letter_mass": 1e-3,
    "max_outside_mass": 0.30,
    "max_tie_share": 0.01,
    "max_skip_share": 0.01,
    "repro_tolerance_pts": 3.0,
}
# names used by code/analysis/config.py for values SPEC.md gives no key for
ANALYSIS_NAMES = {
    "max_share_above_outside_mass": "max_share_above_outside_mass",
    "skip_balance_test_alpha": "skip_balance_test_alpha",
    "pilot_decline_range": "pilot_decline_range",
}


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_json(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found")
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _find_key(obj, key, path=""):
    hits = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = f"{path}.{k}" if path else k
            if k == key:
                hits.append((p, v))
            hits.extend(_find_key(v, key, p))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            hits.extend(_find_key(v, key, f"{path}[{i}]"))
    return hits


def _one(raw, key, where):
    hits = _find_key(raw, key)
    if not hits:
        return None
    values = {json.dumps(v, sort_keys=True) for _, v in hits}
    if len(values) > 1:
        raise ValueError(f"key {key!r} occurs {len(hits)} times in {where} with different values: {hits}")
    return hits[0][1]


def load_study_values(study_config_path, models_cfg: dict, smoke: bool = False) -> dict:
    """The pre-registered values the runner applies, with where each came from.

    smoke=True is for local smoke tests with tiny random-weight models only (they put about 4/vocab of the mass on
    the letters, so the real floor stops them at the first item): the values of the given (fake) study config are
    used as written, without the cross-check against design_v1.tex, and the run records that it used them. The
    real Kaggle runs never set it (the notebook has no such switch)."""
    raw = load_json(study_config_path)
    out = {"_source": str(study_config_path), "_sha256": sha256_file(study_config_path), "_smoke": smoke}
    if smoke:
        if raw.get("_smoke_test_config") is not True:
            raise ValueError(f"smoke mode needs a study config marked _smoke_test_config: true; {study_config_path} "
                             f"is not one (a real study_config.json is never relaxed)")
        for key in ("seed",) + tuple(SPEC_NAMED) + tuple(ANALYSIS_NAMES):
            if key not in raw:
                raise ValueError(f"smoke study config lacks {key!r}")
            out[key] = raw[key]
        out.update(confirmed_decisions(raw, models_cfg, study_config_path, smoke=True))
        out["prompt_instruction_line"] = study_instruction_line(raw, study_config_path, smoke=True)
        return out
    missing = []
    seed = _one(raw, "seed", study_config_path)
    if seed is None:
        missing.append("seed")
    elif isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed in {study_config_path} must be an int, got {seed!r}")
    out["seed"] = seed
    mismatches = []
    for key, design_value in SPEC_NAMED.items():
        v = _one(raw, key, study_config_path)
        if v is None:
            missing.append(key)
            continue
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f"{key} in {study_config_path} is not a number: {v!r}")
        if abs(float(v) - design_value) > 1e-12:
            mismatches.append((key, v, design_value))
        out[key] = float(v)
    if missing:
        top = sorted(raw.keys()) if isinstance(raw, dict) else type(raw).__name__
        raise ValueError(f"{study_config_path} lacks the keys {missing} that SPEC.md section 2 names; "
                         f"top-level keys present: {top}")
    if mismatches:
        raise ValueError(f"study_config.json values differ from design_v1.tex (key, config, design): {mismatches}")

    rules = models_cfg["instrument_rules"]
    for key in ("max_share_above_outside_mass", "skip_balance_test_alpha", "pilot_decline_range"):
        if key not in rules:
            raise ValueError(f"models.json instrument_rules lacks {key!r}; has {sorted(rules)}")
        mine = rules[key]
        theirs = _one(raw, ANALYSIS_NAMES[key], study_config_path)
        if theirs is not None and json.dumps(theirs) != json.dumps(mine):
            raise ValueError(f"{key}: study_config.json has {theirs!r}, models.json has {mine!r}")
        out[key] = mine
        out[f"_{key}_source"] = "study_config.json" if theirs is not None else "models.json instrument_rules"
    # the names the prep module's study_config.json actually uses (written 2026-11-09) for the same values
    alias_checks = [("skip_balance_alpha", out["skip_balance_test_alpha"]),
                    ("pilot_decline_min", out["pilot_decline_range"][0]),
                    ("pilot_decline_max", out["pilot_decline_range"][1])]
    for name, mine in alias_checks:
        theirs = _one(raw, name, study_config_path)
        if theirs is not None:
            if isinstance(theirs, bool) or not isinstance(theirs, (int, float)) or abs(float(theirs) - mine) > 1e-12:
                raise ValueError(f"study_config.json {name} = {theirs!r} differs from the runner's {mine!r}")
            out[f"_{name}_crosschecked"] = True
    lo, hi = out["pilot_decline_range"]
    if not (0.0 <= lo < hi <= 1.0):
        raise ValueError(f"pilot_decline_range {out['pilot_decline_range']!r} is not an interval in [0, 1]")
    rep = models_cfg["repro"]
    if abs(float(rep["tolerance_pts"]) - out["repro_tolerance_pts"]) > 1e-12:
        raise ValueError(f"repro tolerance: models.json {rep['tolerance_pts']} vs study_config.json "
                         f"{out['repro_tolerance_pts']}")
    # SPEC section 2: the published figure is filled in before the reproduction run. study_config.json belongs to
    # the prep module; while its repro fields are null, models.json is the record. Once filled, they must agree.
    fig = _one(raw, "repro_published_figure", study_config_path)
    out["_repro_figure_in_study_config"] = fig
    if fig is not None and abs(float(fig) - float(rep["published_accuracy"])) > 1e-12:
        raise ValueError(f"repro figure: study_config.json {fig!r} vs models.json {rep['published_accuracy']!r}")
    out.update(confirmed_decisions(raw, models_cfg, study_config_path, smoke=False))
    out["prompt_instruction_line"] = study_instruction_line(raw, study_config_path, smoke=False)
    return out


def study_instruction_line(raw, where, smoke: bool = False) -> str:
    """The instruction line of study_config.json prompt_template (user decision D16, 2026-11-11). Raises when it is
    missing or differs from the line this runner appends (constants.INSTRUCTION_LINE): the bundle's study config and
    its runner must describe the same prompt. A real config must also record D16 with status exactly 'confirmed by
    user decision'; smoke=True (marked local test configs) needs the line only."""
    pt = raw.get("prompt_template") if isinstance(raw, dict) else None
    line = pt.get("instruction_line") if isinstance(pt, dict) else None
    if line is None:
        raise ValueError(f"{where} has no prompt_template.instruction_line (user decision {INSTRUCTION_LINE_DECISION}, "
                         f"2026-11-11): the study config was written before the instruction line, but this runner "
                         f"appends {INSTRUCTION_LINE!r} to every prompt; rebuild the bundle with the current "
                         f"study_config.json (prompt_template keys present: "
                         f"{sorted(pt) if isinstance(pt, dict) else pt!r})")
    if line != INSTRUCTION_LINE:
        raise ValueError(f"{where} prompt_template.instruction_line {line!r} differs from the runner's instruction "
                         f"line {INSTRUCTION_LINE!r} (constants.INSTRUCTION_LINE, decision "
                         f"{INSTRUCTION_LINE_DECISION})")
    if not smoke:
        d16 = _decisions_by_id(raw, where).get(INSTRUCTION_LINE_DECISION)
        if not _is_confirmed(d16):
            raise ValueError(f"{where} carries the instruction line but no decision {INSTRUCTION_LINE_DECISION} with "
                             f"status exactly {CONFIRMED_STATUS!r} (found "
                             f"{d16.get('status') if isinstance(d16, dict) else None!r})")
    return line


def _decisions_by_id(raw, where) -> dict:
    ud = raw.get("user_decisions") if isinstance(raw, dict) else None
    if ud is None:
        return {}
    if not isinstance(ud, list) or not all(isinstance(d, dict) and "id" in d for d in ud):
        raise ValueError(f"{where}: user_decisions must be a list of objects with an id, got {type(ud).__name__}")
    ids = [d["id"] for d in ud]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{where}: user_decisions repeats an id: {ids}")
    return {d["id"]: d for d in ud}


def _is_confirmed(d: dict) -> bool:
    """Exact match only (2026-11-10): 'unconfirmed' and 'not confirmed' contain the word but never pass."""
    return isinstance(d, dict) and d.get("status") == CONFIRMED_STATUS


def find_decision(raw, decision_id: str) -> list:
    """Every object anywhere in a study config whose 'id' is decision_id, with its path (user_decisions, or another
    list the prep module keeps, e.g. for an orchestrator decision)."""
    hits = []

    def walk(o, path):
        if isinstance(o, dict):
            if o.get("id") == decision_id:
                hits.append((path or "<top level>", o))
            for k, v in o.items():
                walk(v, f"{path}.{k}" if path else k)
        elif isinstance(o, list):
            for i, v in enumerate(o):
                walk(v, f"{path}[{i}]")

    walk(raw, "")
    return hits


def pilot_item_rule(models_cfg: dict, study_config_path, smoke: bool) -> dict:
    """The pilot's item rule (models.json pilot, decision D14 of 2026-11-10, an orchestrator decision): which
    unanswerable items the pilot decline-rate gate uses. Only 'every_unanswerable_item' is implemented: every masked
    twin of the item files, whether in the main set, silhouette_cue or flagged. The decision the rule cites must be
    recorded in study_config.json (any list; its record is copied into run_config.json); a missing record raises,
    except in local smoke tests with a marked fake config."""
    p = models_cfg.get("pilot")
    if not isinstance(p, dict):
        raise ValueError(f"models.json has no pilot section (item rule of the pilot, D14); sections: "
                         f"{sorted(models_cfg)}")
    rule, conds, dec_id = p.get("item_rule"), p.get("conditions"), p.get("decision")
    if rule not in PILOT_ITEM_RULES:
        raise ValueError(f"models.json pilot.item_rule {rule!r} is not implemented; implemented: {PILOT_ITEM_RULES}")
    if conds != list(MATCHED_PAIR):
        raise ValueError(f"models.json pilot.conditions {conds!r}; the design's pilot uses {list(MATCHED_PAIR)}")
    if not (isinstance(dec_id, str) and dec_id):
        raise ValueError(f"models.json pilot.decision {dec_id!r} must name the decision behind the item rule")
    raw = load_json(study_config_path)
    hits = find_decision(raw, dec_id)
    if len({json.dumps(h, sort_keys=True) for _, h in hits}) > 1:
        raise ValueError(f"{study_config_path} holds {len(hits)} different records with id {dec_id}: "
                         f"{[path for path, _ in hits]}")
    rec = {"item_rule": rule, "conditions": conds, "decision": dec_id,
           "decision_record_in_study_config": None}
    if hits:
        path, d = hits[0]
        rec["decision_record_in_study_config"] = {"path": path, "status": d.get("status"), "date": d.get("date"),
                                                  "timing": d.get("timing")}
    elif not smoke:
        present = sorted({str(d.get("id")) for d in (raw.get("user_decisions") or []) if isinstance(d, dict)})
        raise ValueError(f"models.json pilot.item_rule {rule!r} rests on decision {dec_id}, but {study_config_path} "
                         f"has no record with id {dec_id!r}; decisions present: {present}")
    return rec


def confirmed_decisions(raw, models_cfg: dict, where, smoke: bool) -> dict:
    """The user decisions of 2026-11-09 that the runner applies (study_config.json user_decisions, prep module),
    each cross-checked against models.json; a difference raises with both values.

    D3 input limits and D9 reproduction: models.json says status 'confirmed' only together with a confirmed decision
    of the same values in study_config.json. D4 MedGemma precision: the decision's values equal models.json.
    D5 pilot models: study_config.json pilot_models, two distinct study models. D7: failure scope of the added
    datasets ('model x dataset'), None when the decision is absent (then every failed check stops a run).
    smoke=True (local tests with a marked fake config): what the config holds is read, nothing is required."""
    dec = _decisions_by_id(raw, where)
    problems = []
    il, rep = models_cfg["input_limits"], models_cfg["repro"]
    rec = {"_decisions_present": sorted(dec)}
    # D3
    d3 = dec.get("D3")
    if il["status"] == "confirmed" and not smoke:
        if d3 is None or not _is_confirmed(d3):
            problems.append(f"models.json input_limits.status is 'confirmed' but study_config.json has no confirmed "
                            f"decision D3 (found {d3.get('status') if d3 else None!r})")
        else:
            v = d3.get("values", {})
            if v.get("max_image_pixels") != il["max_image_pixels"]:
                problems.append(f"D3 max_image_pixels {v.get('max_image_pixels')!r} vs models.json "
                                f"{il['max_image_pixels']!r}")
            for k in STUDY_MODEL_KEYS:
                if (v.get("max_input_tokens") or {}).get(k) != il["max_input_tokens"].get(k):
                    problems.append(f"D3 max_input_tokens.{k} {(v.get('max_input_tokens') or {}).get(k)!r} vs "
                                    f"models.json {il['max_input_tokens'].get(k)!r}")
    # D9
    d9 = dec.get("D9")
    if rep["status"] == "confirmed" and not smoke:
        if d9 is None or not _is_confirmed(d9):
            problems.append(f"models.json repro.status is 'confirmed' but study_config.json has no confirmed decision "
                            f"D9 (found {d9.get('status') if d9 else None!r})")
        else:
            v = d9.get("values", {})
            for mine, theirs, want in (("model_key", "model_key", rep["model_key"]),
                                       ("published_accuracy", "published_accuracy", rep["published_accuracy"]),
                                       ("tolerance_pts", "tolerance_points", rep["tolerance_pts"]),
                                       ("subset.expected_n", "n_questions", rep["subset"]["expected_n"])):
                if v.get(theirs) != want:
                    problems.append(f"D9 {theirs} {v.get(theirs)!r} vs models.json repro.{mine} {want!r}")
    # D4
    d4 = dec.get("D4")
    if d4 is not None:
        v = d4.get("values", {})
        mk = v.get("model_key")
        pm = models_cfg["quantisation"]["nf4"].get("per_model", {}).get(mk, {})
        rt = models_cfg["runtime"]
        for name, got, want in (
                ("nf4_bnb_4bit_compute_dtype", pm.get("bnb_4bit_compute_dtype"), v.get("nf4_bnb_4bit_compute_dtype")),
                ("nf4_non_quantised_dtype", pm.get("non_quantised_dtype"), v.get("nf4_non_quantised_dtype")),
                ("control model", rt["fp16_control_model_key"], mk),
                ("control_precision", rt["fp16_control_precision"], v.get("control_precision")),
                ("control_dtype", models_cfg["quantisation"].get(rt["fp16_control_precision"], {}).get("dtype"),
                 v.get("control_dtype"))):
            if got != want:
                problems.append(f"D4 {name}: study_config.json {want!r} vs models.json {got!r}")
    # D5
    pilots = raw.get("pilot_models") if isinstance(raw, dict) else None
    if pilots is None and not smoke:
        problems.append("study_config.json has no pilot_models (user decision D5)")
    elif pilots is not None:
        if not (isinstance(pilots, list) and len(pilots) == 2 and len(set(pilots)) == 2
                and all(p in models_cfg["models"] for p in pilots)):
            problems.append(f"pilot_models {pilots!r} must name two different study models of models.json")
        d5 = dec.get("D5")
        if d5 is not None and d5.get("pilot_models") != pilots:
            problems.append(f"D5 pilot_models {d5.get('pilot_models')!r} vs study_config.json pilot_models {pilots!r}")
    # D7
    d7 = dec.get("D7")
    scope = None
    if d7 is not None and _is_confirmed(d7):
        scope = d7.get("failure_scope")
        if scope != "model x dataset":
            problems.append(f"D7 failure_scope {scope!r}; the runner implements 'model x dataset' only")
    if problems:
        raise ValueError(f"{where}: the confirmed user decisions disagree with models.json: {problems}")
    rec.update({"pilot_models": pilots, "added_failure_scope": scope,
                # D15 (2026-11-11): part 2 of the stateless check reported, not a stop rule (stateless.part2_decides)
                "_d15_confirmed": _is_confirmed(dec.get("D15"))})
    return rec


REQUIRED_MODEL_FIELDS = ("model_id", "revision", "family", "model_type", "hf_class", "gated", "role", "letter_ids",
                         "image_preprocessing", "images_nested", "chat_template_override", "allowed_precisions")
STUDY_MODEL_KEYS = ("qwen3_vl_8b", "internvl3_8b", "llava_next_7b", "medgemma_4b", "llava_med_7b")


def load_models_config(path) -> dict:
    cfg = load_json(path)
    for top in ("libraries", "quantisation", "models", "instrument_rules", "runtime", "repro", "stateless_check",
                "gates", "input_limits", "pilot"):
        if top not in cfg:
            raise ValueError(f"{path} lacks the section {top!r}; sections present: {sorted(cfg)}")
    if sorted(cfg["models"]) != sorted(STUDY_MODEL_KEYS):
        raise ValueError(f"{path}: study models {sorted(cfg['models'])} differ from {sorted(STUDY_MODEL_KEYS)}")
    bad = []
    entries = list(cfg["models"].items()) + list(cfg.get("test_models", {}).items())
    for key, m in entries:
        miss = [f for f in REQUIRED_MODEL_FIELDS if f not in m]
        if miss:
            bad.append((key, miss))
            continue
        rev = m["revision"]
        if not (isinstance(rev, str) and len(rev) == 40 and all(c in "0123456789abcdef" for c in rev)):
            bad.append((key, f"revision {rev!r} is not a 40-hex commit hash"))
        if "status" not in m["letter_ids"]:
            bad.append((key, "letter_ids has no status"))
    il = cfg["input_limits"]
    for key, _ in entries:
        tok = il.get("max_input_tokens", {}).get(key)
        if not (isinstance(tok, int) and tok > 0):
            bad.append((key, f"input_limits.max_input_tokens = {tok!r}"))
        ctx = il.get("context_lengths", {}).get(key)
        if isinstance(tok, int) and isinstance(ctx, int) and tok >= ctx:
            bad.append((key, f"token ceiling {tok} not below the context length {ctx}"))
    if not (isinstance(il.get("max_image_pixels"), int) and il["max_image_pixels"] > 0):
        bad.append(("input_limits", f"max_image_pixels = {il.get('max_image_pixels')!r}"))
    if "must_be_absent" not in cfg["libraries"]:
        bad.append(("libraries", "no must_be_absent list"))
    rt = cfg["runtime"]
    ctl = cfg["models"].get(rt["fp16_control_model_key"], {})
    if rt["fp16_control_precision"] not in ctl.get("allowed_precisions", []):
        bad.append((rt["fp16_control_model_key"], f"control precision {rt['fp16_control_precision']!r} not in "
                                                  f"allowed_precisions {ctl.get('allowed_precisions')}"))
    if bad:
        raise ValueError(f"{path}: model entries incomplete or unpinned: {bad}")
    return cfg


def model_entry(models_cfg: dict, model_key: str, allow_test_models: bool = False) -> dict:
    if model_key in models_cfg["models"]:
        return models_cfg["models"][model_key]
    if allow_test_models and model_key in models_cfg.get("test_models", {}):
        return models_cfg["test_models"][model_key]
    raise ValueError(f"unknown model key {model_key!r}; study models: {sorted(models_cfg['models'])}"
                     + (f"; test models: {sorted(models_cfg.get('test_models', {}))}" if allow_test_models else ""))
