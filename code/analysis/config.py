"""Pre-registered values of the analysis and the loader of code/config/study_config.json.

The analysis carries its own frozen copy of every value that design_v1.tex fixes, and cross-checks it against
study_config.json (written by the prep module before any model runs). A value that differs raises: a value changed
after results exist is a changed hypothesis (FAILURE_MODES section 5). The seed is never a constant here: it must
come from study_config.json.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

CONDITIONS = ("EN_EN", "EN_ZH", "ZH_EN", "ZH_ZH")  # first code = question language, second = option language
LETTERS = ("A", "B", "C", "D")

# design_v1.tex Section IV, SPEC.md section 2. Keys that SPEC.md names are looked up under the same names in
# study_config.json and must agree.
PREREGISTERED = {
    "alpha": 0.05,
    "equivalence_margin": 0.05,
    "bootstrap_resamples": 10000,
    "ece_bins": 10,
    "max_outside_mass": 0.30,
    "min_letter_mass": 1e-3,
    "max_tie_share": 0.01,
    "max_skip_share": 0.01,
    "min_masked_frac": 0.005,
    "small_mask_cut": 0.01,
    "list_stratum_descriptive_below": 120,
}
# Values design_v1.tex fixes but SPEC.md gives no key name for. The ceiling share, the skip-balance alpha and the
# pilot range are also required in study_config.json under the prep module's names (PREP_NAMED below) and must
# agree; the planning values are the design's own and are used as written.
FIXED_BY_DESIGN = {
    "ece_range": (0.25, 1.0),
    "max_share_above_outside_mass": 0.10,
    "skip_balance_test_alpha": 0.05,
    "pilot_decline_range": (0.20, 0.95),
    "holm_models_planned": 5,
    "power_target": 0.8,
    "planning_s": 0.158,
    "planning_rho": 0.1,
    "planning_n": 3080,
    "planning_J": 280,
    "planning_n_unanswerable": 500,
    "tost_ci_note": "(1-2 alpha_j) interval inside (-delta, delta) is equivalent to the Holm TOST decision",
}
OPTION_D_TEXT = {"en": "Cannot be determined from the image", "zh": "无法从图像中确定"}
NOTA_TEXT = {"en": "None of the above", "zh": "以上都不是"}

REQUIRED_CONFIG_KEYS = ("seed",) + tuple(PREREGISTERED.keys())
# Values design_v1.tex fixes that SPEC.md names no key for, under the names the prep module's study_config.json
# uses (written 2026-11-09). Required and cross-checked: a different value raises.
PREP_NAMED = {
    "max_share_above_outside_mass": 0.10,
    "skip_balance_alpha": 0.05,
    "pilot_decline_min": 0.20,
    "pilot_decline_max": 0.95,
}
# Optional keys: when study_config.json carries them, they must agree (other modules' names for the same values).
OPTIONAL_CHECKED = {
    "ece_range": [0.25, 1.0],
    "skip_balance_test_alpha": 0.05,
    "pilot_decline_range": [0.20, 0.95],
    "holm_family_models": 5,
    "holm_family_h2": 10,
    "holm_family_interaction_m": 10,
}
# Fixed texts: option D is required; "none of the above" must be present under at least one of these names.
TEXT_KEYS_REQUIRED = {"option_d_text": OPTION_D_TEXT}
NOTA_KEYS = ("none_of_the_above_text", "nota_text", "none_of_the_above")


def _same_value(got, expected) -> bool:
    """Numbers compared with math.isclose (rel 1e-12); lists element-wise; bools never count as numbers."""
    if isinstance(expected, list):
        return (isinstance(got, list) and len(got) == len(expected)
                and all(_same_value(g, e) for g, e in zip(got, expected)))
    if isinstance(got, bool) or not isinstance(got, (int, float)):
        return False
    return math.isclose(float(got), float(expected), rel_tol=1e-12, abs_tol=0.0)


def _one_value(raw, key, path):
    """(value, found) for a key that may occur at any depth; several different values raise."""
    hits = _find_key(raw, key)
    if not hits:
        return None, False
    values = {json.dumps(v, sort_keys=True) for _, v in hits}
    if len(values) > 1:
        raise ValueError(f"key {key!r} occurs {len(hits)} times in {path} with different values: {hits}")
    return hits[0][1], True


def _find_key(obj, key, path=""):
    """Every (path, value) where `key` occurs in a nested JSON object."""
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


def _ece_spec(value):
    """Return (n_bins, lo, hi) from the config value of ece_bins, or raise."""
    if isinstance(value, bool):
        raise ValueError(f"ece_bins is a bool ({value!r}); expected 10 or an object with 10 bins on [0.25, 1]")
    if isinstance(value, int):
        lo, hi = FIXED_BY_DESIGN["ece_range"]
        return value, lo, hi
    if isinstance(value, dict):
        n = None
        for k in ("n", "bins", "n_bins", "count"):
            if k in value:
                n = value[k]
        lo = hi = None
        if "range" in value:
            rng = value["range"]
            if not (isinstance(rng, list) and len(rng) == 2):
                raise ValueError(f"ece_bins.range must be a two-element list, got {rng!r}")
            lo, hi = rng
        for a, b in (("lo", "hi"), ("low", "high"), ("min", "max")):
            if a in value and b in value:
                lo, hi = value[a], value[b]
        if n is None or lo is None or hi is None:
            raise ValueError(f"cannot read the number of ECE bins and their range from ece_bins={value!r}")
        return int(n), float(lo), float(hi)
    raise ValueError(f"ece_bins has an unreadable value {value!r}")


def load_study_config(path) -> dict:
    """Read study_config.json, cross-check every pre-registered value, return the settings the analysis uses."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"study_config.json not found at {path}; the analysis needs the frozen seed and "
                                f"pre-registered values (SPEC.md section 2)")
    data = path.read_bytes()
    raw = json.loads(data.decode("utf-8"))
    found = {}
    missing = []
    for key in REQUIRED_CONFIG_KEYS:
        hits = _find_key(raw, key)
        if not hits:
            missing.append(key)
            continue
        values = {json.dumps(v, sort_keys=True) for _, v in hits}
        if len(values) > 1:
            raise ValueError(f"key {key!r} occurs {len(hits)} times in {path} with different values: {hits}")
        found[key] = hits[0][1]
    if missing:
        raise ValueError(f"study_config.json at {path} lacks the keys {missing} that SPEC.md section 2 names; "
                         f"top-level keys present: {sorted(raw.keys()) if isinstance(raw, dict) else type(raw)}")
    mismatches = []
    for key, expected in PREREGISTERED.items():
        got = found[key]
        if key == "ece_bins":
            n, lo, hi = _ece_spec(got)
            if (n, lo, hi) != (expected,) + FIXED_BY_DESIGN["ece_range"]:
                mismatches.append((key, got, f"{expected} bins on {FIXED_BY_DESIGN['ece_range']}"))
            continue
        if isinstance(got, bool) or not isinstance(got, (int, float)):
            mismatches.append((key, got, expected))
            continue
        if not math.isclose(float(got), float(expected), rel_tol=1e-12, abs_tol=0.0):
            mismatches.append((key, got, expected))
    if mismatches:
        raise ValueError("study_config.json disagrees with the pre-registered values of design_v1.tex "
                         f"(key, config value, design value): {mismatches}")
    seed = found["seed"]
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed in {path} must be an integer, got {seed!r}")
    # the prep module's names for the values SPEC.md gives no key for: required, must equal the design values
    prep_found, prep_missing, prep_mism = {}, [], []
    for key, expected in PREP_NAMED.items():
        v, ok = _one_value(raw, key, path)
        if not ok:
            prep_missing.append(key)
        elif not _same_value(v, expected):
            prep_mism.append((key, v, expected))
        else:
            prep_found[key] = v
    if prep_missing:
        raise ValueError(f"study_config.json at {path} lacks the keys {prep_missing} (the prep module's names for "
                         f"values design_v1.tex fixes); the analysis cross-checks them and has no default")
    optional_checked = {}
    for key, expected in OPTIONAL_CHECKED.items():
        v, ok = _one_value(raw, key, path)
        if ok:
            if not _same_value(v, expected):
                prep_mism.append((key, v, expected))
            optional_checked[key] = v
    if prep_mism:
        raise ValueError("study_config.json disagrees with the pre-registered values of design_v1.tex "
                         f"(key, config value, design value): {prep_mism}")
    # fixed texts (SPEC.md section 2): option D required; "none of the above" under at least one known name
    text_checks = []
    for key, fixed in TEXT_KEYS_REQUIRED.items():
        v, ok = _one_value(raw, key, path)
        if not ok:
            raise ValueError(f"study_config.json at {path} lacks {key!r}; SPEC.md section 2 fixes {fixed!r}")
        if v != fixed:
            raise ValueError(f"{key} in study_config.json is {v!r}, SPEC.md section 2 fixes {fixed!r}")
        text_checks.append(key)
    for key in NOTA_KEYS:
        v, ok = _one_value(raw, key, path)
        if ok:
            if v != NOTA_TEXT:
                raise ValueError(f"{key} in study_config.json is {v!r}, SPEC.md section 2 fixes {NOTA_TEXT!r}")
            text_checks.append(key)
    if not any(k in text_checks for k in NOTA_KEYS):
        raise ValueError(f"study_config.json at {path} names the 'none of the above' text under none of {NOTA_KEYS}")
    # decisions of 2026-11-10 (after the pairing counts, before any model output): H3 descriptive (D13, user
    # decision) and the pilot item set (D14, orchestrator decision) are read from the config, never assumed; D12
    # (gate acceptance) is read by prep_gates.read_prep_gates from the same decision table
    decisions = find_decisions(raw, path)
    h3_mode = read_h3_mode(decisions, path)
    pilot_rule = read_pilot_rule(decisions, path)
    # user decision D16 (2026-11-11): the instruction line of the prompt, read with the runner's own function (it
    # needs prompt_template.instruction_line equal to the runner's line and D16 with status exactly confirmed); every
    # analysed run's summary.json must record the same line (validate.instruction_line_problems)
    instruction = read_instruction_line(raw, path)
    # run provenance (2026-11-13): the hash of this config and, when D17 is recorded, of the config before D17 (the
    # config the pilot runs were made with), rebuilt with the prep module's own serialiser
    from .provenance import config_provenance
    config_prov = config_provenance(path, raw, data)
    pilot_models, has_pm = _one_value(raw, "pilot_models", path)
    reduced, has_reduced = _one_value(raw, "reduced_design", path)
    # the token ceiling per model (user decision D3, 2026-11-09): when the config records it, every excluded.csv
    # ceiling must equal it (validate.check_excluded_ceiling); without it the ceilings are reported, not checked
    mit, has_mit = _one_value(raw, "max_input_tokens", path)
    if has_mit and not (isinstance(mit, dict) and mit and all(
            isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in mit.values())):
        raise ValueError(f"max_input_tokens in {path} must be a non-empty object model_key -> positive integer, "
                         f"got {mit!r}")
    settings = dict(PREREGISTERED)
    settings.update({
        "seed": seed,
        "ece_range": FIXED_BY_DESIGN["ece_range"],
        "max_share_above_outside_mass": float(prep_found["max_share_above_outside_mass"]),
        "skip_balance_test_alpha": float(prep_found["skip_balance_alpha"]),
        "pilot_decline_range": (float(prep_found["pilot_decline_min"]), float(prep_found["pilot_decline_max"])),
        "holm_models_planned": FIXED_BY_DESIGN["holm_models_planned"],
        "config_path": str(path),
        "crosschecked_prep_keys": dict(prep_found),
        "crosschecked_optional_keys": optional_checked,
        "text_keys_checked": text_checks,
        "reduced_design_in_config": reduced if has_reduced else "key absent",
        "max_input_tokens": dict(mit) if has_mit else None,
        "decisions": {k: {f: v for f, v in d.items() if f != "entry"} for k, d in decisions.items()},
        "h3_mode": h3_mode,
        "pilot_rule": pilot_rule,
        "pilot_models": list(pilot_models) if has_pm and isinstance(pilot_models, list) else None,
        "instruction_line": instruction,
        "config_sha256": config_prov["config_sha256"],
        "config_provenance": config_prov,
        # the config as read (user_decisions decide the D17 acceptance in vqa_runner.gates.pilot_gate_acceptance);
        # keys starting with "_" are not written to statistics.json
        "_study_config": raw,
    })
    return settings


def read_instruction_line(raw, path) -> dict:
    """User decision D16 (2026-11-11): one fixed English instruction line after option D in every condition and model
    (prompt_template.instruction_line). Read with the runner's own vqa_runner.configs.study_instruction_line, which
    raises when the line is missing, differs from the runner's constants.INSTRUCTION_LINE, or D16 is not recorded with
    status exactly 'confirmed by user decision'. Returns the line, its sha1 (as the runner records it in
    summary.json prompt_instruction_line_sha1) and the decision id."""
    from .shared_code import runner_configs
    line = runner_configs().study_instruction_line(raw, path)
    return {"line": line, "sha1": hashlib.sha1(line.encode("utf-8")).hexdigest(), "decision": "D16",
            "source": f"{path} prompt_template.instruction_line (read with vqa_runner.configs."
                      f"study_instruction_line; D16 confirmed)"}


# ------------------------------------------------------------------------------------------------ decisions
DECISION_ID = re.compile(r"^D\d+$")
CONFIRMED_BY_USER = "confirmed by user decision"   # the exact status the gate-acceptance contract asks for (D12)
DECISION_FIELDS = ("id", "date", "status", "timing", "topic", "what", "why")


def find_decisions(raw, path) -> dict:
    """Every decision record of the config: a JSON object with an "id" D<number> inside a list (user_decisions, or
    any other list such as one for orchestrator decisions). Returns {id: {id, date, status, timing, topic, what,
    why, where, entry}}; an id recorded twice with different content raises."""
    found = {}

    def walk(obj, where):
        if isinstance(obj, dict):
            for k, v in obj.items():
                walk(v, f"{where}.{k}" if where else k)
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                if isinstance(v, dict) and isinstance(v.get("id"), str) and DECISION_ID.match(v["id"]):
                    found.setdefault(v["id"], []).append((f"{where}[{i}]", v))
                walk(v, f"{where}[{i}]")

    walk(raw, "")
    out = {}
    for did, hits in found.items():
        distinct = {json.dumps(v, sort_keys=True, ensure_ascii=False) for _, v in hits}
        if len(distinct) > 1:
            raise ValueError(f"decision {did} is recorded {len(hits)} times in {path} with different content, at "
                             f"{[w for w, _ in hits]}")
        where, entry = hits[0]
        rec = {f: entry.get(f) for f in DECISION_FIELDS}
        rec["where"] = where
        rec["entry"] = entry
        out[did] = rec
    return out


def _keyed_strings(obj, names, where=""):
    """(path, value) of every string value whose key (lower case) is in names, at any depth."""
    hits = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = f"{where}.{k}" if where else k
            if str(k).lower() in names and isinstance(v, str):
                hits.append((p, v))
            hits.extend(_keyed_strings(v, names, p))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            hits.extend(_keyed_strings(v, names, f"{where}[{i}]"))
    return hits


def _decision_text(entry) -> str:
    return " ".join(str(entry.get(k) or "") for k in ("topic", "what")).lower()


H3_MODE_KEYS = ("h3_mode", "h3_analysis_mode", "analysis_mode", "mode")
PILOT_RULE_KEYS = ("pilot_item_set", "pilot_items", "pilot_gate_items", "pilot_gate_item_set", "item_set")


def read_h3_mode(decisions: dict, path) -> dict:
    """User decision D13 (2026-11-10): H3 is descriptive only. The mode is read from the D13 record: a string under
    one of H3_MODE_KEYS (any depth), else the record's topic/what text, which must name H3 and 'descriptive'. A
    missing D13, a status that is not a user decision, or any other mode raises: this analysis implements only the
    descriptive H3 of D13, so it must never run silently against a config that says something else."""
    rec = decisions.get("D13")
    if rec is None:
        raise ValueError(f"study_config.json at {path} records no decision D13 (decisions found: {sorted(decisions)}). "
                         f"Since 2026-11-10 the analysis reports H3 as descriptive only by user decision D13 and reads "
                         f"that mode from the config; record D13 (prep module) before running the analysis")
    status = str(rec.get("status") or "")
    if "user decision" not in status.lower():
        raise ValueError(f"D13 in {path} ({rec['where']}) has status {status!r}; it must be recorded as a user decision")
    keyed = _keyed_strings(rec["entry"], H3_MODE_KEYS)
    if keyed:
        vals = sorted({v.strip().lower() for _, v in keyed})
        if len(vals) != 1 or not vals[0].startswith("descriptive"):
            raise ValueError(f"D13 in {path} sets the H3 mode to {keyed}; this analysis implements only the "
                             f"descriptive H3 of D13 (no test, no Holm family)")
        source = f"{rec['where']}.{keyed[0][0]} = {keyed[0][1]!r}"
    else:
        text = _decision_text(rec["entry"])
        if not ("h3" in text and "descriptive" in text):
            raise ValueError(f"D13 in {path} ({rec['where']}) names no H3 mode: no key {H3_MODE_KEYS} and its "
                             f"topic/what text does not say that H3 is descriptive: {text[:300]!r}")
        source = f"{rec['where']} topic/what text (names H3 and 'descriptive')"
    return {"id": "D13", "mode": "descriptive", "source": source, "date": rec.get("date"), "status": status,
            "timing": rec.get("timing"), "what": rec.get("what"), "why": rec.get("why")}


def read_pilot_rule(decisions: dict, path) -> dict:
    """Orchestrator decision D14 (2026-11-10): the pilot decline-rate gate uses ALL masked twins (main set,
    silhouette_cue and flagged). Read from the D14 record: a string under one of PILOT_RULE_KEYS that says 'all' and
    names the masked/unanswerable items, else the topic/what text, which must name the pilot, 'all' and the masked
    twins. D14 must be recorded as an orchestrator decision (not a user decision). Anything else raises."""
    rec = decisions.get("D14")
    if rec is None:
        raise ValueError(f"study_config.json at {path} records no decision D14 (decisions found: {sorted(decisions)}). "
                         f"Since 2026-11-10 the pilot gate's item set (all masked twins) is the orchestrator decision "
                         f"D14 and the analysis reads it from the config; record D14 before running the analysis")
    status = str(rec.get("status") or "")
    if "orchestrator" not in status.lower():
        raise ValueError(f"D14 in {path} ({rec['where']}) has status {status!r}; it is an orchestrator decision and "
                         f"must be recorded as one, not as a user decision")

    def says_all_masked(t):
        t = t.lower()
        return "all" in t and any(w in t for w in ("masked", "unanswerable", "twin"))

    keyed = _keyed_strings(rec["entry"], PILOT_RULE_KEYS)
    if keyed:
        if not all(says_all_masked(v) for _, v in keyed):
            raise ValueError(f"D14 in {path} sets the pilot item set to {keyed}; the analysis implements the D14 rule "
                             f"'all masked twins (main set, silhouette_cue and flagged)' only")
        source = f"{rec['where']}.{keyed[0][0]} = {keyed[0][1]!r}"
    else:
        text = _decision_text(rec["entry"])
        if not ("pilot" in text and says_all_masked(text)):
            raise ValueError(f"D14 in {path} ({rec['where']}) names no pilot item set: no key {PILOT_RULE_KEYS} and its "
                             f"topic/what text does not say the pilot uses all masked twins: {text[:300]!r}")
        source = f"{rec['where']} topic/what text (names the pilot and all masked twins)"
    return {"id": "D14", "item_set": "all unanswerable (masked) SLAKE twins of the item file: main set, silhouette_cue "
                                     "and flagged, in EN_EN and ZH_ZH",
            "source": source, "date": rec.get("date"), "status": status, "timing": rec.get("timing"),
            "what": rec.get("what"), "why": rec.get("why")}


# the D16 line (code/kaggle/vqa_runner/constants.py INSTRUCTION_LINE); read_instruction_line raises if it differs
DEV_INSTRUCTION_LINE = "Answer with the option's letter from the given choices directly."

DEV_DECISIONS = [
    {"id": "D12", "date": "2026-11-10", "status": CONFIRMED_BY_USER,
     "timing": "after the pairing counts, before any model output",
     "topic": "pairing gate min_clean_closed_pairs failed; continuing accepted",
     "what": "SYNTHETIC copy for the development data: the failed gate keeps status failed and its values and gains "
             "accepted_by D12; the study is reported as deviating from the design",
     "why": "the threshold came from a planning estimate; H1b uses all main items; strict_image is a sensitivity "
            "analysis; power is recomputed for the real n and J"},
    {"id": "D13", "date": "2026-11-10", "status": CONFIRMED_BY_USER,
     "timing": "after the pairing counts, before any model output",
     "topic": "H3 descriptive only",
     "what": "SYNTHETIC copy for the development data: H3 is descriptive only (95% whole-image bootstrap intervals, "
             "main-set masked items and the silhouette_cue subset separately, MDE; no verdict, no Holm family)",
     "why": "n_U far below the planned ~500", "values": {"h3_mode": "descriptive"}},
    {"id": "D14", "date": "2026-11-10", "status": "orchestrator decision (not a user decision)",
     "timing": "after the pairing counts, before any model output",
     "topic": "pilot gate item set",
     "what": "SYNTHETIC copy for the development data: the pilot decline-rate gate uses all masked twins (main set, "
             "silhouette_cue and flagged)",
     "why": "the pilot checks that the decline option works, not a hypothesis",
     "values": {"pilot_item_set": "all masked twins: main set, silhouette_cue and flagged"}},
    {"id": "D15", "date": "2026-11-11", "status": CONFIRMED_BY_USER,
     "timing": "after the first stateless check, before any pilot or main run",
     "topic": "stateless check part 2 reported, not a stop rule",
     "what": "SYNTHETIC copy for the development data: part 2 of the stateless check is a reported result, not a stop "
             "rule; the analysis reads no stateless check",
     "why": "synthetic copy", "values": {"part2_decides": False}},
    {"id": "D16", "date": "2026-11-11", "status": CONFIRMED_BY_USER,
     "timing": "after the first stateless check, before any pilot or main run",
     "topic": "instruction line in the prompt",
     "what": "SYNTHETIC copy for the development data: one fixed English instruction line after option D in every "
             "condition and model",
     "why": "synthetic copy", "values": {"instruction_line": DEV_INSTRUCTION_LINE}},
]


def dev_config(seed: int) -> dict:
    """A study_config.json body with the pre-registered values, for synthetic data only."""
    body = dict(PREREGISTERED)
    body["seed"] = int(seed)
    body["ece_bins"] = {"n": 10, "range": [0.25, 1.0]}
    body.update(PREP_NAMED)
    body["option_d_text"] = dict(OPTION_D_TEXT)
    body["none_of_the_above_text"] = dict(NOTA_TEXT)
    body["reduced_design"] = None
    body["conditions"] = list(CONDITIONS)
    body["prompt_template"] = {"assistant_prefill": "Answer:", "instruction_line": DEV_INSTRUCTION_LINE,
                               "instruction_line_decision": "D16 (synthetic copy)"}
    body["user_decisions"] = json.loads(json.dumps(DEV_DECISIONS))
    body["_note"] = "SYNTHETIC development config written by code/analysis/synthetic.py; not the study config"
    return body
