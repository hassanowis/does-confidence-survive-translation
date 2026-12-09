"""Upstream gates enforced in code (models.json "gates" and "input_limits"; design_v1.tex: the study stops if the
pairing gate fails, if the reproduction gate fails or if a pilot fails).

1. Prep pairing gate and the gate-acceptance contract (2026-11-10, user decision D12): a failed prep gate stays
   listed (gates_failed_in_pairing, its entry keeps status 'failed' and its values). The bundle is NORMAL only if
   every failed gate's entry has accepted_by naming a decision of study_config.json user_decisions whose status is
   exactly 'confirmed by user decision' (and which, as the prep module's recorded rule requires, is the one decision
   naming the gate in values.accepts_failed_gate, with values.gate_values_at_decision equal to the gate's values
   now), and the prep summary says cleared_for_main_run true with cleared_by the same decisions; otherwise it is a
   DEVELOPMENT bundle, which refuses main, pilot and fp16_control (no override).
   prep_gate_acceptance() decides it; make_bundle.py and the runner both call it (the runner on the bundle's own
   gates/prep_summary.json and study config) and the runner raises if the manifest says otherwise.
2. Evidence before main and fp16_control: the bundle must carry a passed stateless check of the model, the passed
   reproduction gate with the confirmed figure, and two complete pilots without failures on the same item files
   (a pilot whose only failure is its decline-rate gate counts when a confirmed user decision accepts it, 6.).
   Missing or failing evidence raises unless an override reason is given; the reason and the problems are then
   returned for run_config.json and printed.
3. Input limits: items of datasets other than SLAKE run only after the user has confirmed input_limits (confirmed
   by user decision D3 on 2026-11-09; configs.confirmed_decisions checks the record in study_config.json).
4. Pilot models (D5): the evidence counts only passed pilots of study_config.json pilot_models.
4a. Prompt (D16, 2026-11-11, runner 1.5.0): a stateless report or pilot summary counts only when its
   prompt_instruction_line equals the bundle study config's prompt_template.instruction_line; reports made before D16
   record none and are refused. The repro report is not affected (its prompt is the published study's).
5. Pilot items (D14, 2026-11-10): the pilot uses every masked twin the prep built (check_pilot_items compares the
   task list with the bundle's prep summary).
6. The gate-acceptance contract extended to the pilot decline-rate gate (user decision D17, 2026-11-11, runner 1.5.1):
   a pilot summary whose only check failure is its decline-rate gate counts as evidence only when exactly one decision
   of the bundle's study config names that gate of that model in values.accepts_failed_gate (pilot_gate_id), its
   status is exactly 'confirmed by user decision' and its values.gate_values_at_decision equal the summary's values
   and the evidence file's sha256 (pilot_gate_acceptance, shared with make_bundle.py). The summary is never edited:
   the gate keeps status failed and its values. Any other pilot failure stays refused. The repro tests
   (repro_report_problems) and the pilot scope tests (pilot_scope_problems: study model, D5 pilot model, item files)
   are shared with make_bundle.py --evidence too, so the builder never writes a bundle whose evidence the runner
   refuses for these reasons.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from .constants import CONFIRMED_STATUS

GATED_BY_PREP = ("main", "pilot", "fp16_control")
NEED_EVIDENCE = ("main", "fp16_control")
ACCEPTANCE_RULE = ("a failed prep gate is accepted only if its entry in the prep summary has accepted_by naming a "
                   "decision of study_config.json user_decisions whose status is exactly "
                   f"'{CONFIRMED_STATUS}', that decision is the only one naming the gate in "
                   "values.accepts_failed_gate and its values.gate_values_at_decision equal the gate's values now, "
                   "and the prep summary says cleared_for_main_run true with cleared_by those decisions; the bundle "
                   "is normal only if every failed gate is accepted, otherwise it is a development build "
                   "(gate-acceptance contract of 2026-11-10, user decision D12; the prep module's rule in "
                   "study_config.json gate_acceptance). The failed gate stays listed with its values.")


def _gate_entries(prep_summary: dict, gate: str) -> list:
    """Every object the prep summary holds under the key `gate` (the gate entry), with its path."""
    hits = []

    def walk(o, path):
        if isinstance(o, dict):
            for k, v in o.items():
                p = f"{path}.{k}" if path else k
                if k == gate and isinstance(v, dict):
                    hits.append((p, v))
                walk(v, p)
        elif isinstance(o, list):
            for i, v in enumerate(o):
                walk(v, f"{path}[{i}]")

    walk(prep_summary, "")
    return hits


def _decision_brief(d: dict) -> dict:
    return {k: d.get(k) for k in ("id", "status", "date", "timing", "topic", "what")}


# gate values only build_items.py knows; the pairing-stage entry lacks them (as code/prep/common.py)
GATE_VALUES_KNOWN_AFTER_BUILD = ("count_buildable",)


def _decision_matches_gate(gate: str, entry: dict, d: dict, decisions: list) -> list:
    """The prep module's recorded rule (study_config.json gate_acceptance.rule; code/prep/common.py
    gate_acceptance), applied here too so that every module decides the same: exactly one decision names the gate in
    values.accepts_failed_gate (this one), and every value of its values.gate_values_at_decision (count and threshold
    at least) equals the gate's value now, so an acceptance never carries over to a build with other counts."""
    why = []
    v = d.get("values") if isinstance(d.get("values"), dict) else {}
    if v.get("accepts_failed_gate") != gate:
        why.append(f"gate {gate!r}: decision {d.get('id')} names {v.get('accepts_failed_gate')!r} in "
                   f"values.accepts_failed_gate, not this gate")
    naming = [x.get("id") for x in decisions
              if isinstance(x.get("values"), dict) and x["values"].get("accepts_failed_gate") == gate]
    if len(naming) > 1:
        why.append(f"gate {gate!r}: {len(naming)} decisions name it in values.accepts_failed_gate: {naming}")
    at = v.get("gate_values_at_decision")
    if not (isinstance(at, dict) and "count" in at and "threshold" in at):
        why.append(f"gate {gate!r}: decision {d.get('id')} records no values.gate_values_at_decision with count and "
                   f"threshold: {at!r}")
    else:
        diffs = [(k, entry[k] if k in entry else "absent", val) for k, val in at.items()
                 if (k in entry and entry[k] != val) or (k not in entry and k not in GATE_VALUES_KNOWN_AFTER_BUILD)]
        if diffs:
            why.append(f"gate {gate!r}: decision {d.get('id')} was made for other gate values (key, now, at "
                       f"decision): {diffs}")
    return why


def prep_gate_acceptance(prep_summary: dict, study_config: dict, where: str = "prep summary") -> dict:
    """Decide whether the prep side clears a normal bundle (ACCEPTANCE_RULE). Returns the record written to
    BUNDLE_MANIFEST.json and run_config.json; development_reasons lists every reason the build stays a development
    build (a failed gate without accepted_by, a decision that is absent or whose status is not exactly
    'confirmed by user decision', cleared_for_main_run not true, cleared_by naming other decisions, or the prep
    summary's clearing fields contradicting the rule). Raises ValueError on a malformed summary or config, and when a
    gate listed as failed has an entry whose status is not 'failed' (the failure must stay visible); every value is
    in the message."""
    if not isinstance(prep_summary, dict):
        raise ValueError(f"{where} is not a JSON object: {type(prep_summary).__name__}")
    failed = prep_summary.get("gates_failed_in_pairing")
    if not (isinstance(failed, list) and all(isinstance(g, str) and g for g in failed)):
        raise ValueError(f"{where} has no gates_failed_in_pairing list of gate names (got {failed!r}); keys: "
                         f"{sorted(prep_summary)}")
    if len(set(failed)) != len(failed):
        raise ValueError(f"{where}: gates_failed_in_pairing repeats a gate: {failed}")
    ud = study_config.get("user_decisions", []) if isinstance(study_config, dict) else None
    if not (isinstance(ud, list) and all(isinstance(d, dict) and "id" in d for d in ud)):
        raise ValueError(f"study_config.json user_decisions must be a list of objects with an id, got {ud!r:.200}")
    ids = [d["id"] for d in ud]
    if len(set(ids)) != len(ids):
        raise ValueError(f"study_config.json user_decisions repeats an id: {ids}")
    decisions = {d["id"]: d for d in ud}
    gates, accepted, unaccepted, accepting = {}, [], [], set()
    for g in failed:
        hits = _gate_entries(prep_summary, g)
        if len({json.dumps({k: e.get(k) for k in ("status", "accepted_by")}, sort_keys=True) for _, e in hits}) > 1:
            raise ValueError(f"{where}: the entries of gate {g} disagree on status/accepted_by: "
                             f"{[(p, e.get('status'), e.get('accepted_by')) for p, e in hits]}")
        hits.sort(key=lambda h: (h[0] != f"gates.{g}", h[0]))  # prefer gates.<name>
        rec = {"entry_path": None, "status": None, "values": None, "accepted_by": [], "decisions": {},
               "accepted": False, "not_accepted_because": []}
        if not hits:
            rec["not_accepted_because"].append(f"{where} has no entry for gate {g!r}, so no accepted_by")
        else:
            path, entry = hits[0]
            status = entry.get("status")
            if not (isinstance(status, str) and status.strip().lower() == "failed"):
                raise ValueError(f"{where} lists {g!r} in gates_failed_in_pairing but its entry {path} has status "
                                 f"{status!r}; the failed status must stay visible")
            rec.update(entry_path=path, status=status,
                       values={k: v for k, v in entry.items()
                               if k not in ("status", "accepted_by", "acceptance", "acceptance_refused")})
            acc = entry.get("accepted_by")
            if acc in (None, "", []):
                rec["not_accepted_because"].append(f"gate {g!r}: no accepted_by in {path}")
            else:
                acc_ids = [acc] if isinstance(acc, str) else acc
                if not (isinstance(acc_ids, list) and all(isinstance(a, str) and a for a in acc_ids)):
                    raise ValueError(f"{where}: {path}.accepted_by = {acc!r} is neither a decision id nor a list of "
                                     f"ids")
                rec["accepted_by"] = list(acc_ids)
                for a in acc_ids:
                    d = decisions.get(a)
                    if d is None:
                        rec["not_accepted_because"].append(
                            f"gate {g!r}: accepted_by {a!r} is not in study_config.json user_decisions "
                            f"(ids present: {ids})")
                        continue
                    rec["decisions"][a] = _decision_brief(d)
                    if d.get("status") != CONFIRMED_STATUS:
                        rec["not_accepted_because"].append(
                            f"gate {g!r}: decision {a} has status {d.get('status')!r}, not exactly "
                            f"{CONFIRMED_STATUS!r}")
                    rec["not_accepted_because"].extend(_decision_matches_gate(g, entry, d, ud))
        rec["accepted"] = not rec["not_accepted_because"]
        gates[g] = rec
        if rec["accepted"]:
            accepted.append(g)
            accepting.update(rec["accepted_by"])
        else:
            unaccepted.append(g)
    cleared, cleared_by = prep_summary.get("cleared_for_main_run"), prep_summary.get("cleared_by")
    dev_flag = prep_summary.get("development_build_with_failed_gates")
    why_not = prep_summary.get("cleared_for_main_run_why_not")
    reasons = []   # each one keeps the build a development build (the contract: otherwise it stays development)
    for g in unaccepted:
        reasons.extend(gates[g]["not_accepted_because"])
    if unaccepted and cleared is True:
        reasons.append(f"inconsistent prep summary: cleared_for_main_run is true (cleared_by {cleared_by!r}) although "
                       f"the failed gate(s) {unaccepted} are not accepted by a confirmed user decision")
    if unaccepted and dev_flag is False:
        reasons.append(f"inconsistent prep summary: development_build_with_failed_gates is false although "
                       f"{unaccepted} failed and are not accepted")
    if failed and not unaccepted:
        if cleared is not True:
            reasons.append(f"every failed gate is accepted ({sorted(accepting)}), but {where} says "
                           f"cleared_for_main_run = {cleared!r} (why not: {why_not!r})")
        elif not (isinstance(cleared_by, list) and sorted(cleared_by) == sorted(accepting)):
            reasons.append(f"inconsistent prep summary: cleared_by {cleared_by!r} differs from the decisions that "
                           f"accept the failed gates {sorted(accepting)}")
    if not failed:
        if cleared is False:
            reasons.append(f"{where} says cleared_for_main_run = false (why not: {why_not!r})")
        if dev_flag is True:
            reasons.append(f"inconsistent prep summary: development_build_with_failed_gates is true but no gate "
                           f"failed")
    return {"rule": ACCEPTANCE_RULE, "failed_gates": list(failed), "gates": gates, "accepted_gates": accepted,
            "unaccepted_gates": unaccepted, "accepting_decisions": sorted(accepting),
            "cleared_for_main_run": cleared, "cleared_by": cleared_by,
            "development_build_with_failed_gates_in_prep_summary": dev_flag,
            "development_build": bool(reasons), "development_reasons": reasons}


# The pilot decline-rate gate under the gate-acceptance contract (user decision D17, 2026-11-11)
PILOT_GATE = "pilot_decline_rate"
PILOT_VALUE_KEYS = ("model_key", "decline_rate", "rows", "n_declined", "range", "summary_sha256", "bundle_content_id",
                    "item_files_sha256")
PILOT_ACCEPTANCE_RULE = ("a failed pilot decline-rate gate is accepted only if the pilot summary is complete with its "
                         "checks decided, its only check failure (also the only stopping one) is that gate's line, "
                         "exactly one decision of study_config.json user_decisions names the gate of that model in "
                         "values.accepts_failed_gate ('pilot_decline_rate:<model_key>'), its status is exactly "
                         f"'{CONFIRMED_STATUS}', and its values.gate_values_at_decision "
                         f"({', '.join(PILOT_VALUE_KEYS)}) equal the summary's values and the evidence file's sha256 "
                         "now; the range must be the "
                         "pre-registered one (models.json instrument_rules.pilot_decline_range). The summary is not "
                         "edited: the gate keeps status failed and its values (user decision D17, 2026-11-11, the "
                         "gate-acceptance contract of D12 extended to this gate).")


def pilot_gate_id(model_key: str) -> str:
    return f"{PILOT_GATE}:{model_key}"


def pilot_decline_failure_text(rate: float, rows: int, lo, hi) -> str:
    """The check-failure line checks.py writes when a pilot's pooled decline rate lies outside [lo, hi] (the same
    format string)."""
    return (f"pilot: decline rate {rate:.4f} (EN_EN and ZH_ZH pooled, {rows} rows) outside [{lo}, {hi}]: the study "
            f"stops (design_v1.tex, Unanswerable items)")


def _is_number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def pilot_gate_acceptance(summary: dict, study_config: dict, summary_sha256: str, decline_range,
                          where: str = "pilot summary") -> dict:
    """Decide whether a pilot summary whose checks failed is accepted under PILOT_ACCEPTANCE_RULE. Returns the record
    written to BUNDLE_MANIFEST.json, GATE_DECISIONS.txt and run_config.json: gate, model_key, status 'failed', values
    (the gate's values now), failure, accepted_by (the decisions naming the gate), decisions, accepted and
    not_accepted_because (every reason, with the values). Raises ValueError on a malformed study config."""
    ud = study_config.get("user_decisions", []) if isinstance(study_config, dict) else None
    if not (isinstance(ud, list) and all(isinstance(d, dict) and "id" in d for d in ud)):
        raise ValueError(f"study_config.json user_decisions must be a list of objects with an id, got {ud!r:.200}")
    s = summary if isinstance(summary, dict) else {}
    mk = s.get("model_key")
    gate = pilot_gate_id(mk)
    why = []
    rec = {"gate": gate, "model_key": mk, "evidence": where, "status": "failed", "values": None, "failure": None,
           "accepted_by": [], "decisions": {}, "accepted": False, "not_accepted_because": why}
    if not isinstance(summary, dict):
        why.append(f"{where} is not a JSON object: {type(summary).__name__}")
        return rec
    if s.get("run_mode") != "pilot" or s.get("status") != "complete" or s.get("checks_decided") is not True:
        why.append(f"{where}: run_mode {s.get('run_mode')!r}, status {s.get('status')!r}, checks_decided "
                   f"{s.get('checks_decided')!r} (a complete pilot with its checks decided is required)")
    pdr = (s.get("two_proportion_skip_tests") or {}).get("pilot_decline_rate")
    if not isinstance(pdr, dict):
        why.append(f"{where} records no two_proportion_skip_tests.pilot_decline_rate (got {pdr!r:.200})")
        return rec
    rate, rows, rng = pdr.get("pooled"), pdr.get("rows"), pdr.get("range")
    if not (_is_number(rate) and isinstance(rows, int) and not isinstance(rows, bool) and rows > 0
            and isinstance(rng, list) and len(rng) == 2 and all(_is_number(x) for x in rng)):
        why.append(f"{where}: pilot_decline_rate pooled {rate!r}, rows {rows!r}, range {rng!r} are not a rate, a row "
                   f"count and an interval")
        return rec
    n = round(rate * rows)
    if abs(rate * rows - n) > 1e-9:
        why.append(f"{where}: decline rate {rate!r} x {rows} rows = {rate * rows!r} is not a whole number of declines")
    gates = s.get("gates") if isinstance(s.get("gates"), dict) else {}
    values = {"model_key": mk, "decline_rate": rate, "rows": rows, "n_declined": n, "range": list(rng),
              "summary_sha256": summary_sha256, "bundle_content_id": gates.get("bundle_content_id"),
              "item_files_sha256": s.get("item_files_sha256")}
    lo, hi = rng
    text = pilot_decline_failure_text(rate, rows, lo, hi)
    rec.update(values=values, failure=text)
    if list(rng) != list(decline_range):
        why.append(f"{where}: pilot range {list(rng)} differs from the pre-registered range {list(decline_range)} "
                   f"(models.json instrument_rules.pilot_decline_range)")
    if lo <= rate <= hi:
        why.append(f"{where}: decline rate {rate!r} lies inside [{lo}, {hi}]: the decline-rate gate did not fail, so "
                   f"there is no failed gate to accept")
    if s.get("check_failures") != [text]:
        why.append(f"{where}: check_failures {s.get('check_failures')!r} are not exactly the decline-rate gate's "
                   f"failure [{text!r}]; only that failure can be accepted")
    if s.get("check_failures_stopping") != [text]:
        why.append(f"{where}: check_failures_stopping {s.get('check_failures_stopping')!r} is not exactly "
                   f"[{text!r}]")
    if s.get("dropped_model_datasets"):
        why.append(f"{where}: dropped_model_datasets {s.get('dropped_model_datasets')!r} is not empty")
    naming = [d for d in ud if isinstance(d.get("values"), dict) and d["values"].get("accepts_failed_gate") == gate]
    rec["accepted_by"] = [d["id"] for d in naming]
    rec["decisions"] = {d["id"]: _decision_brief(d) for d in naming}
    if not naming:
        why.append(f"gate {gate!r}: no decision of study_config.json user_decisions names it in "
                   f"values.accepts_failed_gate (decisions present: {[d['id'] for d in ud]})")
    elif len(naming) > 1:
        why.append(f"gate {gate!r}: {len(naming)} decisions name it in values.accepts_failed_gate: "
                   f"{rec['accepted_by']}")
    for d in naming:
        if d.get("status") != CONFIRMED_STATUS:
            why.append(f"gate {gate!r}: decision {d['id']} has status {d.get('status')!r}, not exactly "
                       f"{CONFIRMED_STATUS!r}")
        at = d["values"].get("gate_values_at_decision")
        if not isinstance(at, dict):
            why.append(f"gate {gate!r}: decision {d['id']} records no values.gate_values_at_decision: {at!r}")
            continue
        missing = [k for k in PILOT_VALUE_KEYS if k not in at]
        extra = sorted(k for k in at if k not in PILOT_VALUE_KEYS)
        if missing or extra:
            why.append(f"gate {gate!r}: decision {d['id']} values.gate_values_at_decision lacks {missing} / has "
                       f"keys this rule does not know {extra} (needs exactly {list(PILOT_VALUE_KEYS)})")
        diffs = [(k, values[k], at[k]) for k in PILOT_VALUE_KEYS if k in at and at[k] != values[k]]
        if diffs:
            why.append(f"gate {gate!r}: decision {d['id']} was made for other gate values (key, now, at decision): "
                       f"{diffs}")
    rec["accepted"] = not why
    return rec


def read_manifest(bundle) -> dict:
    p = Path(bundle) / "BUNDLE_MANIFEST.json"
    if not p.is_file():
        raise FileNotFoundError(f"{p} not found: the bundle was not built by make_bundle.py")
    with open(p, encoding="utf-8") as fh:
        m = json.load(fh)
    if "upstream_gates" not in m:
        raise ValueError(f"{p} has no upstream_gates (bundle_format {m.get('bundle_format')!r}): rebuild the bundle "
                         f"with the current make_bundle.py")
    return m


def _load(bundle, rel):
    with open(Path(bundle) / rel, encoding="utf-8") as fh:
        return json.load(fh)


def instruction_line_problem(rel: str, d: dict, expected: str):
    """D16 (2026-11-11): a stateless report or pilot summary counts as evidence only when it records the instruction
    line of the bundle's study config (made with the same prompt). Returns the problem text or None. Reports of
    runner 1.4.0 and earlier record no line and are refused."""
    got = d.get("prompt_instruction_line") if isinstance(d, dict) else None
    if got is None:
        return (f"{rel}: records no prompt_instruction_line: it was made with the prompt before user decision D16 "
                f"(2026-11-11), the bundle's study config has {expected!r}; run it again with this bundle")
    if got != expected:
        return f"{rel}: prompt_instruction_line {got!r} differs from the bundle's study config {expected!r} (D16)"
    return None


def repro_report_problems(d: dict, rep: dict) -> list:
    """Every reason a repro_report.json is not the passed reproduction gate of models.json repro (`rep`): passed true,
    not a smoke run, the confirmed published figure and the tolerance of models.json. Empty: passed. Shared by
    evidence_check (on Kaggle) and make_bundle.py --evidence (before anything is written)."""
    bad = []
    if d.get("passed") is not True:
        bad.append(f"passed = {d.get('passed')!r} (delta {d.get('delta_pts')} points)")
    if d.get("smoke_only_gate_not_decided") is not False:
        bad.append("a smoke run, gate not decided")
    if d.get("status_of_published_figure") != "confirmed":
        bad.append(f"published figure status {d.get('status_of_published_figure')!r}")
    if d.get("published_accuracy") != rep["published_accuracy"]:
        bad.append(f"published accuracy {d.get('published_accuracy')!r} vs models.json {rep['published_accuracy']!r}")
    if d.get("tolerance_pts") != rep["tolerance_pts"]:
        bad.append(f"tolerance {d.get('tolerance_pts')!r} vs models.json {rep['tolerance_pts']!r}")
    return bad


def pilot_scope_problems(d: dict, models_cfg: dict, item_files_sha256: dict, pilot_models=None,
                         against: str = "this run's") -> list:
    """Every reason a pilot summary is not a pilot of this study on these item files: its model must be a study model
    of models.json and, when pilot_models is given, a confirmed pilot model (study_config.json pilot_models, D5); its
    item_files_sha256 must be recorded and each file in it must have the same sha256 in item_files_sha256 (on Kaggle
    the run's item files, in make_bundle.py the bundle's). Empty: in scope. Shared by evidence_check and
    make_bundle.py --evidence."""
    bad = []
    if d.get("model_key") not in models_cfg["models"]:
        bad.append(f"model {d.get('model_key')!r} is not a study model")
    pil_files = d.get("item_files_sha256")
    if not isinstance(pil_files, dict) or not pil_files:
        bad.append("no item_files_sha256 in the pilot summary")
    else:
        diff = {n: (h, item_files_sha256.get(n)) for n, h in pil_files.items() if item_files_sha256.get(n) != h}
        if diff:
            bad.append(f"pilot item files differ from {against} (name: pilot, now): {diff}")
    if pilot_models is not None and d.get("model_key") not in pilot_models:
        bad.append(f"model {d.get('model_key')!r} is not a confirmed pilot model {list(pilot_models)} (D5)")
    return bad


def evidence_problems(bundle, manifest: dict, model_key: str, models_cfg: dict, item_files_sha256: dict,
                      pilot_models=None, instruction_line=None, study_config=None) -> list:
    """Every reason the bundle's evidence does not clear a main / fp16_control run of model_key (empty: cleared);
    evidence_check gives the same list with the accepted pilot gates (D17)."""
    return evidence_check(bundle, manifest, model_key, models_cfg, item_files_sha256, pilot_models, instruction_line,
                          study_config)["problems"]


def evidence_check(bundle, manifest: dict, model_key: str, models_cfg: dict, item_files_sha256: dict,
                   pilot_models=None, instruction_line=None, study_config=None) -> dict:
    """{"problems": every reason the bundle's evidence does not clear a main / fp16_control run of model_key (empty:
    cleared), "pilot_gates_accepted": the pilot_gate_acceptance record of every counted pilot whose failed
    decline-rate gate a confirmed user decision accepts (D17), "pilot_acceptance_by_file": that decision for every
    pilot summary with check failures, counted or not}.
    pilot_models: the two confirmed pilot models (study_config.json pilot_models, user decision D5); a passed pilot
    of another model is listed and not counted. None (local smoke configs only): any two study models.
    instruction_line: the bundle study config's prompt_template.instruction_line (D16); None reads it from
    <bundle>/config/study_config.json. Stateless reports and pilot summaries must record the same line; the repro
    report (its own published prompt) is not affected. study_config: the bundle's study config (its user_decisions
    decide the pilot gate acceptance, D17); None reads <bundle>/config/study_config.json."""
    from .configs import sha256_file

    if instruction_line is None or study_config is None:
        from .configs import load_json, study_instruction_line

        sc = Path(bundle) / "config" / "study_config.json"
        raw = load_json(sc)
        if instruction_line is None:
            instruction_line = study_instruction_line(raw, sc, smoke=True)
        if study_config is None:
            study_config = raw
    ev = manifest["upstream_gates"]["evidence"]
    by_kind = {}
    for rel, meta in ev.items():
        by_kind.setdefault(meta["kind"], []).append((rel, meta))
    problems = []
    # stateless check of this model
    st = [(rel, m) for rel, m in by_kind.get("stateless", []) if m["model_key"] == model_key]
    if not st:
        problems.append(f"no stateless_check report of {model_key} in the bundle")
    for rel, _ in st:
        d = _load(bundle, rel)
        if d.get("passed") is not True or d.get("model_key") != model_key:
            problems.append(f"{rel}: stateless check of {d.get('model_key')} passed = {d.get('passed')!r}, failures "
                            f"{d.get('failures')}")
        why = instruction_line_problem(rel, d, instruction_line)
        if why:
            problems.append(why)
    # reproduction gate
    rep = models_cfg["repro"]
    rp = [(rel, m) for rel, m in by_kind.get("repro", []) if m["model_key"] == rep["model_key"]]
    if not rp:
        problems.append(f"no repro_report.json of {rep['model_key']} in the bundle")
    for rel, _ in rp:
        d = _load(bundle, rel)
        bad = repro_report_problems(d, rep)
        if bad:
            problems.append(f"{rel}: " + "; ".join(bad))
    # two pilots
    good_pilots, accepted, by_file = set(), [], {}
    for rel, meta in by_kind.get("pilot", []):
        d = _load(bundle, rel)
        bad = []
        acc = None
        if d.get("run_mode") != "pilot" or d.get("status") != "complete" or d.get("checks_decided") is not True:
            bad.append(f"run_mode {d.get('run_mode')!r}, status {d.get('status')!r}, checks decided "
                       f"{d.get('checks_decided')!r}")
        if d.get("check_failures"):
            # D17: only a failed decline-rate gate that a confirmed user decision accepts for exactly these values
            acc = pilot_gate_acceptance(d, study_config, sha256_file(Path(bundle) / rel),
                                        models_cfg["instrument_rules"]["pilot_decline_range"], where=rel)
            by_file[rel] = acc
            if not acc["accepted"]:
                bad.append(f"check failures {d.get('check_failures')}, not accepted by a confirmed user decision "
                           f"({acc['not_accepted_because']})")
        bad += pilot_scope_problems(d, models_cfg, item_files_sha256, pilot_models)
        why = instruction_line_problem(rel, d, instruction_line)
        if why:
            bad.append(why.split(": ", 1)[1])
        if bad:
            problems.append(f"{rel}: " + "; ".join(bad))
        else:
            good_pilots.add(d["model_key"])
            if acc is not None:
                accepted.append(acc)
    if pilot_models is not None:
        missing = [m for m in pilot_models if m not in good_pilots]
        if missing:
            problems.append(f"no passed pilot of the confirmed pilot model(s) {missing} in the bundle (D5: "
                            f"{list(pilot_models)}); passed pilots found: {sorted(good_pilots)}")
    elif len(good_pilots) < 2:
        problems.append(f"{len(good_pilots)} passed pilot(s) of different models in the bundle "
                        f"({sorted(good_pilots)}); the design needs two")
    return {"problems": problems, "pilot_gates_accepted": accepted, "pilot_acceptance_by_file": by_file}


def bundle_gate_acceptance(bundle, manifest: dict, study_config_path=None) -> dict:
    """The gate-acceptance rule decided again on the bundle's own gates/prep_summary.json and study config (default:
    <bundle>/config/study_config.json). Raises if BUNDLE_MANIFEST.json says otherwise (development_build or the
    failed gates), so a hand-edited manifest cannot turn a development bundle into a normal one."""
    ug = manifest["upstream_gates"]
    rel = ug.get("prep_summary")
    if not rel:
        raise ValueError(f"BUNDLE_MANIFEST.json upstream_gates has no prep_summary path; keys: {sorted(ug)}")
    ps_path = Path(bundle) / rel
    sc_path = Path(study_config_path) if study_config_path else Path(bundle) / "config" / "study_config.json"
    for p in (ps_path, sc_path):
        if not p.is_file():
            raise FileNotFoundError(f"{p} not found: the gate-acceptance rule needs the prep summary and the study "
                                    f"config of the bundle")
    acc = prep_gate_acceptance(_load(bundle, rel), json.loads(sc_path.read_text(encoding="utf-8")),
                               where=f"bundle {rel}")
    diff = []
    if bool(ug.get("development_build")) != acc["development_build"]:
        diff.append(f"development_build: manifest {ug.get('development_build')!r}, decided now "
                    f"{acc['development_build']!r} ({acc['development_reasons']})")
    if list(ug.get("prep_pairing_gates_failed", [])) != acc["failed_gates"]:
        diff.append(f"failed gates: manifest {ug.get('prep_pairing_gates_failed')!r}, prep summary "
                    f"{acc['failed_gates']!r}")
    if diff:
        raise RuntimeError(f"BUNDLE_MANIFEST.json disagrees with the gate-acceptance rule applied to the bundle's "
                           f"{rel} and {sc_path}: {diff}; rebuild the bundle with make_bundle.py")
    return acc


def check_bundle_gates(bundle, mode: str, model_key: str, models_cfg: dict, item_files_sha256: dict,
                       override: str = "", pilot_models=None, study_config_path=None) -> dict:
    """Raise if the bundle does not clear this run; return the record written to run_config.json."""
    m = read_manifest(bundle)
    ug = m["upstream_gates"]
    acc = bundle_gate_acceptance(bundle, m, study_config_path)
    rec = {"bundle_content_id": m.get("content_id"), "prep_pairing_gates_failed": acc["failed_gates"],
           "prep_gates_accepted": acc["accepted_gates"], "prep_gates_accepted_by": acc["accepting_decisions"],
           "prep_gates_not_accepted": acc["unaccepted_gates"],
           "development_build": acc["development_build"], "development_reasons": acc["development_reasons"],
           "evidence_files": sorted(ug["evidence"]),
           "evidence_problems": [], "override_reason": None,
           "pilot_models": list(pilot_models) if pilot_models is not None else None,
           "pilot_gates_accepted": [], "pilot_gates_accepted_by": []}
    if acc["accepted_gates"]:
        print(f"[gates] prep gate(s) {acc['accepted_gates']} FAILED and stay reported; accepted by the confirmed "
              f"user decision(s) {acc['accepting_decisions']} (gate-acceptance contract): a normal bundle", flush=True)
    if acc["development_build"] and mode in GATED_BY_PREP:
        raise RuntimeError(f"the bundle is a development build: the prep module's pairing gates failed "
                           f"({acc['failed_gates']}) and are not accepted by a confirmed user decision "
                           f"({acc['development_reasons']}), and the design stops the study, so {mode} does not "
                           f"run (models.json gates.prep_pairing; no override). stateless_check and repro may run.")
    if mode in NEED_EVIDENCE:
        from .configs import load_json, study_instruction_line

        sc = Path(study_config_path) if study_config_path else Path(bundle) / "config" / "study_config.json"
        sc_raw = load_json(sc)
        line = study_instruction_line(sc_raw, sc, smoke=True)
        rec["prompt_instruction_line"] = line
        ev = evidence_check(bundle, m, model_key, models_cfg, item_files_sha256, pilot_models,
                            instruction_line=line, study_config=sc_raw)
        problems = ev["problems"]
        rec["evidence_problems"] = problems
        # D17: the bundle builder decided the same rule on the same files; a manifest that says otherwise was edited
        # or built by other code
        if "pilot_gates_accepted" in ug:
            built = sorted(a["gate"] for a in ug["pilot_gates_accepted"])
            now = sorted(a["gate"] for a in ev["pilot_acceptance_by_file"].values() if a["accepted"])
            if built != now:
                raise RuntimeError(f"BUNDLE_MANIFEST.json lists the accepted pilot gates {built}, but the rule applied "
                                   f"now to the bundle's evidence and {sc} accepts {now}; rebuild the bundle with "
                                   f"make_bundle.py")
        rec["pilot_gates_accepted"] = [{k: a[k] for k in ("gate", "model_key", "evidence", "status", "values",
                                                          "failure", "accepted_by", "decisions")}
                                       for a in ev["pilot_gates_accepted"]]
        rec["pilot_gates_accepted_by"] = sorted({i for a in ev["pilot_gates_accepted"] for i in a["accepted_by"]})
        for a in ev["pilot_gates_accepted"]:
            v = a["values"]
            print(f"[gates] pilot {a['model_key']}: decline-rate gate FAILED ({v['decline_rate']:.4f}, "
                  f"{v['n_declined']} of {v['rows']} declined, range {v['range']}) and stays reported; accepted by "
                  f"the confirmed user decision {', '.join(a['accepted_by'])} (gate {a['gate']}, evidence "
                  f"{a['evidence']})", flush=True)
        if problems:
            if not (isinstance(override, str) and override.strip()):
                raise RuntimeError(f"{mode} of {model_key} is not cleared by the gate evidence in the bundle "
                                   f"(models.json gates.evidence_before_main): {problems}. Add the passed reports with "
                                   f"make_bundle.py --evidence (runbook part C), or set GATES_OVERRIDE to a written "
                                   f"reason, which is recorded.")
            rec["override_reason"] = override.strip()
            print(f"[gates] OVERRIDE of the missing/failing gate evidence, reason: {override.strip()!r}; problems: "
                  f"{problems}", flush=True)
    return rec


def check_pilot_items(bundle, task_report: dict, local_smoke: bool) -> dict:
    """D14 (orchestrator decision, 2026-11-10): the pilot uses every masked twin the prep built, in the main set or
    not (silhouette_cue, flagged). The SLAKE unanswerable items in the pilot's task list must equal the prep
    summary's count in the bundle (unanswerable.main_set + unanswerable.flagged), else raise with both counts. Local
    smoke bundles carry a fake prep summary without these counts: recorded as not checked."""
    m = read_manifest(bundle)
    rel = m["upstream_gates"].get("prep_summary")
    ps = _load(bundle, rel) if rel else {}
    un = ps.get("unanswerable") if isinstance(ps, dict) else None
    n = task_report.get("unanswerable_items_by_dataset", {}).get("slake", 0)
    if not (isinstance(un, dict) and isinstance(un.get("main_set"), int) and isinstance(un.get("flagged"), int)):
        if local_smoke:
            return {"checked": False, "why": f"local smoke: the prep summary {rel} has no unanswerable counts",
                    "pilot_slake_unanswerable_items": n}
        raise ValueError(f"the bundle's prep summary {rel} has no unanswerable.main_set / unanswerable.flagged counts "
                         f"(got {un!r:.300}); the pilot cannot be checked against the masked twins the prep built "
                         f"(D14)")
    want = un["main_set"] + un["flagged"]
    rec = {"checked": True, "pilot_slake_unanswerable_items": n, "prep_built_masked_twins": want,
           "prep_main_set": un["main_set"], "prep_out_of_main_set": un["flagged"],
           "prep_silhouette_cue": un.get("silhouette_cue_flagged")}
    if n != want:
        raise RuntimeError(f"pilot (D14: every masked twin): the task list holds {n} SLAKE unanswerable items, but the "
                           f"prep built {want} ({un['main_set']} in the main set + {un['flagged']} out of it, "
                           f"{un.get('silhouette_cue_flagged')} of them silhouette_cue) according to {rel}")
    return rec


def check_input_limits_status(models_cfg: dict, datasets, local_smoke: bool) -> dict:
    il = models_cfg["input_limits"]
    other = sorted(set(datasets) - {"slake"})
    if other and il["status"] != "confirmed" and not local_smoke:
        raise RuntimeError(f"items of {other} run only after the user confirms models.json input_limits (status "
                           f"{il['status']!r}): the pixel cap {il['max_image_pixels']} and the token ceilings "
                           f"{il['max_input_tokens']} decide which items are sent and which are excluded")
    return {"status": il["status"], "datasets_other_than_slake": other}
