"""The pilot decline-rate gate under the gate-acceptance contract (user decision D17, 2026-11-11; code/SPEC.md 3.4).

The medgemma_4b pilot (bundle 72209f075bf34e36, runner 1.5.0) finished complete with one check failure, its
decline-rate gate (2 of 76 masked-twin answers declined, EN_EN and ZH_ZH pooled, outside [0.20, 0.95]). D17 accepts
that failure as a reported deviation, as D12 accepted the failed pairing gate: the pilot summary.json is never
edited and the gate keeps status failed and its values everywhere.

The analysis accepts such a pilot ONLY through the runner's own vqa_runner.gates.pilot_gate_acceptance (imported
from code/kaggle, shared with the runner on Kaggle and make_bundle.py --evidence), called with the run folder's
summary.json as the evidence (its sha256 must equal gate_values_at_decision.summary_sha256) and the study config's
user_decisions, and only if, in addition:
- the accepting decision is exactly D17 (the only decision the analysis knows for this gate);
- the analysis's own recount from the pilot rows (all masked twins, EN_EN and ZH_ZH pooled, D14) gives the same rows,
  n_declined and decline_rate as D17 values.gate_values_at_decision.
Anything else is refused and stops the analysis exactly as before D17: another model's failing pilot, an extra or
different failure, an incomplete run, D17 missing or with a status that is not exactly 'confirmed by user decision',
a second decision naming the gate, other values or sha256, a recount that differs.

The accepted gate is reported (statistics.json design_deviation_D17, analysis_report.md) as failed and accepted by
D17, and that model's EN_EN vs ZH_ZH decline comparison on the masked items (H3, descriptive, D13) carries the label
H3_FLOOR_LABEL: it is not interpreted (floor).
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from .loading import SUMMARY_FIELDS_NOT_KEPT
from .shared_code import runner_gates

ACCEPTING_DECISIONS = ("D17",)
PILOT_CONDITIONS = ("EN_EN", "ZH_ZH")
RECOUNT_KEYS = ("rows", "n_declined", "decline_rate")
H3_FLOOR_LABEL = "not interpreted (floor; D17)"


def masked_pilot_rows(rows):
    """The pilot rows the gate counts: SLAKE masked twins (kind unanswerable) in EN_EN and ZH_ZH (D14: all of them)."""
    return rows[(rows["run_mode"] == "pilot") & (rows["dataset"] == "slake") & (rows["kind"] == "unanswerable")
                & rows["condition"].isin(list(PILOT_CONDITIONS))]


def recount(un) -> dict:
    """The analysis's own count of the gate from the selected pilot rows."""
    return {"rows": int(len(un)), "n_declined": int(un["declined"].sum()),
            "decline_rate": float(un["declined"].mean()) if len(un) else None}


def _same(a, b, key) -> bool:
    if key == "decline_rate":
        return (isinstance(a, float) and isinstance(b, (int, float)) and not isinstance(b, bool)
                and math.isclose(a, float(b), rel_tol=1e-12, abs_tol=0.0))
    return isinstance(b, int) and not isinstance(b, bool) and a == b


def accept_failed_pilot(summary, settings: dict, counted, where: str) -> dict:
    """Decide whether a pilot run folder's failed decline-rate gate is accepted (D17). summary: the folder's summary
    as loading.load_run_summaries returns it (the file under _file is read again and hashed: the evidence);
    counted: recount() of the folder's or model's masked pilot rows, or None. Returns the record (accepted,
    not_accepted_because with every reason and value); never accepts without the runner's function."""
    why = []
    rec = {"gate": None, "model_key": None, "status": "failed", "values": None, "failure": None, "accepted_by": [],
           "decisions": {}, "evidence": where, "summary_file": None, "summary_sha256": None, "recount": counted,
           "rule": None, "accepted": False, "not_accepted_because": why}
    if not isinstance(summary, dict) or not summary.get("_file"):
        why.append(f"{where}: no summary.json of the run folder to serve as the evidence")
        return rec
    p = Path(summary["_file"])
    data = p.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    doc = json.loads(data.decode("utf-8"))
    if {k: v for k, v in doc.items() if k not in SUMMARY_FIELDS_NOT_KEPT} != \
            {k: v for k, v in summary.items() if not k.startswith("_")}:
        why.append(f"{p} differs from the summary loaded at the start of the analysis (changed while it ran)")
    study = settings.get("_study_config")
    if not isinstance(study, dict):
        why.append("the settings carry no study config (config.load_study_config keeps it under _study_config): "
                   "the user decisions cannot be read")
        return rec
    g = runner_gates()
    r = g.pilot_gate_acceptance(doc, study, sha, list(settings["pilot_decline_range"]), where=str(p))
    rec.update(gate=r["gate"], model_key=r["model_key"], values=r["values"], failure=r["failure"],
               accepted_by=list(r["accepted_by"]), decisions=r["decisions"], summary_file=str(p),
               summary_sha256=sha, rule=g.PILOT_ACCEPTANCE_RULE)
    why.extend(r["not_accepted_because"])
    if r["accepted"] and list(r["accepted_by"]) != list(ACCEPTING_DECISIONS):
        why.append(f"gate {r['gate']!r} is accepted by {r['accepted_by']}; the analysis accepts a failed pilot gate "
                   f"only by {list(ACCEPTING_DECISIONS)}")
    # the analysis's own recount of the gate (D14 item set, EN_EN and ZH_ZH pooled) against the decision's values
    naming = [d for d in study.get("user_decisions") or [] if isinstance(d, dict) and d.get("id") in r["accepted_by"]]
    at = (naming[0].get("values") or {}).get("gate_values_at_decision") if len(naming) == 1 and \
        isinstance(naming[0].get("values"), dict) else None
    if counted is None:
        why.append(f"{where}: no recount of the pilot rows")
    elif isinstance(at, dict):
        diffs = [(k, counted.get(k), at.get(k)) for k in RECOUNT_KEYS if not _same(counted.get(k), at.get(k), k)]
        if diffs:
            why.append(f"{where}: the analysis's recount from the pilot rows (all masked twins, EN_EN and ZH_ZH pooled, "
                       f"D14) differs from the decision's gate_values_at_decision (key, recount, at decision): {diffs}")
    rec["accepted"] = not why
    return rec


def pilot_coverage_failures(pil: dict, run_dirs_by_model: dict, settings: dict) -> list:
    """The study-level pilot gate needs its pilots (fix of 2026-11-13): every model of study_config.json pilot_models
    (D5) must have its pilot rows in exactly one run folder among the analysed runs, pilot rows of another model are
    refused, and every decision recorded with status exactly 'confirmed by user decision' that accepts a failed pilot
    gate (values.accepts_failed_gate 'pilot_decline_rate:<model>', D17) needs that model's pilot among the analysed
    runs with its gate failed and accepted by that decision. Without this, leaving a pilot folder out of --runs would
    skip the stop rule and drop the D17 reporting. pil: the pilot gate per model (validate.pilot_gate_review);
    run_dirs_by_model: {model: run folders holding its pilot rows}. Returns failures [(model, text)]."""
    out = []
    pm = settings.get("pilot_models")
    if not (isinstance(pm, list) and pm and all(isinstance(m, str) and m for m in pm)):
        out.append(("(study)", f"study_config.json records no pilot_models (D5, the pilot models), got {pm!r}: the "
                               f"study-level pilot gate cannot be checked for completeness"))
        pm = []
    for m in pm:
        dirs = run_dirs_by_model.get(m)
        if not dirs:
            out.append((m, f"D5: pilot model {m!r} has no pilot rows among the analysed runs (expected the run folder "
                           f"{m}_pilot, SPEC 5.3), so the study-level pilot gate cannot be decided"))
        elif len(dirs) != 1:
            out.append((m, f"D5: the pilot rows of {m!r} lie in {len(dirs)} run folders {dirs}; one pilot run folder "
                           f"per pilot model"))
    for m in sorted(set(run_dirs_by_model) - set(pm)):
        out.append((m, f"pilot rows of {m!r} (run folders {run_dirs_by_model[m]}), which is not a D5 pilot model "
                       f"{pm}"))
    g = runner_gates()
    prefix = g.PILOT_GATE + ":"
    for d in (settings.get("_study_config") or {}).get("user_decisions") or []:
        if not isinstance(d, dict) or d.get("status") != g.CONFIRMED_STATUS or not isinstance(d.get("values"), dict):
            continue
        gate = d["values"].get("accepts_failed_gate")
        if not (isinstance(gate, str) and gate.startswith(prefix)):
            continue
        m = gate[len(prefix):]
        v = pil.get(m) if isinstance(pil, dict) else None
        if v is None:
            state = "no pilot gate of that model is decided on the analysed runs"
        elif v.get("gate_status") != "failed":
            state = (f"the analysed pilot of {m!r} has gate status {v.get('gate_status')!r} (pooled rate "
                     f"{v.get('decline_rate')}), not the failed gate the decision accepts")
        elif d.get("id") not in (v.get("accepted_by") or []):
            state = f"the failed gate of {m!r} is not accepted by {d.get('id')} (accepted_by {v.get('accepted_by')})"
        else:
            continue
        out.append((m, f"{d.get('id')} is recorded (accepts {gate!r}) but its pilot evidence is not among the "
                       f"analysed runs: {state}"))
    return out


def brief(rec: dict) -> dict:
    """The accepted gate as statistics.json and the reports show it (no per-condition value)."""
    return {k: rec[k] for k in ("gate", "model_key", "status", "values", "failure", "accepted_by", "decisions",
                                "evidence", "summary_file", "summary_sha256", "recount")}


def floor_labels(pilot: dict) -> dict:
    """{model_key: label} for every pilot model whose failed gate was accepted (the H3 label of D17)."""
    if not isinstance(pilot, dict):
        return {}
    return {mk: H3_FLOOR_LABEL for mk, v in pilot.items() if v.get("gate_status") == "failed" and v.get("accepted_by")}


def observed_declines(per_model: dict, pilot, labels: dict) -> dict:
    """The observed decline counts of each model whose failed pilot gate was accepted (D17), printed next to the D17
    note in the tables and the report (author decision of 2026-11-14 on finding v4-F3; the recorded D17 wording is
    kept). All counts come from the rows: the main-set masked items (H3) in EN_EN and ZH_ZH, the pilot (all masked
    twins, EN_EN and ZH_ZH pooled, the analysis's own recount, D14) and the silhouette_cue subset per condition."""
    out = {}
    for m in sorted(labels):
        h = (per_model.get(m) or {}).get("H3") or {}
        s = (per_model.get(m) or {}).get("H3_silhouette_cue") or {}
        p = (pilot or {}).get(m) or {} if isinstance(pilot, dict) else {}
        f4 = h.get("four_conditions") or {}
        s4 = s.get("four_conditions") or {}
        out[m] = {
            "main_set_masked": {"n": h.get("n"), "EN_EN": h.get("declined_count_EN"),
                                "ZH_ZH": h.get("declined_count_ZH"),
                                "per_condition": f4.get("decline_count"), "n_four_conditions": f4.get("n")},
            "pilot_all_masked_twins": {"rows": p.get("n_rows"), "declined": p.get("n_declined"),
                                       "pooled": "EN_EN and ZH_ZH pooled over all masked twins (D14)"},
            "silhouette_cue": {"n": s4.get("n", s.get("n")),
                               "per_condition": s4.get("decline_count")
                               or ({"EN_EN": s.get("declined_count_EN"), "ZH_ZH": s.get("declined_count_ZH")}
                                   if s.get("n") else None)}}
    return out


def deviation_record(pilot, settings: dict) -> dict:
    """statistics.json design_deviation_D17 (as design_deviation_D12): the failed gate, its values, the accepting
    decision with its recorded text, the H3 label, and the plain statement of the report."""
    dec = (settings.get("decisions") or {}).get("D17")
    raw = next((d for d in (settings.get("_study_config") or {}).get("user_decisions") or []
                if isinstance(d, dict) and d.get("id") == "D17"), None)
    record = None
    if dec is not None:
        record = {k: dec.get(k) for k in ("id", "date", "status", "timing", "topic", "what", "why")}
        if isinstance(raw, dict):
            record["deviation_from"] = raw.get("deviation_from")
            record["analysis_note"] = (raw.get("values") or {}).get("analysis_note") \
                if isinstance(raw.get("values"), dict) else None
    gates = []
    if isinstance(pilot, dict):
        for mk, v in sorted(pilot.items()):
            if v.get("gate_status") == "failed" and v.get("accepted_by"):
                gates.append(v["acceptance"])
    out = {"decision": "user decision D17 (2026-11-11): the failed pilot decline-rate gate of medgemma_4b is accepted "
                       "as a reported deviation under the gate-acceptance contract of D12, extended to this gate "
                       "(code/SPEC.md 3.4); the study is reported as deviating from the design",
           "recorded_in_study_config": dec is not None, "decision_record": record, "pilot_gates": gates,
           "h3_label": {"label": H3_FLOOR_LABEL, "models": [g["model_key"] for g in gates],
                        "applies_to": "the EN_EN vs ZH_ZH decline comparison on the masked items (H3, descriptive, "
                                      "D13: main set and silhouette_cue subset) of these models only"}}
    if not gates:
        out["statement"] = ("No pilot decline-rate gate failed in the analysed runs, so D17 is not applied"
                            + ("" if dec is not None else " (and the study config records no D17)") + ".")
        return out
    parts = []
    for gt in gates:
        v = gt["values"]
        decs = "; ".join(f"{d.get('id')} ({d.get('status')}, {d.get('date')})" for d in gt["decisions"].values())
        parts.append(f"The pilot decline-rate gate {gt['gate']} FAILED (decline rate {v['decline_rate']} = "
                     f"{v['n_declined']} of {v['rows']} masked-twin answers declined, EN_EN and ZH_ZH pooled, outside "
                     f"{v['range']}); status: failed (the pilot summary.json is not edited, sha256 "
                     f"{gt['summary_sha256']}); accepted by: {decs}")
    out["statement"] = ("; ".join(parts) + ". The study continues by that decision and is reported as DEVIATING FROM "
                        "THE DESIGN (design_v1.tex: a pilot of two models must find decline rates between 0.20 and "
                        "0.95, or the study stops). H1a, H1b, H2 and H4 are not affected; H3 is descriptive only "
                        "(D13); the EN_EN vs ZH_ZH decline comparison on the masked items of "
                        f"{', '.join(g['model_key'] for g in gates)} is {H3_FLOOR_LABEL}.")
    return out
