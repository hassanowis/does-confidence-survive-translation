"""The prep module's pairing gates and their acceptance (gate-acceptance contract of 2026-11-10, user decision D12).

The contract (prep writes it, make_bundle and the runner read it, the analysis reports it): in the prep summary
(data/slake/derived/summary.json) a failed gate's entry keeps status "failed" and its values and gains
accepted_by: "D12"; the top level carries cleared_for_main_run true and cleared_by ["D12"]. A build counts as NORMAL
only if every failed gate has accepted_by naming a decision that exists in study_config.json with status exactly
"confirmed by user decision"; otherwise it is a development build, on which the runner refuses main runs.

This module reads the summary, checks that it belongs to the analysed SLAKE item file (bundle.sha256_eval_items),
checks the contract and returns the record that statistics.json and analysis_report.md show: the failed gate, its
values, the accepting decision (what, why, when) and the build status. Every check raises with the values; nothing
here weakens or changes a gate: a failed gate stays failed and visible.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .config import CONFIRMED_BY_USER, _find_key


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _gate_entry(summary: dict, gate: str, path) -> tuple[dict, list]:
    """The entry of a failed gate: every JSON object stored under the gate's name; several must be identical."""
    hits = [(p, v) for p, v in _find_key(summary, gate) if isinstance(v, dict)]
    if not hits:
        raise ValueError(f"{path} lists the failed gate {gate!r} in gates_failed_in_pairing but holds no entry for it "
                         f"(an object under the key {gate!r} with its status and values); the gate-acceptance contract "
                         f"of 2026-11-10 keeps the failed entry with status 'failed', its values and accepted_by")
    distinct = {json.dumps(v, sort_keys=True, ensure_ascii=False) for _, v in hits}
    if len(distinct) > 1:
        raise ValueError(f"{path} holds {len(hits)} different entries for the gate {gate!r} at {[p for p, _ in hits]}")
    return hits[0][1], [p for p, _ in hits]


def read_prep_gates(prep_summary, slake_item_file, settings) -> dict:
    """Read and check the pairing gates of the prep summary against the decisions of the config (settings from
    config.load_study_config). Returns the gate record; build is 'normal' or 'development'."""
    path = Path(prep_summary)
    if not path.is_file():
        raise FileNotFoundError(f"prep summary {path} not found; the analysis reports the pairing gates and their "
                                f"acceptance (user decision D12) from data/slake/derived/summary.json")
    try:
        s = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ValueError(f"prep summary {path} is not valid JSON: {e}") from e
    if not isinstance(s, dict):
        raise ValueError(f"prep summary {path} is not a JSON object")
    failed = s.get("gates_failed_in_pairing")
    if not isinstance(failed, list) or not all(isinstance(g, str) for g in failed):
        raise ValueError(f"prep summary {path} has no gates_failed_in_pairing list of gate names: {failed!r}")
    # the summary must describe the analysed SLAKE item file
    bundle = s.get("bundle")
    pinned = bundle.get("sha256_eval_items") if isinstance(bundle, dict) else None
    if not isinstance(pinned, str) or len(pinned) != 64:
        raise ValueError(f"prep summary {path} has no bundle.sha256_eval_items ({pinned!r}); without it the analysis "
                         f"cannot tell which item file its gates belong to")
    got = sha256_file(slake_item_file)
    if got != pinned:
        raise ValueError(f"prep summary {path} was written for an item file with sha256 {pinned}, but the analysed "
                         f"SLAKE item file {slake_item_file} has sha256 {got}: the gates do not belong to these items")
    decisions = settings["decisions"]
    gates = []
    for g in failed:
        entry, where = _gate_entry(s, g, path)
        status = str(entry.get("status") or "")
        if not status.lower().startswith("failed"):
            raise ValueError(f"prep summary {path}: the gate {g!r} is listed as failed but its entry has status "
                             f"{status!r}; the contract keeps status 'failed' on an accepted gate")
        acc = entry.get("accepted_by")
        if acc is None:
            acc_ids = []
        elif isinstance(acc, str):
            acc_ids = [acc]
        elif isinstance(acc, list) and all(isinstance(a, str) for a in acc):
            acc_ids = list(acc)
        else:
            raise ValueError(f"prep summary {path}: accepted_by of gate {g!r} is {acc!r}; expected a decision id")
        problems = []
        if not acc_ids:
            problems.append("no accepted_by: the failed gate is not accepted by any decision")
        recs = []
        for d in acc_ids:
            rec = decisions.get(d)
            if rec is None:
                problems.append(f"accepted_by names {d}, which study_config.json does not record")
                continue
            recs.append(rec)
            if rec.get("status") != CONFIRMED_BY_USER:
                problems.append(f"{d} has status {rec.get('status')!r}, not exactly {CONFIRMED_BY_USER!r}")
        values = {k: v for k, v in entry.items()
                  if isinstance(v, (int, float)) and not isinstance(v, bool)}
        gates.append({"gate": g, "status": status, "values": values, "rule": entry.get("rule"),
                      "note": entry.get("note"), "entry_paths": where, "accepted_by": acc_ids,
                      "decisions": recs, "accepted": not problems, "problems": problems})
    normal = all(gt["accepted"] for gt in gates)
    cleared, cleared_by = s.get("cleared_for_main_run"), s.get("cleared_by")
    need = sorted({d for gt in gates for d in gt["accepted_by"]})
    if gates and normal:
        if cleared is not True or not isinstance(cleared_by, list) or not set(need) <= set(cleared_by):
            raise ValueError(f"prep summary {path}: every failed gate is accepted by {need}, but cleared_for_main_run "
                             f"is {cleared!r} and cleared_by is {cleared_by!r}; the contract sets "
                             f"cleared_for_main_run true and cleared_by {need}")
    if gates and normal:
        build = "normal"
        why = (f"every failed pairing gate ({[gt['gate'] for gt in gates]}) is accepted by a decision recorded in "
               f"study_config.json with status {CONFIRMED_BY_USER!r} ({need})")
    elif gates:
        build = "development"
        why = "; ".join(f"{gt['gate']}: {', '.join(gt['problems'])}" for gt in gates if gt["problems"])
    else:
        build = "normal"
        why = "no pairing gate failed"
    return {"prep_summary": str(path), "prep_summary_sha256": sha256_file(path), "slake_item_file": str(slake_item_file),
            "slake_item_file_sha256": got, "gates_failed_in_pairing": list(failed), "failed_gates": gates,
            "build": build, "build_reason": why, "cleared_for_main_run": cleared, "cleared_by": cleared_by,
            "development_build_with_failed_gates_in_summary": s.get("development_build_with_failed_gates"),
            "synthetic": bool(s.get("synthetic", False)),
            "contract": "a build counts as normal only if every failed gate has accepted_by naming a decision of "
                        f"study_config.json with status exactly {CONFIRMED_BY_USER!r}; the failed gate keeps status "
                        "'failed' and its values (gate-acceptance contract, 2026-11-10)"}


def deviation_statement(rec: dict) -> str:
    """The plain sentence of the report: what failed, with which values, who accepted it, and that the study
    deviates from the design."""
    if not rec.get("failed_gates"):
        return "No pairing gate failed."
    parts = []
    for gt in rec["failed_gates"]:
        vals = ", ".join(f"{k} {v:,}" if isinstance(v, int) else f"{k} {v}" for k, v in gt["values"].items())
        dec = "; ".join(f"{d.get('id')} ({d.get('status')}, {d.get('date')})" for d in gt["decisions"]) or "none"
        parts.append(f"The pairing gate {gt['gate']} FAILED ({vals}); status in the prep summary: {gt['status']}; "
                     f"accepted by: {dec}")
    head = "; ".join(parts)
    if rec["build"] == "normal":
        return (f"{head}. The study continues by that decision and is reported as DEVIATING FROM THE DESIGN "
                f"(design_v1.tex: the study stops below the threshold). The failure stays visible in every output.")
    return (f"{head}. DEVELOPMENT BUILD: {rec['build_reason']}. The runner refuses main runs on such a bundle, so "
            f"these results cannot be study results.")
