"""Run provenance (2026-11-13): which study config, bundle, runner and prompt line each analysed run folder was made with.

Rule: a run is accepted only if its run_config.json study_config_sha256 equals the sha256 of the study config given
to the analysis, OR it is a pilot run whose study_config_sha256 equals the sha256 of that same config with exactly the
D17 user_decisions record and its single config_changes entry removed (the config the pilots were made with: D17 was
appended after the pilots by code/prep/write_config.py --append-decision D17), re-serialised with the prep module's
own serialiser, AND whose bundle content id equals D17 values.gate_values_at_decision.bundle_content_id. The
serialiser is first shown to reproduce the current file byte for byte; if it does not, no pre-D17 hash is derived and
such a pilot is refused. Any other hash stops that run (like any other summary problem). A pilot run is a folder
whose rows are all pilot rows and whose summary.json (and run_config.json) say pilot; what the summary declares alone
never makes a run a pilot (fix of 2026-11-13).

The run's item files (fix of 2026-11-13, item_file_problems): summary.json item_files_sha256 must name the analysed
item files (--items) with equal sha256 and name every analysed file that holds an item of the folder's rows;
run_config.json item_files_sha256, when present, must equal it.

Folder names follow SPEC 5.3: <model_key> or <model_key>_added (main), <model_key>_pilot, <model_key>_fp16_control.
Only the top-level files of a folder are read (raw_predictions.csv, skips.csv, excluded.csv, summary.json,
run_config.json); workers/, workers_merged/, task_workers.csv and kaggle_notebook_log.txt are never read.
"""
from __future__ import annotations

import hashlib
import json
import re
import tempfile
from pathlib import Path

from .shared_code import prep_write_config

D17_ID = "D17"
_D17_WORD = re.compile(r"\bD17\b")
FOLDER_SUFFIX = {"pilot": ["_pilot"], "fp16_control": ["_fp16_control"], "main": ["", "_added"]}
RUNNER_VERSION_NOTE = ("in this study the pilots were made with runner 1.5.0 (bundle 72209f075bf34e36), the main runs with runner "
                       "1.5.1 (bundle 566cad35b46b50a0); in the D17 round (code/SPEC.md, v3 runner 1.5.1) runner 1.5.1 "
                       "changed only gates.py and __init__.py, the other 17 runner files (all the prediction code: "
                       "prompt, readout, model loading, the two-GPU split, items, letters, checks) are byte-identical "
                       "to runner 1.5.0")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _serialise(obj) -> bytes:
    """The bytes code/prep/write_config.py writes for obj (its write_json, from prep/common.py)."""
    wc = prep_write_config()
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "study_config.json"
        wc.write_json(p, obj)
        return p.read_bytes()


def config_provenance(path, raw: dict, data: bytes) -> dict:
    """The sha256 of the analysed study config and, when it records D17, the sha256 of the config before D17 with the
    bundle the pilots ran on. Never raises for a config without D17 (no pilot can then use the pre-D17 rule)."""
    out = {"config": str(path), "config_sha256": sha256_bytes(data),
           "pre_d17": {"applicable": False, "why": None}}
    pre = out["pre_d17"]
    ud = raw.get("user_decisions") if isinstance(raw, dict) else None
    d17 = [d for d in ud if isinstance(d, dict) and d.get("id") == D17_ID] if isinstance(ud, list) else []
    if not d17:
        pre["why"] = "the study config records no D17: every run must have been made with this config"
        return out
    cc = raw.get("config_changes")
    entries = [i for i, c in enumerate(cc) if _D17_WORD.search(json.dumps(c, ensure_ascii=False))] \
        if isinstance(cc, list) else []
    if len(d17) != 1 or len(entries) != 1:
        pre["why"] = (f"the config holds {len(d17)} D17 record(s) and {len(entries)} config_changes entr(y/ies) "
                      f"naming D17 (exactly one of each is needed to rebuild the config before D17)")
        return out
    if _serialise(raw) != data:
        pre["why"] = ("the prep serialiser (code/prep/write_config.py write_json) does not reproduce the study config "
                      "byte for byte, so the config before D17 cannot be rebuilt from it")
        return out
    at = (d17[0].get("values") or {}).get("gate_values_at_decision") if isinstance(d17[0].get("values"), dict) \
        else None
    bundle = at.get("bundle_content_id") if isinstance(at, dict) else None
    if not isinstance(bundle, str) or not bundle:
        pre["why"] = f"D17 values.gate_values_at_decision has no bundle_content_id ({at!r:.200})"
        return out
    before = dict(raw)
    before["user_decisions"] = [d for d in ud if d is not d17[0]]
    before["config_changes"] = [c for i, c in enumerate(cc) if i != entries[0]]
    pre.update(applicable=True, why=None, sha256=sha256_bytes(_serialise(before)), bundle_content_id=bundle,
               serialiser="code/prep/write_config.py write_json (prep/common.py), shown to reproduce the analysed "
                          "config byte for byte",
               removed={"user_decisions": [D17_ID], "config_changes_index": entries[0]})
    return out


def _bundle_ids(summary: dict, rc: dict) -> list:
    ids = []
    g = summary.get("gates")
    if isinstance(g, dict):
        ids.append(g.get("bundle_content_id"))
    for s in rc.get("sessions") or []:
        if isinstance(s, dict) and isinstance(s.get("gates"), dict):
            ids.append(s["gates"].get("bundle_content_id"))
    return ids


def item_file_problems(summary: dict, item_files: dict | None, row_items) -> tuple[str, list]:
    """The item files of a run folder against the analysed item files (fix of 2026-11-13): summary.json
    item_files_sha256 (the runner writes {file name: sha256} of every item file of the run) must be a non-empty object;
    every file it names must be an analysed item file (--items, by file name) with the same sha256; every analysed file
    that holds an item of the folder's rows must be named; run_config.json item_files_sha256, when present, must equal
    the summary's. This also ties a pilot's D17 gate_values_at_decision.item_files_sha256 (equal to the summary's, the
    runner's pilot_gate_acceptance) to the analysed items. item_files: {"sha256": {name: sha256}, "file_of_item":
    {item_id: name}}, or None for a direct call without the item files (then nothing is checked and the rule says so).
    Returns (rule, problems)."""
    if item_files is None:
        return "not checked (no item files given: a direct call)", []
    have = item_files["sha256"]
    problems = []
    named = summary.get("item_files_sha256")
    if not isinstance(named, dict) or not named:
        problems.append(f"summary.json item_files_sha256 is {named!r:.200} (the runner records the sha256 of every item "
                        f"file of the run): the run cannot be tied to the analysed item files {sorted(have)}")
    else:
        for name, h in sorted(named.items()):
            if name not in have:
                problems.append(f"summary.json names the item file {name!r} (sha256 {h}), which is not among the "
                                f"analysed item files {sorted(have)}")
            elif h != have[name]:
                problems.append(f"item file {name!r}: sha256 {h} in summary.json but {have[name]} in the analysed file "
                                f"(the run was made on other items)")
        used = sorted({item_files["file_of_item"].get(i) for i in row_items} - {None})
        unnamed = [n for n in used if n not in named]
        if unnamed:
            problems.append(f"the folder's rows hold items of the analysed item file(s) {unnamed}, which summary.json "
                            f"item_files_sha256 does not name ({sorted(named)})")
    rc = summary.get("_run_config")
    if isinstance(rc, dict) and "item_files_sha256" in rc and rc.get("item_files_sha256") != named:
        problems.append(f"run_config.json item_files_sha256 {rc.get('item_files_sha256')!r:.300} differs from "
                        f"summary.json's {named!r:.300}")
    return ("summary.json item_files_sha256 names the analysed item files with equal sha256" if not problems
            else "refused"), problems


def run_provenance(rd: str, summary: dict, settings: dict, row_modes: list, item_files: dict | None = None,
                   row_items=()) -> tuple[dict, list]:
    """The provenance record of one run folder and its problems (empty: accepted). summary is the folder's
    summary.json as loading.load_run_summaries returns it (with its run_config.json under _run_config); row_modes the
    sorted run modes of the folder's rows (the pre-D17 rule applies only to a folder whose rows are all pilot rows,
    never to what the summary declares); item_files and row_items for item_file_problems."""
    problems = []
    rc = summary.get("_run_config")
    rec = {"run_folder": rd, "run_mode": summary.get("run_mode"), "model_key": summary.get("model_key"),
           "runner_version": None, "bundle_content_ids": [], "study_config_sha256": None,
           "prompt_instruction_line_sha1": summary.get("prompt_instruction_line_sha1"),
           "summary_sha256": summary.get("_sha256"), "run_config_sha256": summary.get("_run_config_sha256")}
    if summary.get("session_hours") is not None:
        rec["session_hours"] = summary.get("session_hours")
    if not isinstance(rc, dict):
        problems.append(f"no run_config.json in the run folder ({summary.get('_run_config_problem')}): its study "
                        f"config, runner and bundle cannot be checked")
        rec["study_config_rule"] = "not checked"
        return rec, problems
    rec["runner_version"] = rc.get("runner_version")
    rec["n_sessions"] = len(rc.get("sessions") or [])
    ids = _bundle_ids(summary, rc)
    rec["bundle_content_ids"] = sorted({str(i) for i in ids})
    mg = summary.get("multi_gpu")
    if isinstance(mg, dict) and mg.get("runner_version") not in (None, rc.get("runner_version")):
        problems.append(f"runner version {mg.get('runner_version')!r} in summary.json multi_gpu but "
                        f"{rc.get('runner_version')!r} in run_config.json")
    for key in ("run_mode", "model_key"):
        if key in rc and rc.get(key) != summary.get(key):
            problems.append(f"run_config.json {key} {rc.get(key)!r} but summary.json {summary.get(key)!r}")
    sha = rc.get("study_config_sha256")
    rec["study_config_sha256"] = sha
    current = settings["config_sha256"]
    pre = (settings.get("config_provenance") or {}).get("pre_d17") or {}
    # a pilot run: its rows are all pilot rows AND its summary says pilot (and lists no other run mode); the summary's
    # word alone never makes a run a pilot (fix of 2026-11-13: a main folder whose summary claimed run_mode pilot)
    is_pilot = (list(row_modes) == ["pilot"] and summary.get("run_mode") == "pilot"
                and summary.get("run_modes", ["pilot"]) == ["pilot"] and rc.get("run_mode", "pilot") == "pilot")
    if sha == current:
        rec["study_config_rule"] = "equals the sha256 of the analysed study config"
    elif is_pilot and pre.get("applicable") and sha == pre.get("sha256"):
        bundle = pre.get("bundle_content_id")
        if ids and all(i == bundle for i in ids):
            rec["study_config_rule"] = (f"the analysed study config before D17 (D17 and its config_changes entry "
                                        f"removed, re-serialised with the prep serialiser); pilot on bundle {bundle}, "
                                        f"the D17 gate_values_at_decision.bundle_content_id")
        else:
            rec["study_config_rule"] = "refused"
            problems.append(f"study_config_sha256 {sha} is the config before D17, which a pilot may carry only on the "
                            f"bundle {bundle} (D17 gate_values_at_decision.bundle_content_id); this run's bundle "
                            f"content id(s): {ids}")
    else:
        rec["study_config_rule"] = "refused"
        why = (f"the config before D17 has {pre.get('sha256')} and is accepted on pilot runs only (a folder whose rows "
               f"are all pilot rows and whose summary says pilot)" if pre.get("applicable")
               else f"no config before D17 can be derived: {pre.get('why')}")
        problems.append(f"study_config_sha256 {sha!r} differs from the analysed study config {current} ({why}; run "
                        f"mode {summary.get('run_mode')!r} in summary.json, {list(row_modes)} in the rows)")
    # folder name (SPEC 5.3), always checked: the folder of a synthetic development run that holds several run modes
    # is named after its main run, as a real main folder is
    mk, mode = summary.get("model_key"), summary.get("run_mode")
    allowed = [f"{mk}{s}" for s in FOLDER_SUFFIX.get(mode, [])]
    rec["folder_name_expected"] = allowed
    if rd not in allowed:
        problems.append(f"folder name {rd!r} does not follow SPEC 5.3 for run mode {mode!r} of {mk!r} "
                        f"(expected {allowed})")
    # the item files of the run against the analysed item files
    rule, ip = item_file_problems(summary, item_files, row_items)
    rec["item_files_rule"] = rule
    rec["item_files_sha256"] = summary.get("item_files_sha256")
    problems.extend(ip)
    return rec, problems


def provenance_note(records: dict) -> dict:
    """Runner versions and bundles over the accepted run folders, with the note on 1.5.0 and 1.5.1."""
    by_version = {}
    for rd, r in sorted(records.items()):
        by_version.setdefault(str(r.get("runner_version")), []).append(rd)
    return {"runner_versions": by_version, "note": RUNNER_VERSION_NOTE}
