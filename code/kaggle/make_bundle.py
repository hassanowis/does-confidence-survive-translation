"""Build the folder (and zip) that the user uploads as ONE Kaggle dataset.

Contents (paths inside the bundle):
  BUNDLE_MANIFEST.json           every file with its size and SHA-256, the sources and the counts
  code/vqa_runner/            the runner package (code/kaggle/vqa_runner)
  config/models.json             code/config/models.json
  config/study_config.json       code/config/study_config.json (prep module)
  items/<item file>              each item file given (data/slake/derived/eval_items.csv; later the added items)
  images/...                     every image an item file references, copied byte for byte (never re-encoded)
  repro/slake_test.json          data/slake/test.json, for the reproduction gate
  images/slake/<img>/source.jpg  also every image of the reproduction subset (English yes/no test questions)
  gates/prep_summary.json        data/slake/derived/summary.json (prep module): its gates_failed_in_pairing list
                                 and gate entries (status, values, accepted_by)
  GATE_DECISIONS.txt             normal build with failed gates accepted by confirmed user decisions: each failed
                                 gate, its values, the decision id, status and date (GATES_FAILED.txt instead on a
                                 development build; neither when no gate failed)
  gates/prep_GATE_DECISIONS.txt  the prep module's own GATE_DECISIONS.txt (or gates/prep_GATES_FAILED.txt), copied
  gates/evidence/<model>__<kind>.json   passed check reports given with --evidence (stateless, repro, pilot)

Each item file comes with the folder its image paths are relative to (--items FILE=ROOT). Images are taken from
image_paths and, when the column exists, from image_paths_by_lang (language-specific images, e.g. JMMMU's edited
Japanese images). An image that two sources both supply must be byte-identical. Every referenced image must exist;
the copy is verified by hash.

Upstream gates (models.json "gates"), gate-acceptance contract of 2026-11-10 (user decision D12; the rule is
vqa_runner/gates.py prep_gate_acceptance, which the runner applies again on Kaggle): a failed prep gate stays
listed with status failed and its values. The build is NORMAL only if every failed gate's entry in the prep summary
has accepted_by naming a decision of study_config.json user_decisions with status exactly 'confirmed by user
decision' and the prep summary says cleared_for_main_run true with cleared_by those decisions; the prep's own
GATE_DECISIONS.txt (in the SLAKE image root, data/slake/derived/bundle) must then exist and name each accepted gate
and decision, and no GATES_FAILED.txt may sit beside it. A normal build with accepted gates gets GATE_DECISIONS.txt
at the bundle root (failed gate, values, decision id, date) and the prep's file as gates/prep_GATE_DECISIONS.txt.
Otherwise the build stops, unless --allow-development, which stamps the bundle development_build = true and writes
GATES_FAILED.txt; the runner then refuses main, pilot and fp16_control. --evidence adds the passed reports that main
and fp16_control require. A stateless report is taken only when its cross-GPU check (part 4, runner 1.4.0, two GPUs)
ran and passed, because main and fp16_control split their items over both GPUs; --allow-no-cross-gpu takes a report
without it (only for a study run on one GPU).
Prompt (user decision D16, 2026-11-11, runner 1.5.0): the study config must carry prompt_template.instruction_line equal
to the bundled runner's line and, unless it is a marked local smoke config, record D16 with status exactly 'confirmed
by user decision' (else the build stops: every session would stop at its start), and a stateless report or pilot
summary given with --evidence must record the same prompt_instruction_line (reports of runner 1.4.0 record none and
are refused); repro reports are not affected (their prompt is the published study's). Only passed reports are taken
(as the runner's gates.evidence_problems): a stateless report with passed true (parts 1, 3 and 4 since D15), a pilot
summary with status complete, checks_decided true and no check_failures, and (since the D17 review, with the
runner's own functions) a repro report that is the passed reproduction gate (gates.repro_report_problems) and a pilot
of a study model and a confirmed pilot model (D5) on item files the bundle holds with the same sha256
(gates.pilot_scope_problems). Every report is checked before anything is written.
Pilot decline-rate gate (user decision D17, 2026-11-11, runner 1.5.1): a pilot summary whose only check failure is its
decline-rate gate is taken only when gates.pilot_gate_acceptance (the runner's code) accepts it: exactly one decision
of the study config names 'pilot_decline_rate:<model_key>' in values.accepts_failed_gate, with status exactly
'confirmed by user decision' and values.gate_values_at_decision equal to the summary's values and the file's sha256.
The summary is copied unchanged (the gate stays failed); GATE_DECISIONS.txt lists the gate as failed and accepted
with its values and decision, BUNDLE_MANIFEST.json upstream_gates.pilot_gates_accepted records it, and the runner
decides the same rule again on Kaggle. Any other failing pilot is refused.
An eval_items.csv must be the file the prep summary was written for (bundle.sha256_eval_items), and an
eval_items_added.csv the file the added module's build report pins (item_file_sha256); otherwise the build stops.

Usage:
  python code/kaggle/make_bundle.py --out <dir> \
      --items data/slake/derived/eval_items.csv=data/slake/derived/bundle \
      [--items data/added/eval_items_added.csv=data/added/bundle_images] [--zip] [--allow-development] \
      [--evidence results/phase5/checks/<model>_stateless_check/stateless_report.json ...] [--allow-no-cross-gpu]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
import zipfile
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
_KAGGLE = str(Path(__file__).resolve().parent)
if _KAGGLE not in sys.path:  # the runner package next to this file holds the gate-acceptance rule
    sys.path.insert(0, _KAGGLE)
from vqa_runner.configs import study_instruction_line  # noqa: E402
from vqa_runner.gates import (ACCEPTANCE_RULE, PILOT_ACCEPTANCE_RULE, instruction_line_problem,  # noqa: E402
                                 pilot_gate_acceptance, pilot_scope_problems, prep_gate_acceptance,
                                 repro_report_problems)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def copy_verified(src: Path, dst: Path, placed: dict, origin: str) -> None:
    rel = dst.as_posix()
    if not src.is_file():
        raise FileNotFoundError(f"{origin}: source file {src} does not exist")
    h = sha256(src)
    if rel in placed:
        if placed[rel]["sha256"] != h:
            raise RuntimeError(f"{rel} is supplied twice with different content: {placed[rel]['source']} and {src}")
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    if sha256(dst) != h:
        raise RuntimeError(f"copy of {src} to {dst} does not match its source hash")
    placed[rel] = {"sha256": h, "source": str(src)}


def _check_rel(item_csv, iid, p):
    if not isinstance(p, str) or p.startswith("/") or ".." in Path(p).parts or not p.startswith("images/"):
        raise ValueError(f"{item_csv}: item {iid}: image path {p!r} is not bundle-relative under images/")


def item_image_paths(item_csv: Path):
    """(rows, paths from image_paths, paths that only image_paths_by_lang names). Every path is checked."""
    with open(item_csv, encoding="utf-8-sig", newline="") as fh:
        rd = csv.DictReader(fh)
        if "image_paths" not in (rd.fieldnames or []) or "item_id" not in (rd.fieldnames or []):
            raise ValueError(f"{item_csv} lacks item_id/image_paths columns: {rd.fieldnames}")
        has_by_lang = "image_paths_by_lang" in (rd.fieldnames or [])
        rows = list(rd)
    if not rows:
        raise RuntimeError(f"{item_csv} has zero rows")
    paths, by_lang_only = [], []
    for r in rows:
        lst = json.loads(r["image_paths"])
        if not (isinstance(lst, list) and lst):
            raise ValueError(f"{item_csv}: item {r['item_id']} has image_paths {r['image_paths']!r}")
        for p in lst:
            _check_rel(item_csv, r["item_id"], p)
            paths.append(p)
        if has_by_lang and r["image_paths_by_lang"].strip():
            by = json.loads(r["image_paths_by_lang"])
            if not (isinstance(by, dict) and by and all(isinstance(v, list) and v for v in by.values())):
                raise ValueError(f"{item_csv}: item {r['item_id']} has image_paths_by_lang "
                                 f"{r['image_paths_by_lang']!r}")
            for lang_list in by.values():
                for p in lang_list:
                    _check_rel(item_csv, r["item_id"], p)
                    if p not in lst:
                        by_lang_only.append(p)
    return len(rows), paths, by_lang_only


def read_prep_summary(prep_summary: Path, item_specs, study_config: Path):
    """The prep module's summary.json under the gate-acceptance contract (gates.prep_gate_acceptance with the study
    config given), and a check that it belongs to the SLAKE item file given (bundle.sha256_eval_items). Returns the
    acceptance record."""
    s = json.loads(prep_summary.read_text(encoding="utf-8"))
    sc = json.loads(Path(study_config).read_text(encoding="utf-8"))
    acc = prep_gate_acceptance(s, sc, where=str(prep_summary))
    want = (s.get("bundle") or {}).get("sha256_eval_items")
    slake_files = [p for p, _ in item_specs if p.name == "eval_items.csv"]
    if want is not None:
        if not slake_files:
            raise ValueError(f"{prep_summary} describes eval_items.csv (sha256 {want}) but no item file of that name "
                             f"was given: {[str(p) for p, _ in item_specs]}")
        got = sha256(slake_files[0])
        if got != want:
            raise RuntimeError(f"{slake_files[0]} has sha256 {got}, but {prep_summary} was written for {want}: "
                               f"the summary does not belong to this item file")
    return acc


def prep_gate_texts(prep_summary: Path, item_specs, acc: dict) -> dict:
    """The prep module's own gate text files (GATE_DECISIONS.txt for accepted gates, GATES_FAILED.txt for a
    development build) in the SLAKE image root (data/slake/derived/bundle) or beside the prep summary. With accepted
    failed gates on a normal build, GATE_DECISIONS.txt must exist, name every accepted gate and decision id, and no
    GATES_FAILED.txt may sit beside it; with no failed gate, no GATES_FAILED.txt may exist. Returns the paths found."""
    dirs = []
    for p, root in item_specs:
        if p.name == "eval_items.csv" and root not in dirs:
            dirs.append(root)
    if Path(prep_summary).parent / "bundle" not in dirs:
        dirs.append(Path(prep_summary).parent / "bundle")
    dec = [d / "GATE_DECISIONS.txt" for d in dirs if (d / "GATE_DECISIONS.txt").is_file()]
    fail = [d / "GATES_FAILED.txt" for d in dirs if (d / "GATES_FAILED.txt").is_file()]
    found = {"GATE_DECISIONS.txt": dec[0] if dec else None, "GATES_FAILED.txt": fail[0] if fail else None,
             "searched": [str(d) for d in dirs]}
    if not acc["development_build"] and acc["accepted_gates"]:
        if fail:
            raise RuntimeError(f"the prep summary accepts the failed gate(s) {acc['accepted_gates']} by "
                               f"{acc['accepting_decisions']}, but {fail[0]} (a development build's file) is in the "
                               f"prep's bundle folder: the folder belongs to another prep build")
        if not dec:
            raise FileNotFoundError(f"the prep summary accepts the failed gate(s) {acc['accepted_gates']} by "
                                    f"{acc['accepting_decisions']}, but the prep's GATE_DECISIONS.txt is in none of "
                                    f"{found['searched']}")
        text = dec[0].read_text(encoding="utf-8")
        missing = [x for x in acc["accepted_gates"] + acc["accepting_decisions"] if x not in text]
        if missing:
            raise ValueError(f"{dec[0]} does not name {missing} (accepted gates {acc['accepted_gates']}, decisions "
                             f"{acc['accepting_decisions']})")
    if not acc["failed_gates"] and fail:
        raise RuntimeError(f"no prep gate failed, but {fail[0]} is in the prep's bundle folder: the folder belongs to "
                           f"another prep build")
    return found


def pilot_gate_lines(pilot_acc) -> list:
    """GATE_DECISIONS.txt lines of each accepted pilot decline-rate gate (user decision D17): the gate stays failed with
    its values, its failure line, the evidence file and the accepting decision."""
    lines = []
    for a in pilot_acc:
        lines += [f"Pilot gate: {a['gate']}", "  status: failed (kept; the failure stays reported)",
                  f"  values: {json.dumps(a['values'], ensure_ascii=False, sort_keys=True)}",
                  f"  rule: design_v1.tex, Unanswerable items: a pilot of two models must find decline rates between "
                  f"0.20 and 0.95, or the study stops (the runner applies it per model)",
                  f"  failure in the pilot summary: {a['failure']}",
                  f"  evidence: {a['evidence']} (the pilot's summary.json, unchanged)",
                  f"  accepted_by: {', '.join(a['accepted_by'])}"]
        for did, d in sorted(a["decisions"].items()):
            lines += [f"  decision {did}: status {d.get('status')!r}, date {d.get('date')}",
                      f"    timing: {d.get('timing')}", f"    what: {d.get('what')}"]
    return lines


def gate_text(acc: dict, pilot_acc=()):
    """(file name, text) the bundle carries at its root: GATE_DECISIONS.txt for a normal build with accepted failed
    gates (prep gates, and pilot decline-rate gates accepted under D17 in pilot_acc), GATES_FAILED.txt for a
    development build, None when no gate failed and the build is normal."""
    def gate_lines(g, rec):
        vals = rec["values"] or {}
        nums = {k: v for k, v in vals.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
        lines = [f"Gate: {g}", f"  status: {rec['status']} (kept; the failure stays reported)",
                 f"  values: {json.dumps(nums, ensure_ascii=False, sort_keys=True)}"]
        if isinstance(vals.get("rule"), str):
            lines.append(f"  rule: {vals['rule']}")
        lines += [f"  entry in the prep summary: {rec['entry_path']} (every field in gates/prep_summary.json)",
                 f"  accepted_by: {', '.join(rec['accepted_by']) if rec['accepted_by'] else '(none)'}"]
        for did, d in sorted(rec["decisions"].items()):
            lines += [f"  decision {did}: status {d.get('status')!r}, date {d.get('date')}",
                      f"    timing: {d.get('timing')}", f"    what: {d.get('what')}"]
        for why in rec["not_accepted_because"]:
            lines.append(f"  NOT accepted: {why}")
        return lines

    gates = [line for g in acc["failed_gates"] for line in gate_lines(g, acc["gates"][g])]
    if pilot_acc:
        gates += ([""] if gates else []) + pilot_gate_lines(pilot_acc)
    tail = ["", f"Prep summary (gates/prep_summary.json): cleared_for_main_run = "
                f"{json.dumps(acc['cleared_for_main_run'])}, cleared_by = {json.dumps(acc['cleared_by'])}",
            f"Study config: config/study_config.json", f"Rule: {ACCEPTANCE_RULE}"]
    tail += ([f"Pilot rule: {PILOT_ACCEPTANCE_RULE}"] if pilot_acc else []) + [""]
    if acc["development_build"]:
        head = ["DEVELOPMENT BUILD (make_bundle.py --allow-development)",
                "The prep side does not clear a run bundle: the runner refuses pilot, main and fp16_control on this",
                "bundle; stateless_check and repro may run.", "", "Why:"] + [f"  - {r}" for r in
                                                                           acc["development_reasons"]] + [""]
        return "GATES_FAILED.txt", "\n".join(head + gates + tail)
    if acc["failed_gates"] and not pilot_acc:
        head = ["GATE DECISIONS of this bundle (make_bundle.py)",
                "Each prep gate below FAILED and stays reported with its values; each is accepted by a decision with",
                "status exactly 'confirmed by user decision', so this is a normal build that deviates from the",
                "design as the decision records.", ""]
        return "GATE_DECISIONS.txt", "\n".join(head + gates + tail)
    if acc["failed_gates"] or pilot_acc:
        head = ["GATE DECISIONS of this bundle (make_bundle.py)",
                "Each gate below (the prep gates and the pilot decline-rate gates given as evidence) FAILED and stays",
                "reported with its values; each is accepted by a decision with status exactly 'confirmed by user",
                "decision', so this is a normal build that deviates from the design as the decisions record.", ""]
        return "GATE_DECISIONS.txt", "\n".join(head + gates + tail)
    return None


def write_generated(out: Path, rel: str, text: str, placed: dict, source: str) -> None:
    dst = out / rel
    if dst.as_posix() in placed:
        raise RuntimeError(f"{rel} is written twice")
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(text, encoding="utf-8")
    placed[dst.as_posix()] = {"sha256": sha256(dst), "source": source}


def check_added_report(added_report, item_specs):
    """The added-datasets module's build_report.json pins its item file by sha256 (item_file_sha256): an
    eval_items_added.csv given here must be that file. Returns the record for the manifest (None: no added file)."""
    added = [p for p, _ in item_specs if p.name == "eval_items_added.csv"]
    if not added:
        return None
    if added_report is None or not Path(added_report).is_file():
        raise FileNotFoundError(f"eval_items_added.csv is given but the added module's build report {added_report} "
                                f"is missing; it pins the item file by sha256")
    rep = json.loads(Path(added_report).read_text(encoding="utf-8"))
    want = rep.get("item_file_sha256")
    got = sha256(added[0])
    if want != got:
        raise RuntimeError(f"{added[0]} has sha256 {got}, but {added_report} was written for {want!r}: the build "
                           f"report does not belong to this item file")
    return {"build_report": str(added_report), "item_file_sha256": got, "items_total": rep.get("items_total"),
            "forward_passes_per_model": rep.get("forward_passes_per_model")}


EVIDENCE_KINDS = ("stateless", "repro", "pilot")


def evidence_kind(path: Path):
    """Recognise a check report by its content: (kind, model_key)."""
    d = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(d, dict) or "model_key" not in d:
        raise ValueError(f"evidence {path}: not a runner report (no model_key)")
    if "part1_separate_calls" in d:
        return "stateless", d["model_key"]
    if "accuracy_primary" in d and "published_accuracy" in d:
        return "repro", d["model_key"]
    if d.get("run_mode") == "pilot" and "check_failures" in d:
        return "pilot", d["model_key"]
    raise ValueError(f"evidence {path}: not a stateless_report.json, repro_report.json or pilot summary.json")


def check_evidence(evidence, study_config: dict, line: str, models_cfg: dict, allow_no_cross_gpu: bool,
                   item_files_sha256: dict) -> list:
    """Every --evidence report checked before anything is written (the runner's gates.evidence_check refuses the same
    on Kaggle): [{"source", "kind", "model_key", "rel", "pilot_acceptance"}]. A stateless report must have passed
    (parts 1, 3 and 4 since D15) with its cross-GPU part 4 (unless allow_no_cross_gpu); a stateless report or pilot
    summary must record the bundle's instruction line (D16); a repro report must be the passed reproduction gate
    (gates.repro_report_problems: passed, not a smoke run, the confirmed figure and tolerance of models.json); a pilot
    summary must be complete with its checks decided and either without check failures or, since D17, with only its
    decline-rate gate failed and accepted by a confirmed user decision of the study config (gates.pilot_gate_acceptance,
    the runner's code), and it must be a pilot of a study model and of a confirmed pilot model (study config
    pilot_models, D5) on item files the bundle holds with the same sha256 (gates.pilot_scope_problems against
    item_files_sha256, {name: sha256} of the item files given). Raises on the first refused report."""
    pilot_models = study_config.get("pilot_models") if isinstance(study_config, dict) else None
    out, seen = [], set()
    for f in evidence:
        f = Path(f)
        kind, mk = evidence_kind(f)
        if (kind, mk) in seen:
            raise ValueError(f"evidence: two {kind} reports for {mk}")
        seen.add((kind, mk))
        d = json.loads(f.read_text(encoding="utf-8"))
        if kind == "stateless" and not allow_no_cross_gpu:
            xg = d.get("cross_gpu_check")
            if not (isinstance(xg, dict) and xg.get("run") is True and xg.get("passed") is True):
                raise ValueError(f"evidence {f}: the stateless check of {mk} has no passed cross-GPU check (part 4; "
                                 f"cross_gpu_check = {xg!r}). Main and fp16_control use both GPUs, so run the "
                                 f"stateless check with the bundled runner (1.5.0 or later) on GPU T4 x2 (N_GPUS "
                                 f"'auto' or '2'), or give --allow-no-cross-gpu for a study run on one GPU.")
        if kind in ("stateless", "pilot"):   # D16: made with this bundle's prompt (repro has its own prompt)
            why = instruction_line_problem(str(f), d, line)
            if why:
                raise ValueError(f"evidence: the {kind} report of {mk} is refused: {why}")
        # only passed reports are evidence: a stateless check passes on parts 1, 3 and 4 since D15 (part 2 and part 5
        # reported); a pilot must be complete, its checks decided and without check failures, except a failed
        # decline-rate gate that a confirmed user decision accepts for exactly these values (D17)
        if kind == "stateless" and d.get("passed") is not True:
            raise ValueError(f"evidence {f}: the stateless check of {mk} did not pass (passed = {d.get('passed')!r}, "
                             f"failures {d.get('failures')!r}); only a passed report is evidence")
        if kind == "repro":
            bad = repro_report_problems(d, models_cfg["repro"])
            if bad:
                raise ValueError(f"evidence {f}: the repro report of {mk} is not the passed reproduction gate: "
                                 f"{'; '.join(bad)}; only a passed report is evidence (the runner refuses it on "
                                 f"Kaggle)")
        rel = f"gates/evidence/{mk}__{kind}.json"
        acc = None
        if kind == "pilot":
            not_passed = (f"evidence {f}: the pilot of {mk} is not a complete, passed pilot (status "
                          f"{d.get('status')!r}, checks_decided {d.get('checks_decided')!r}, check_failures "
                          f"{d.get('check_failures')!r}); only a passed pilot is evidence")
            if d.get("status") != "complete" or d.get("checks_decided") is not True:
                raise ValueError(not_passed)
            if d.get("check_failures"):
                acc = pilot_gate_acceptance(d, study_config, sha256(f),
                                            models_cfg["instrument_rules"]["pilot_decline_range"], where=str(f))
                if not acc["accepted"]:
                    raise ValueError(f"{not_passed}, unless a confirmed user decision accepts its failed decline-rate "
                                     f"gate, which none does: {acc['not_accepted_because']}")
                acc = dict(acc, evidence=rel, source=str(f))   # the record names the file as the bundle holds it
            bad = pilot_scope_problems(d, models_cfg, item_files_sha256, pilot_models,
                                       against="the bundle's item files")
            if bad:
                raise ValueError(f"evidence {f}: the pilot of {mk} is not a pilot of this study on the bundle's item "
                                 f"files: {'; '.join(bad)} (the runner refuses it on Kaggle)")
        out.append({"source": f, "kind": kind, "model_key": mk, "rel": rel, "pilot_acceptance": acc})
    return out


def repro_images(test_json: Path, models_cfg: dict):
    rep = models_cfg["repro"]
    rows = json.loads(test_json.read_text(encoding="utf-8"))
    sel = [r for r in rows if r["q_lang"] == rep["subset"]["q_lang"]
           and r["answer"].strip().lower() in rep["subset"]["answers_lower"]]
    if len(sel) != rep["subset"]["expected_n"]:
        raise RuntimeError(f"repro subset of {test_json}: {len(sel)} questions, expected {rep['subset']['expected_n']}")
    dirs = sorted({r["img_name"].split("/")[0] for r in sel})
    return len(sel), dirs


def build(out: Path, item_specs, study_config: Path, models_config: Path, slake_dir: Path, make_zip: bool,
          prep_summary: Path, allow_development: bool = False, evidence=(), added_report=None,
          allow_no_cross_gpu: bool = False):
    if out.exists() and any(out.iterdir()):
        raise RuntimeError(f"output folder {out} is not empty; give a new folder (bundles are never patched)")
    # D16 (2026-11-11): the study config must carry the instruction line the bundled runner appends, else every
    # session on the bundle would stop at its start. A real config must also record D16 with status exactly
    # 'confirmed by user decision', which every real session requires (configs.load_study_values), so the build fails
    # here and not at the start of a Kaggle session; only a marked local smoke config (_smoke_test_config true) needs
    # the line alone, as in the runner
    sc_raw = json.loads(Path(study_config).read_text(encoding="utf-8"))
    line = study_instruction_line(sc_raw, study_config,
                                  smoke=isinstance(sc_raw, dict) and sc_raw.get("_smoke_test_config") is True)
    acc = read_prep_summary(prep_summary, item_specs, study_config)
    failed = acc["failed_gates"]
    if acc["development_build"] and not allow_development:
        raise RuntimeError(f"the prep summary {prep_summary} does not clear a normal build: failed pairing gates "
                           f"{failed}, not accepted by a confirmed user decision: {acc['unaccepted_gates']} "
                           f"({acc['development_reasons']}). The design stops the study, so no run bundle is built. "
                           f"--allow-development builds a development bundle on which the runner refuses main, pilot "
                           f"and fp16_control.")
    texts_found = prep_gate_texts(prep_summary, item_specs, acc)
    added_rec = check_added_report(added_report, item_specs)
    models_cfg = json.loads(models_config.read_text(encoding="utf-8"))
    # every evidence report is checked before anything is written (D17: a pilot's failed decline-rate gate only with
    # a confirmed user decision that accepts exactly its values)
    ev_checked = check_evidence(evidence, sc_raw, line, models_cfg, allow_no_cross_gpu,
                                {p.name: sha256(p) for p, _ in item_specs})
    pilot_acc = [e["pilot_acceptance"] for e in ev_checked if e["pilot_acceptance"] is not None]
    out.mkdir(parents=True, exist_ok=True)
    placed, counts = {}, {"item_files": {}}
    gt = gate_text(acc, pilot_acc)
    if gt is not None:
        write_generated(out, gt[0], gt[1], placed, "generated by make_bundle.py from the prep summary and the study "
                                                   "config (gate-acceptance contract)")
    prep_texts = {}
    for name, src in (("GATE_DECISIONS.txt", texts_found["GATE_DECISIONS.txt"]),
                      ("GATES_FAILED.txt", texts_found["GATES_FAILED.txt"])):
        if src is not None:
            copy_verified(src, out / "gates" / f"prep_{name}", placed, f"prep {name}")
            prep_texts[f"gates/prep_{name}"] = str(src)
    if added_rec is not None:
        counts["added_build_report"] = added_rec
    sc = json.loads(Path(study_config).read_text(encoding="utf-8"))
    counts["study_config_version"] = sc.get("config_version") if isinstance(sc, dict) else None
    counts["prompt_instruction_line"] = line
    copy_verified(prep_summary, out / "gates" / "prep_summary.json", placed, "prep summary")
    ev_meta = {}
    for e in ev_checked:
        rel = e["rel"]
        copy_verified(e["source"], out / rel, placed, f"evidence {e['kind']}")
        ev_meta[rel] = {"kind": e["kind"], "model_key": e["model_key"], "source": str(e["source"])}
        if e["pilot_acceptance"] is not None:
            got, want = placed[(out / rel).as_posix()]["sha256"], e["pilot_acceptance"]["values"]["summary_sha256"]
            if got != want:
                raise RuntimeError(f"{e['source']} changed while the bundle was built: the copy has sha256 {got}, the "
                                   f"accepted pilot summary {want}")
            ev_meta[rel].update(pilot_gate_failed_and_accepted=e["pilot_acceptance"]["gate"],
                                accepted_by=e["pilot_acceptance"]["accepted_by"])
    # code
    pkg = PROJECT / "code" / "kaggle" / "vqa_runner"
    n_code = 0
    for f in sorted(pkg.rglob("*.py")):
        rel = Path("code/vqa_runner") / f.relative_to(pkg)
        copy_verified(f, out / rel, placed, "runner code")
        n_code += 1
    counts["code_files"] = n_code
    copy_verified(models_config, out / "config" / "models.json", placed, "models.json")
    copy_verified(study_config, out / "config" / "study_config.json", placed, "study_config.json")
    # items and their images
    n_img_refs = 0
    for item_csv, root in item_specs:
        n_rows, paths, by_lang_only = item_image_paths(item_csv)
        copy_verified(item_csv, out / "items" / item_csv.name, placed, "item file")
        uniq = sorted(set(paths) | set(by_lang_only))
        for p in uniq:
            copy_verified(root / p, out / p, placed, f"{item_csv.name}")
        counts["item_files"][item_csv.name] = {"rows": n_rows, "image_references": len(paths),
                                               "distinct_images": len(uniq),
                                               "images_only_in_image_paths_by_lang": len(set(by_lang_only)),
                                               "image_root": str(root)}
        n_img_refs += len(uniq)
    # reproduction gate data
    test_json = slake_dir / "test.json"
    copy_verified(test_json, out / models_cfg["repro"]["slake_test_json"], placed, "repro test.json")
    n_q, dirs = repro_images(test_json, models_cfg)
    for d in dirs:
        rel = models_cfg["repro"]["image_path_pattern"].format(img_dir=d)
        copy_verified(slake_dir / "imgs" / "imgs" / d / "source.jpg", out / rel, placed, "repro image")
    counts["repro"] = {"questions": n_q, "images": len(dirs)}
    # manifest: every file under out, re-hashed from the bundle itself
    files = {}
    for f in sorted(out.rglob("*")):
        if f.is_file():
            rel = f.relative_to(out).as_posix()
            files[rel] = {"bytes": f.stat().st_size, "sha256": sha256(f)}
    if len(files) != len(placed):
        raise RuntimeError(f"{len(files)} files in {out}, {len(placed)} placed by the build")
    manifest = {"bundle_format": 3, "counts": counts, "n_files": len(files),
                "upstream_gates": {"prep_summary": "gates/prep_summary.json", "prep_summary_source": str(prep_summary),
                                   "prep_pairing_gates_failed": failed,
                                   "prep_gates_accepted": acc["accepted_gates"],
                                   "prep_gates_accepted_by": acc["accepting_decisions"],
                                   "prep_gates_not_accepted": acc["unaccepted_gates"],
                                   "development_build": acc["development_build"],
                                   "development_reasons": acc["development_reasons"],
                                   "gate_text_file": gt[0] if gt else None,
                                   "prep_gate_text_files": prep_texts,
                                   "gate_acceptance": acc,
                                   "pilot_gates_accepted": pilot_acc,
                                   "pilot_gates_accepted_by": sorted({i for a in pilot_acc for i in a["accepted_by"]}),
                                   "pilot_gate_acceptance_rule": PILOT_ACCEPTANCE_RULE,
                                   "evidence": ev_meta},
                "sources": {Path(k).relative_to(out).as_posix(): v["source"] for k, v in sorted(placed.items())},
                "files": files}
    content_id = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()[:16]
    manifest["content_id"] = content_id
    (out / "BUNDLE_MANIFEST.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    zip_path = None
    if make_zip:
        zip_path = out.with_suffix(".zip")
        if zip_path.exists():
            raise RuntimeError(f"{zip_path} exists; remove it or choose another --out")
        with zipfile.ZipFile(zip_path, "w") as z:
            for f in sorted(out.rglob("*")):
                if f.is_file():
                    comp = zipfile.ZIP_STORED if f.suffix.lower() in (".jpg", ".jpeg", ".png") else zipfile.ZIP_DEFLATED
                    z.write(f, f.relative_to(out).as_posix(), compress_type=comp)
        with zipfile.ZipFile(zip_path) as z:
            names = set(z.namelist())
        if names != set(files) | {"BUNDLE_MANIFEST.json"}:
            raise RuntimeError(f"zip holds {len(names)} names, the folder {len(files) + 1}")
    return manifest, zip_path


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--items", action="append", required=True, help="ITEM_CSV=IMAGE_ROOT (repeatable)")
    ap.add_argument("--study-config", default=str(PROJECT / "code" / "config" / "study_config.json"))
    ap.add_argument("--models-config", default=str(PROJECT / "code" / "config" / "models.json"))
    ap.add_argument("--slake-dir", default=str(PROJECT / "data" / "slake"))
    ap.add_argument("--prep-summary", default=str(PROJECT / "data" / "slake" / "derived" / "summary.json"))
    ap.add_argument("--added-report", default=str(PROJECT / "results" / "phase5" / "added" / "build_report.json"),
                    help="the added module's build_report.json; checked when eval_items_added.csv is given")
    ap.add_argument("--allow-development", action="store_true",
                    help="build although a failed prep gate is not accepted by a confirmed user decision (gate-"
                         "acceptance contract); the runner then refuses main/pilot/fp16_control")
    ap.add_argument("--evidence", action="append", default=[],
                    help="a passed stateless_report.json, repro_report.json or pilot summary.json (repeatable)")
    ap.add_argument("--allow-no-cross-gpu", action="store_true",
                    help="take a stateless report without a passed cross-GPU check (only for a study run on one GPU)")
    ap.add_argument("--zip", action="store_true")
    a = ap.parse_args(argv)
    specs = []
    for s in a.items:
        if "=" not in s:
            raise ValueError(f"--items needs ITEM_CSV=IMAGE_ROOT, got {s!r}")
        f, r = s.split("=", 1)
        specs.append((Path(f).resolve(), Path(r).resolve()))
    names = [p.name for p, _ in specs]
    if len(set(names)) != len(names):
        raise ValueError(f"item files share a name: {names}")
    manifest, zip_path = build(Path(a.out).resolve(), specs, Path(a.study_config), Path(a.models_config),
                               Path(a.slake_dir), a.zip, prep_summary=Path(a.prep_summary),
                               allow_development=a.allow_development, evidence=[Path(e) for e in a.evidence],
                               allow_no_cross_gpu=a.allow_no_cross_gpu,
                               added_report=Path(a.added_report))
    print(json.dumps({"n_files": manifest["n_files"], "counts": manifest["counts"],
                      "upstream_gates": manifest["upstream_gates"],
                      "content_id": manifest["content_id"], "zip": str(zip_path) if zip_path else None}, indent=1))


if __name__ == "__main__":
    sys.exit(main())
