"""Two-GPU split of a Kaggle session (runner 1.4.0, 2026-11-10; KAGGLE_RUNBOOK.md, SPEC.md 5.2).

N_GPUS (notebook parameter): "auto" = two workers when two CUDA GPUs are visible, else one; "1" = the single-worker
path, unchanged (run_predictions / run_repro / run_stateless in this process, only "multi_gpu" records the setting);
"2" = two workers, and a RuntimeError when fewer than two GPUs are visible.

With two workers (main, pilot, fp16_control, repro):
- the parent (the notebook process) decides everything a single session decides before a model is loaded (configs,
  items, tasks, gates, the resume state), downloads the model snapshot once (the token comes from RunArgs.hf_token,
  i.e. the Kaggle Secret, and is never written anywhere), and never loads a model;
- each worker is a separate Python process (python -u -m vqa_runner.worker --spec <spec.json>) started with
  CUDA_VISIBLE_DEVICES set to its GPU before it imports torch, so device_map {"": 0} is that GPU; its environment has
  no Hugging Face token and HF_HUB_OFFLINE=1 (it loads the weights from the cache the parent filled), no progress
  bars, and PYTHONSAFEPATH=1; it refuses to run when it imported another copy of the runner than the parent's; it
  stops at its next pass when the parent process has ended (it watches the parent's pid, _ParentWatch);
- the items with passes left are assigned round-robin in task order (item k -> worker k mod n), every condition of an
  item on the same worker (task_workers.csv: this split session's assignment; an earlier session's file moves with
  its shards); worker 1 starts loading only after worker 0 reports its model loaded;
- each worker runs the per-task code of a single session (runner.run_items) into <run dir>/workers/w<i>/, with the
  session's one deadline, its own early A4a check and timing on its own first passes; a D7 drop decided by one worker
  is applied by the other before its next pass; the parent prints every worker line with a [w<i>] prefix;
- when every worker has ended, the parent merges the worker files into the standard run files (rows already in the
  run files first, then this session's rows in task order: the order a single-worker session writes them) and calls
  runner.finish_run on the merged files: the same end-of-run checks and gates as a single-worker run;
- a worker that fails (an exception, a stopping check, out of memory, killed) makes the parent stop the other one (a
  STOP file, then terminate and kill after a grace period), merge both shards (kept for resume) and raise with the
  worker's last lines; no summary.json is written then, as in a single-worker session that stops on an error.
Resume works on item x condition keys: an earlier session's merged files and any worker shards it left (copied from
RESUME_FROM, or already in the run folder) are consolidated first; only the keys found in neither are run, re-split.
Consolidation checks the shards' identity record (run_config.json, letter_ids.json) like a single-worker resume: the
shards against each other and against the run's run_config.json; when the run has none (the parent of that session
died before its merge) the shards' record becomes the run's, with that session in sessions[], so the new session is
compared with it exactly as a single-worker resume is.

stateless_check stays a single-model check on GPU 0 in this process; with two GPUs it adds the cross-GPU check
(models.json stateless_check.cross_gpu): a child process on GPU 1 (its lines start with [gpu1]) repeats the first
separate calls and the letter probabilities must agree, else the check fails.

Local tests (no GPU on the development PC): run_session(..., cpu_workers=2) starts the workers on the CPU
(CUDA_VISIBLE_DEVICES empty); worker_cmd replaces the worker command (test wrappers). The notebook uses neither.
"""
from __future__ import annotations

import argparse
import collections
import csv
import dataclasses
import hashlib
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from . import __version__
from . import runner as R
from .constants import DATASETS, EXCLUDED_COLUMNS, OUTPUT_COLUMNS, PREDICTION_MODES, SKIP_COLUMNS
from .io_utils import AppendCSV, JsonlLog, load_done, load_excluded, read_rows, read_skips, write_json

N_GPUS_CHOICES = ("auto", "1", "2")
IDENTITY_KEYS = R.IDENTITY_KEYS
# environment names under which a Hugging Face token can reach a process; none of them reaches a worker
TOKEN_ENV_NAMES = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN")
TASK_WORKER_COLUMNS = ["item_id", "condition", "worker", "gpu_name"]
ASSIGNMENT_RULE = ("round-robin by item: the items with passes left, in task order, item k -> worker k mod n; every "
                   "condition of an item on the same worker; resumed sessions re-split the items with keys left")
STOP_GRACE_S = 180.0    # after a worker failed: how long the other may take to stop at its next pass
TERM_GRACE_S = 30.0     # then terminate; after this much more, kill
DEADLINE_MARGIN_H = 0.5  # the workers stop themselves at the session budget; a worker still running this long after
#                          it (stuck in one call) is stopped by the parent, which then merges well before Kaggle's 12 h
EOF_WAIT_S = 30.0       # after every worker exited: how long to wait for the end of their output
POLL_S = 0.2
TAIL_LINES = 40
LOADED_STATES = ("loaded", "running", "finished", "time_budget", "stopped")   # not 'loading': the next one waits
FINAL_OK_STATES = ("finished", "time_budget")
DEFAULT_WORKER_CMD = [sys.executable, "-u", "-m", "vqa_runner.worker"]
PARENT_WATCH = "pid_poll"   # how a worker notices that its parent ended (spec fields parent_watch, parent_pid)
_PARENT = {"watch": None, "why": None, "log": None, "fh": None,   # worker process only (worker_main, _stop_reason)
           "announced": False}
PARENT_GONE_WAIT_S = 5.0   # a write to the dead parent's pipe can fail a moment before the parent counts as ended


# ---------------------------------------------------------------- the N_GPUS setting
def resolve_n_workers(setting, visible: int) -> int:
    """N_GPUS -> number of workers. 'auto': 2 when at least two CUDA GPUs are visible, else 1; '1': 1; '2': 2, and a
    RuntimeError when fewer than two are visible. Anything else raises ValueError."""
    if isinstance(visible, bool) or not isinstance(visible, int) or visible < 0:
        raise ValueError(f"visible GPU count must be an int >= 0, got {visible!r}")
    s = "" if setting is None or isinstance(setting, bool) else str(setting).strip().lower()
    if s not in N_GPUS_CHOICES:
        raise ValueError(f"N_GPUS = {setting!r}: use 'auto' (two workers when two CUDA GPUs are visible, else one), "
                         f"'1' (one worker on GPU 0) or '2' (two workers, one per GPU)")
    if s == "auto":
        return 2 if visible >= 2 else 1
    if s == "1":
        return 1
    if visible < 2:
        raise RuntimeError(f"N_GPUS = '2' needs two CUDA GPUs, {visible} visible: set the accelerator to GPU T4 x2 "
                           f"(notebook settings), or set N_GPUS = 'auto' or '1'")
    return 2


def visible_gpu_count() -> int:
    import torch

    return int(torch.cuda.device_count()) if torch.cuda.is_available() else 0


def assign_round_robin(item_order: list, n: int) -> dict:
    """{item_id: worker}: item k of item_order -> worker k mod n (item_order: the items with passes left, in task
    order)."""
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError(f"number of workers must be an int >= 1, got {n!r}")
    if len(set(item_order)) != len(item_order):
        raise ValueError("item_order repeats an item")
    return {iid: k % n for k, iid in enumerate(item_order)}


def tasks_sha1(tasks) -> str:
    return hashlib.sha1("\n".join(f"{t.item.item_id}\t{t.condition}" for t in tasks).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- entry point used by the notebook
def run_session(args, n_gpus="auto", *, cpu_workers: int = 0, worker_cmd=None):
    """Run one session of args.mode with N_GPUS = n_gpus (see the module text). cpu_workers > 0 (local tests only):
    that many workers on the CPU, whatever GPUs are visible."""
    if cpu_workers:
        if isinstance(cpu_workers, bool) or not isinstance(cpu_workers, int) or cpu_workers < 1:
            raise ValueError(f"cpu_workers must be an int >= 1, got {cpu_workers!r}")
        visible, n = 0, cpu_workers
    else:
        visible = visible_gpu_count()
        n = resolve_n_workers(n_gpus, visible)
    rec = {"n_gpus_setting": str(n_gpus), "visible_gpus": visible, "n_workers": n,
           "cpu_test_workers": cpu_workers or None, "runner_version": __version__}
    print(f"[multi-gpu] N_GPUS = {n_gpus!r}: {visible} CUDA GPU(s) visible -> {n} worker(s)"
          + (f" on the CPU (local test)" if cpu_workers else ""), flush=True)
    cpu = bool(cpu_workers)
    if args.mode == "stateless_check":
        from .stateless import run_stateless

        if n >= 2:
            rec["cross_gpu_check"] = "run: models.json stateless_check.cross_gpu (GPU 1 repeats the first calls)"
            a = dataclasses.replace(args, n_gpus_record=rec)
            return run_stateless(a, cross_gpu=CrossGpuCheck(a, cpu=cpu, worker_cmd=worker_cmd))
        rec["cross_gpu_check"] = "not run: one worker (one GPU used)"
        return run_stateless(dataclasses.replace(args, n_gpus_record=rec))
    if args.mode == "repro":
        from .repro import run_repro

        if n == 1:
            return run_repro(dataclasses.replace(args, n_gpus_record=rec))
        return run_repro_split(dataclasses.replace(args, n_gpus_record=rec), n, cpu=cpu, worker_cmd=worker_cmd)
    if args.mode not in PREDICTION_MODES:
        raise ValueError(f"run_session serves {PREDICTION_MODES + ('repro', 'stateless_check')}, not {args.mode!r}")
    a = dataclasses.replace(args, n_gpus_record=rec)
    if n == 1:
        copied_from = prepare_single_after_split(a)
        return R.run_predictions(a, copied_from=copied_from)
    return run_predictions_split(a, n, cpu=cpu, worker_cmd=worker_cmd)


# ---------------------------------------------------------------- small file helpers (atomic, Windows-safe)
def _write_json_retry(path, obj, tries: int = 100):
    """write_json (temp file + os.replace); on Windows the replace fails while another process has the file open for
    reading, so it is tried again for up to ~5 s, then the error is raised."""
    for k in range(tries):
        try:
            write_json(path, obj)
            return
        except PermissionError:
            if k == tries - 1:
                raise
            time.sleep(0.05)


def _read_json_retry(path, tries: int = 100):
    for k in range(tries):
        try:
            with open(path, encoding="utf-8") as fh:
                return json.load(fh)
        except (PermissionError, json.JSONDecodeError):
            if k == tries - 1:
                raise
            time.sleep(0.05)
    raise RuntimeError(f"unreachable: {path}")


def _read_csv(path):
    p = Path(path)
    if not p.exists() or p.stat().st_size == 0:
        return []
    with open(p, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


class _Status:
    """A worker's status.json (written by the worker only; read by the parent and the next worker)."""

    def __init__(self, path: Path, worker: int):
        self.path = Path(path)
        self.d = {"worker": worker}

    def update(self, **kw):
        self.d.update(kw)
        _write_json_retry(self.path, self.d)


def _shard_dirs(wdir: Path) -> list:
    if not wdir.is_dir():
        return []
    return sorted((d for d in wdir.iterdir() if d.is_dir() and d.name.startswith("w") and d.name[1:].isdigit()),
                  key=lambda d: int(d.name[1:]))


# ---------------------------------------------------------------- merging worker shards into the run files
def merge_shards(rdir: Path, shard_dirs: list, tasks, mode: str, model_key: str, log: JsonlLog | None) -> dict:
    """Append the shards' rows that the run files do not hold yet: raw_predictions.csv, skips.csv and excluded.csv,
    each in task order after the rows already there (the order a single-worker session writes them). Every shard is
    validated like a resumed file (load_done / load_excluded: header, task keys, no repeated key, probabilities sum
    to 1; a line cut off by a killed worker goes to the shard's .cut_tail.txt). A key already in the run files must
    have the identical row (a shard merged before); a key in two shards, or predicted and skipped or excluded, raises.
    Returns the counts."""
    task_index = {t.key: k for k, t in enumerate(tasks)}
    task_keys = set(task_index)
    pred, skips, excl = rdir / "raw_predictions.csv", rdir / "skips.csv", rdir / "excluded.csv"
    done, skipped, _ = load_done(pred, skips, OUTPUT_COLUMNS, task_keys, mode, model_key, log)
    excluded = load_excluded(excl, task_keys, done, skipped, log)
    old = {"pred": {(r["item_id"], r["condition"]): r for r in _read_csv(pred)},
           "skip": {(r["item_id"], r["condition"]): r for r in read_skips(skips)},
           "excl": {(r["item_id"], r["condition"]): r for r in _read_csv(excl)}}
    if set(old["pred"]) != done or set(old["skip"]) != skipped or set(old["excl"]) != excluded:
        raise RuntimeError(f"{rdir}: the run files changed while they were read")
    new = {"pred": {}, "skip": {}, "excl": {}}
    origin, already, per_shard = {}, 0, {}
    for sd in shard_dirs:
        sp, ss, se = sd / "raw_predictions.csv", sd / "skips.csv", sd / "excluded.csv"
        d_s, s_s, rep = load_done(sp, ss, OUTPUT_COLUMNS, task_keys, mode, model_key, log)
        e_s = load_excluded(se, task_keys, d_s, s_s, log)
        got = {"pred": _read_csv(sp), "skip": read_skips(ss), "excl": _read_csv(se)}
        per_shard[sd.name] = {"predicted": len(d_s), "skipped": len(s_s), "excluded": len(e_s),
                              "cut_tails_moved": rep["cut_tails_moved"]}
        for kind, rows in got.items():
            for r in rows:
                k = (r["item_id"], r["condition"])
                if k in old[kind]:
                    if old[kind][k] != r:
                        raise RuntimeError(f"{sd}: the {kind} row of {k} differs from the one already in the run "
                                           f"files of {rdir}")
                    already += 1
                    continue
                if k in new[kind]:
                    raise RuntimeError(f"{kind} row of {k} in two worker shards: {origin[(kind, k)]} and {sd.name}")
                new[kind][k] = r
                origin[(kind, k)] = sd.name
    P = set(old["pred"]) | set(new["pred"])
    S = set(old["skip"]) | set(new["skip"])
    E = set(old["excl"]) | set(new["excl"])
    both = sorted((P & S) | (P & E) | (S & E))
    if both:
        raise RuntimeError(f"merging the worker shards of {rdir}: {len(both)} keys would be predicted, skipped or "
                           f"excluded twice, e.g. {both[:5]}")
    for kind, path, cols in (("pred", pred, OUTPUT_COLUMNS), ("skip", skips, SKIP_COLUMNS),
                             ("excl", excl, EXCLUDED_COLUMNS)):
        w = AppendCSV(path, cols)
        for k in sorted(new[kind], key=task_index.__getitem__):
            w.write(new[kind][k])
        w.close()
    # the merged files are read back as a resumed session reads them (no repeated key, an item excluded in all its
    # conditions)
    d2, s2, _ = load_done(pred, skips, OUTPUT_COLUMNS, task_keys, mode, model_key, None)
    load_excluded(excl, task_keys, d2, s2, None)
    out = {"rows_added": len(new["pred"]), "skips_added": len(new["skip"]), "excluded_added": len(new["excl"]),
           "rows_already_in_run_files": already, "per_shard": per_shard}
    if log is not None:
        log.write({"event": "worker_shards_merged", "shards": [d.name for d in shard_dirs], **out})
    return out


def merge_early_drops(rdir: Path, shard_dirs: list, before: dict, args) -> dict:
    """The run's D7 drops: those of earlier sessions plus every drop a worker decided (its early_dropped_datasets.json,
    or the drops it published to the other worker). Written to the run's early_dropped_datasets.json when a worker
    added one; returns {dataset: record}."""
    drops = dict(before)
    decided, applied = {}, {}
    for sd in shard_dirs:
        for name, into in ((R.EARLY_DROPS_FILE, decided), ("drops_published.json", applied)):
            p = sd / name
            if not p.is_file():
                continue
            d = _read_json_retry(p)
            if not isinstance(d.get("datasets"), dict):
                raise RuntimeError(f"{p}: datasets is {d.get('datasets')!r}")
            for ds, rec in d["datasets"].items():
                if ds == "slake" or ds not in DATASETS:
                    raise RuntimeError(f"{p}: D7 drop of {ds!r}, which is not an added dataset")
                if not (isinstance(rec, dict) and isinstance(rec.get("failures"), list) and rec["failures"]):
                    raise RuntimeError(f"{p}: drop record of {ds!r} without failures: {rec!r}")
                if rec.get("applied_from_worker") is not None:
                    continue   # a copy of another worker's decision; that worker's own record is used
                prev = into.get(ds)
                if prev is None or (rec.get("dropped_at_epoch") or 0) < (prev.get("dropped_at_epoch") or 0):
                    into[ds] = dict(rec, decided_by_worker=int(sd.name[1:]))
    for src in (applied, decided):   # a worker's own early_dropped_datasets.json record wins
        for ds, rec in src.items():
            if ds not in before:
                drops[ds] = rec
    if set(drops) != set(before):
        write_json(rdir / R.EARLY_DROPS_FILE, {"model_key": args.model_key, "run_mode": args.mode,
                                               "rule": "user decision D7 (model x dataset) applied to the early A4a "
                                                       "spelling check", "datasets": drops})
    return drops


def _merge_worker_logs(log: JsonlLog, shard_dirs: list, consolidated: bool = False):
    for sd in shard_dirs:
        p = sd / "run_log.jsonl"
        if not p.is_file():
            continue
        with open(p, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except json.JSONDecodeError:   # a line cut off by a killed worker: kept as text, counted
                    ev = {"event": "worker_log_line_not_json", "text": line[:2000]}
                ev = {"worker": int(sd.name[1:]), **ev}
                if consolidated:
                    ev["consolidated_from_an_earlier_session"] = True
                log.write(ev)


def _has_data_lines(p: Path) -> bool:
    """True when the CSV file holds anything after its header line (a cut-off last line counts)."""
    if not p.is_file():
        return False
    data = p.read_bytes()
    nl = data.find(b"\n")
    return nl >= 0 and data[nl + 1:].strip() != b""


def check_shard_identity(rdir: Path, shards: list) -> tuple:
    """Before an earlier split session's shards are merged on resume: the identity record of every shard that got past
    its model load (run_config.json, letter_ids.json; written before its first row) is compared with the others
    (runner._identity, letters.compare_frozen), and with the run's run_config.json / letter_ids.json when they exist
    (runner.check_resume_identity, as a single-worker resume does). A shard with rows but without its record raises.
    Returns (report, the shards' run_config, the shards' letter ids, [(shard name, its run_config)]); the configs are
    None when no shard has one (no worker got past its model load, so no shard has rows)."""
    from .letters import compare_frozen

    cfgs, lets = [], {}
    for sd in shards:
        rows = [n for n in ("raw_predictions.csv", "skips.csv", "excluded.csv") if _has_data_lines(sd / n)]
        cfg_p, let_p = sd / "run_config.json", sd / "letter_ids.json"
        if not cfg_p.is_file():
            if rows:
                raise RuntimeError(f"resume: the worker shard {sd} holds rows in {rows} but no run_config.json (a worker "
                                   f"writes it before its first row): its rows cannot be checked against this run")
            continue
        if not let_p.is_file():
            raise RuntimeError(f"resume: the worker shard {sd} has a run_config.json but no letter_ids.json")
        cfgs.append((sd.name, _read_json_retry(cfg_p)))
        lets[sd.name] = _read_json_retry(let_p)
    rep = {"shards_with_identity_record": [n for n, _ in cfgs]}
    if not cfgs:
        rep["identity"] = "no shard has a run_config.json (no worker got past its model load): nothing to compare"
        return rep, None, None, []
    name0, base = cfgs[0]
    for name, c in cfgs:
        missing = [k for k in IDENTITY_KEYS if k not in c] + ([] if c.get("sessions") else ["sessions"])
        if missing:
            raise RuntimeError(f"resume: the run_config.json of worker shard {name} lacks {missing} (another runner "
                               f"version, or not written by a worker)")
    for name, c in cfgs[1:]:
        a, b = R._identity(c), R._identity(base)
        diff = {k: {name0: b[k], name: a[k]} for k in a if json.dumps(a[k], sort_keys=True) !=
                json.dumps(b[k], sort_keys=True)}
        if diff:
            raise RuntimeError(f"resume: the worker shards {name0} and {name} of the earlier split session differ in "
                               f"{sorted(diff)}: {diff}")
        compare_frozen(lets[name], lets[name0], f"resume: letter ids of worker shard {name} vs {name0}")
    run_cfg_p, run_let_p = rdir / "run_config.json", rdir / "letter_ids.json"
    if run_cfg_p.exists():
        try:
            R.check_resume_identity(base, _read_json_retry(run_cfg_p))
        except RuntimeError as e:   # raised again with where the difference is
            raise RuntimeError(f"the worker shards of the earlier split session do not match the run's "
                               f"run_config.json: {e}") from e
        rep["identity"] = "the shards agree with each other and with the run's run_config.json"
    else:
        rep["identity"] = ("the shards agree with each other; the run has no run_config.json (the parent of that "
                           "session died before its merge): the shards' record becomes the run's")
    if run_let_p.exists():
        compare_frozen(lets[name0], _read_json_retry(run_let_p),
                       "resume: letter ids of the earlier split session's worker shards vs the run's letter_ids.json")
    return rep, base, lets[name0], cfgs


def record_shard_session(rdir: Path, base: dict, letters: dict, cfgs: list) -> str:
    """After the merge of an earlier split session's shards: the run's letter_ids.json and run_config.json hold that
    session. Without a run_config.json the shards' record is written as the run's (sessions = that session); with one,
    that session is appended to sessions[] unless its parent recorded it already (the same 'started'). Returns what was
    done."""
    run_cfg_p, run_let_p = rdir / "run_config.json", rdir / "letter_ids.json"
    if not run_let_p.exists():
        write_json(run_let_p, letters)
    sess0 = base["sessions"][-1]
    rec = dict(sess0)
    rec["multi_gpu"] = {"recorded_from_worker_shards": True,
                        "note": "this split session's parent did not record it (it died before its merge); recorded "
                                "by the session that consolidated its worker shards",
                        "workers": [{"shard": n, "gpu": c["sessions"][-1].get("gpu"),
                                     "load_info": c["sessions"][-1].get("load_info")} for n, c in cfgs]}
    if not run_cfg_p.exists():
        full = dict(base)
        full["sessions"] = [rec]
        write_json(run_cfg_p, full)
        return "run_config.json written from the shards (that session recorded)"
    old = _read_json_retry(run_cfg_p)
    if any(s.get("started") == sess0.get("started") for s in old["sessions"]):
        return "that session is in run_config.json sessions[] already"
    old["sessions"] = old["sessions"] + [rec]
    write_json(run_cfg_p, old)
    return "that session appended to run_config.json sessions[]"


def _next_archive_dir(rdir: Path) -> Path:
    dest_root = rdir / "workers_merged"
    dest_root.mkdir(exist_ok=True)
    k = 1 + sum(1 for d in dest_root.iterdir() if d.is_dir())
    return dest_root / f"session{k:02d}"


def archive_orphan_task_workers(rdir: Path, log: JsonlLog | None) -> str | None:
    """A task_workers.csv in the run folder without a workers/ folder beside it describes an earlier split session
    (task_workers.csv holds only the current split session's assignment): it moves to workers_merged/sessionNN/."""
    p = rdir / "task_workers.csv"
    if not p.is_file() or (rdir / "workers").exists():
        return None
    dest = _next_archive_dir(rdir)
    dest.mkdir()
    shutil.move(str(p), str(dest / "task_workers.csv"))
    rel = str((dest / "task_workers.csv").relative_to(rdir)).replace(os.sep, "/")
    if log is not None:
        log.write({"event": "earlier_task_workers_moved", "moved_to": rel})
    return rel


def consolidate_shards(rdir: Path, tasks, args, log: JsonlLog | None) -> dict:
    """Worker shards an earlier split session left in <run dir>/workers (copied from RESUME_FROM or from this folder):
    their identity record is checked first (check_shard_identity: the same refusal as a single-worker resume); rows
    the run files lack are appended (merge_shards), their D7 drops added, their logs merged when the parent of that
    session did not merge them (no workers/merged.json), and that session is recorded in the run's run_config.json and
    letter_ids.json (record_shard_session); then the folder moves to workers_merged/sessionNN together with that
    session's task_workers.csv, so this session's workers start in empty shards."""
    wdir = rdir / "workers"
    shards = _shard_dirs(wdir)
    if not wdir.exists():
        return {"earlier_shards": 0}
    rep = {"earlier_shards": len(shards)}
    if shards:
        idrep, base, letters, cfgs = check_shard_identity(rdir, shards)
        rep.update(idrep)
        rep.update(merge_shards(rdir, shards, tasks, args.mode, args.model_key, log))
        before = R.load_early_drops(rdir / R.EARLY_DROPS_FILE, args, {t.item.dataset for t in tasks})
        after = merge_early_drops(rdir, shards, before, args)
        rep["early_drops_added"] = sorted(set(after) - set(before))
        was_merged = (wdir / "merged.json").is_file()
        rep["earlier_session_merged_by_its_parent"] = was_merged
        if log is not None and not was_merged:
            _merge_worker_logs(log, shards, consolidated=True)
        if base is not None:
            rep["session_record"] = record_shard_session(rdir, base, letters, cfgs)
    dest = _next_archive_dir(rdir)
    shutil.move(str(wdir), str(dest))
    rep["moved_to"] = str(dest.relative_to(rdir)).replace(os.sep, "/")
    if (rdir / "task_workers.csv").is_file():
        shutil.move(str(rdir / "task_workers.csv"), str(dest / "task_workers.csv"))
        rep["task_workers_moved_to"] = rep["moved_to"] + "/task_workers.csv"
    if log is not None:
        log.write({"event": "earlier_worker_shards_consolidated", **rep})
    print(f"[resume] worker files of an earlier split session consolidated: {rep.get('rows_added', 0)} rows, "
          f"{rep.get('skips_added', 0)} skips, {rep.get('excluded_added', 0)} exclusions added to the run files "
          f"({rep.get('rows_already_in_run_files', 0)} rows were there already); identity: "
          f"{rep.get('identity', 'no shards')}; moved to {rep['moved_to']}", flush=True)
    return rep


def _task_list(args):
    """The run's task list (configs and item files only; no environment, GPU or gate check)."""
    from .configs import load_models_config, pilot_item_rule
    from .items import build_tasks, read_item_files

    models_cfg = load_models_config(args.models_config)
    bundle = Path(args.bundle)
    item_paths = [Path(p) if Path(p).is_absolute() else bundle / p for p in args.item_files]
    items = read_item_files(item_paths, bundle)
    pilot_rec = pilot_item_rule(models_cfg, args.study_config, args.local_smoke) if args.mode == "pilot" else None
    tasks, _ = build_tasks(items, args.mode, args.datasets or None,
                           pilot_rule=pilot_rec["item_rule"] if pilot_rec else None)
    return tasks


def _quiet_resume_source(args, run_name: str):
    """find_resume_dir's choice without printing or raising (None when it would start fresh or raise)."""
    if args.resume_from in ("", None):
        return None
    if args.resume_from not in ("auto", "require"):
        p = Path(args.resume_from)
        return p if (p / "raw_predictions.csv").is_file() else None
    root = Path(args.resume_search_root)
    if not root.is_dir():
        return None
    hits = sorted({c.parent for c in root.glob(f"**/{args.model_key}/{run_name}/raw_predictions.csv")})
    return hits[0] if len(hits) == 1 else None


def prepare_single_after_split(args):
    """Before an unchanged single-worker session (N_GPUS resolved to 1): when the run's history holds worker shards
    of a split session (in the run folder, or in the folder RESUME_FROM points to), copy the earlier files and the
    shards and consolidate them, so that run_predictions continues the merged files. Returns the earlier session's
    folder when its files were copied here (run_predictions records it as resumed_from), else None. Does nothing
    otherwise (a task_workers.csv left without its workers/ folder is moved to workers_merged/)."""
    rdir = R.run_dir_for(args)
    src = None
    if (rdir / "raw_predictions.csv").exists():
        if not (rdir / "workers").is_dir():
            if (rdir / "task_workers.csv").is_file():
                log = JsonlLog(rdir / "run_log.jsonl")
                archive_orphan_task_workers(rdir, log)
                log.close()
            return None
    else:
        src = _quiet_resume_source(args, rdir.name)
        if src is None or not (src / "workers").is_dir():
            return None
        rdir.mkdir(parents=True, exist_ok=True)
        for name in R.RESUME_FILES:
            if (src / name).is_file():
                shutil.copy2(src / name, rdir / name)
        _copy_shards(src, rdir)
        print(f"[resume] the earlier session in {src} was a split session: its files and worker shards are copied "
              f"and consolidated before this single-worker session continues them", flush=True)
    log = JsonlLog(rdir / "run_log.jsonl")
    consolidate_shards(rdir, _task_list(args), args, log)
    log.write({"event": "single_worker_session_after_split", "resumed_from": str(src) if src else None,
               "time": time.time()})
    log.close()
    return str(src) if src else None


def _copy_shards(src: Path, rdir: Path) -> int:
    """The earlier session's workers/ folder and its task_workers.csv (they belong together) into the run folder."""
    sw = Path(src) / "workers"
    if not sw.is_dir():
        return 0
    dst = rdir / "workers"
    if dst.exists():
        raise RuntimeError(f"{dst} exists already; the worker files of {src} cannot be copied over it")
    if (rdir / "task_workers.csv").exists():
        raise RuntimeError(f"{rdir / 'task_workers.csv'} exists already; the one of {src} cannot be copied over it")
    shutil.copytree(sw, dst)
    if (Path(src) / "task_workers.csv").is_file():
        shutil.copy2(Path(src) / "task_workers.csv", rdir / "task_workers.csv")
    return len(_shard_dirs(dst))


def write_task_workers(rdir: Path, tasks, todo, assign: dict, gpu_names: list) -> None:
    """task_workers.csv (item_id, condition, worker, gpu_name): one row per key THIS split session assigned, task
    order, written atomically. An earlier session's file was moved to workers_merged/sessionNN/ with its shards
    (consolidate_shards, archive_orphan_task_workers); one still here raises."""
    p = rdir / "task_workers.csv"
    if p.exists():
        raise RuntimeError(f"{p} exists: the assignment of an earlier split session must have moved to "
                           f"workers_merged/ before this session writes its own")
    index = {t.key: k for k, t in enumerate(tasks)}
    rows = {}
    for t in todo:
        w = assign[t.item.item_id]
        rows[t.key] = {"item_id": t.item.item_id, "condition": t.condition, "worker": w, "gpu_name": gpu_names[w]}
    tmp = p.with_name(p.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=TASK_WORKER_COLUMNS, lineterminator="\n")
        wr.writeheader()
        for k in sorted(rows, key=index.__getitem__):
            wr.writerow(rows[k])
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, p)


# ---------------------------------------------------------------- launching and watching the workers
def child_cuda_device(gpu_index: int, parent_visible: str | None) -> str:
    """CUDA_VISIBLE_DEVICES of the worker on the parent's torch device gpu_index: when the parent itself runs with
    CUDA_VISIBLE_DEVICES set (for example '1,0'), its device i is the i-th entry of that list, not physical GPU i."""
    if parent_visible is None or parent_visible.strip() == "":
        return str(gpu_index)
    ids = [x.strip() for x in parent_visible.split(",") if x.strip() != ""]
    if not 0 <= gpu_index < len(ids):
        raise RuntimeError(f"GPU index {gpu_index} is not visible to this process (CUDA_VISIBLE_DEVICES = "
                           f"{parent_visible!r})")
    return ids[gpu_index]


def _child_env(gpu_index, cpu: bool) -> dict:
    """The worker's environment: the parent's without any Hugging Face token, CUDA_VISIBLE_DEVICES = its GPU (empty on
    the CPU; mapped through the parent's own CUDA_VISIBLE_DEVICES when that is set), offline Hugging Face Hub, no
    progress bars (a bar's carriage-return refreshes would each become a [w<i>] log line), UTF-8 output, the runner
    package on PYTHONPATH and PYTHONSAFEPATH=1 (Python 3.11+: the working directory is not put first on sys.path, so a
    folder named vqa_runner there cannot replace the parent's copy; worker_main checks the copy anyway).
    The CPU thread count is left at torch's default, as in a single-worker session (the CPU-side numbers stay those
    of a single-worker session; the two workers share the 4 vCPUs of GPU T4 x2, which the time estimate does not
    model: each worker's [timing] line is the measure)."""
    env = {k: v for k, v in os.environ.items() if k not in TOKEN_ENV_NAMES}
    env["CUDA_VISIBLE_DEVICES"] = "" if cpu else child_cuda_device(gpu_index, os.environ.get("CUDA_VISIBLE_DEVICES"))
    env["HF_HUB_OFFLINE"] = "1"
    env["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONSAFEPATH"] = "1"
    root = str(Path(__file__).resolve().parents[1])
    env["PYTHONPATH"] = root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return env


def _runner_identity() -> dict:
    """Which copy of the runner a process imported: written by the parent into every spec, checked by the worker."""
    return {"runner_package_dir": os.path.normcase(str(Path(__file__).resolve().parent)),
            "runner_version": __version__}


def _spec_common() -> dict:
    """Fields of every worker spec: the parent's runner copy (checked by the worker) and the parent's pid (watched by
    the worker, _ParentWatch)."""
    return {**_runner_identity(), "parent_watch": PARENT_WATCH, "parent_pid": os.getpid()}


@dataclasses.dataclass
class _Worker:
    index: int
    gpu_index: int | None
    gpu_name: str
    shard: Path
    spec_path: Path
    label: str = ""          # the prefix of its printed lines (default w<index>; the cross-GPU child: gpu1)
    items: int = 0
    passes: int = 0
    proc: subprocess.Popen | None = None
    pid: int | None = None
    command: list | None = None
    started_at: float | None = None
    ended_at: float | None = None
    exit_code: int | None = None
    eof: bool = False
    terminated: bool = False
    killed: bool = False
    tail: collections.deque = dataclasses.field(default_factory=lambda: collections.deque(maxlen=TAIL_LINES))
    out_fh: object = None

    def status(self) -> dict:
        p = self.shard / "status.json"
        return _read_json_retry(p) if p.is_file() else {}

    def tag(self) -> str:
        return self.label or f"w{self.index}"


def _reader(i: int, stream, q: queue.Queue):
    try:
        for line in stream:
            q.put((i, line.rstrip("\r\n")))
    finally:
        q.put((i, None))


def _drain(q: queue.Queue, workers: list):
    while True:
        try:
            i, line = q.get_nowait()
        except queue.Empty:
            return
        w = workers[i]
        if line is None:
            w.eof = True
            continue
        print(f"[{w.tag()}] {line}", flush=True)
        w.tail.append(line)
        if w.out_fh is not None:
            w.out_fh.write(line + "\n")
            w.out_fh.flush()


def _failure_reason(w: _Worker) -> str:
    st = w.status()
    if st.get("state") == "failed" and st.get("error"):
        return st["error"]
    rc = w.exit_code
    extra = " (ended by a signal: killed, for example out of CPU memory)" if isinstance(rc, int) and rc < 0 else ""
    if st.get("state") == "loading":
        extra += (" while loading the model (a process that dies during the load has most often run out of CPU "
                  "memory)")
    return f"exit code {rc}{extra}; last state {st.get('state')!r}"


def _request_stop(stop_file: Path, reason: str):
    if not stop_file.exists():
        _write_json_retry(stop_file, {"reason": reason, "at": time.time()})


def _kill_all(workers: list, log: JsonlLog | None):
    for w in workers:
        if w.proc is not None and w.proc.poll() is None:
            w.proc.kill()
            w.killed = True
            if log is not None:
                log.write({"event": "worker_killed", "worker": w.index, "pid": w.pid})
    for w in workers:
        if w.proc is not None:
            w.proc.wait()
            if w.exit_code is None:
                w.exit_code = w.proc.returncode
                w.ended_at = time.time()


def run_workers(workers: list, worker_cmd, stop_file: Path, cpu: bool, log: JsonlLog, deadline: float | None = None):
    """Start every worker, print their lines with a [w<i>] prefix (and keep them in shard/stdout.log), and wait for all
    of them. The first worker that exits with a non-zero code is the failure: the others are asked to stop (STOP
    file), terminated after STOP_GRACE_S and killed after TERM_GRACE_S more. A worker still running at `deadline`
    (epoch seconds; the session budget plus a margin: it is stuck) is stopped the same way and is the failure. No
    worker outlives this call. Returns None or (worker index, reason)."""
    cmd0 = list(worker_cmd or DEFAULT_WORKER_CMD)
    q: queue.Queue = queue.Queue()
    threads, failure, stop_at, all_exited_at = [], None, None, None
    try:
        for w in workers:
            w.command = cmd0 + ["--spec", str(w.spec_path)]
            w.out_fh = open(w.shard / "stdout.log", "a", encoding="utf-8", newline="\n")
            w.proc = subprocess.Popen(w.command, env=_child_env(w.gpu_index, cpu), stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, text=True,
                                      encoding="utf-8", errors="replace", bufsize=1)
            w.pid, w.started_at = w.proc.pid, time.time()
            log.write({"event": "worker_started", "worker": w.index, "label": w.tag(), "pid": w.pid,
                       "gpu_index": w.gpu_index, "gpu_name": w.gpu_name, "command": w.command, "time": w.started_at})
            th = threading.Thread(target=_reader, args=(w.index, w.proc.stdout, q), daemon=True)
            th.start()
            threads.append(th)
        while True:
            _drain(q, workers)
            for w in workers:
                if w.exit_code is None and w.proc.poll() is not None:
                    w.exit_code, w.ended_at = w.proc.returncode, time.time()
                    log.write({"event": "worker_exited", "worker": w.index, "exit_code": w.exit_code,
                               "time": w.ended_at})
                    if w.exit_code != 0 and failure is None:
                        _drain(q, workers)
                        failure = (w.index, _failure_reason(w))
                        _request_stop(stop_file, f"worker {w.index} failed: {failure[1][:500]}")
                        stop_at = time.time()
                        print(f"[multi-gpu] worker {w.index} failed (exit code {w.exit_code}); asking the other "
                              f"worker(s) to stop", flush=True)
            if all(w.exit_code is not None and w.eof for w in workers):
                break
            if all(w.exit_code is not None for w in workers):
                all_exited_at = all_exited_at or time.time()
                if time.time() - all_exited_at > EOF_WAIT_S:   # an inherited pipe kept open: stop reading it
                    log.write({"event": "worker_output_not_closed", "workers": [w.index for w in workers if not w.eof]})
                    break
            if deadline is not None and stop_at is None and time.time() > deadline:
                running = [w.index for w in workers if w.exit_code is None]
                failure = (running[0], f"still running {DEADLINE_MARGIN_H} h after the session budget (stuck); "
                                       f"stopped by the parent")
                _request_stop(stop_file, failure[1])
                stop_at = time.time()
                log.write({"event": "workers_past_deadline", "workers": running})
                print(f"[multi-gpu] worker(s) {running} still running after the session budget; stopping them",
                      flush=True)
            if stop_at is not None:
                waited = time.time() - stop_at
                for w in workers:
                    if w.exit_code is None and not w.terminated and waited > STOP_GRACE_S:
                        w.proc.terminate()
                        w.terminated = True
                        log.write({"event": "worker_terminated", "worker": w.index, "after_s": waited})
                    if w.exit_code is None and not w.killed and waited > STOP_GRACE_S + TERM_GRACE_S:
                        w.proc.kill()
                        w.killed = True
                        log.write({"event": "worker_killed", "worker": w.index, "after_s": waited})
            time.sleep(POLL_S)
    finally:
        _kill_all(workers, log)   # only workers still running (the parent itself was interrupted)
        for th in threads:
            th.join(timeout=30)
        _drain(q, workers)
        for w in workers:
            if w.out_fh is not None:
                w.out_fh.close()
                w.out_fh = None
    return failure


def _gpus_for(n: int, cpu: bool, models_cfg: dict, local_smoke: bool):
    """(GPU indices, GPU names) of n workers; every GPU must be the study's GPU type (models.json runtime)."""
    if cpu:
        return [None] * n, ["cpu"] * n
    import torch

    k = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if k < n:
        raise RuntimeError(f"{n} workers need {n} CUDA GPUs, {k} visible")
    names = [torch.cuda.get_device_name(i) for i in range(n)]
    want = models_cfg["runtime"]["required_gpu_substring"]
    bad = [(i, nm) for i, nm in enumerate(names) if want not in nm]
    if bad and not local_smoke:
        raise RuntimeError(f"GPU(s) {bad} are not {want!r}: this study runs on GPU T4 x2")
    return list(range(n)), names


def _download_once(args, entry: dict, log: JsonlLog) -> str:
    """The model files at the pinned commit, downloaded once by the parent (token from args.hf_token, never written);
    the workers load them from the cache with HF_HUB_OFFLINE=1."""
    from . import models as M

    t0 = time.time()
    path = M.snapshot(entry, token=args.hf_token)
    log.write({"event": "snapshot_ready", "snapshot_path": str(path), "seconds": round(time.time() - t0, 1)})
    print(f"[multi-gpu] the model files at the pinned commit are in the cache ({path}, {time.time() - t0:.0f} s); "
          f"the workers load them offline", flush=True)
    return str(path)


def _args_dict(args, t_session: float) -> dict:
    """RunArgs for a worker spec: no token, no N_GPUS record (the parent records it), the parent's session start (one
    deadline for every worker), no resume search (the parent resolved it)."""
    d = dataclasses.asdict(args)
    d.update(hf_token=None, n_gpus_record=None, session_start=t_session, resume_from="")
    return d


def _make_workers(wdir: Path, n: int, gpu_idx: list, gpu_names: list) -> list:
    out = []
    for i in range(n):
        shard = wdir / f"w{i}"
        shard.mkdir(parents=True, exist_ok=False)
        out.append(_Worker(index=i, gpu_index=gpu_idx[i], gpu_name=gpu_names[i], shard=shard,
                           spec_path=shard / "spec.json"))
    return out


def _worker_record(w: _Worker) -> dict:
    st = w.status()
    rec = {"worker": w.index, "gpu_index": w.gpu_index, "gpu_name": w.gpu_name, "items": w.items,
           "passes_assigned": w.passes, "pid": w.pid, "exit_code": w.exit_code, "state": st.get("state"),
           "started_at": w.started_at, "loaded_at": st.get("loaded_at"), "ended_at": w.ended_at,
           "wall_seconds": (w.ended_at - w.started_at) if (w.ended_at and w.started_at) else None,
           "load_seconds": st.get("load_seconds"), "gpu_memory_after_load_gb": st.get("gpu_memory_after_load_gb"),
           "peak_gpu_memory_gb": st.get("peak_gpu_memory_gb"),
           "gpu_device_memory_after_load": st.get("gpu_device_memory_after_load"),
           "gpu_device_memory_at_end": st.get("gpu_device_memory_at_end"), "torch_threads": st.get("torch_threads"),
           "cpu_count": st.get("cpu_count"), "new_rows": st.get("n_new"),
           "excluded_new": st.get("n_excluded_new"), "stopped_for_time": st.get("stopped_for_time"),
           "stop_reason": st.get("stop_reason"), "mean_latency_s": st.get("mean_latency_s"),
           "gpu_seen_by_worker": st.get("gpu"), "terminated": w.terminated, "killed": w.killed}
    if st.get("error"):
        rec["error"] = st["error"]
    return rec


def _failure_message(what: str, failure, workers: list, rdir: Path) -> str:
    i, reason = failure
    w = workers[i]
    lines = "\n".join(f"    {ln}" for ln in w.tail)
    return (f"{what}: worker {i} [{w.tag()}] (GPU {w.gpu_index}, {w.gpu_name}) failed: {reason}. The other worker(s) "
            f"were stopped; every finished row is merged into {rdir} and the worker files stay in {rdir / 'workers'} "
            f"for resume (RESUME_FROM, runbook part D). Last lines of worker {i}:\n{lines}")


# ---------------------------------------------------------------- split prediction session (parent)
def combine_early_results(statuses: list) -> dict | None:
    """summary.json early_spelling_check of a split session: every worker decided A4a on its own first passes."""
    per = {f"w{i}": st.get("early_result") for i, st in enumerate(statuses)}
    present = [r for r in per.values() if r]
    if not present:
        return None
    dropped = {}
    for r in present:
        for ds, fs in (r.get("dropped_datasets") or {}).items():
            dropped.setdefault(ds, []).extend(fs)
    return {"decided_per_worker": True, "n_workers": len(statuses), "passes": sum(r["passes"] for r in present),
            "failures": [f for r in present for f in r["failures"]],
            "failures_stopping": [f for r in present for f in r["failures_stopping"]],
            "dropped_datasets": dropped, "added_failure_scope": present[0]["added_failure_scope"],
            "fatal": present[0]["fatal"], "applied": present[0]["applied"], "per_worker": per}


def _merge_letter_ids(rdir: Path, workers: list):
    from .letters import compare_frozen

    found = [(w.index, _read_json_retry(w.shard / "letter_ids.json")) for w in workers
             if (w.shard / "letter_ids.json").is_file()]
    for i, d in found[1:]:
        compare_frozen(d, found[0][1], f"letter ids of worker {i} vs worker {found[0][0]}")
    if found and not (rdir / "letter_ids.json").exists():
        write_json(rdir / "letter_ids.json", found[0][1])


def _merge_run_config(args, plan, rdir: Path, workers: list, resumed_from, rec: dict):
    """run_config.json of the run: a worker's own run_config.json (the same identity in every worker; compared), this
    session appended to the earlier sessions, with the parent's environment, GPUs, gates and the multi_gpu record."""
    found = [(w.index, _read_json_retry(w.shard / "run_config.json")) for w in workers
             if (w.shard / "run_config.json").is_file()]
    if not found:
        return None
    base = found[0][1]
    for i, c in found[1:]:
        a, b = R._identity(c), R._identity(base)
        diff = sorted(k for k in a if json.dumps(a[k], sort_keys=True) != json.dumps(b[k], sort_keys=True))
        if diff:
            raise RuntimeError(f"worker {i} and worker {found[0][0]} differ in {diff}: {[(k, a[k], b[k]) for k in diff]}")
    path = rdir / "run_config.json"
    sessions = []
    if path.exists():
        old = _read_json_retry(path)
        R.check_resume_identity(base, old)
        sessions = old["sessions"]
    sess = {"started": plan.t_session, "resumed_from": resumed_from, "environment": plan.env_report, "gpu": plan.gpu,
            "load_info": base["sessions"][0]["load_info"], "gates": plan.gate_rec,
            "input_limits_status": plan.limits_rec, "multi_gpu": rec}
    full = dict(base)
    full["sessions"] = sessions + [sess]
    full["task_report"] = plan.task_report   # the parent's (it made the pilot's item check)
    write_json(path, full)
    return full


def _merge_timing(rdir: Path, workers: list):
    per = {f"w{w.index}": _read_json_retry(w.shard / "timing.json") for w in workers
           if (w.shard / "timing.json").is_file()}
    if per:
        write_json(rdir / "timing.json", {
            "n_workers": len(workers), "workers": per,
            "projected_hours_left": max(v["projected_hours_left"] for v in per.values()),
            "note": "each worker timed its own first passes; the workers run at the same time, so the session ends "
                    "with the slower one"})


def _merge_early_check_files(rdir: Path, workers: list):
    per = {f"w{w.index}": _read_json_retry(w.shard / "early_spelling_check.json") for w in workers
           if (w.shard / "early_spelling_check.json").is_file()}
    if per:
        dropped = {}
        for r in per.values():
            for ds, fs in (r.get("dropped_datasets") or {}).items():
                dropped.setdefault(ds, []).extend(fs)
        write_json(rdir / "early_spelling_check.json", {
            "decided_per_worker": True, "failures": [f for r in per.values() for f in r["failures"]],
            "failures_stopping": [f for r in per.values() for f in r["failures_stopping"]],
            "dropped_datasets": dropped, "per_worker": per})


def run_predictions_split(args, n: int, *, cpu: bool = False, worker_cmd=None) -> dict:
    """A main / pilot / fp16_control session on n workers (module text). Returns summary.json as run_predictions."""
    rec = args.n_gpus_record
    plan = R.plan_run(args, probe_bf16=False)   # this process never loads a model: no CUDA context on GPU 0
    gpu_idx, gpu_names = _gpus_for(n, cpu, plan.models_cfg, args.local_smoke)
    rdir, resumed_from, src = R.open_run_dir(args)
    if src is not None:
        _copy_shards(src, rdir)
    log = JsonlLog(rdir / "run_log.jsonl")
    log.write({"event": "session_start", "time": time.time(), "mode": args.mode, "model_key": args.model_key,
               "resumed_from": resumed_from, "resume_setting": args.resume_from, "runner_version": __version__,
               "gates": plan.gate_rec, "multi_gpu": dict(rec)})
    cons = consolidate_shards(rdir, plan.tasks, args, log) if (rdir / "workers").exists() else {"earlier_shards": 0}
    _download_once(args, plan.entry, log)
    done, skipped, _, early_dropped, todo = R.load_run_state(args, plan, rdir, log)
    for path, cols in ((rdir / "raw_predictions.csv", OUTPUT_COLUMNS), (rdir / "skips.csv", SKIP_COLUMNS),
                       (rdir / "excluded.csv", EXCLUDED_COLUMNS)):
        AppendCSV(path, cols).close()   # the run files exist from now on: a later session finds this one to resume
    item_order, todo_by_item = R.group_tasks_by_item(todo)
    n_launch = n if len(item_order) >= n else max(1, len(item_order))
    assign = assign_round_robin(item_order, n_launch)
    archive_orphan_task_workers(rdir, log)
    write_task_workers(rdir, plan.tasks, todo, assign, gpu_names)
    wdir = rdir / "workers"
    workers = _make_workers(wdir, n_launch, gpu_idx, gpu_names)
    stop_file = wdir / "STOP"
    t_sha = tasks_sha1(plan.tasks)
    for w in workers:
        items_i = [iid for iid in item_order if assign[iid] == w.index]
        keys_i = [list(t.key) for iid in items_i for t in todo_by_item[iid]]
        in_i = set(items_i)
        w.items, w.passes = len(items_i), len(keys_i)
        spec = {"kind": "predictions", "worker": w.index, "n_workers": n_launch, "gpu_index": w.gpu_index,
                "gpu_name": w.gpu_name, "args": _args_dict(args, plan.t_session), "run_dir": str(rdir),
                "shard_dir": str(w.shard), "stop_file": str(stop_file),
                "wait_for_status": str(wdir / f"w{w.index - 1}" / "status.json") if w.index > 0 else None,
                "peer_drop_files": [[j, str(wdir / f"w{j}" / "drops_published.json")] for j in range(n_launch)
                                    if j != w.index],
                "items": items_i, "todo_keys": keys_i,
                "done_keys": sorted(list(k) for k in done if k[0] in in_i),
                "skipped_keys": sorted(list(k) for k in skipped if k[0] in in_i),
                "early_dropped": early_dropped, "env_report": plan.env_report, "gate_rec": plan.gate_rec,
                "resumed_from": resumed_from, "tasks_sha1": t_sha, **_spec_common()}
        write_json(w.spec_path, spec)
    rec.update({"n_workers_started": n_launch, "assignment_rule": ASSIGNMENT_RULE,
                "assignment": [{"worker": w.index, "gpu_index": w.gpu_index, "gpu_name": w.gpu_name,
                                "items": w.items, "passes": w.passes} for w in workers],
                "consolidated_earlier_shards": cons})
    log.write({"event": "workers_assigned", "assignment": rec["assignment"], "rule": ASSIGNMENT_RULE})
    print(f"[multi-gpu] {n_launch} worker(s), {ASSIGNMENT_RULE}: " + "; ".join(
        f"worker {w.index} on {'the CPU' if w.gpu_index is None else f'GPU {w.gpu_index}'} ({w.gpu_name}): "
        f"{w.items} items, {w.passes} passes" for w in workers), flush=True)
    t_launch = time.time()
    failure = run_workers(workers, worker_cmd, stop_file, cpu, log,
                          deadline=plan.t_session + (plan.budget_h + DEADLINE_MARGIN_H) * 3600.0)
    statuses = [w.status() for w in workers]
    if failure is None:
        bad = [(w.index, st.get("state")) for w, st in zip(workers, statuses) if st.get("state") not in FINAL_OK_STATES]
        if bad:
            failure = (bad[0][0], f"the worker ended with exit code 0 in state {bad[0][1]!r}, not "
                                  f"{FINAL_OK_STATES}")
    # merge always: the finished rows of every worker reach the run files; the shards stay for resume
    merged = merge_shards(rdir, [w.shard for w in workers], plan.tasks, args.mode, args.model_key, log)
    _merge_worker_logs(log, [w.shard for w in workers])
    drops = merge_early_drops(rdir, [w.shard for w in workers], early_dropped, args)
    _merge_early_check_files(rdir, workers)
    _merge_timing(rdir, workers)
    rec.update({"workers": [_worker_record(w) for w in workers], "merge": merged,
                "workers_wall_seconds": time.time() - t_launch})
    _merge_letter_ids(rdir, workers)
    _merge_run_config(args, plan, rdir, workers, resumed_from, rec)
    write_json(wdir / "merged.json", {"merged_at": time.time(), "shards": [w.shard.name for w in workers],
                                      **merged})
    print(f"[multi-gpu] merged: " + "; ".join(f"worker {w.index}: {merged['per_shard'][w.shard.name]['predicted']} "
                                              f"rows in its shard, state {st.get('state')}"
                                              for w, st in zip(workers, statuses))
          + f"; {merged['rows_added']} rows, {merged['skips_added']} skips, {merged['excluded_added']} exclusions "
            f"added to the run files", flush=True)
    if failure is not None:
        msg = _failure_message(f"{args.model_key} {args.mode} (split session)", failure, workers, rdir)
        log.write({"event": "session_failed", "worker": failure[0], "reason": failure[1][:4000]})
        log.close()
        raise RuntimeError(msg)
    early_result = combine_early_results(statuses)
    return R.finish_run(args, plan, rdir, log, n_new=sum(int(st.get("n_new") or 0) for st in statuses),
                        early_result=early_result,
                        stopped_for_time=any(bool(st.get("stopped_for_time")) for st in statuses),
                        early_dropped=drops)


# ---------------------------------------------------------------- split repro session (parent)
def run_repro_split(args, n: int, *, cpu: bool = False, worker_cmd=None) -> dict:
    """The reproduction gate on n workers: question k -> worker k mod n (the sampling seeds keep the index k); the
    parent merges repro_predictions.csv in question order and decides the gate with the same code (repro.py)."""
    from .configs import load_models_config
    from .repro import COLUMNS, build_report, check_repro_allowed, finish_repro, load_questions, row_counts
    from .session import prepare_session

    rec = args.n_gpus_record
    models_cfg = load_models_config(args.models_config)
    rep = check_repro_allowed(args, models_cfg)
    s = prepare_session(args, "repro", probe_bf16=False)   # this process never loads a model
    rdir, log = s["rdir"], s["log"]
    wdir = rdir / "workers"
    if wdir.exists() or (rdir / "repro_predictions.csv").exists():
        raise RuntimeError(f"{rdir} holds the files of an earlier repro session; the reproduction gate runs in one "
                           f"session into an empty folder")
    log.write({"event": "multi_gpu", **rec})
    bundle = Path(args.bundle)
    qs = load_questions(bundle, rep)
    qids = [str(r["qid"]) for r in qs]
    if len(set(qids)) != len(qids):
        raise RuntimeError(f"repro questions repeat a qid ({len(qids) - len(set(qids))} repeats); the merge needs one "
                           f"row per qid")
    gpu_idx, gpu_names = _gpus_for(n, cpu, models_cfg, args.local_smoke)
    _download_once(args, s["entry"], log)
    n_launch = min(n, len(qs))
    workers = _make_workers(wdir, n_launch, gpu_idx, gpu_names)
    stop_file = wdir / "STOP"
    q_sha = hashlib.sha1("\n".join(qids).encode("utf-8")).hexdigest()
    ks_of = {}
    t_session = args.session_start if args.session_start > 0 else time.time()
    for w in workers:
        ks = [k for k in range(len(qs)) if k % n_launch == w.index]
        ks_of[w.index] = set(ks)
        w.items = w.passes = len(ks)
        write_json(w.spec_path, {"kind": "repro", "worker": w.index, "n_workers": n_launch, "gpu_index": w.gpu_index,
                                 "gpu_name": w.gpu_name, "args": _args_dict(args, t_session),
                                 "shard_dir": str(w.shard), "stop_file": str(stop_file),
                                 "wait_for_status": str(wdir / f"w{w.index - 1}" / "status.json") if w.index else None,
                                 "ks": ks, "questions_sha1": q_sha, "env_report": s["env"], **_spec_common()})
    rec.update({"n_workers_started": n_launch, "assignment_rule": "question k of the 355 -> worker k mod n",
                "assignment": [{"worker": w.index, "gpu_index": w.gpu_index, "gpu_name": w.gpu_name,
                                "questions": w.items} for w in workers]})
    print(f"[multi-gpu] repro on {n_launch} worker(s): " + "; ".join(
        f"worker {w.index} ({w.gpu_name}): {w.items} questions" for w in workers), flush=True)
    t_launch = time.time()
    failure = run_workers(workers, worker_cmd, stop_file, cpu, log)
    by_k = {}
    for w in workers:
        for r in _read_csv(w.shard / "repro_predictions.csv"):
            if r["qid"] not in qids:
                raise RuntimeError(f"worker {w.index}: qid {r['qid']} is not a repro question")
            k = qids.index(r["qid"])
            if k not in ks_of[w.index] or k in by_k:
                raise RuntimeError(f"worker {w.index}: question {k} (qid {r['qid']}) not assigned to it, or twice")
            by_k[k] = r
    out = AppendCSV(rdir / "repro_predictions.csv", COLUMNS)
    for k in sorted(by_k):
        out.write(by_k[k])
    out.close()
    _merge_worker_logs(log, [w.shard for w in workers])
    statuses = [w.status() for w in workers]
    rec.update({"workers": [_worker_record(w) for w in workers], "workers_wall_seconds": time.time() - t_launch,
                "rows_merged": len(by_k)})
    if failure is None:
        bad = [(w.index, st.get("state")) for w, st in zip(workers, statuses) if st.get("state") != "finished"]
        if bad:
            failure = (bad[0][0], f"the worker ended with exit code 0 in state {bad[0][1]!r}")
    if failure is not None:
        log.write({"event": "session_failed", "worker": failure[0], "reason": failure[1][:4000]})
        log.close()
        raise RuntimeError(_failure_message(f"{args.model_key} repro (split session)", failure, workers, rdir))
    missing = [k for k in range(len(qs)) if k not in by_k]
    if missing:
        raise RuntimeError(f"repro: {len(missing)} of {len(qs)} questions have no row after the merge, e.g. qid "
                           f"{[qids[k] for k in missing[:5]]}")
    n_g = n_other = n_p = n_ties = 0
    for k in range(len(qs)):
        g, o, p, t = row_counts(by_k[k])
        n_g, n_other, n_p, n_ties = n_g + g, n_other + o, n_p + p, n_ties + t
    report = build_report(args, s, rep, len(qs), n_g, n_other, n_p, n_ties)
    return finish_repro(args, s, rep, report)


# ---------------------------------------------------------------- stateless_check: the cross-GPU check (parent side)
class CrossGpuCheck:
    """Part 4 of the stateless check with two GPUs: a child process on GPU 1 (the CPU in local tests) loads the same
    model and runs the same first separate calls; run_stateless calls this object with (tasks, GPU-0 values, letter
    ids, session) and records what it returns."""

    def __init__(self, args, cpu: bool = False, worker_cmd=None):
        self.args, self.cpu, self.worker_cmd = args, cpu, worker_cmd

    def __call__(self, tasks: list, gpu0: dict, letters: dict, s: dict) -> dict:
        from .stateless import compare_cross_gpu

        xcfg = s["models_cfg"]["stateless_check"]["cross_gpu"]
        if xcfg["same_choice"] is not True:
            raise ValueError(f"models.json stateless_check.cross_gpu.same_choice must be true, got "
                             f"{xcfg['same_choice']!r}")
        log, rdir = s["log"], s["rdir"]
        wdir = rdir / "workers"
        shard = wdir / "cross_gpu"
        if shard.exists():
            raise RuntimeError(f"{shard} exists already: the stateless check runs into an empty folder")
        shard.mkdir(parents=True)
        if self.cpu:
            gidx, gname = None, "cpu"
        else:
            import torch

            if torch.cuda.device_count() < 2:
                raise RuntimeError(f"cross-GPU check needs two CUDA GPUs, {torch.cuda.device_count()} visible")
            gidx, gname = 1, torch.cuda.get_device_name(1)
        _download_once(self.args, s["entry"], log)   # already in the cache: GPU 0 loaded from it
        w = _Worker(index=0, gpu_index=gidx, gpu_name=gname, shard=shard, spec_path=shard / "spec.json",
                    label="gpu1", items=len({t[0] for t in tasks}), passes=len(tasks))
        t_session = self.args.session_start if self.args.session_start > 0 else time.time()
        write_json(w.spec_path, {"kind": "stateless_cross_gpu", "worker": 0, "gpu_index": gidx, "gpu_name": gname,
                                 "args": _args_dict(self.args, t_session), "shard_dir": str(shard),
                                 "stop_file": str(wdir / "STOP"), "wait_for_status": None,
                                 "tasks": [list(t) for t in tasks], "env_report": s["env"], **_spec_common()})
        print(f"[stateless_check] cross-GPU check: {len(tasks)} first separate calls again on "
              f"{'the CPU' if gidx is None else f'GPU {gidx}'} ({gname})", flush=True)
        failure = run_workers([w], self.worker_cmd, wdir / "STOP", self.cpu, log)
        gpu1 = {}
        for r in _read_csv(shard / "cross_gpu_rows.csv"):
            gpu1[(r["item_id"], r["condition"])] = ({L: float(r[f"p_{L}"]) for L in "ABCD"}, r["chosen"])
        res = compare_cross_gpu(gpu0, gpu1, tasks, float(xcfg["max_abs_diff"]))
        res.update({"gpu0": "this process (GPU 0)", "gpu1_worker": _worker_record(w),
                    "rule": "models.json stateless_check.cross_gpu"})
        if failure is not None:
            res["failures"].insert(0, f"cross-GPU check: the process on GPU 1 failed: {failure[1][:1500]}")
            res["passed"] = False
        elif (shard / "letter_ids.json").is_file():
            other = _read_json_retry(shard / "letter_ids.json")
            res["letter_ids_gpu1"] = other["letter_ids"]
            a = {k: int(v) for k, v in other["letter_ids"].items()}
            b = {k: int(v) for k, v in letters["letter_ids"].items()}
            if a != b or other["spelling"] != letters["spelling"]:
                res["failures"].insert(0, f"cross-GPU check: letter ids on GPU 1 {a} / {other['spelling']!r} differ "
                                          f"from GPU 0 {b} / {letters['spelling']!r}")
                res["passed"] = False
        else:
            res["failures"].insert(0, "cross-GPU check: the process on GPU 1 wrote no letter_ids.json")
            res["passed"] = False
        return res


# ---------------------------------------------------------------- worker processes
class _ParentWatch:
    """Worker side of the parent watch (spec parent_watch 'pid_poll', parent_pid = the parent's os.getpid()): asked
    before every pass, it tells whether the parent process has ended (normally the parent outlives its workers; it
    ends first only when it is killed). Windows: a SYNCHRONIZE handle to the parent opened at the worker's start
    (WaitForSingleObject; the handle keeps the process object, so a reused pid cannot be mistaken for it; a venv's
    python.exe launcher between the two processes does not matter). POSIX: the parent pid of this process changes
    when its parent dies (the orphan is re-parented). When the watch cannot be set up, it says so (status.json) and
    never reports the parent gone."""

    def __init__(self, spec: dict):
        self.pid, self.mode, self.note = spec.get("parent_pid"), None, None
        if spec.get("parent_watch") != PARENT_WATCH or isinstance(self.pid, bool) or not isinstance(self.pid, int):
            self.note = f"not watched (spec parent_watch {spec.get('parent_watch')!r}, parent_pid {self.pid!r})"
            return
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes

            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            k32.OpenProcess.restype = wintypes.HANDLE
            k32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
            k32.WaitForSingleObject.restype = wintypes.DWORD
            h = k32.OpenProcess(0x00100000, False, self.pid)   # SYNCHRONIZE
            if not h:
                err = ctypes.get_last_error()
                if err == 87:   # ERROR_INVALID_PARAMETER: no process with that pid any more
                    self.mode, self.note = "gone_at_start", f"parent pid {self.pid} did not exist at the worker's start"
                else:
                    self.note = f"not watched: OpenProcess({self.pid}) failed with Windows error {err}"
                return
            self.ctypes, self.k32, self.handle, self.mode = ctypes, k32, h, "windows_process_handle"
        elif os.getppid() == self.pid:
            self.mode = "posix_parent_pid"
        else:
            self.note = f"not watched: this process's parent is pid {os.getppid()}, the spec names {self.pid}"

    def gone(self) -> bool:
        if self.mode == "gone_at_start":
            return True
        if self.mode == "windows_process_handle":
            r = self.k32.WaitForSingleObject(self.handle, 0)
            if r not in (0, 258):   # WAIT_OBJECT_0 (ended), WAIT_TIMEOUT (running); anything else is an error
                raise RuntimeError(f"WaitForSingleObject on the parent process {self.pid} returned {r} (Windows error "
                                   f"{self.ctypes.get_last_error()})")
            return r == 0
        if self.mode == "posix_parent_pid":
            return os.getppid() != self.pid
        return False

    def record(self) -> dict:
        return {"parent_pid": self.pid, "mode": self.mode, "note": self.note}


def _mark_parent_gone() -> None:
    """Once the parent has ended: from now on this worker's output goes to its stdout.log (_GuardedStream)."""
    if _PARENT["why"] is None:
        _PARENT["why"] = (f"the parent process (pid {_PARENT['watch'].pid}) ended; the rows written so far stay in "
                          f"this worker's files for resume")
        _PARENT["fh"] = open(_PARENT["log"], "a", encoding="utf-8", buffering=1)


class _GuardedStream:
    """sys.stdout / sys.stderr of a worker. Writes go to the pipe to the parent; after the parent has ended they go to
    the worker's stdout.log (the pipe is closed then, and a print would raise in the middle of a pass; the worker stops
    at its next pass instead). A write error while the parent still runs is raised."""

    def __init__(self, stream):
        self.stream = stream

    def _parent_gone_after_error(self) -> bool:
        w = _PARENT["watch"]
        if w is None:
            return False
        t0 = time.time()
        while time.time() - t0 < PARENT_GONE_WAIT_S:
            if w.gone():
                _mark_parent_gone()
                return True
            time.sleep(0.05)
        return False

    def write(self, s):
        if _PARENT["why"] is None:
            try:
                return self.stream.write(s)
            except OSError:
                if not self._parent_gone_after_error():
                    raise
        return _PARENT["fh"].write(s)

    def flush(self):
        if _PARENT["why"] is None:
            try:
                return self.stream.flush()
            except OSError:
                if not self._parent_gone_after_error():
                    raise
        return _PARENT["fh"].flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


def _stop_reason(spec) -> str | None:
    """The parent's STOP file, or the parent ended (then the worker's output goes to its stdout.log)."""
    p = Path(spec["stop_file"])
    if p.exists():
        return f"stop requested by the parent: {_read_json_retry(p).get('reason')}"
    w = _PARENT["watch"]
    if w is not None and w.gone():
        _mark_parent_gone()
        if not _PARENT["announced"]:
            _PARENT["announced"] = True
            print(f"[worker {spec['worker']}] stopping: {_PARENT['why']}", flush=True)
        return f"stopped because {_PARENT['why']}"
    return None


def _wait_for_turn(spec, st: _Status, t_session: float, budget_h: float) -> str | None:
    """Worker i > 0 loads its model only after worker i - 1 reports its model loaded (one load at a time keeps the
    CPU memory peak low). Returns None (go on), 'time_budget', or a stop reason."""
    prev = spec.get("wait_for_status")
    if not prev:
        return None
    st.update(state="waiting_for_load_turn")
    print(f"[worker {spec['worker']}] waiting until worker {spec['worker'] - 1} has loaded its model", flush=True)
    while True:
        r = _stop_reason(spec)
        if r:
            return r
        if (time.time() - t_session) / 3600.0 > budget_h:
            return "time_budget"
        if Path(prev).is_file():
            d = _read_json_retry(prev)
            if d.get("state") in LOADED_STATES:
                return None
            if d.get("state") == "failed":
                return (f"worker {spec['worker'] - 1} failed (its status.json says 'failed') while this worker waited "
                        f"for its turn to load")
        time.sleep(0.5)


class _Poller:
    """run_items' poll hook in a worker: the parent's STOP file, and the D7 drops of the other workers (applied before
    the next pass); this worker's own drops are published for them (drops_published.json)."""

    def __init__(self, spec, early_dropped: dict, log: JsonlLog):
        self.spec = spec
        self.own = Path(spec["shard_dir"]) / "drops_published.json"
        self.peers = [(int(j), Path(p)) for j, p in spec["peer_drop_files"]]
        self.worker = spec["worker"]
        self.published = set(early_dropped)
        self.seen = {}
        self.log = log

    def publish(self, early_dropped: dict):
        if set(early_dropped) != self.published:
            _write_json_retry(self.own, {"worker": self.worker, "datasets": early_dropped})
            self.published = set(early_dropped)

    def __call__(self, early_dropped: dict):
        stop = _stop_reason(self.spec)   # the parent's STOP file, or the parent ended
        if stop:
            return stop
        self.publish(early_dropped)
        for j, p in self.peers:
            if not p.is_file():
                continue
            m = p.stat().st_mtime_ns
            if self.seen.get(p) == m:
                continue
            self.seen[p] = m
            d = _read_json_retry(p)
            for ds, rec in d["datasets"].items():
                if ds not in early_dropped:
                    early_dropped[ds] = dict(rec, applied_from_worker=j)
                    self.log.write({"event": "early_drop_d7_from_other_worker", "dataset": ds, "from_worker": j,
                                    "failures": rec.get("failures")})
                    print(f"[D7] the dataset {ds} was dropped by the early A4a check of worker {j} (user decision "
                          f"D7); its remaining passes are not run by this worker either", flush=True)
        return None


def _gpu_name(gpu: dict) -> str:
    return gpu["devices"][0] if gpu.get("cuda_available") and gpu.get("devices") else "cpu"


def _peak_gpu_gb():
    import torch

    return round(torch.cuda.max_memory_allocated(0) / 1e9, 2) if torch.cuda.is_available() else None


def _gpu_device_memory():
    """This worker's GPU as the driver sees it (free / total: every process on the GPU counts, so worker 0's free
    memory shows any CUDA context of the notebook process on GPU 0) and this process's reserved memory; None on the
    CPU."""
    import torch

    if not torch.cuda.is_available():
        return None
    free, total = torch.cuda.mem_get_info(0)
    return {"free_gb": round(free / 1e9, 3), "total_gb": round(total / 1e9, 3),
            "reserved_gb": round(torch.cuda.memory_reserved(0) / 1e9, 3),
            "max_reserved_gb": round(torch.cuda.max_memory_reserved(0) / 1e9, 3),
            "max_allocated_gb": round(torch.cuda.max_memory_allocated(0) / 1e9, 3)}


def _cpu_record() -> dict:
    import torch

    return {"torch_threads": torch.get_num_threads(), "cpu_count": os.cpu_count()}


def _worker_predictions(spec: dict, st: _Status):
    args = R.RunArgs(**spec["args"])
    run_dir, shard = Path(spec["run_dir"]), Path(spec["shard_dir"])
    i = spec["worker"]
    plan = R.plan_run(args, worker_env=spec["env_report"], worker_gate_rec=spec["gate_rec"])
    if tasks_sha1(plan.tasks) != spec["tasks_sha1"]:
        raise RuntimeError(f"worker {i}: the task list built here differs from the parent's (sha1 "
                           f"{tasks_sha1(plan.tasks)} vs {spec['tasks_sha1']})")
    st.update(state="planned", gpu=plan.gpu, gpu_name=_gpu_name(plan.gpu))
    log = JsonlLog(shard / "run_log.jsonl")
    log.write({"event": "worker_start", "time": time.time(), "pid": os.getpid(), "gpu": plan.gpu,
               "items": len(spec["items"]), "passes": len(spec["todo_keys"]), "runner_version": __version__})
    reason = _wait_for_turn(spec, st, plan.t_session, plan.budget_h)
    if reason:
        for_time = reason == "time_budget"
        log.write({"event": "worker_end", "state": "time_budget" if for_time else "stopped", "reason": reason,
                   "new_rows": 0})
        log.close()
        st.update(state="time_budget" if for_time else "stopped", stop_reason=None if for_time else reason, n_new=0,
                  n_excluded_new=0, stopped_for_time=for_time, early_result=None, finished_at=time.time())
        return
    st.update(state="loading", loading_at=time.time(), **_cpu_record())
    scorer, processor, load_info = R.load_scorer(args, plan, log, local_files_only=True)
    st.update(state="loaded", loaded_at=time.time(), load_seconds=load_info.get("load_seconds"),
              gpu_memory_after_load_gb=load_info.get("gpu_memory_allocated_gb"),
              gpu_device_memory_after_load=_gpu_device_memory())
    letters, rendered0 = R.resolve_run_letters(args, plan, processor, scorer, log, run_dir / "letter_ids.json",
                                               shard / "letter_ids.json")
    R.write_run_config(args, plan, letters, scorer, processor, load_info, rendered0, spec["resumed_from"],
                       run_dir / "run_config.json", shard / "run_config.json", keep_sessions=False)
    want = [tuple(k) for k in spec["todo_keys"]]
    todo = [t for t in plan.tasks if t.key in set(want)]
    if [t.key for t in todo] != want:
        raise RuntimeError(f"worker {i}: {len(want)} keys assigned, {len(todo)} found in the task list in that order")
    done = {tuple(k) for k in spec["done_keys"]}
    skipped = {tuple(k) for k in spec["skipped_keys"]}
    early_dropped = dict(spec["early_dropped"])
    print(f"[{args.model_key}/{run_dir.name}] worker {i} ({_gpu_name(plan.gpu)}): {len(spec['items'])} items, "
          f"{len(todo)} passes to run", flush=True)
    st.update(state="running")
    poll = _Poller(spec, early_dropped, log)
    res = R.run_items(args, plan, todo=todo, done=done, skipped=skipped, early_dropped=early_dropped, scorer=scorer,
                      processor=processor, letters=letters, rdir=shard, log=log,
                      writer=AppendCSV(shard / "raw_predictions.csv", OUTPUT_COLUMNS),
                      skip_writer=AppendCSV(shard / "skips.csv", SKIP_COLUMNS),
                      excl_writer=AppendCSV(shard / "excluded.csv", EXCLUDED_COLUMNS), poll=poll)
    poll.publish(early_dropped)
    state = "time_budget" if res.stopped_for_time else ("stopped" if res.stop_reason else "finished")
    peak = _peak_gpu_gb()
    log.write({"event": "worker_end", "state": state, "new_rows": res.n_new, "excluded_new": res.n_excluded_new,
               "stop_reason": res.stop_reason, "peak_gpu_memory_gb": peak, "time": time.time()})
    log.close()
    st.update(state=state, n_new=res.n_new, n_excluded_new=res.n_excluded_new, stopped_for_time=res.stopped_for_time,
              stop_reason=res.stop_reason, early_result=res.early_result, peak_gpu_memory_gb=peak,
              gpu_device_memory_at_end=_gpu_device_memory(),
              mean_latency_s=(sum(res.latencies) / len(res.latencies)) if res.latencies else None,
              finished_at=time.time())


def _worker_repro(spec: dict, st: _Status):
    from .repro import COLUMNS, load_questions, repro_question, row_counts
    from .session import load_into_session, prepare_session

    args = R.RunArgs(**spec["args"])
    shard = Path(spec["shard_dir"])
    i = spec["worker"]
    s = prepare_session(args, "repro", rdir=shard, env_report=spec["env_report"])
    st.update(state="planned", gpu=s["gpu"], gpu_name=_gpu_name(s["gpu"]))
    reason = _wait_for_turn(spec, st, args.session_start, float("inf"))
    if reason:
        s["log"].write({"event": "worker_end", "state": "stopped", "reason": reason})
        s["log"].close()
        st.update(state="stopped", stop_reason=reason, n_new=0, finished_at=time.time())
        return
    st.update(state="loading", loading_at=time.time(), **_cpu_record())
    load_into_session(s, args, local_files_only=True)
    st.update(state="loaded", loaded_at=time.time(), load_seconds=s["load_info"].get("load_seconds"),
              gpu_memory_after_load_gb=s["load_info"].get("gpu_memory_allocated_gb"),
              gpu_device_memory_after_load=_gpu_device_memory())
    rep = s["models_cfg"]["repro"]
    bundle = Path(args.bundle)
    qs = load_questions(bundle, rep)
    q_sha = hashlib.sha1("\n".join(str(r["qid"]) for r in qs).encode("utf-8")).hexdigest()
    if q_sha != spec["questions_sha1"]:
        raise RuntimeError(f"worker {i}: the repro questions differ from the parent's (sha1 {q_sha} vs "
                           f"{spec['questions_sha1']})")
    st.update(state="running")
    out = AppendCSV(shard / "repro_predictions.csv", COLUMNS)
    n_done, n_g, stop = 0, 0, None
    for k in spec["ks"]:
        stop = _stop_reason(spec)
        if stop:
            break
        row = repro_question(k, qs[k], s, rep, bundle)
        out.write(row)
        n_done += 1
        n_g += row_counts(row)[0]
        if n_done % 50 == 0:
            print(f"  repro worker {i}: {n_done}/{len(spec['ks'])}: greedy accuracy so far {n_g / n_done:.3f}",
                  flush=True)
    out.close()
    peak = _peak_gpu_gb()
    s["log"].write({"event": "worker_end", "state": "stopped" if stop else "finished", "rows": n_done,
                    "stop_reason": stop, "peak_gpu_memory_gb": peak})
    s["log"].close()
    st.update(state="stopped" if stop else "finished", n_new=n_done, stop_reason=stop, peak_gpu_memory_gb=peak,
              gpu_device_memory_at_end=_gpu_device_memory(), finished_at=time.time())


def _worker_stateless_cross(spec: dict, st: _Status):
    from .items import images_for
    from .prompt import single_turn_messages
    from .session import load_into_session, prepare_session
    from .stateless import COLUMNS, letter_row, score_messages, stateless_items

    args = R.RunArgs(**spec["args"])
    shard = Path(spec["shard_dir"])
    s = prepare_session(args, "stateless_check", rdir=shard, env_report=spec["env_report"])
    st.update(state="planned", gpu=s["gpu"], gpu_name=_gpu_name(s["gpu"]))
    st.update(state="loading", loading_at=time.time(), **_cpu_record())
    load_into_session(s, args, local_files_only=True)
    st.update(state="loaded", loaded_at=time.time(), load_seconds=s["load_info"].get("load_seconds"),
              gpu_memory_after_load_gb=s["load_info"].get("gpu_memory_allocated_gb"),
              gpu_device_memory_after_load=_gpu_device_memory())
    from . import models as M

    bundle, _, items, letters = stateless_items(args, s)
    write_json(shard / "letter_ids.json", letters)
    by_id = {it.item_id: it for it in items}
    max_pixels = s["models_cfg"]["input_limits"]["max_image_pixels"]
    out = AppendCSV(shard / "cross_gpu_rows.csv", COLUMNS)
    images = {}
    st.update(state="running")
    n_done, stop = 0, None
    for iid, cond in spec["tasks"]:
        stop = _stop_reason(spec)
        if stop:   # the parent ended (nobody reads the result); the missing tasks fail the comparison anyway
            break
        if iid not in by_id:
            raise RuntimeError(f"cross-GPU task item {iid} is not among the stateless check's items")
        it = by_id[iid]
        if iid not in images:
            images[iid], _ = M.prepare_images(images_for(it, "EN_EN"), bundle, s["entry"], s["processor"], max_pixels)
        m, _ = single_turn_messages(it, cond)
        probs, rendered = score_messages(s, m, images[iid], f"{iid} {cond} cross-GPU call")
        row = letter_row(iid, cond, "cross_gpu", probs, rendered, letters["letter_ids"], letters["alt_letter_ids"])[0]
        out.write(row)
        n_done += 1
    out.close()
    peak = _peak_gpu_gb()
    state = "stopped" if stop else "finished"
    s["log"].write({"event": "worker_end", "state": state, "rows": n_done, "stop_reason": stop,
                    "peak_gpu_memory_gb": peak})
    s["log"].close()
    st.update(state=state, n_new=n_done, stop_reason=stop, peak_gpu_memory_gb=peak,
              gpu_device_memory_at_end=_gpu_device_memory(), finished_at=time.time())


def worker_main(argv=None):
    """python -u -m vqa_runner.worker --spec <spec.json>: one worker of a split session (or the cross-GPU check).
    Its status.json says what it did; an error is written there and raised (non-zero exit code)."""
    ap = argparse.ArgumentParser(prog="vqa_runner.worker")
    ap.add_argument("--spec", required=True)
    a = ap.parse_args(argv)
    spec = json.loads(Path(a.spec).read_text(encoding="utf-8"))
    st = _Status(Path(spec["shard_dir"]) / "status.json", spec["worker"])
    own = _runner_identity()
    st.update(state="starting", pid=os.getpid(), started_at=time.time(), kind=spec["kind"],
              cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
              runner_package_dir=own["runner_package_dir"], runner_version=own["runner_version"])
    try:
        want = {k: spec.get(k) for k in ("runner_package_dir", "runner_version")}
        if want != {k: own[k] for k in want}:
            raise RuntimeError(f"worker {spec['worker']} imported the runner package {own['runner_package_dir']} "
                               f"(version {own['runner_version']}), the parent runs {want['runner_package_dir']} "
                               f"(version {want['runner_version']}): another copy of vqa_runner shadows the "
                               f"parent's (sys.path {sys.path[:4]}); remove it or start the notebook elsewhere")
        _PARENT["watch"] = _ParentWatch(spec)
        _PARENT["log"] = Path(spec["shard_dir"]) / "stdout.log"
        if _PARENT["watch"].mode is not None:
            sys.stdout, sys.stderr = _GuardedStream(sys.stdout), _GuardedStream(sys.stderr)
        st.update(parent_watch=_PARENT["watch"].record())
        if spec["kind"] == "predictions":
            _worker_predictions(spec, st)
        elif spec["kind"] == "repro":
            _worker_repro(spec, st)
        elif spec["kind"] == "stateless_cross_gpu":
            _worker_stateless_cross(spec, st)
        else:
            raise ValueError(f"unknown worker kind {spec['kind']!r}")
    except BaseException as e:   # recorded for the parent, then raised (the exit code is non-zero)
        st.update(state="failed", error=f"{type(e).__name__}: {e}"[:6000], failed_at=time.time())
        raise
