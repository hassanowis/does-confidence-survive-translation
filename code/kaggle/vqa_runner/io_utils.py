"""Append-only CSV and JSONL writers that flush to disk after every row, and the resume logic.

Resume compares item x condition keys with the task list, never a row count or a file's existence
(AGENT_BRIEF T4, FAILURE_MODES section 2). A last line cut off by a killed session is moved to a side file, logged,
and its key is run again.
"""
from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path

from .constants import LETTERS, SKIP_COLUMNS


class AppendCSV:
    def __init__(self, path, columns):
        self.path = Path(path)
        self.columns = list(columns)
        new = not self.path.exists() or self.path.stat().st_size == 0
        if not new:
            with open(self.path, encoding="utf-8", newline="") as fh:
                header = next(csv.reader(fh), None)
            if header != self.columns:
                raise RuntimeError(f"{self.path} has header {header}, expected {self.columns}")
        self.fh = open(self.path, "a", encoding="utf-8", newline="")
        self.w = csv.DictWriter(self.fh, fieldnames=self.columns, extrasaction="raise", lineterminator="\n")
        if new:
            self.w.writeheader()
            self._sync()

    def _sync(self):
        self.fh.flush()
        os.fsync(self.fh.fileno())

    def write(self, row: dict):
        miss = [c for c in self.columns if c not in row]
        if miss:
            raise ValueError(f"row for {self.path.name} lacks columns {miss}")
        self.w.writerow(row)
        self._sync()

    def close(self):
        self.fh.close()


class JsonlLog:
    def __init__(self, path):
        self.path = Path(path)
        self.fh = open(self.path, "a", encoding="utf-8", newline="\n")

    def write(self, obj: dict):
        self.fh.write(json.dumps(obj, ensure_ascii=False) + "\n")
        self.fh.flush()
        os.fsync(self.fh.fileno())

    def close(self):
        self.fh.close()


def _repair_tail(path: Path, n_fields: int, log: JsonlLog | None) -> int:
    """Move a cut-off last line (no newline at the end, or the wrong number of fields) to <name>.cut_tail.txt."""
    if not path.exists() or path.stat().st_size == 0:
        return 0
    data = path.read_bytes()
    if data.endswith(b"\n"):
        last_start = data.rstrip(b"\n").rfind(b"\n") + 1
        last = data[last_start:].decode("utf-8")
        rows = list(csv.reader([last]))
        if rows and len(rows[0]) == n_fields:
            return 0
    else:
        last_start = data.rfind(b"\n") + 1
    cut = data[last_start:]
    side = path.with_name(path.name + ".cut_tail.txt")
    with open(side, "ab") as fh:
        fh.write(cut + b"\n")
    with open(path, "wb") as fh:
        fh.write(data[:last_start])
        fh.flush()
        os.fsync(fh.fileno())
    if log is not None:
        log.write({"event": "cut_tail_moved", "file": path.name, "bytes": len(cut), "side_file": side.name})
    return 1


def _check_num(row, col, where):
    v = row[col]
    try:
        x = float(v)
    except ValueError as e:
        raise RuntimeError(f"{where}: column {col} = {v!r} is not a number") from e
    if not math.isfinite(x):
        raise RuntimeError(f"{where}: column {col} = {v!r} is not finite")
    return x


def load_done(pred_path, skips_path, columns, task_keys: set, run_mode: str, model_key: str,
              log: JsonlLog | None = None):
    """Keys already predicted and keys already skipped; every existing row is validated against the task list."""
    pred_path, skips_path = Path(pred_path), Path(skips_path)
    report = {"cut_tails_moved": 0}
    report["cut_tails_moved"] += _repair_tail(pred_path, len(columns), log)
    done, skipped = set(), set()
    if pred_path.exists() and pred_path.stat().st_size > 0:
        with open(pred_path, encoding="utf-8", newline="") as fh:
            rd = csv.DictReader(fh)
            if rd.fieldnames != list(columns):
                raise RuntimeError(f"{pred_path} header {rd.fieldnames} differs from {list(columns)}")
            for n, r in enumerate(rd, start=2):
                where = f"{pred_path.name} line {n}"
                key = (r["item_id"], r["condition"])
                if r["run_mode"] != run_mode or r["model_key"] != model_key:
                    raise RuntimeError(f"{where}: row of run_mode {r['run_mode']!r} model {r['model_key']!r} in a "
                                       f"{run_mode!r} run of {model_key!r}")
                if key not in task_keys:
                    raise RuntimeError(f"{where}: key {key} is not in this run's task list (another item file?)")
                if key in done:
                    raise RuntimeError(f"{where}: key {key} appears twice")
                # twin_id is empty for answerable items; alt_letter_mass when the tokenizer has no other spelling
                empty = [c for c in columns if r[c] == "" and c not in ("twin_id", "alt_letter_mass")]
                if empty:
                    raise RuntimeError(f"{where}: incomplete row, empty columns {empty}")
                s = math.fsum(_check_num(r, f"p_{L}", where) for L in LETTERS)
                if abs(s - 1.0) > 1e-6:
                    raise RuntimeError(f"{where}: renormalised probabilities sum to {s}")
                if r["chosen"] not in LETTERS:
                    raise RuntimeError(f"{where}: chosen {r['chosen']!r}")
                done.add(key)
    report["cut_tails_moved"] += _repair_tail(skips_path, len(SKIP_COLUMNS), log)
    if skips_path.exists() and skips_path.stat().st_size > 0:
        with open(skips_path, encoding="utf-8", newline="") as fh:
            rd = csv.DictReader(fh)
            for n, r in enumerate(rd, start=2):
                key = (r["item_id"], r["condition"])
                if key not in task_keys:
                    raise RuntimeError(f"{skips_path.name} line {n}: key {key} is not in the task list")
                if key in done:
                    raise RuntimeError(f"{skips_path.name} line {n}: key {key} is both predicted and skipped")
                if key in skipped:
                    raise RuntimeError(f"{skips_path.name} line {n}: key {key} skipped twice")
                skipped.add(key)
    report["done"] = len(done)
    report["skipped"] = len(skipped)
    return done, skipped, report


def load_excluded(excluded_path, task_keys: set, done: set, skipped: set, log: JsonlLog | None = None):
    """Keys excluded by the token ceiling in earlier sessions (excluded.csv). Every key must be a task, neither
    predicted nor skipped, and listed once; an item is excluded in all its conditions or in none."""
    from .constants import EXCLUDED_COLUMNS

    p = Path(excluded_path)
    _repair_tail(p, len(EXCLUDED_COLUMNS), log)
    excluded = set()
    if not p.exists() or p.stat().st_size == 0:
        return excluded
    with open(p, encoding="utf-8", newline="") as fh:
        rd = csv.DictReader(fh)
        if rd.fieldnames != EXCLUDED_COLUMNS:
            raise RuntimeError(f"{p} header {rd.fieldnames} differs from {EXCLUDED_COLUMNS}")
        for n, r in enumerate(rd, start=2):
            key = (r["item_id"], r["condition"])
            where = f"{p.name} line {n}"
            if key not in task_keys:
                raise RuntimeError(f"{where}: key {key} is not in the task list")
            if key in done or key in skipped:
                raise RuntimeError(f"{where}: key {key} is excluded but also predicted or skipped")
            if key in excluded:
                raise RuntimeError(f"{where}: key {key} excluded twice")
            excluded.add(key)
    items = {i for i, _ in excluded}
    partial = sorted(i for i in items if {k for k in task_keys if k[0] == i} - excluded)
    if partial:
        raise RuntimeError(f"{p}: items excluded in only some of their conditions (an item is excluded in all its "
                           f"conditions or none): {partial[:5]}")
    return excluded


def read_rows(pred_path):
    with open(pred_path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def read_skips(skips_path):
    p = Path(skips_path)
    if not p.exists() or p.stat().st_size == 0:
        return []
    with open(p, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def write_json(path, obj):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
