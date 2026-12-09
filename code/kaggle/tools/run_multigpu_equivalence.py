"""Equivalence of the two-GPU split on the local CPU with the tiny random-weight models (runner 1.4.0, multigpu.py;
re-run with runner 1.5.0, whose prompts carry the D16 instruction line and whose study config is the version-4 one).

For every case, the same session runs once with one worker (multigpu.run_session N_GPUS = "1": the unchanged
single-worker path) and once with two worker processes on the CPU (run_session cpu_workers=2), each in a fresh
single-threaded Python process (OMP_NUM_THREADS=1, so the float results do not depend on the thread count), from the
same subset bundle built by make_bundle.py from the REAL item files. Compared: raw_predictions.csv (every column but
latency_s, row order included), skips.csv, excluded.csv and summary.json (without session_hours, multi_gpu and the
early check, which each worker decides on its own first passes), the run's error message when it stops; for repro
repro_predictions.csv and repro_report.json (without environment, gpu, multi_gpu). Random weights fail the A4a and
tie checks somewhere, so a run may end with its own RuntimeError; both runs must then end with the same one.

Cases: main_slake (tiny_qwen3_vl), main_added (tiny_qwen3_vl, RUN_TAG added: the 16-image DermaVQA item is over the
real token ceiling and lands in excluded.csv; random-weight check failures on added datasets are D7 drops), pilot
(tiny_qwen3_vl, every masked twin of the subset), fp16_control (tiny_gemma3), repro (tiny_qwen3_vl, the real 355
questions), kill_resume (worker 1 killed after 5 passes leaving a cut-off line, then resumed with 2 and with 1
worker), stateless_cross (the cross-GPU check with the second process on the CPU).
The result records its provenance: the runner version, the instruction line (D16) and its sha1, the sha256 and version
of the real study config the relaxed subset config is copied from, and the subset bundle's content id and config files.

Run with the smoke venv (torchvision; the tiny models in the Hugging Face cache):
  <smoke python> -X utf8 code/kaggle/tools/run_multigpu_equivalence.py --work <empty scratch folder> \
      [--cases main_slake ...] [--out results/phase5/kaggle_smoke/multi_gpu_equivalence.json]
Nothing is written outside --work and --out.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
KAGGLE = HERE.parent
PROJECT = KAGGLE.parents[1]
sys.path.insert(0, str(KAGGLE))

CASES = ["main_slake", "main_added", "pilot", "fp16_control", "repro", "kill_resume", "stateless_cross"]
ADDED = ["worldmedqa_v", "jmmmu", "dermavqa", "woundcarevqa"]
OVERRIDE = "local equivalence test: tiny random-weight models have no gate evidence"
WRAPPER = KAGGLE / "tests" / "mgpu_worker_entry.py"
TIMING_SUMMARY_KEYS = ("session_hours", "multi_gpu", "early_spelling_check")
csv.field_size_limit(10 ** 8)


# ---------------------------------------------------------------- the subset bundle (real items)
def _read(path):
    with open(path, encoding="utf-8", newline="") as fh:
        rd = csv.DictReader(fh)
        return rd.fieldnames, list(rd)


def _write(path, cols, rows):
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def build_subset_bundle(work: Path) -> dict:
    """A small subset of the real item files (rows copied unchanged), an INTEGRATION-ONLY copy of the real prep summary
    (its sha256 and masked-twin counts set to the subset's; the failed gate and its acceptance by D12 kept), an
    INTEGRATION-ONLY added build report, a relaxed runner-only smoke study config (random weights put ~4/vocab on the
    letters), a models.json with a 4-item stateless check, and the bundle built by make_bundle.py."""
    import make_bundle

    sub = work / "subset"
    sub.mkdir(parents=True)
    T = "True"
    cols, rows = _read(PROJECT / "data/slake/derived/eval_items.csv")
    by_id = {r["item_id"]: r for r in rows}
    un_main = sorted((r for r in rows if r["kind"] == "unanswerable" and r["in_main_set"] == T),
                     key=lambda r: r["item_id"])
    sil = sorted((r for r in rows if r["kind"] == "unanswerable" and r["silhouette_cue"] == T),
                 key=lambda r: r["item_id"])
    sel = []
    for u in un_main[:2] + sil[:1]:
        twin = by_id[u["twin_id"]]
        others = sorted((r for r in rows if r["img_name"] == u["img_name"] and r["kind"] == "answerable"
                         and r["in_main_set"] == T and r["item_id"] != twin["item_id"]), key=lambda r: r["item_id"])
        sel += [twin] + others[:1] + [u]
    used = {r["img_name"] for r in sel}
    extra_imgs = sorted({r["img_name"] for r in rows if r["kind"] == "answerable" and r["in_main_set"] == T} - used)
    for img in extra_imgs[:2]:   # two more images, so the 4-item stateless check finds 4 distinct images
        sel += sorted((r for r in rows if r["img_name"] == img and r["kind"] == "answerable" and r["in_main_set"] == T),
                      key=lambda r: r["item_id"])[:1]
    seen = set()
    sel = [r for r in sel if not (r["item_id"] in seen or seen.add(r["item_id"]))]
    sl = sub / "eval_items.csv"
    _write(sl, cols, sel)
    acols, arows = _read(PROJECT / "data/added/eval_items_added.csv")
    pick = []
    pick += sorted((r for r in arows if r["dataset"] == "worldmedqa_v"), key=lambda r: r["item_id"])[:2]
    jm = sorted((r for r in arows if r["dataset"] == "jmmmu"), key=lambda r: r["item_id"])
    pick += [r for r in jm if r["same_image_all_langs"] in ("False", "0")][:1]
    dv = sorted((r for r in arows if r["dataset"] == "dermavqa"), key=lambda r: r["item_id"])
    dv_most = max(dv, key=lambda r: (len(json.loads(r["image_paths"])), r["item_id"]))
    pick += [r for r in dv if r is not dv_most and len(json.loads(r["image_paths"])) <= 2][:1] + [dv_most]
    wc = sorted((r for r in arows if r["dataset"] == "woundcarevqa"), key=lambda r: r["item_id"])
    pick += [r for r in wc if r["cluster_id"] == wc[0]["cluster_id"]][:2]
    ad = sub / "eval_items_added.csv"
    _write(ad, acols, pick)
    summ = json.loads((PROJECT / "data/slake/derived/summary.json").read_text(encoding="utf-8"))
    fake = json.loads(json.dumps(summ))
    un = [r for r in sel if r["kind"] == "unanswerable"]
    fake["_integration_only"] = ("INTEGRATION-ONLY copy of data/slake/derived/summary.json for a SUBSET bundle: "
                                 "bundle.sha256_eval_items and unanswerable counts are the subset's")
    fake["bundle"]["sha256_eval_items"] = hashlib.sha256(sl.read_bytes()).hexdigest()
    fake["unanswerable"]["main_set"] = sum(r["in_main_set"] == T for r in un)
    fake["unanswerable"]["flagged"] = sum(r["in_main_set"] != T for r in un)
    fake["unanswerable"]["silhouette_cue_flagged"] = sum(r["silhouette_cue"] == T for r in un)
    ps = sub / "prep_summary_integration_only.json"
    ps.write_text(json.dumps(fake, indent=1, ensure_ascii=False), encoding="utf-8")
    ar = sub / "added_build_report_integration_only.json"
    ar.write_text(json.dumps({"_note": "INTEGRATION-ONLY added build report for the subset",
                              "item_file_sha256": hashlib.sha256(ad.read_bytes()).hexdigest(),
                              "items_total": len(pick)}), encoding="utf-8")
    study = json.loads((PROJECT / "code/config/study_config.json").read_text(encoding="utf-8"))
    relaxed = dict(study)
    relaxed.update({"_smoke_test_config": True, "skip_balance_test_alpha": study["skip_balance_alpha"],
                    "min_letter_mass": 0.0, "max_outside_mass": 1.0, "pilot_decline_range": [0.0, 1.0],
                    "_integration_only": "relaxed letter-mass floor and outside-mass ceiling for random weights"})
    sc = sub / "study_config_relaxed_runner_only.json"
    sc.write_text(json.dumps(relaxed, indent=1, ensure_ascii=False), encoding="utf-8")
    m = json.loads((PROJECT / "code/config/models.json").read_text(encoding="utf-8"))
    m["stateless_check"]["n_items"] = 4
    m["stateless_check"]["cross_gpu"]["n_tasks"] = 6
    mj = sub / "models_stateless4.json"
    mj.write_text(json.dumps(m, indent=1, ensure_ascii=False), encoding="utf-8")
    bundle = work / "bundle"
    make_bundle.build(bundle, [(sl, PROJECT / "data/slake/derived/bundle"),
                               (ad, PROJECT / "data/added/bundle_images")], sc, mj, PROJECT / "data/slake", False,
                      prep_summary=ps, added_report=ar)
    return {"bundle": str(bundle), "slake_items": len(sel), "slake_unanswerable": len(un),
            "added_items": {d: sum(r["dataset"] == d for r in pick) for d in ADDED},
            "dermavqa_images_of_the_largest_item": len(json.loads(dv_most["image_paths"])),
            "slake_ids": [r["item_id"] for r in sel], "added_ids": [r["item_id"] for r in pick]}


# ---------------------------------------------------------------- one session in a fresh process
def _child_env(extra=None):
    env = dict(os.environ)
    for k in ("STUDY_TEST_FAKE_MODEL", "STUDY_TEST_DIE", "STUDY_TEST_DELAY_S", "HF_TOKEN",
              "HUGGING_FACE_HUB_TOKEN"):
        env.pop(k, None)
    env.update({"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "HF_HUB_OFFLINE": "1",
                "TOKENIZERS_PARALLELISM": "false", "PYTHONIOENCODING": "utf-8",
                "PYTHONPATH": str(KAGGLE) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")})
    env.update(extra or {})
    return env


def session(work: Path, bundle: Path, name: str, *, mode, model, n, tag="", datasets=(), items=("eval_items.csv",),
            resume_from="", wrapper=False, env=None, log_name=None) -> dict:
    """Run one session in a new process (this file with --child); returns its result record."""
    out_root = work / "runs" / name
    job = {"mode": mode, "model_key": model, "bundle": str(bundle), "out_root": str(out_root),
           "item_files": [f"items/{i}" for i in items],
           "study_config": str(bundle / "config" / "study_config.json"),
           "models_config": str(bundle / "config" / "models.json"), "tag": tag, "datasets": list(datasets),
           "resume_from": resume_from, "local_smoke": True,
           "gate_override": OVERRIDE if mode in ("main", "fp16_control") else "", "n": n,
           "worker_cmd": [sys.executable, "-u", str(WRAPPER)] if wrapper else None,
           "result": str(work / "results" / f"{name}.json")}
    (work / "results").mkdir(exist_ok=True)
    jp = work / "results" / f"{name}.job.json"
    jp.write_text(json.dumps(job, indent=1), encoding="utf-8")
    t0 = time.time()
    with open(work / "results" / f"{log_name or name}.log", "w", encoding="utf-8") as fh:
        proc = subprocess.run([sys.executable, "-X", "utf8", str(Path(__file__).resolve()), "--child", str(jp)],
                              env=_child_env(env), stdout=fh, stderr=subprocess.STDOUT)
    res = json.loads(Path(job["result"]).read_text(encoding="utf-8")) if Path(job["result"]).is_file() else {}
    res.update(exit_code=proc.returncode, seconds=round(time.time() - t0, 1),
               run_dir=str(out_root / model / (mode + (f"_{tag}" if tag else ""))))
    return res


def child(job_path: str):
    from vqa_runner.multigpu import run_session
    from vqa_runner.runner import RunArgs

    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    args = RunArgs(mode=job["mode"], model_key=job["model_key"], bundle=job["bundle"], out_root=job["out_root"],
                   item_files=job["item_files"], study_config=job["study_config"],
                   models_config=job["models_config"], tag=job["tag"], datasets=job["datasets"],
                   resume_from=job["resume_from"], local_smoke=True, gate_override=job["gate_override"])
    rec = {"error": None}
    try:
        if job["n"] == 1:
            r = run_session(args, "1")
        else:
            r = run_session(args, "2", cpu_workers=job["n"], worker_cmd=job["worker_cmd"])
        rec["status"] = r.get("status")
    except (RuntimeError, ValueError, FloatingPointError) as e:   # recorded for the comparison, then raised
        rec["error"] = f"{type(e).__name__}: {e}"
        Path(job["result"]).write_text(json.dumps(rec), encoding="utf-8")
        raise
    Path(job["result"]).write_text(json.dumps(rec), encoding="utf-8")


# ---------------------------------------------------------------- comparisons
def _rows(p):
    if not Path(p).is_file():
        return None
    with open(p, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _summary_core(p):
    if not Path(p).is_file():
        return None
    s = json.loads(Path(p).read_text(encoding="utf-8"))
    s = {k: v for k, v in s.items() if k not in TIMING_SUMMARY_KEYS}
    s["dropped_model_datasets"] = {ds: {k: v for k, v in r.items() if k not in ("dropped_at_epoch",
                                                                                "decided_on_passes")}
                                   for ds, r in s["dropped_model_datasets"].items()}
    return s


def _norm_error(e):
    """The run's error message without the split session's own wording (worker number, last lines)."""
    if e is None:
        return None
    return e.split("Last lines of worker")[0]


def compare_prediction_runs(r1: dict, r2: dict, same_order=True) -> dict:
    d1, d2 = Path(r1["run_dir"]), Path(r2["run_dir"])
    out = {"exit_codes": [r1["exit_code"], r2["exit_code"]], "errors": [r1.get("error"), r2.get("error")],
           "seconds": [r1["seconds"], r2["seconds"]], "differences": []}
    if r1["exit_code"] != r2["exit_code"]:
        out["differences"].append("exit codes differ")
    for r in (r1, r2):
        if r["exit_code"] != 0 and not r.get("error"):
            out["differences"].append(f"{Path(r['run_dir']).parents[1].name}: crashed without a recorded run error "
                                      f"(see its log in results/)")
    a, b = _rows(d1 / "raw_predictions.csv"), _rows(d2 / "raw_predictions.csv")
    if a is None or b is None:
        out["differences"].append("raw_predictions.csv missing")
        out["verdict"] = "different"
        return out
    with open(d1 / "raw_predictions.csv", encoding="utf-8", newline="") as fh:
        h1 = next(csv.reader(fh))
    with open(d2 / "raw_predictions.csv", encoding="utf-8", newline="") as fh:
        h2 = next(csv.reader(fh))
    from vqa_runner.constants import OUTPUT_COLUMNS

    if h1 != OUTPUT_COLUMNS or h2 != OUTPUT_COLUMNS:
        out["differences"].append("raw_predictions.csv columns differ from SPEC 5.1")
    na = [{k: v for k, v in r.items() if k != "latency_s"} for r in a]
    nb = [{k: v for k, v in r.items() if k != "latency_s"} for r in b]
    keys_a = [(r["item_id"], r["condition"]) for r in a]
    keys_b = [(r["item_id"], r["condition"]) for r in b]
    if len(set(keys_a)) != len(keys_a) or len(set(keys_b)) != len(keys_b):
        out["differences"].append("a key repeats")
    if same_order and na != nb:
        out["differences"].append(f"raw rows differ ({len(na)} vs {len(nb)} rows; first at "
                                  f"{next((i for i, (x, y) in enumerate(zip(na, nb)) if x != y), None)})")
    if not same_order and sorted(map(json.dumps, na)) != sorted(map(json.dumps, nb)):
        out["differences"].append(f"raw rows differ as sets ({len(na)} vs {len(nb)})")
    for name in ("skips.csv", "excluded.csv"):
        x, y = _rows(d1 / name) or [], _rows(d2 / name) or []
        if (x if same_order else sorted(map(json.dumps, x))) != (y if same_order else sorted(map(json.dumps, y))):
            out["differences"].append(f"{name} differs")
    s1, s2 = _summary_core(d1 / "summary.json"), _summary_core(d2 / "summary.json")
    if not same_order and s1 and s2:
        s1.pop("new_this_session", None)
        s2.pop("new_this_session", None)
    if s1 != s2:
        out["differences"].append(f"summary.json differs in {sorted(k for k in (s1 or {}) if (s1 or {}).get(k) != (s2 or {}).get(k))}")
    if _norm_error(r1.get("error")) != _norm_error(r2.get("error")):
        out["differences"].append("the runs ended with different errors")
    out.update(rows=len(a), skips=len(_rows(d1 / "skips.csv") or []), excluded=len(_rows(d1 / "excluded.csv") or []),
               status=(s1 or {}).get("status"), check_failures_stopping=len((s1 or {}).get("check_failures_stopping",
                                                                                           [])),
               dropped_model_datasets={ds: r["stage"] for ds, r in ((s1 or {}).get("dropped_model_datasets")
                                                                    or {}).items()})
    out["verdict"] = "identical" if not out["differences"] else "different"
    return out


def compare_repro(r1: dict, r2: dict) -> dict:
    d1, d2 = Path(r1["run_dir"]), Path(r2["run_dir"])
    out = {"exit_codes": [r1["exit_code"], r2["exit_code"]], "seconds": [r1["seconds"], r2["seconds"]],
           "differences": []}
    if r1["exit_code"] != 0 or r2["exit_code"] != 0:
        out["differences"].append(f"a repro run failed: {r1.get('error')} / {r2.get('error')}")
        out["verdict"] = "different"
        return out
    if (d1 / "repro_predictions.csv").read_bytes() != (d2 / "repro_predictions.csv").read_bytes():
        out["differences"].append("repro_predictions.csv differs")
    drop = ("environment", "gpu", "multi_gpu")
    a = {k: v for k, v in json.loads((d1 / "repro_report.json").read_text(encoding="utf-8")).items() if k not in drop}
    b = {k: v for k, v in json.loads((d2 / "repro_report.json").read_text(encoding="utf-8")).items() if k not in drop}
    if a != b:
        out["differences"].append(f"repro_report.json differs in {sorted(k for k in a if a[k] != b.get(k))}")
    out.update(n=a.get("n"), accuracy_greedy=a.get("accuracy_greedy"), rows=len(_rows(d1 / "repro_predictions.csv")))
    out["verdict"] = "identical" if not out["differences"] else "different"
    return out


# ---------------------------------------------------------------- the cases
def run_case(name: str, work: Path, bundle: Path, cache: dict) -> dict:
    if name in ("main_slake", "main_added", "pilot", "fp16_control"):
        kw = {"main_slake": dict(mode="main", model="tiny_qwen3_vl"),
              "main_added": dict(mode="main", model="tiny_qwen3_vl", tag="added", datasets=ADDED,
                                 items=("eval_items.csv", "eval_items_added.csv")),
              "pilot": dict(mode="pilot", model="tiny_qwen3_vl"),
              "fp16_control": dict(mode="fp16_control", model="tiny_gemma3")}[name]
        r1 = session(work, bundle, f"{name}_n1", n=1, **kw)
        r2 = session(work, bundle, f"{name}_n2", n=2, **kw)
        cache[name] = (r1, r2)
        return compare_prediction_runs(r1, r2)
    if name == "repro":
        r1 = session(work, bundle, "repro_n1", mode="repro", model="tiny_qwen3_vl", n=1)
        r2 = session(work, bundle, "repro_n2", mode="repro", model="tiny_qwen3_vl", n=2)
        return compare_repro(r1, r2)
    if name == "kill_resume":
        if "main_slake" not in cache:
            cache["main_slake"] = (None, session(work, bundle, "main_slake_n2", mode="main", model="tiny_qwen3_vl",
                                                 n=2))
        ref = cache["main_slake"][1]
        rk = session(work, bundle, "killed", mode="main", model="tiny_qwen3_vl", n=2, wrapper=True,
                     env={"STUDY_TEST_DIE": "1:5:cut", "STUDY_TEST_DELAY_S": "0:0.3"})
        out = {"killed": {"exit_code": rk["exit_code"], "error": (rk.get("error") or "")[:300],
                          "rows_after_failure": len(_rows(Path(rk["run_dir"]) / "raw_predictions.csv") or []),
                          "summary_written": (Path(rk["run_dir"]) / "summary.json").exists(),
                          "worker1_cut_tail_moved": (Path(rk["run_dir"]) / "workers" / "w1" /
                                                     "raw_predictions.csv.cut_tail.txt").is_file()}}
        res = {}
        for n in (2, 1):
            src = work / "runs" / f"killed_copy{n}"
            shutil.copytree(work / "runs" / "killed", src)
            res[n] = session(work, bundle, f"resumed_n{n}", mode="main", model="tiny_qwen3_vl", n=n,
                             resume_from=str(src / "tiny_qwen3_vl" / "main"))
        out["resumed_2_vs_1"] = compare_prediction_runs(res[2], res[1], same_order=True)
        out["resumed_2_vs_uninterrupted"] = compare_prediction_runs(ref, res[2], same_order=False)
        out["resumed_1_vs_uninterrupted"] = compare_prediction_runs(ref, res[1], same_order=False)
        ok = (rk["exit_code"] != 0 and "worker 1" in (rk.get("error") or "") and not out["killed"]["summary_written"]
              and out["killed"]["worker1_cut_tail_moved"]
              and all(out[k]["verdict"] == "identical" for k in ("resumed_2_vs_1", "resumed_2_vs_uninterrupted",
                                                                  "resumed_1_vs_uninterrupted")))
        out["verdict"] = "identical" if ok else "different"
        return out
    if name == "stateless_cross":
        r = session(work, bundle, "stateless_n2", mode="stateless_check", model="tiny_qwen3_vl", n=2)
        rep_p = Path(r["run_dir"]) / "stateless_report.json"
        rep = json.loads(rep_p.read_text(encoding="utf-8")) if rep_p.is_file() else {}
        x = rep.get("cross_gpu_check") or {}
        out = {"exit_code": r["exit_code"], "error": (r.get("error") or "")[:400],
               "cross_gpu_check": {k: x.get(k) for k in ("tasks", "compared", "max_abs_diff", "max_abs_diff_allowed",
                                                         "n_choice_differs", "passed", "failures")},
               "stateless_failures_other_than_part4": [f for f in rep.get("failures", []) if "part 4" not in f]}
        out["verdict"] = "identical" if x.get("passed") is True and x.get("compared") == 6 and \
            x.get("max_abs_diff") == 0.0 else "different"
        return out
    raise ValueError(f"unknown case {name!r}")


def _sha256(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def provenance(bundle: Path) -> dict:
    """What the result was made with: runner version, instruction line (D16), the real study config the relaxed
    subset config was copied from, and the subset bundle's own config files and content id."""
    from vqa_runner import __version__
    from vqa_runner.constants import INSTRUCTION_LINE
    from vqa_runner.prompt import sha1_text

    real = PROJECT / "code/config/study_config.json"
    man = json.loads((bundle / "BUNDLE_MANIFEST.json").read_text(encoding="utf-8"))
    bsc = json.loads((bundle / "config/study_config.json").read_text(encoding="utf-8"))
    rec = {"runner_version": __version__, "prompt_instruction_line": INSTRUCTION_LINE,
           "prompt_instruction_line_sha1": sha1_text(INSTRUCTION_LINE),
           "study_config_source": {"path": "code/config/study_config.json", "sha256": _sha256(real),
                                   "config_version": json.loads(real.read_text(encoding="utf-8")).get(
                                       "config_version")},
           "models_json_source_sha256": _sha256(PROJECT / "code/config/models.json"),
           "subset_bundle": {"content_id": man.get("content_id"),
                             "prompt_instruction_line": man["counts"].get("prompt_instruction_line"),
                             "study_config_sha256": _sha256(bundle / "config/study_config.json"),
                             "study_config_version": bsc.get("config_version"),
                             "study_config_instruction_line": (bsc.get("prompt_template") or {}).get(
                                 "instruction_line"),
                             "models_json_sha256": _sha256(bundle / "config/models.json")}}
    if rec["subset_bundle"]["prompt_instruction_line"] != INSTRUCTION_LINE or \
            rec["subset_bundle"]["study_config_instruction_line"] != INSTRUCTION_LINE:
        raise RuntimeError(f"the subset bundle's instruction line differs from the runner's: {rec}")
    return rec


def run_all(work: Path, cases=CASES) -> dict:
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    if any(work.iterdir()):
        raise RuntimeError(f"{work} is not empty")
    t0 = time.time()
    sub = build_subset_bundle(work)
    bundle = Path(sub["bundle"])
    res = {"provenance": provenance(bundle), "subset": sub, "cases": {}, "python": sys.version,
           "threads": "OMP_NUM_THREADS=1 in every process"}
    cache = {}
    for c in cases:
        t1 = time.time()
        res["cases"][c] = run_case(c, work, bundle, cache)
        res["cases"][c]["case_seconds"] = round(time.time() - t1, 1)
        print(c, json.dumps(res["cases"][c], ensure_ascii=False)[:600], flush=True)
    res["seconds"] = round(time.time() - t0, 1)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--child", help=argparse.SUPPRESS)
    ap.add_argument("--work")
    ap.add_argument("--cases", nargs="*", default=CASES)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if a.child:
        child(a.child)
        return
    if not a.work:
        raise SystemExit("--work <empty folder> is required")
    res = run_all(Path(a.work), a.cases)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    bad = [c for c, v in res["cases"].items() if v.get("verdict") != "identical"]
    print("verdicts:", {c: v.get("verdict") for c, v in res["cases"].items()}, flush=True)
    if bad:
        raise SystemExit(f"cases not identical: {bad}")


if __name__ == "__main__":
    main()
