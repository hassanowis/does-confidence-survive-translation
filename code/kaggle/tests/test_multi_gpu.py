"""The two-GPU split (runner 1.4.0, multigpu.py), checked against the requirements R1-R10 of 2026-11-10.

Part 1 (shared venv, fast): the workers are real processes started by the real parent code (multigpu.run_session
with cpu_workers=2); only the model is replaced, by the deterministic stand-in of mgpu_fakes.py (logits from the
prompt text), in the pytest process and in every worker (mgpu_worker_entry.py). Bundles are built by make_bundle.py;
configs, gates, items, readout, checks, resume, merge and output files are the real ones.
  (a) a 2-worker run equals a 1-worker run for main SLAKE, main added (an excluded item and a D7 drop), pilot,
      fp16_control and repro: identical rows and order in raw_predictions.csv (latency_s aside), skips.csv,
      excluded.csv, repro_predictions.csv, and identical gate results in summary.json / repro_report.json;
  (b) a worker killed half way (leaving a cut-off line), then resume with 2 and with 1 worker: complete, the same rows
      as (a), the two resumed files identical, no repeated key; also when the parent died before merging;
  (c) a stopping SLAKE A4a failure in one worker stops the other and the run fails with the reason;
  (d) N_GPUS parsing and '2 requested, 1 visible';
  (e) the cross-GPU equality check (compare function, a mock, and a real child process);
  (f) the token never reaches a file, a command line or a worker's environment;
  plus: a D7 drop decided by one worker is applied by the other (R6), the shared time budget, the single-worker path
  unchanged (only multi_gpu records added), and split evidence accepted by the evidence gates (R8).
Part 2 (smoke venv only: torchvision and the cached tiny random-weight models): the same equivalence with the real
tiny models on CPU, through tools/run_multigpu_equivalence.py; skipped under the shared venv."""
import csv
import json
import os
import shutil
import sys
from pathlib import Path

import pytest

import mgpu_fakes
from vqa_runner import __version__
from vqa_runner import multigpu as MG
from vqa_runner.constants import INSTRUCTION_LINE, OUTPUT_COLUMNS
from vqa_runner.runner import RunArgs, _identity
from test_items_configs_bundle import GATE_VALUES, item_row, spec_study

KAGGLE = Path(__file__).resolve().parents[1]
PROJECT = KAGGLE.parents[1]
MODELS_JSON = PROJECT / "code" / "config" / "models.json"
SLAKE = PROJECT / "data" / "slake"
GATE = "min_clean_closed_pairs"
WORKER_CMD = [sys.executable, "-u", str(KAGGLE / "tests" / "mgpu_worker_entry.py")]
OVERRIDE = "unit test: no gate evidence for the stand-in model"
SUMMARY_TIMING_KEYS = ("session_hours", "multi_gpu", "early_spelling_check")
SECRET = "hf_TESTsecretTOKEN_9f3a1c77e2"


# ---------------------------------------------------------------- items, bundles, runs
def slake(iid, img, kind="answerable", twin="", question="Q?", in_main=True, sil=False):
    r = item_row(iid, img, kind=kind, twin=twin, gold="D" if kind == "unanswerable" else "A")
    t = json.loads(r["texts"])
    t["en"]["question"], t["zh"]["question"] = question, "问" + question
    r.update(texts=json.dumps(t, ensure_ascii=False), in_main_set=str(in_main), silhouette_cue=str(sil))
    return r


def added(iid, ds, img, question="Q?"):
    texts = {"en": {"question": question, "options": ["a", "b", "c", "d"]},
             "zh": {"question": "问" + question, "options": ["甲", "乙", "丙", "丁"]}}
    return {"item_id": iid, "dataset": ds, "kind": "answerable", "twin_id": "", "image_paths": json.dumps([img]),
            "texts": json.dumps(texts, ensure_ascii=False), "conditions": json.dumps(["EN_EN", "ZH_ZH"]),
            "gold_letter": "A", "item_type": "nonbinary_closed", "is_list": "False", "in_main_set": "True",
            "silhouette_cue": ""}


def study(drop=()):
    s = spec_study()
    s["user_decisions"] = [d for d in s["user_decisions"] if d["id"] not in drop]
    return s


def accepted_prep(main_set=1, flagged=2):
    return {"gates_failed_in_pairing": [GATE], "gates": {GATE: dict(GATE_VALUES, status="FAILED", accepted_by="D12")},
            "cleared_for_main_run": True, "cleared_by": ["D12"], "development_build_with_failed_gates": False,
            "unanswerable": {"main_set": main_set, "flagged": flagged, "silhouette_cue_flagged": 1}}


def mk_bundle(root: Path, rows, prep=None, early_passes=4, n_stateless=None, n_cross=None, evidence=(),
              item_name="items_test.csv", models_edit=None, study_drop=()):
    """A bundle built by make_bundle.py around the items (one small image per image path); models.json with a short
    early check (and a small stateless check when n_stateless is given). models_edit: a function changing models.json
    in place; study_drop: decision ids left out of the study config."""
    sys.path.insert(0, str(KAGGLE))
    import make_bundle
    from PIL import Image

    root.mkdir(parents=True, exist_ok=True)
    src = root / "src"
    for k, rel in enumerate(sorted({p for r in rows for p in json.loads(r["image_paths"])})):
        p = src / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (8, 8), (5 + k, 6, 7)).save(p)
    src.mkdir(parents=True, exist_ok=True)
    cols = list(dict.fromkeys(c for r in rows for c in r))
    with open(src / item_name, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, lineterminator="\n", restval="")
        w.writeheader()
        w.writerows(rows)
    m = json.loads(MODELS_JSON.read_text(encoding="utf-8"))
    m["runtime"]["early_spelling_check"]["passes"] = early_passes
    if n_stateless:
        m["stateless_check"]["n_items"] = n_stateless
        m["stateless_check"]["cross_gpu"]["n_tasks"] = n_cross
    if models_edit is not None:
        models_edit(m)
    mj, sj, pj = root / "models.json", root / "study.json", root / "prep_summary.json"
    mj.write_text(json.dumps(m), encoding="utf-8")
    sj.write_text(json.dumps(study(drop=study_drop)), encoding="utf-8")
    prep = prep or {"gates_failed_in_pairing": []}
    pj.write_text(json.dumps(prep), encoding="utf-8")
    if prep.get("gates_failed_in_pairing"):
        (root / "bundle").mkdir(exist_ok=True)
        (root / "bundle" / "GATE_DECISIONS.txt").write_text(f"{GATE} failed, accepted by D12\n", encoding="utf-8")
    out = root / "kaggle_bundle"
    make_bundle.build(out, [(src / item_name, src)], sj, mj, SLAKE, make_zip=False, prep_summary=pj,
                      evidence=list(evidence))
    return out


def args_for(bundle, out_root, mode, model="qwen3_vl_8b", tag="", datasets=(), override=OVERRIDE, resume_from="",
             max_hours=-1.0, hf_token=None, item_name="items_test.csv"):
    return RunArgs(mode=mode, model_key=model, bundle=str(bundle), out_root=str(out_root),
                   item_files=[f"items/{item_name}"], study_config=str(bundle / "config" / "study_config.json"),
                   models_config=str(bundle / "config" / "models.json"), tag=tag, datasets=list(datasets),
                   resume_from=resume_from, gate_override=override, max_hours=max_hours, hf_token=hf_token)


@pytest.fixture
def fake(monkeypatch):
    """Install the stand-in model in this process; the workers install it too (STUDY_TEST_FAKE_MODEL=1)."""
    monkeypatch.setenv("STUDY_TEST_FAKE_MODEL", "1")
    for k in ("STUDY_TEST_DIE", "STUDY_TEST_DELAY_S", "STUDY_TEST_DIE_AT_LOAD"):
        monkeypatch.delenv(k, raising=False)
    mgpu_fakes.CALLS["snapshot_token_given"].clear()

    def use(model_key, bundle):
        mgpu_fakes.install(monkeypatch.setattr, model_key, bundle)
    return use


def run(args, n):
    if n == 1:
        return MG.run_session(args, "1")
    return MG.run_session(args, "2", cpu_workers=n, worker_cmd=WORKER_CMD)


def run_raising(args, n):
    """Run; a RuntimeError is returned (the run's own stop), anything else raises."""
    try:
        return run(args, n), None
    except RuntimeError as e:   # the stop is the outcome compared below
        return None, str(e)


def rdir_of(args):
    return Path(args.out_root) / args.model_key / (args.mode + (f"_{args.tag}" if args.tag else ""))


def read_csv(p):
    if not Path(p).exists():
        return []
    with open(p, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def no_latency(rows):
    return [{k: v for k, v in r.items() if k != "latency_s"} for r in rows]


def summary_core(s: dict) -> dict:
    s = {k: v for k, v in s.items() if k not in SUMMARY_TIMING_KEYS}
    s["dropped_model_datasets"] = {ds: {k: v for k, v in rec.items() if k not in ("dropped_at_epoch",
                                                                                   "decided_on_passes")}
                                   for ds, rec in s["dropped_model_datasets"].items()}
    return s


def assert_same_run(d1: Path, d2: Path, same_order=True):
    """The run files of two run folders: raw rows (latency_s aside), skips, exclusions and the summary's gates."""
    with open(d1 / "raw_predictions.csv", encoding="utf-8", newline="") as fh:
        h1 = next(csv.reader(fh))
    with open(d2 / "raw_predictions.csv", encoding="utf-8", newline="") as fh:
        h2 = next(csv.reader(fh))
    if h1 != OUTPUT_COLUMNS or h2 != OUTPUT_COLUMNS:
        raise AssertionError(f"raw_predictions.csv columns differ from SPEC 5.1: {h1} / {h2}")
    r1, r2 = no_latency(read_csv(d1 / "raw_predictions.csv")), no_latency(read_csv(d2 / "raw_predictions.csv"))
    k1 = [(r["item_id"], r["condition"]) for r in r1]
    k2 = [(r["item_id"], r["condition"]) for r in r2]
    if len(set(k1)) != len(k1) or len(set(k2)) != len(k2):
        raise AssertionError("a key repeats in raw_predictions.csv")
    if same_order:
        if r1 != r2:
            diff = [(a["item_id"], a["condition"], b["item_id"], b["condition"]) for a, b in zip(r1, r2) if a != b]
            raise AssertionError(f"raw rows differ: {len(r1)} vs {len(r2)} rows, first differences {diff[:5]}")
    else:
        if sorted(map(json.dumps, r1)) != sorted(map(json.dumps, r2)):
            raise AssertionError(f"raw rows differ as sets: {len(r1)} vs {len(r2)}")
    for name in ("skips.csv", "excluded.csv"):
        a, b = read_csv(d1 / name), read_csv(d2 / name)
        if (a if same_order else sorted(map(json.dumps, a))) != (b if same_order else sorted(map(json.dumps, b))):
            raise AssertionError(f"{name} differs: {a} vs {b}")
    s1 = json.loads((d1 / "summary.json").read_text(encoding="utf-8"))
    s2 = json.loads((d2 / "summary.json").read_text(encoding="utf-8"))
    c1, c2 = summary_core(s1), summary_core(s2)
    if not same_order:
        c1.pop("new_this_session"), c2.pop("new_this_session")
    if c1 != c2:
        raise AssertionError(f"summary.json differs in {sorted(k for k in c1 if c1.get(k) != c2.get(k))}")
    return s1, s2


# ---------------------------------------------------------------- scenarios
def rows_main_slake():
    img = [f"images/slake/i{k}/source.jpg" for k in range(6)]
    return [slake("slake_a_0", img[0]), slake("slake_a_1", img[1]), slake("slake_a_2", img[2]),
            slake("slake_a_0_M", img[3], kind="unanswerable", twin="slake_a_0", question="DECLINE Q?"),
            slake("slake_a_3", img[4]), slake("slake_a_4", img[5]), slake("slake_a_5", img[0], question="Q5?"),
            slake("slake_a_6", img[1], question="Q6?")]


def rows_main_added():
    img = "images/added/x.png"
    wc = [added(f"woundcarevqa_{i}", "woundcarevqa", img, "LONGPROMPT Q?" if i == 2 else f"Q{i}?") for i in range(6)]
    dv = [added(f"dermavqa_{i}", "dermavqa", img, "BADSPELL Q?") for i in range(2)]
    return wc + dv


def rows_pilot():
    img = [f"images/slake/p{k}/source.jpg" for k in range(3)]
    return [slake("slake_a_0", img[0]), slake("slake_a_1", img[1]), slake("slake_a_2", img[2]),
            slake("slake_a_0_M", img[0], kind="unanswerable", twin="slake_a_0", question="DECLINE Q?"),
            slake("slake_a_1_M", img[1], kind="unanswerable", twin="slake_a_1", question="DECLINE Q?", in_main=False,
                  sil=True),
            slake("slake_a_2_M", img[2], kind="unanswerable", twin="slake_a_2", in_main=False)]


SCENARIOS = {
    # name: (rows, prep, mode, model, tag, datasets)
    "main_slake": (rows_main_slake, None, "main", "qwen3_vl_8b", "", ()),
    "main_added": (rows_main_added, None, "main", "qwen3_vl_8b", "added", ("woundcarevqa", "dermavqa")),
    "pilot": (rows_pilot, accepted_prep(), "pilot", "qwen3_vl_8b", "", ()),
    "fp16_control": (rows_main_slake, None, "fp16_control", "medgemma_4b", "", ()),
}


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_a_two_workers_equal_one_worker(tmp_path, fake, name):
    rows_fn, prep, mode, model, tag, datasets = SCENARIOS[name]
    b = mk_bundle(tmp_path / "b", rows_fn(), prep)
    fake(model, b)
    outs = {}
    for n in (1, 2):
        a = args_for(b, tmp_path / f"out{n}", mode, model=model, tag=tag, datasets=datasets,
                     override="" if mode == "pilot" else OVERRIDE)
        res, err = run_raising(a, n)
        outs[n] = (rdir_of(a), res, err)
    (d1, s1, e1), (d2, s2, e2) = outs[1], outs[2]
    if e1 != e2:
        raise AssertionError(f"the runs ended differently: {e1!r} vs {e2!r}")
    if e1 is not None:
        raise AssertionError(f"{name}: the stand-in run must pass its checks: {e1}")
    s1, s2 = assert_same_run(d1, d2)
    if s1["status"] != "complete" or s2["multi_gpu"]["n_workers"] != 2 or s1["multi_gpu"]["n_workers"] != 1:
        raise AssertionError((s1["status"], s1["multi_gpu"], s2["multi_gpu"]))
    if name == "main_added":
        excl = read_csv(d2 / "excluded.csv")
        if sorted((r["item_id"], r["condition"]) for r in excl) != [("woundcarevqa_2", "EN_EN"),
                                                                    ("woundcarevqa_2", "ZH_ZH")]:
            raise AssertionError(excl)
        dm = s2["dropped_model_datasets"]
        if sorted(dm) != ["dermavqa"] or dm["dermavqa"]["stage"] != "complete_run" or s2["check_failures_stopping"]:
            raise AssertionError(dm)
    if name == "pilot":
        pt = s2["two_proportion_skip_tests"]["pilot_decline_rate"]
        if pt["rows"] != 6 or abs(pt["pooled"] - 4 / 6) > 1e-12:
            raise AssertionError(pt)
        cfg = json.loads((d2 / "run_config.json").read_text(encoding="utf-8"))
        if not cfg["task_report"]["pilot_items_check"]["checked"]:
            raise AssertionError(cfg["task_report"])
    # run_config: the same identity; the split session records workers, GPUs, timing and the rule
    c1 = json.loads((d1 / "run_config.json").read_text(encoding="utf-8"))
    c2 = json.loads((d2 / "run_config.json").read_text(encoding="utf-8"))
    if _identity(c1) != _identity(c2) or c1["task_report"] != c2["task_report"]:
        raise AssertionError("run_config identity differs")
    mg = c2["sessions"][-1]["multi_gpu"]
    if (mg["n_workers"], mg["n_workers_started"], len(mg["workers"])) != (2, 2, 2) or \
            mg["assignment_rule"] != MG.ASSIGNMENT_RULE or any(w["gpu_name"] != "cpu" or w["wall_seconds"] is None
                                                               for w in mg["workers"]):
        raise AssertionError(mg)
    # the bf16 probe (it starts CUDA on GPU 0) runs in the workers, not in the parent of a split session; the
    # single-worker session probes as before
    if c2["sessions"][-1]["gpu"].get("bf16_probe_run") is not False or \
            any(w["gpu_seen_by_worker"].get("bf16_probe_run") is not True for w in mg["workers"]) or \
            c1["sessions"][-1]["gpu"].get("bf16_probe_run") is not True:
        raise AssertionError((c2["sessions"][-1]["gpu"], [w["gpu_seen_by_worker"] for w in mg["workers"]]))
    if any(w["torch_threads"] is None or w["cpu_count"] is None for w in mg["workers"]):
        raise AssertionError([(w["torch_threads"], w["cpu_count"]) for w in mg["workers"]])
    if (d1 / "letter_ids.json").read_text(encoding="utf-8") != (d2 / "letter_ids.json").read_text(encoding="utf-8"):
        raise AssertionError("letter_ids.json differs")
    # task_workers.csv: every key that ran, round-robin by item in task order
    tw = read_csv(d2 / "task_workers.csv")
    order = list(dict.fromkeys(r["item_id"] for r in tw))
    if any(r["worker"] != str(order.index(r["item_id"]) % 2) or r["gpu_name"] != "cpu" for r in tw):
        raise AssertionError(tw)
    if (d1 / "task_workers.csv").exists():
        raise AssertionError("a single-worker session writes no task_workers.csv")


def test_a_repro_two_workers_equal_one_worker(tmp_path, fake):
    b = mk_bundle(tmp_path / "b", rows_main_slake())
    fake("qwen3_vl_8b", b)
    reps = {}
    for n in (1, 2):
        a = args_for(b, tmp_path / f"out{n}", "repro")
        reps[n] = (run(a, n), rdir_of(a))
    (r1, d1), (r2, d2) = reps[1], reps[2]
    if (d1 / "repro_predictions.csv").read_bytes() != (d2 / "repro_predictions.csv").read_bytes():
        raise AssertionError("repro_predictions.csv differs")
    drop = ("environment", "gpu", "multi_gpu")
    if {k: v for k, v in r1.items() if k not in drop} != {k: v for k, v in r2.items() if k not in drop}:
        raise AssertionError("repro_report.json differs")
    if r2["n"] != 355 or r2["passed"] is not True or r2["multi_gpu"]["rows_merged"] != 355:
        raise AssertionError({k: r2[k] for k in ("n", "accuracy_primary", "passed")})


# ---------------------------------------------------------------- (b) a killed worker, then resume
def test_b_killed_worker_then_resume_with_two_and_with_one(tmp_path, fake, monkeypatch):
    b = mk_bundle(tmp_path / "b", rows_main_slake())
    fake("qwen3_vl_8b", b)
    ref = args_for(b, tmp_path / "ref", "main")
    run(ref, 2)                                   # (a): the uninterrupted run
    monkeypatch.setenv("STUDY_TEST_DIE", "1:5:cut")
    monkeypatch.setenv("STUDY_TEST_DELAY_S", "0:0.15")
    a = args_for(b, tmp_path / "killed", "main")
    with pytest.raises(RuntimeError, match="worker 1 .* failed: exit code 3"):
        run(a, 2)
    monkeypatch.delenv("STUDY_TEST_DIE")
    monkeypatch.delenv("STUDY_TEST_DELAY_S")
    kd = rdir_of(a)
    if (kd / "summary.json").exists():
        raise AssertionError("a failed split session must not write summary.json")
    w1 = read_csv(kd / "workers" / "w1" / "raw_predictions.csv")
    if len(w1) != 5 or not (kd / "workers" / "w1" / "raw_predictions.csv.cut_tail.txt").is_file():
        raise AssertionError(f"worker 1 should have left 5 rows and a moved cut-off line: {len(w1)}")
    log = [json.loads(x) for x in (kd / "run_log.jsonl").read_text(encoding="utf-8").splitlines()]
    if not any(e["event"] == "session_failed" and e["worker"] == 1 for e in log):
        raise AssertionError("the failure must be logged")
    st0 = json.loads((kd / "workers" / "w0" / "status.json").read_text(encoding="utf-8"))
    if st0["state"] not in ("stopped", "finished"):
        raise AssertionError(st0)
    killed_rows = read_csv(kd / "raw_predictions.csv")
    if not 5 <= len(killed_rows) < 32:
        raise AssertionError(len(killed_rows))
    # resume: with 2 workers and with 1 worker, each from a copy of the failed session's output
    outs = {}
    killed_tw = read_csv(kd / "task_workers.csv")
    for n in (2, 1):
        src = tmp_path / f"input{n}"
        shutil.copytree(tmp_path / "killed", src)
        src_run = rdir_of(args_for(b, src, "main"))
        r = args_for(b, tmp_path / f"resumed{n}", "main", resume_from=str(src_run))
        s = run(r, n)
        if s["status"] != "complete" or s["new_this_session"] != 32 - len(killed_rows):
            raise AssertionError((n, s["status"], s["new_this_session"]))
        outs[n] = rdir_of(r)
        # the session record names the folder it continued (also for one worker after a split session)
        cfg = json.loads((outs[n] / "run_config.json").read_text(encoding="utf-8"))
        if cfg["sessions"][-1]["resumed_from"] != str(src_run) or len(cfg["sessions"]) != 2:
            raise AssertionError((n, [x["resumed_from"] for x in cfg["sessions"]]))
        # task_workers.csv: only this split session's assignment; the killed session's file moved with its shards
        if read_csv(outs[n] / "workers_merged" / "session01" / "task_workers.csv") != killed_tw:
            raise AssertionError("the earlier task_workers.csv must move to workers_merged/session01")
        if n == 2:
            tw = read_csv(outs[n] / "task_workers.csv")
            ran = {(r_["item_id"], r_["condition"]) for r_ in read_csv(outs[n] / "raw_predictions.csv")} - \
                {(r_["item_id"], r_["condition"]) for r_ in killed_rows}
            order = list(dict.fromkeys(r_["item_id"] for r_ in tw))
            if {(r_["item_id"], r_["condition"]) for r_ in tw} != ran or len(tw) != len(ran) or \
                    any(r_["worker"] != str(order.index(r_["item_id"]) % 2) for r_ in tw):
                raise AssertionError(f"task_workers.csv of the resumed split session: {len(tw)} rows, {len(ran)} run")
        elif (outs[n] / "task_workers.csv").exists():
            raise AssertionError("a single-worker session leaves no task_workers.csv in the run folder")
    assert_same_run(outs[2], outs[1], same_order=True)       # the two resumed runs: identical, in order
    assert_same_run(rdir_of(ref), outs[2], same_order=False)  # and the same rows as the uninterrupted run
    moved = list((outs[1] / "workers_merged").glob("session*/w1/raw_predictions.csv.cut_tail.txt"))
    if len(moved) != 1:
        raise AssertionError("the earlier shards must be kept under workers_merged")


def test_b_parent_died_before_merging(tmp_path, fake, monkeypatch):
    """Only worker shards hold the rows (the parent never merged): resume consolidates them, with 1 and 2 workers."""
    b = mk_bundle(tmp_path / "b", rows_main_slake())
    fake("qwen3_vl_8b", b)
    ref = args_for(b, tmp_path / "ref", "main")
    run(ref, 2)
    monkeypatch.setenv("STUDY_TEST_DIE", "1:6")
    a = args_for(b, tmp_path / "killed", "main")
    with pytest.raises(RuntimeError, match="failed"):
        run(a, 2)
    monkeypatch.delenv("STUDY_TEST_DIE")
    kd = rdir_of(a)
    shard_rows = sum(len(read_csv(kd / "workers" / w / "raw_predictions.csv")) for w in ("w0", "w1"))
    for name in ("raw_predictions.csv", "skips.csv", "excluded.csv"):   # as if the parent died before its merge
        lines = (kd / name).read_text(encoding="utf-8").splitlines(keepends=True)
        (kd / name).write_text(lines[0], encoding="utf-8")
    for name in ("run_config.json", "letter_ids.json", "workers/merged.json"):
        (kd / name).unlink()
    for n in (1, 2):
        src = tmp_path / f"input{n}"
        shutil.copytree(tmp_path / "killed", src)
        r = args_for(b, tmp_path / f"resumed{n}", "main", resume_from=str(rdir_of(args_for(b, src, "main"))))
        s = run(r, n)
        if s["status"] != "complete" or s["new_this_session"] != 32 - shard_rows:
            raise AssertionError((n, s["status"], s["new_this_session"], shard_rows))
        assert_same_run(rdir_of(ref), rdir_of(r), same_order=False)
        log = [json.loads(x) for x in (rdir_of(r) / "run_log.jsonl").read_text(encoding="utf-8").splitlines()]
        ev = [e for e in log if e["event"] == "earlier_worker_shards_consolidated"]
        if len(ev) != 1 or ev[0]["rows_added"] != shard_rows or ev[0]["earlier_session_merged_by_its_parent"]:
            raise AssertionError(ev)
        # the dead session's identity record became the run's (so this session was compared with it) and the dead
        # session is in sessions[]
        cfg = json.loads((rdir_of(r) / "run_config.json").read_text(encoding="utf-8"))
        first = cfg["sessions"][0].get("multi_gpu") or {}
        if len(cfg["sessions"]) != 2 or first.get("recorded_from_worker_shards") is not True or \
                [w_["shard"] for w_ in first["workers"]] != ["w0", "w1"] or \
                ev[0]["session_record"] != "run_config.json written from the shards (that session recorded)":
            raise AssertionError((len(cfg["sessions"]), first, ev[0].get("session_record")))
        if not (rdir_of(r) / "letter_ids.json").is_file():
            raise AssertionError("letter_ids.json must be written from the shards")


@pytest.mark.parametrize("tamper", ["both_shards", "one_shard", "run_config"])
def test_b_resume_checks_the_identity_of_worker_shards(tmp_path, fake, monkeypatch, tamper):
    """The earlier split session's identity (here item_files_sha256, as if its item file had other content) differs
    from this session's: the resume refuses, with one and with two workers, as a single-worker resume refuses
    (both_shards: its parent died before merging, so only the shards hold the record); shards that differ from each
    other, or from the run's run_config.json, are refused before any row of them is merged."""
    b = mk_bundle(tmp_path / "b", rows_main_slake())
    fake("qwen3_vl_8b", b)
    monkeypatch.setenv("STUDY_TEST_DIE", "1:6")
    a = args_for(b, tmp_path / "killed", "main")
    with pytest.raises(RuntimeError, match="failed"):
        run(a, 2)
    monkeypatch.delenv("STUDY_TEST_DIE")
    kd = rdir_of(a)
    if tamper == "both_shards":   # as if the parent died before its merge
        for name in ("raw_predictions.csv", "skips.csv", "excluded.csv"):
            lines = (kd / name).read_text(encoding="utf-8").splitlines(keepends=True)
            (kd / name).write_text(lines[0], encoding="utf-8")
        for name in ("run_config.json", "letter_ids.json", "workers/merged.json"):
            (kd / name).unlink()
    files = {"both_shards": ["workers/w0/run_config.json", "workers/w1/run_config.json"],
             "one_shard": ["workers/w1/run_config.json"], "run_config": ["run_config.json"]}[tamper]
    for f in files:
        d = json.loads((kd / f).read_text(encoding="utf-8"))
        d["item_files_sha256"]["items_test.csv"] = "0" * 64
        (kd / f).write_text(json.dumps(d), encoding="utf-8")
    want = {"both_shards": r"resume: this session differs from the earlier one in \['item_files_sha256'\]",
            "one_shard": r"resume: the worker shards w0 and w1 of the earlier split session differ in "
                         r"\['item_files_sha256'\]",
            "run_config": r"resume: this session differs from the earlier one in \['item_files_sha256'\]"}[tamper]
    for n in (1, 2):
        src = tmp_path / f"input{n}"
        shutil.copytree(tmp_path / "killed", src)
        r = args_for(b, tmp_path / f"resumed{n}", "main", resume_from=str(rdir_of(args_for(b, src, "main"))))
        with pytest.raises(RuntimeError, match=want):
            run(r, n)
        rd = rdir_of(r)
        if tamper == "one_shard" and len(read_csv(rd / "raw_predictions.csv")) != len(read_csv(kd /
                                                                                              "raw_predictions.csv")):
            raise AssertionError("no row of differing shards may be merged")
        if (rd / "summary.json").exists():
            raise AssertionError("a refused resume writes no summary.json")


# ---------------------------------------------------------------- (c) a stopping failure in one worker
@pytest.mark.parametrize("delays,during_passes", [
    # worker 0 needs 4 x 2 s to reach its early check; worker 1 (16 passes x 1 s) is running its passes. 2026-11-11:
    # was 0:0.5,1:0.2, too short on the development PC, where worker 1 needs about 2-3 s after its load turn before
    # its first pass (it failed there before and after runner 1.5.0; a timing change of the test only)
    ("0:2.0,1:1.0", True),
    ("", False)])             # worker 0 fails at once; worker 1 may still be waiting for its turn to load
def test_c_slake_a4a_failure_in_one_worker_stops_both(tmp_path, fake, monkeypatch, delays, during_passes):
    rows = rows_main_slake()
    t = json.loads(rows[0]["texts"])            # item 0 -> worker 0: the other spelling carries the mass
    t["en"]["question"] = t["zh"]["question"] = "BADSPELL Q?"
    rows[0]["texts"] = json.dumps(t, ensure_ascii=False)
    b = mk_bundle(tmp_path / "b", rows)
    fake("qwen3_vl_8b", b)
    if delays:
        monkeypatch.setenv("STUDY_TEST_DELAY_S", delays)
    a = args_for(b, tmp_path / "out", "main")
    with pytest.raises(RuntimeError) as ei:
        run(a, 2)
    msg = str(ei.value)
    if "worker 0" not in msg or "A4a spelling check failed" not in msg or "Last lines of worker 0" not in msg:
        raise AssertionError(msg[:2000])
    d = rdir_of(a)
    st1 = json.loads((d / "workers" / "w1" / "status.json").read_text(encoding="utf-8"))
    ok_reason = "stop requested by the parent" in st1["stop_reason"] or (
        not during_passes and "worker 0 failed" in st1["stop_reason"])
    if st1["state"] != "stopped" or not ok_reason or st1["n_new"] >= 16 or (during_passes and st1["n_new"] < 1):
        raise AssertionError(st1)
    w1_rows = read_csv(d / "workers" / "w1" / "raw_predictions.csv")
    merged = read_csv(d / "raw_predictions.csv")
    if len(w1_rows) != st1["n_new"] or len(merged) != 4 + st1["n_new"]:
        raise AssertionError((len(w1_rows), len(merged)))
    if (d / "summary.json").exists() or not (d / "early_spelling_check.json").is_file():
        raise AssertionError("no summary.json after a stopping failure; the early check record is merged")
    log = [json.loads(x) for x in (d / "run_log.jsonl").read_text(encoding="utf-8").splitlines()]
    exited = {e["worker"]: e["exit_code"] for e in log if e["event"] == "worker_exited"}
    if exited.get(0) in (None, 0) or exited.get(1) != 0 or any(e["event"] == "worker_killed" for e in log):
        raise AssertionError(f"both workers must have ended (worker 1 cleanly), none left running: {exited}")
    esc = json.loads((d / "early_spelling_check.json").read_text(encoding="utf-8"))
    if not esc["failures_stopping"] or "w0" not in esc["per_worker"]:
        raise AssertionError(esc)
    # the single-worker run stops with the same check
    with pytest.raises(RuntimeError, match="A4a spelling check failed"):
        run(args_for(b, tmp_path / "out1", "main"), 1)


def test_r6_d7_drop_of_one_worker_is_applied_by_the_other(tmp_path, fake, monkeypatch):
    img = "images/added/x.png"
    d = lambda i: added(f"dermavqa_{i}", "dermavqa", img, "BADSPELL Q?")   # noqa: E731
    w = lambda i: added(f"woundcarevqa_{i}", "woundcarevqa", img, f"Q{i}?")   # noqa: E731
    # round-robin: worker 0 gets dermavqa_0, dermavqa_1 first (its early check fails on them after 4 passes);
    # worker 1 gets four woundcarevqa items first, then dermavqa_2 and dermavqa_3
    rows = [d(0), w(0), d(1), w(1), w(2), w(3), w(4), w(5), w(6), d(2), w(7), d(3)]
    b = mk_bundle(tmp_path / "b", rows)
    fake("qwen3_vl_8b", b)
    monkeypatch.setenv("STUDY_TEST_DELAY_S", "1:0.3")
    a = args_for(b, tmp_path / "out", "main", tag="added", datasets=("dermavqa", "woundcarevqa"))
    s = run(a, 2)
    got = read_csv(rdir_of(a) / "raw_predictions.csv")
    dv = sorted({r["item_id"] for r in got if r["dataset"] == "dermavqa"})
    if dv != ["dermavqa_0", "dermavqa_1"]:
        raise AssertionError(f"worker 1 must not run dermavqa_2/3 after worker 0 dropped dermavqa: {dv}")
    rec = s["dropped_model_datasets"].get("dermavqa")
    if s["status"] != "complete" or not rec or rec["stage"] != "early_spelling_check" or rec["keys_not_run"] != 4:
        raise AssertionError((s["status"], s["dropped_model_datasets"]))
    drops = json.loads((rdir_of(a) / "early_dropped_datasets.json").read_text(encoding="utf-8"))
    if sorted(drops["datasets"]) != ["dermavqa"] or drops["datasets"]["dermavqa"].get("decided_by_worker") != 0:
        raise AssertionError(drops)
    log1 = (rdir_of(a) / "workers" / "w1" / "run_log.jsonl").read_text(encoding="utf-8")
    if "early_drop_d7_from_other_worker" not in log1:
        raise AssertionError("worker 1 must log the drop it applied")
    # a later session keeps the drop: nothing of dermavqa runs again
    s2 = run(args_for(b, tmp_path / "out", "main", tag="added", datasets=("dermavqa", "woundcarevqa")), 2)
    if s2["new_this_session"] != 0 or s2["status"] != "complete":
        raise AssertionError(s2["new_this_session"])


def test_shared_time_budget_then_resume(tmp_path, fake):
    b = mk_bundle(tmp_path / "b", rows_main_slake())
    fake("qwen3_vl_8b", b)
    a = args_for(b, tmp_path / "out", "main", max_hours=1e-9)
    s = run(a, 2)
    if s["status"] != "incomplete_time_budget" or s["new_this_session"] != 0:
        raise AssertionError((s["status"], s["new_this_session"]))
    states = [w["state"] for w in s["multi_gpu"]["workers"]]
    if states != ["time_budget", "time_budget"]:
        raise AssertionError(states)
    s2 = run(args_for(b, tmp_path / "out", "main"), 2)
    if s2["status"] != "complete" or s2["predicted"] != 32:
        raise AssertionError(s2["status"])


def test_r9_stuck_worker_is_stopped_terminated_and_reaped(tmp_path, monkeypatch):
    """A worker that ignores the STOP file (stuck) is terminated after the grace period; nothing outlives the parent."""
    from vqa_runner.io_utils import JsonlLog

    monkeypatch.setattr(MG, "STOP_GRACE_S", 1.0)
    monkeypatch.setattr(MG, "TERM_GRACE_S", 1.0)
    wdir = tmp_path / "workers"
    workers = MG._make_workers(wdir, 2, [None, None], ["cpu", "cpu"])
    stub = tmp_path / "stub.py"
    stub.write_text("import sys, time\nprint('stub worker', flush=True)\n"
                    "if sys.argv[-1].endswith('w1' + chr(92) + 'spec.json') or sys.argv[-1].endswith('w1/spec.json'):\n"
                    "    raise SystemExit(5)\ntime.sleep(120)\n", encoding="utf-8")
    log = JsonlLog(tmp_path / "run_log.jsonl")
    import time as _t
    t0 = _t.time()
    failure = MG.run_workers(workers, [sys.executable, "-u", str(stub)], wdir / "STOP", True, log)
    log.close()
    if failure is None or failure[0] != 1 or "exit code 5" not in failure[1]:
        raise AssertionError(failure)
    if workers[0].exit_code in (None, 0) or not workers[0].terminated or _t.time() - t0 > 60:
        raise AssertionError((workers[0].exit_code, workers[0].terminated))
    if any(w.proc.poll() is None for w in workers) or not (wdir / "STOP").is_file():
        raise AssertionError("every worker must have ended, and the STOP file must exist")
    if "stub worker" not in (workers[0].shard / "stdout.log").read_text(encoding="utf-8"):
        raise AssertionError("the worker's lines are kept in its stdout.log")
    # past the session deadline: the running worker is stopped and reported as the failure
    workers = MG._make_workers(tmp_path / "workers2", 1, [None], ["cpu"])
    stub2 = tmp_path / "stub2.py"
    stub2.write_text("import time\ntime.sleep(120)\n", encoding="utf-8")
    log = JsonlLog(tmp_path / "run_log2.jsonl")
    failure = MG.run_workers(workers, [sys.executable, "-u", str(stub2)], tmp_path / "workers2" / "STOP", True, log,
                             deadline=_t.time() + 1.0)
    log.close()
    if failure is None or "after the session budget" not in failure[1] or workers[0].proc.poll() is None:
        raise AssertionError(failure)


@pytest.mark.parametrize("dying", [0, 1])
def test_r9_worker_dying_while_loading_is_named(tmp_path, fake, monkeypatch, dying):
    """A worker that dies during its model load (on Kaggle most often out of CPU memory) is reported in state
    'loading'; the other worker is stopped (worker 1 waits while worker 0 is 'loading')."""
    b = mk_bundle(tmp_path / "b", rows_main_slake())
    fake("qwen3_vl_8b", b)
    monkeypatch.setenv("STUDY_TEST_DIE_AT_LOAD", f"{dying}:1")
    a = args_for(b, tmp_path / "out", "main")
    with pytest.raises(RuntimeError) as ei:
        run(a, 2)
    msg = str(ei.value)
    if f"worker {dying} [w{dying}]" not in msg or "exit code 77 while loading the model" not in msg or \
            "last state 'loading'" not in msg:
        raise AssertionError(msg[:1500])
    other = json.loads((rdir_of(a) / "workers" / f"w{1 - dying}" / "status.json").read_text(encoding="utf-8"))
    if other["state"] not in ("stopped", "finished"):
        raise AssertionError(other)
    if dying == 0 and other.get("loaded_at") is not None:
        raise AssertionError("worker 1 must not load while worker 0 is still loading")


def _process_alive(pid: int) -> bool:
    if os.name == "nt":   # a SYNCHRONIZE handle: signalled once the process has ended (no such pid: ended)
        return not MG._ParentWatch({"parent_watch": MG.PARENT_WATCH, "parent_pid": pid}).gone()
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_r9_worker_stops_when_its_parent_dies(tmp_path, fake):
    """Only the parent process is killed (not its workers): each worker notices at its next pass, stops cleanly with
    its rows kept, and a resume completes the run with the rows of an uninterrupted run."""
    import signal
    import subprocess
    import time as _t

    b = mk_bundle(tmp_path / "b", rows_main_slake())
    fake("qwen3_vl_8b", b)
    ref = args_for(b, tmp_path / "ref", "main")
    run(ref, 2)
    a = args_for(b, tmp_path / "killed", "main")
    import dataclasses

    job = tmp_path / "parent_job.json"
    pid_file = tmp_path / "parent.pid"
    job.write_text(json.dumps({"args": dataclasses.asdict(a), "bundle": str(b), "model": "qwen3_vl_8b",
                               "pid_file": str(pid_file), "worker_cmd": WORKER_CMD}), encoding="utf-8")
    script = tmp_path / "parent.py"
    script.write_text(
        "import json, os, sys\n"
        f"sys.path.insert(0, {str(KAGGLE)!r})\nsys.path.insert(0, {str(KAGGLE / 'tests')!r})\n"
        "import mgpu_fakes\nfrom vqa_runner import multigpu as MG\nfrom vqa_runner.runner import RunArgs\n"
        "job = json.load(open(sys.argv[1], encoding='utf-8'))\n"
        "open(job['pid_file'], 'w').write(str(os.getpid()))\n"
        "mgpu_fakes.install(setattr, job['model'], job['bundle'])\n"
        "MG.run_session(RunArgs(**job['args']), '2', cpu_workers=2, worker_cmd=job['worker_cmd'])\n",
        encoding="utf-8")
    env = dict(os.environ, STUDY_TEST_DELAY_S="0.4")
    kd = rdir_of(a)
    with open(tmp_path / "parent.log", "w", encoding="utf-8") as fh:
        proc = subprocess.Popen([sys.executable, str(script), str(job)], env=env, stdout=fh, stderr=subprocess.STDOUT)
        t0 = _t.time()
        while _t.time() - t0 < 120:
            n = sum(len(read_csv(kd / "workers" / w / "raw_predictions.csv")) for w in ("w0", "w1"))
            if n >= 3:
                break
            if proc.poll() is not None:
                raise AssertionError(f"the parent ended early: {(tmp_path / 'parent.log').read_text()[-2000:]}")
            _t.sleep(0.05)
        os.kill(int(pid_file.read_text()), signal.SIGTERM)   # the parent's interpreter only (Windows: TerminateProcess)
        proc.wait(timeout=60)
    sts = {}
    t0 = _t.time()
    while _t.time() - t0 < 60:
        sts = {w: json.loads((kd / "workers" / w / "status.json").read_text(encoding="utf-8")) for w in ("w0", "w1")}
        if all(s.get("finished_at") for s in sts.values()):
            break
        _t.sleep(0.2)
    if any(s["state"] != "stopped" or "the parent process" not in (s.get("stop_reason") or "")
           for s in sts.values()):
        raise AssertionError({w: (s["state"], s.get("stop_reason")) for w, s in sts.items()})
    _t.sleep(1.0)
    alive = [s["pid"] for s in sts.values() if _process_alive(s["pid"])]
    if alive:
        raise AssertionError(f"worker processes still running after their parent died: {alive}")
    if "stopping: the parent process" not in (kd / "workers" / "w0" / "stdout.log").read_text(encoding="utf-8"):
        raise AssertionError("the worker's last line goes to its stdout.log")
    if (kd / "workers" / "merged.json").exists() or (kd / "summary.json").exists():
        raise AssertionError("the dead parent merged nothing")
    shard_rows = sum(len(read_csv(kd / "workers" / w / "raw_predictions.csv")) for w in ("w0", "w1"))
    r = args_for(b, tmp_path / "resumed", "main", resume_from=str(kd))
    s = run(r, 2)
    if s["status"] != "complete" or s["new_this_session"] != 32 - shard_rows or shard_rows >= 32:
        raise AssertionError((s["status"], s["new_this_session"], shard_rows))
    assert_same_run(rdir_of(ref), rdir_of(r), same_order=False)


def test_child_environment_maps_the_parents_visible_gpus(monkeypatch):
    for parent, want in (("1,0", ["1", "0"]), ("2, 3", ["2", "3"]), ("", ["0", "1"]), (None, ["0", "1"])):
        if parent is None:
            monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        else:
            monkeypatch.setenv("CUDA_VISIBLE_DEVICES", parent)
        got = [MG._child_env(i, cpu=False)["CUDA_VISIBLE_DEVICES"] for i in (0, 1)]
        if got != want:
            raise AssertionError((parent, got, want))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
    with pytest.raises(RuntimeError, match="GPU index 1 is not visible"):
        MG._child_env(1, cpu=False)
    env = MG._child_env(0, cpu=True)
    if (env["CUDA_VISIBLE_DEVICES"], env["HF_HUB_DISABLE_PROGRESS_BARS"], env["PYTHONSAFEPATH"]) != ("", "1", "1"):
        raise AssertionError({k: env[k] for k in ("CUDA_VISIBLE_DEVICES", "HF_HUB_DISABLE_PROGRESS_BARS",
                                                  "PYTHONSAFEPATH")})


def _spec_for_stub(tmp_path, kind="no_such_kind", **extra):
    shard = tmp_path / "workers" / "w0"
    shard.mkdir(parents=True)
    spec = {"kind": kind, "worker": 0, "shard_dir": str(shard), "stop_file": str(tmp_path / "workers" / "STOP"),
            **MG._spec_common(), **extra}
    (shard / "spec.json").write_text(json.dumps(spec), encoding="utf-8")
    return shard


def test_worker_refuses_another_copy_of_the_runner(tmp_path):
    shard = _spec_for_stub(tmp_path, kind="predictions", runner_package_dir=str(tmp_path / "elsewhere"))
    with pytest.raises(RuntimeError, match="another copy of vqa_runner shadows the parent's"):
        MG.worker_main(["--spec", str(shard / "spec.json")])
    st = json.loads((shard / "status.json").read_text(encoding="utf-8"))
    if st["state"] != "failed" or "shadows" not in st["error"]:
        raise AssertionError(st)


def test_worker_imports_the_parents_runner_not_one_in_the_working_directory(tmp_path, monkeypatch):
    """A folder named vqa_runner in the working directory (python -m puts the working directory first on
    sys.path) is not imported by the default worker command (PYTHONSAFEPATH=1)."""
    from vqa_runner.io_utils import JsonlLog

    cwd = tmp_path / "cwd"
    (cwd / "vqa_runner").mkdir(parents=True)
    (cwd / "vqa_runner" / "__init__.py").write_text("print('SHADOW COPY IMPORTED')\nraise SystemExit(9)\n",
                                                       encoding="utf-8")
    (cwd / "vqa_runner" / "worker.py").write_text("", encoding="utf-8")
    shard = _spec_for_stub(tmp_path)
    monkeypatch.chdir(cwd)
    w = MG._Worker(index=0, gpu_index=None, gpu_name="cpu", shard=shard, spec_path=shard / "spec.json")
    log = JsonlLog(tmp_path / "run_log.jsonl")
    failure = MG.run_workers([w], None, tmp_path / "workers" / "STOP", True, log)
    log.close()
    out = (shard / "stdout.log").read_text(encoding="utf-8")
    if "SHADOW" in out or failure is None or "unknown worker kind 'no_such_kind'" not in failure[1]:
        raise AssertionError((failure, out[-1500:]))


def test_cross_gpu_child_lines_are_labelled_gpu1(tmp_path, capsys):
    import queue as _q

    w = MG._Worker(index=0, gpu_index=1, gpu_name="Tesla T4", shard=tmp_path, spec_path=tmp_path / "s.json",
                   label="gpu1")
    q = _q.Queue()
    q.put((0, "loading the model"))
    MG._drain(q, [w])
    if capsys.readouterr().out != "[gpu1] loading the model\n":
        raise AssertionError("the cross-GPU child prints [gpu1]")
    if MG._Worker(index=1, gpu_index=1, gpu_name="x", shard=tmp_path, spec_path=tmp_path).tag() != "w1":
        raise AssertionError("workers keep [w<i>]")


def test_gpu_check_without_bf16_probe_allocates_nothing(monkeypatch, models_cfg):
    """The parent of a split session calls gpu_check(probe_bf16=False): torch.cuda.is_bf16_supported (which on a T4
    allocates a bfloat16 tensor on GPU 0) is not called; the single-worker call still probes."""
    import torch

    from vqa_runner.env import gpu_check

    calls = []

    class Props:
        total_memory = 15_828_320_256

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda i=0: "Tesla T4")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda i=0: (7, 5))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i=0: Props())
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *a, **k: calls.append("probe") or True)
    parent = gpu_check(models_cfg, require=True, probe_bf16=False)
    if calls or parent["bf16_supported"] is not None or "not run in this process" not in parent["bf16_probe"]:
        raise AssertionError((calls, parent))
    single = gpu_check(models_cfg, require=True)
    if calls != ["probe"] or single["bf16_supported"] is not True or "bf16_probe" in single:
        raise AssertionError((calls, single))


# ---------------------------------------------------------------- (d) N_GPUS
@pytest.mark.parametrize("setting,visible,want", [
    ("auto", 0, 1), ("auto", 1, 1), ("auto", 2, 2), ("auto", 4, 2), ("1", 0, 1), ("1", 2, 1), (1, 2, 1),
    ("2", 2, 2), (2, 2, 2), (" AUTO ", 2, 2)])
def test_d_n_gpus_resolution(setting, visible, want):
    if MG.resolve_n_workers(setting, visible) != want:
        raise AssertionError((setting, visible, MG.resolve_n_workers(setting, visible), want))


@pytest.mark.parametrize("setting", ["3", "0", "two", "", None, True, "1,2"])
def test_d_n_gpus_rejects_other_values(setting):
    with pytest.raises(ValueError, match="N_GPUS"):
        MG.resolve_n_workers(setting, 2)


@pytest.mark.parametrize("visible", [0, 1])
def test_d_two_requested_fewer_visible(tmp_path, fake, monkeypatch, visible):
    with pytest.raises(RuntimeError, match=f"needs two CUDA GPUs, {visible} visible"):
        MG.resolve_n_workers("2", visible)
    b = mk_bundle(tmp_path / "b", rows_main_slake())
    fake("qwen3_vl_8b", b)
    monkeypatch.setattr(MG, "visible_gpu_count", lambda: visible)
    a = args_for(b, tmp_path / "out", "main")
    with pytest.raises(RuntimeError, match=f"N_GPUS = '2' needs two CUDA GPUs, {visible} visible"):
        MG.run_session(a, "2")
    if (tmp_path / "out").exists():
        raise AssertionError("nothing may be written before the N_GPUS check")
    s = MG.run_session(a, "auto")     # auto with fewer than two GPUs: the single-worker path
    if s["multi_gpu"] != {"n_gpus_setting": "auto", "visible_gpus": visible, "n_workers": 1, "cpu_test_workers": None,
                          "runner_version": __version__} or s["status"] != "complete":
        raise AssertionError(s["multi_gpu"])


def test_assignment_is_round_robin_by_item():
    got = MG.assign_round_robin(["a", "b", "c", "d", "e"], 2)
    if got != {"a": 0, "b": 1, "c": 0, "d": 1, "e": 0}:
        raise AssertionError(got)
    with pytest.raises(ValueError):
        MG.assign_round_robin(["a", "a"], 2)
    with pytest.raises(ValueError):
        MG.assign_round_robin(["a"], 0)


def test_single_worker_path_unchanged_except_the_n_gpus_record(tmp_path, fake):
    """run_session with one worker = run_predictions as before; only the multi_gpu records are added."""
    from vqa_runner.runner import run_predictions

    b = mk_bundle(tmp_path / "b", rows_main_added())
    fake("qwen3_vl_8b", b)
    a1 = args_for(b, tmp_path / "plain", "main", tag="added", datasets=("woundcarevqa", "dermavqa"))
    a2 = args_for(b, tmp_path / "session", "main", tag="added", datasets=("woundcarevqa", "dermavqa"))
    s1 = run_predictions(a1)
    s2 = MG.run_session(a2, "1")
    if "multi_gpu" in s1 or s2["multi_gpu"]["n_workers"] != 1:
        raise AssertionError("the record is added only through run_session")
    assert_same_run(rdir_of(a1), rdir_of(a2))
    c1 = json.loads((rdir_of(a1) / "run_config.json").read_text(encoding="utf-8"))
    c2 = json.loads((rdir_of(a2) / "run_config.json").read_text(encoding="utf-8"))
    for c in (c1, c2):
        for sess in c["sessions"]:
            sess.pop("started")
    if [{k: v for k, v in x.items() if k != "multi_gpu"} for x in c2["sessions"]] != c1["sessions"] or \
            {k: v for k, v in c1.items() if k != "sessions"} != {k: v for k, v in c2.items() if k != "sessions"}:
        raise AssertionError("run_config.json differs beyond the multi_gpu record")
    if sorted(p.name for p in rdir_of(a1).iterdir()) != sorted(p.name for p in rdir_of(a2).iterdir()):
        raise AssertionError("the single-worker session writes other files")


# ---------------------------------------------------------------- (e) the cross-GPU equality check
def test_e_compare_cross_gpu():
    from vqa_runner.stateless import compare_cross_gpu

    tasks = [("i1", "EN_EN"), ("i1", "ZH_ZH"), ("i2", "EN_EN")]
    p = {"A": 0.4, "B": 0.3, "C": 0.2, "D": 0.1}
    g0 = {t: (dict(p), "A") for t in tasks}
    ok = compare_cross_gpu(g0, {t: (dict(p), "A") for t in tasks}, tasks, 1e-4)
    if not ok["passed"] or ok["max_abs_diff"] != 0.0 or ok["compared"] != 3:
        raise AssertionError(ok)
    near = {t: ({**p, "A": 0.4 + 9e-5, "B": 0.3 - 9e-5}, "A") for t in tasks}
    if not compare_cross_gpu(g0, near, tasks, 1e-4)["passed"]:
        raise AssertionError("9e-5 is within 1e-4")
    far = dict(near)
    far[("i2", "EN_EN")] = ({**p, "C": 0.2 + 2e-4, "D": 0.1 - 2e-4}, "A")
    r = compare_cross_gpu(g0, far, tasks, 1e-4)
    if r["passed"] or r["n_over_tolerance"] != 1 or abs(r["max_abs_diff"] - 2e-4) > 1e-12:
        raise AssertionError(r)
    other = dict(near)
    other[("i1", "ZH_ZH")] = (dict(p), "B")
    r = compare_cross_gpu(g0, other, tasks, 1e-4)
    if r["passed"] or r["n_choice_differs"] != 1:
        raise AssertionError(r)
    r = compare_cross_gpu(g0, {}, tasks, 1e-4)
    if r["passed"] or r["compared"] != 0 or r["max_abs_diff"] is not None:
        raise AssertionError(r)


def stateless_rows():
    return [slake(f"slake_s_{k}", f"images/slake/s{k}/source.jpg", question=f"Q{k}?") for k in range(3)]


@pytest.mark.parametrize("shift,passes", [(0.0, True), (5e-5, True), (3e-4, False)])
def test_e_cross_gpu_mock_decides_the_stateless_check(tmp_path, fake, shift, passes):
    from vqa_runner.stateless import compare_cross_gpu, run_stateless

    b = mk_bundle(tmp_path / "b", stateless_rows(), n_stateless=3, n_cross=4)
    fake("qwen3_vl_8b", b)
    seen = {}

    def mock(tasks, gpu0, letters, s):
        seen["tasks"] = list(tasks)
        g1 = {t: ({**ren, "A": ren["A"] + shift, "B": ren["B"] - shift}, ch) for t, (ren, ch) in gpu0.items()}
        return compare_cross_gpu(gpu0, g1, tasks, s["models_cfg"]["stateless_check"]["cross_gpu"]["max_abs_diff"])

    a = args_for(b, tmp_path / "out", "stateless_check")
    if passes:
        rep = run_stateless(a, cross_gpu=mock)
    else:
        with pytest.raises(RuntimeError, match="part 4"):
            run_stateless(a, cross_gpu=mock)
        rep = json.loads((rdir_of(a) / "stateless_report.json").read_text(encoding="utf-8"))
    if rep["passed"] is not passes or rep["cross_gpu_check"]["passed"] is not passes:
        raise AssertionError(rep["failures"])
    t = seen["tasks"]   # the first 4 separate calls in the order the check runs them: item 1 EN, ZH; item 2 EN, ZH
    if len(t) != 4 or [c for _, c in t] != ["EN_EN", "ZH_ZH", "EN_EN", "ZH_ZH"] or t[0][0] != t[1][0] or \
            t[2][0] != t[3][0] or t[0][0] == t[2][0] or rep["cross_gpu_check"]["tasks"] != 4:
        raise AssertionError(t)
    rows = read_csv(rdir_of(a) / "stateless_rows.csv")
    first = [(r["item_id"], r["condition"]) for r in rows if r["pass_label"] == "separate_call_1"][:4]
    if first != t:
        raise AssertionError((first, t))


def test_e_cross_gpu_child_process(tmp_path, fake):
    """Two workers: the stateless check runs here and a child process (the CPU in this test) repeats the first calls."""
    b = mk_bundle(tmp_path / "b", stateless_rows(), n_stateless=3, n_cross=4)
    fake("qwen3_vl_8b", b)
    a = args_for(b, tmp_path / "out", "stateless_check")
    rep = MG.run_session(a, "2", cpu_workers=2, worker_cmd=WORKER_CMD)
    x = rep["cross_gpu_check"]
    if not (rep["passed"] and x["passed"] and x["compared"] == 4 and x["max_abs_diff"] == 0.0
            and x["letter_ids_gpu1"] == rep["letter_ids"] and rep["multi_gpu"]["n_workers"] == 2):
        raise AssertionError(x)
    single = MG.run_session(args_for(b, tmp_path / "out1", "stateless_check"), "1")
    if "cross_gpu_check" in single or single["multi_gpu"]["cross_gpu_check"] != "not run: one worker (one GPU used)":
        raise AssertionError(single.get("multi_gpu"))


# ---------------------------------------------------------------- (f) the token
def test_f_token_never_written_nor_on_a_command_line(tmp_path, fake, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", SECRET)
    b = mk_bundle(tmp_path / "b", rows_main_slake())
    fake("qwen3_vl_8b", b)
    a2 = args_for(b, tmp_path / "out", "main", hf_token=SECRET)
    s = run(a2, 2)
    a1 = args_for(b, tmp_path / "out1", "main", hf_token=SECRET)
    run(a1, 1)
    r2 = args_for(b, tmp_path / "out_repro", "repro", hf_token=SECRET)
    run(r2, 2)
    if mgpu_fakes.CALLS["snapshot_token_given"][:1] != [True]:
        raise AssertionError("the parent downloads the snapshot with the token")
    hits = [p for p in tmp_path.rglob("*") if p.is_file() and SECRET.encode() in p.read_bytes()]
    if hits:
        raise AssertionError(f"the token is in {hits}")
    cmds = [e["command"] for p in tmp_path.rglob("run_log.jsonl")
            for e in map(json.loads, p.read_text(encoding="utf-8").splitlines()) if e["event"] == "worker_started"]
    if len(cmds) != 4 or any(SECRET in " ".join(c) for c in cmds):
        raise AssertionError(cmds)
    seen = [json.loads(p.read_text(encoding="utf-8")) for p in tmp_path.rglob("env_seen.json")]
    if len(seen) != 4 or any(x["hf_token_variable_present"] or x["hf_hub_offline"] != "1"
                             or x["cuda_visible_devices"] != "" for x in seen):
        raise AssertionError(seen)
    if s["status"] != "complete":
        raise AssertionError(s["status"])


def test_child_environment_has_no_token_and_one_gpu(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", SECRET)
    monkeypatch.setenv("HUGGING_FACE_HUB_TOKEN", SECRET)
    env = MG._child_env(1, cpu=False)
    if any(SECRET in v for v in env.values()) or env["CUDA_VISIBLE_DEVICES"] != "1" or env["HF_HUB_OFFLINE"] != "1":
        raise AssertionError({k: env[k] for k in ("CUDA_VISIBLE_DEVICES", "HF_HUB_OFFLINE")})
    if MG._child_env(0, cpu=True)["CUDA_VISIBLE_DEVICES"] != "":
        raise AssertionError("CPU workers see no GPU")


# ---------------------------------------------------------------- R8: split evidence accepted like single evidence
def test_r8_split_evidence_is_accepted_by_the_evidence_gate(tmp_path, fake):
    from vqa_runner.gates import check_bundle_gates

    rows = rows_pilot() + [slake(f"slake_s_{k}", f"images/slake/s{k}/source.jpg", question=f"Q{k}?") for k in range(3)]
    b = mk_bundle(tmp_path / "b", rows, accepted_prep(), n_stateless=3, n_cross=4)
    ev = []
    for model in ("qwen3_vl_8b", "medgemma_4b"):
        fake(model, b)
        a = args_for(b, tmp_path / "out", "pilot", model=model, override="")
        s = run(a, 2)
        if s["status"] != "complete" or s["check_failures"]:
            raise AssertionError(s["check_failures"])
        ev.append(rdir_of(a) / "summary.json")
    fake("qwen3_vl_8b", b)
    rep = run(args_for(b, tmp_path / "out", "repro"), 2)
    st = MG.run_session(args_for(b, tmp_path / "out", "stateless_check"), "2", cpu_workers=2, worker_cmd=WORKER_CMD)
    if not (rep["passed"] and st["passed"] and st["cross_gpu_check"]["passed"]):
        raise AssertionError((rep["passed"], st["failures"]))
    ev += [tmp_path / "out" / "qwen3_vl_8b" / "repro" / "repro_report.json",
           tmp_path / "out" / "qwen3_vl_8b" / "stateless_check" / "stateless_report.json"]
    b2 = mk_bundle(tmp_path / "b2", rows, accepted_prep(), n_stateless=3, n_cross=4, evidence=ev)
    man = json.loads((b2 / "BUNDLE_MANIFEST.json").read_text(encoding="utf-8"))
    kinds = sorted(m["kind"] for m in man["upstream_gates"]["evidence"].values())
    if kinds != ["pilot", "pilot", "repro", "stateless"]:
        raise AssertionError(kinds)
    from vqa_runner.configs import load_models_config, sha256_file

    cfg = load_models_config(b2 / "config" / "models.json")
    rec = check_bundle_gates(b2, "main", "qwen3_vl_8b", cfg,
                             {"items_test.csv": sha256_file(b2 / "items" / "items_test.csv")}, "",
                             pilot_models=["qwen3_vl_8b", "medgemma_4b"],
                             study_config_path=b2 / "config" / "study_config.json")
    if rec["evidence_problems"] or rec["override_reason"] is not None:
        raise AssertionError(rec["evidence_problems"])


# ---------------------------------------------------------------- part 2: tiny random-weight models (smoke venv)
def _tiny_available():
    try:
        import torchvision  # noqa: F401
    except ImportError:
        return False
    hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    return all((hub / f"models--trl-internal-testing--tiny-{m}ForConditionalGeneration").is_dir()
               for m in ("Qwen3VL", "Gemma3"))


@pytest.mark.skipif(not _tiny_available(), reason="needs torchvision and the cached tiny models (run with the smoke "
                                                  "venv: tools/run_multigpu_equivalence.py)")
def test_tiny_models_two_workers_equal_one_worker(tmp_path):
    sys.path.insert(0, str(KAGGLE / "tools"))
    import run_multigpu_equivalence as EQ

    res = EQ.run_all(tmp_path, cases=EQ.CASES)
    bad = {k: v for k, v in res["cases"].items() if v.get("verdict") != "identical"}
    if bad:
        raise AssertionError(json.dumps(bad, indent=1)[:4000])
