"""Fixes of the 2026-11-13 review of the D16/D17 analysis build (the run-mode trick, the pilot coverage, the item files,
the exit code of --validate-only, the stricter blind whitelist).

- A main folder whose summary.json claims run_mode 'pilot' (with run_modes ['main']) never gets the pre-D17 config
  rule: the rule needs the folder's rows to be pilot rows, the summary's run_mode must be among its run_modes, and
  run_modes is accepted only under --synthetic.
- Every D5 pilot model needs its one pilot run folder among the analysed runs, and D17 needs the pilot it names there
  with its failed gate accepted (leaving a pilot folder out of --runs no longer skips the pilot gate).
- Every run summary's item_files_sha256 must name the analysed item files with equal sha256.
- --validate-only: a failing fp16_control or an added-dataset failure gives 'passed with design-handled failures',
  exit code 2, listed by name; the whitelist accepts names only of known kinds and count-only maps only with
  integers; texts that name a hypothesis quantity are refused; nothing is written when the Markdown would leak.

Synthetic data and crafted copies in tmp folders; the real study config and the real pilot summaries are read only
(no row of any real run is read here).
"""
import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

from analysis import validate_only
from analysis.config import load_study_config
from analysis.loading import read_run_summary
from analysis.pilot_gates import pilot_coverage_failures
from analysis.provenance import item_file_problems, run_provenance
from analysis.run_analysis import main, parse_args, run
from analysis.synthetic import (EXCLUDED_HEADER, ModelSpec, item_files_sha256, summary_d16_fields, write_dataset,
                                write_prep_summary, write_run_config)
from analysis.validate_only import REPORT_JSON, REPORT_MD, RESULT_DESIGN, enforce_whitelist, forbidden_text

from test_round5_d16_d17 import (PILOT_BUNDLE, RAW_DTYPES, REAL_CONFIG, REAL_RUNS, _args, _copy, _read_json,  # noqa: F401
                                 _sha, _write_json, d17, loaded)

REAL_ITEMS = Path(__file__).resolve().parents[3] / "data" / "slake" / "derived" / "eval_items.csv"


def _vargs(dst, out, synthetic=False, runs=None):
    """--validate-only arguments; without --synthetic unless asked (the real-data setting)."""
    a = ["--runs", str(runs or (Path(dst) / "runs")), "--items", str(Path(dst) / "items" / "eval_items.csv"),
         "--config", str(Path(dst) / "study_config.json"), "--prep-summary", str(Path(dst) / "prep_summary.json"),
         "--out", str(out), "--validate-only"]
    return a + (["--synthetic"] if synthetic else [])


def _stop(dst, tmp_path, match):
    with pytest.raises(RuntimeError, match=match):
        run(parse_args(_args(dst, tmp_path / "out")))


# ============================================================================================ run-mode trick
def _main_as_pilot(dst, d17, run_modes=("main",)):
    """The crafted folder of the review: m1's MAIN rows, its summary claiming run_mode 'pilot' (with run_modes
    ['main']) on the pilot bundle, its run_config.json carrying the config before D17 and the pilot bundle."""
    s = _read_json(dst / "runs" / "m1" / "summary.json")
    s.update(run_mode="pilot", gates={"bundle_content_id": PILOT_BUNDLE})
    if run_modes is None:
        s.pop("run_modes", None)
    else:
        s["run_modes"] = list(run_modes)
    _write_json(dst / "runs" / "m1" / "summary.json", s)
    rc = _read_json(dst / "runs" / "m1" / "run_config.json")
    rc.update(study_config_sha256=d17["pre_sha"], sessions=[{"gates": {"bundle_content_id": PILOT_BUNDLE}}])
    _write_json(dst / "runs" / "m1" / "run_config.json", rc)


def test_a_main_folder_claiming_pilot_never_gets_the_pre_d17_rule(d17, tmp_path):
    dst, _ = _copy(d17, tmp_path)
    _main_as_pilot(dst, d17)
    # full analysis (with --synthetic, so run_modes itself is allowed): the claim is refused on every layer
    with pytest.raises(RuntimeError) as e:
        run(parse_args(_args(dst, tmp_path / "out")))
    msg = str(e.value)
    assert "summary run_mode 'pilot' is not among its run_modes ['main']" in msg
    assert "accepted on pilot runs only" in msg and "['main'] in the rows" in msg
    assert "folder name 'm1' does not follow SPEC 5.3 for run mode 'pilot'" in msg
    # --validate-only on the real-data setting (no --synthetic): exit 1 with the problems, run_modes refused too
    rep = run(parse_args(_vargs(dst, tmp_path / "v")))
    assert rep["exit_code"] == 1 and rep["result"] == "failed"
    text = " ".join(rep["problems"])
    # run_modes ['main'] is not [run_mode] = ['pilot']: refused outside --synthetic
    assert "lists run_modes ['main']" in text and "outside --synthetic a run folder holds one run mode" in text
    assert "accepted on pilot runs only" in text
    assert rep["run_folders"]["m1"]["study_config_rule"] == "refused"


def test_pre_d17_rule_needs_pilot_rows_not_a_pilot_claim(d17, loaded):
    """run_provenance alone: a summary and run_config.json that both say pilot, with the pre-D17 hash on the pilot
    bundle, are refused when the folder's rows are main rows; accepted only for pilot rows."""
    st = loaded["settings"]
    s = json.loads(json.dumps({k: v for k, v in loaded["summaries"]["m1_pilot"].items() if k != "_run_config"}))
    s["_run_config"] = dict(loaded["summaries"]["m1_pilot"]["_run_config"])
    rec, problems = run_provenance("m1_pilot", s, st, ["pilot"])
    assert problems == [] and rec["study_config_rule"].startswith("the analysed study config before D17")
    rec, problems = run_provenance("m1_pilot", s, st, ["main"])
    assert rec["study_config_rule"] == "refused" and any("accepted on pilot runs only" in p for p in problems)
    rec, problems = run_provenance("m1_pilot", {**s, "run_modes": ["main", "pilot"]}, st, ["pilot"])
    assert rec["study_config_rule"] == "refused"


def test_run_modes_is_accepted_only_under_synthetic(d17, tmp_path):
    dst, _ = _copy(d17, tmp_path)
    # the d17 main folders list run_modes == [run_mode]: accepted without --synthetic
    rep = run(parse_args(_vargs(dst, tmp_path / "v0")))
    assert rep["exit_code"] == 0 and rep["result"] == "passed" and rep["design_handled_failures"] == []
    s = _read_json(dst / "runs" / "m3" / "summary.json")
    s["run_modes"] = ["main", "pilot"]
    _write_json(dst / "runs" / "m3" / "summary.json", s)
    rep = run(parse_args(_vargs(dst, tmp_path / "v1")))
    assert rep["exit_code"] == 1
    assert any("m3" in p and "lists run_modes ['main', 'pilot']" in p for p in rep["problems"])
    # under --synthetic the development layout is accepted (its run_mode is among its run_modes)
    rep = run(parse_args(_vargs(dst, tmp_path / "v2", synthetic=True)))
    assert rep["exit_code"] == 0, rep["problems"]


# ============================================================================================ pilot coverage (D5, D17)
@pytest.mark.parametrize("removed,expect", [
    (["m2_pilot"], ["D5: pilot model 'm2' has no pilot rows", "D17 is recorded (accepts 'pilot_decline_rate:m2') "
                                                                "but its pilot evidence is not among the analysed runs"]),
    (["m1_pilot", "m2_pilot"], ["D5: pilot model 'm1' has no pilot rows", "D5: pilot model 'm2' has no pilot rows"]),
])
def test_a_pilot_folder_left_out_stops_both_modes(d17, tmp_path, removed, expect):
    dst, _ = _copy(d17, tmp_path)
    for rd in removed:
        shutil.rmtree(dst / "runs" / rd)
    with pytest.raises(RuntimeError, match="pilot gate failed") as e:
        run(parse_args(_args(dst, tmp_path / "out")))
    for x in expect:
        assert x in str(e.value), (x, str(e.value)[:2000])
    rep = run(parse_args(_vargs(dst, tmp_path / "v")))
    assert rep["exit_code"] == 1 and rep["result"] == "failed"
    for x in expect:
        assert any(x in p for p in rep["problems"]), x


def test_pilot_coverage_with_the_real_config():
    """The real study config (read only): D5 names qwen3_vl_8b and medgemma_4b; D17 accepts medgemma_4b's failed gate.
    Gate records are crafted here (no real row is read)."""
    st = load_study_config(REAL_CONFIG)
    assert st["pilot_models"] == ["qwen3_vl_8b", "medgemma_4b"]
    qwen = {"gate_status": "passed", "accepted_by": [], "decline_rate": 0.5}
    med_ok = {"gate_status": "failed", "accepted_by": ["D17"], "decline_rate": 0.02}
    dirs = {"qwen3_vl_8b": ["qwen3_vl_8b_pilot"], "medgemma_4b": ["medgemma_4b_pilot"]}
    assert pilot_coverage_failures({"qwen3_vl_8b": qwen, "medgemma_4b": med_ok}, dirs, st) == []
    # R1: the medgemma_4b pilot folder left out
    f = pilot_coverage_failures({"qwen3_vl_8b": qwen}, {"qwen3_vl_8b": ["qwen3_vl_8b_pilot"]}, st)
    assert [m for m, _ in f] == ["medgemma_4b", "medgemma_4b"]
    assert "D5: pilot model 'medgemma_4b' has no pilot rows" in f[0][1]
    assert f[1][1].startswith("D17 is recorded (accepts 'pilot_decline_rate:medgemma_4b') but its pilot evidence")
    # the D17 model's pilot passing, or failed but not accepted by D17
    for med in ({"gate_status": "passed", "accepted_by": [], "decline_rate": 0.3},
                {"gate_status": "failed", "accepted_by": [], "decline_rate": 0.02}):
        f = pilot_coverage_failures({"qwen3_vl_8b": qwen, "medgemma_4b": med}, dirs, st)
        assert [m for m, _ in f] == ["medgemma_4b"] and "D17 is recorded" in f[0][1]
    # rows in two folders; a pilot of a model outside D5; no pilot_models in the config
    f = pilot_coverage_failures({"qwen3_vl_8b": qwen, "medgemma_4b": med_ok},
                                {**dirs, "qwen3_vl_8b": ["a", "qwen3_vl_8b_pilot"]}, st)
    assert [m for m, _ in f] == ["qwen3_vl_8b"] and "lie in 2 run folders" in f[0][1]
    f = pilot_coverage_failures({"qwen3_vl_8b": qwen, "medgemma_4b": med_ok}, {**dirs, "internvl3_8b": ["x"]}, st)
    assert [m for m, _ in f] == ["internvl3_8b"] and "not a D5 pilot model" in f[0][1]
    f = pilot_coverage_failures({"qwen3_vl_8b": qwen, "medgemma_4b": med_ok}, dirs, {**st, "pilot_models": None})
    assert f[0][0] == "(study)" and "records no pilot_models" in f[0][1]


# ============================================================================================ item files
def test_a_changed_item_file_stops_the_runs_made_on_the_old_one(d17, tmp_path):
    dst, _ = _copy(d17, tmp_path)
    p = dst / "items" / "eval_items.csv"
    it = pd.read_csv(p, dtype=str, keep_default_na=False)
    i = it.index[it["kind"] == "answerable"][0]
    t = json.loads(it.at[i, "texts"])
    t["en"]["question"] += " (edited)"
    it.at[i, "texts"] = json.dumps(t, ensure_ascii=False)
    it.to_csv(p, index=False, encoding="utf-8")
    write_prep_summary(dst / "prep_summary.json", p)   # the prep summary pinned to the edited file
    _stop(dst, tmp_path, r"in summary.json but [0-9a-f]{64} in the analysed file \(the run was made on other items\)")
    rep = run(parse_args(_vargs(dst, tmp_path / "v")))
    assert rep["exit_code"] == 1
    bad = {rd for rd in ("m1", "m2", "m3", "m1_pilot", "m2_pilot") if any(
        rd in p and "the run was made on other items" in p for p in rep["problems"])}
    assert bad == {"m1", "m2", "m3", "m1_pilot", "m2_pilot"}


def test_item_file_rules(d17, loaded):
    s = loaded["summaries"]["m2_pilot"]
    have = item_files_sha256([d17["info"]["items"][0]])
    files = {"sha256": have, "file_of_item": {i: "eval_items.csv" for i in loaded["items"]["item_id"]}}
    items_used = loaded["rows"].loc[loaded["rows"]["_run_dir"] == "m2_pilot", "item_id"].unique()
    assert item_file_problems(s, files, items_used)[1] == []
    assert "not checked" in item_file_problems(s, None, items_used)[0]
    assert "is None" in item_file_problems({**s, "item_files_sha256": None}, files, items_used)[1][0]
    p = item_file_problems({**s, "item_files_sha256": {"other.csv": "0" * 64}}, files, items_used)[1]
    assert any("not among the analysed item files" in x for x in p) and any("does not name" in x for x in p)
    rc = {**s["_run_config"], "item_files_sha256": {"eval_items.csv": "1" * 64}}
    assert any("run_config.json item_files_sha256" in x
               for x in item_file_problems({**s, "_run_config": rc}, files, items_used)[1])


def test_item_files_of_the_real_pilots():
    """The real pilot summaries (read only) name the real item file with its sha256 now."""
    have = item_files_sha256([REAL_ITEMS])
    for name in ("medgemma_4b_pilot", "qwen3_vl_8b_pilot"):
        s = read_run_summary(REAL_RUNS / name)
        assert item_file_problems(s, {"sha256": have, "file_of_item": {}}, [])[1] == [], name
        assert item_file_problems(s, {"sha256": {"eval_items.csv": "0" * 64}, "file_of_item": {}}, [])[1]


# ============================================================================================ design-handled failures
@pytest.fixture(scope="module")
def fpdata(tmp_path_factory):
    """Synthetic runs with an fp16_control folder of its own (as the runner writes it) and added datasets."""
    d = tmp_path_factory.mktemp("fp16_data")
    info = write_dataset(d, specs=[ModelSpec("m1"), ModelSpec("m2"), ModelSpec("syn4_equiv")], n_images=40,
                         n_answerable=400, n_unanswerable=80, with_added=True)
    src = d / "runs" / "syn4_equiv"
    raw = pd.read_csv(src / "raw_predictions.csv", dtype=RAW_DTYPES, keep_default_na=False)
    fp = raw["run_mode"] == "fp16_control"
    new = d / "runs" / "syn4_equiv_fp16_control"
    new.mkdir()
    raw[fp].to_csv(new / "raw_predictions.csv", index=False, encoding="utf-8")
    raw[~fp].to_csv(src / "raw_predictions.csv", index=False, encoding="utf-8")
    pd.DataFrame(columns=["item_id", "condition", "reason", "run_mode", "model_key"]).to_csv(
        new / "skips.csv", index=False, encoding="utf-8")
    pd.DataFrame(columns=EXCLUDED_HEADER).to_csv(new / "excluded.csv", index=False, encoding="utf-8")
    s = _read_json(src / "summary.json")
    s["run_modes"] = sorted(set(s["run_modes"]) - {"fp16_control"})
    _write_json(src / "summary.json", s)
    _write_json(new / "summary.json", {
        "status": "complete", "run_mode": "fp16_control", "model_key": "syn4_equiv", "checks_decided": True,
        "check_failures": [], "check_failures_stopping": [], "dropped_model_datasets": {}, **summary_d16_fields(),
        "gates": {"bundle_content_id": "synthetic000000"},
        "item_files_sha256": item_files_sha256([info["items"][0]])})
    write_run_config(new, "fp16_control", "syn4_equiv", _sha(d / "study_config.json"), item_files=[info["items"][0]])
    return d, info


def _fp_vargs(d, info, out):
    return ["--runs", str(d / "runs"), "--items", *info["items"], "--config", str(d / "study_config.json"),
            "--prep-summary", str(d / "prep_summary.json"), "--out", str(out), "--validate-only", "--synthetic"]


def _fp_copy(fpdata, tmp_path):
    src, info = fpdata
    dst = tmp_path / "data"
    shutil.copytree(src, dst)
    return dst, {**info, "items": [str(dst / "items" / Path(p).name) for p in info["items"]]}


def test_validate_only_passes_on_clean_runs_with_an_fp16_folder(fpdata, tmp_path):
    d, info = fpdata
    rep = run(parse_args(_fp_vargs(d, info, tmp_path / "v")))
    assert rep["exit_code"] == 0 and rep["problems"] == [] and rep["design_handled_failures"] == []
    assert rep["fp16_control"]["syn4_equiv"]["valid"] is True


@pytest.mark.parametrize("kind", ["rows", "d16", "added"])
def test_design_handled_failures_give_exit_code_2(fpdata, tmp_path, kind):
    dst, info = _fp_copy(fpdata, tmp_path)
    if kind == "rows":     # 10 fp16_control rows missing: the 16-bit comparison only
        f = dst / "runs" / "syn4_equiv_fp16_control" / "raw_predictions.csv"
        raw = pd.read_csv(f, dtype=RAW_DTYPES, keep_default_na=False)
        raw.iloc[10:].to_csv(f, index=False, encoding="utf-8")
        want = ["fp16_control syn4_equiv: invalid", "neither predicted nor in skips.csv"]
    elif kind == "d16":    # the fp16_control summary without the D16 line: the 16-bit comparison only
        p = dst / "runs" / "syn4_equiv_fp16_control" / "summary.json"
        s = _read_json(p)
        s.pop("prompt_instruction_line")
        _write_json(p, s)
        want = ["fp16_control syn4_equiv: invalid", "records no prompt_instruction_line"]
    else:                  # 6 added-dataset rows of m1 missing: that model x dataset only (D7)
        f = dst / "runs" / "m1" / "raw_predictions.csv"
        raw = pd.read_csv(f, dtype=RAW_DTYPES, keep_default_na=False)
        sel = raw.index[(raw["run_mode"] == "main") & (raw["dataset"] == "worldmedqa_v")][:6]
        raw.drop(index=sel).to_csv(f, index=False, encoding="utf-8")
        want = ["added dataset worldmedqa_v of m1: left out of the added-dataset results (D7)"]
    out = tmp_path / "v"
    rep = run(parse_args(_fp_vargs(dst, info, out)))
    assert rep["problems"] == [] and rep["exit_code"] == 2 and rep["result"] == RESULT_DESIGN
    dh = " ".join(rep["design_handled_failures"])
    for w in want:
        assert w in dh, (w, dh)
    md = (out / REPORT_MD).read_text(encoding="utf-8")
    assert "every gate is passed or accepted" not in md and f"**Result: {RESULT_DESIGN}** (exit code 2)" in md
    assert "- none that stops the analysis; see the design-handled failures below" in md and want[0] in md
    assert json.loads((out / REPORT_JSON).read_text(encoding="utf-8"))["exit_code"] == 2
    assert main(_fp_vargs(dst, info, tmp_path / "v2")) == 2


# ============================================================================================ blind whitelist
NAMES = {"model": {"m1"}, "folder": {"m1", "m1_pilot"}, "run_mode": {"main", "pilot"}, "dataset": {"slake"},
         "condition": {"EN_EN", "ZH_ZH"}, "group": {"slake:EN_EN"}, "version": {"1.5.1"}, "decision": {"D17"},
         "item_file": {"eval_items.csv"}}


def test_whitelist_accepts_the_report_shapes():
    ok = {"pilot_gate": {"m1": {"decline_rate_pooled": 0.6, "gate_status": "passed", "run_dirs": ["m1_pilot"]}},
          "rows_by_run_mode": {"main": 10, "pilot": 2},
          "excluded_over_token_ceiling": {"by_run_mode": {"main": {"m1": {"by_dataset_condition": {
              "slake": {"EN_EN": 3}}}}}},
          "runner_versions": {"1.5.1": ["m1"]},
          "run_folders": {"m1": {"item_files_sha256": {"eval_items.csv": "0" * 64}}},
          "skips_run_mode_inferred": {"m1": {"run_mode": "main", "model_key": "m1", "rows": 2}},
          "problems": ["m1_pilot: pilot decline rate 0.026 outside [0.2, 0.95] (EN_EN and ZH_ZH pooled over 76 rows)",
                       "row checks: [('confidence != p of chosen', 3, [0.1])]"],
          "decisions": {"D17": {"id": "D17", "status": "confirmed by user decision", "date": "2026-11-11"}}}
    enforce_whitelist(ok, NAMES)


@pytest.mark.parametrize("bad", [
    {"pilot_gate": {"EN_EN": 0.05, "ZH_ZH": 0.0}},
    {"excluded_over_token_ceiling": {"by_run_mode": {"main": {"m1": {"by_dataset_condition": {
        "slake": {"EN_EN": 0.71}}}}}}},
    {"rows_by_run_mode": {"main": 0.5}},
    {"rows_by_run_mode": {"acc_EN_EN": 1}},
    {"runner_versions": {"acc_EN_EN": ["m1"]}},
    {"runner_versions": {"1.5.1": [0.7]}},
    {"run_folders": {"m9": {}}},
    {"skips_run_mode_inferred": {"m1": {"run_mode": "main", "model_key": "m1", "rows": 0.4}}},
    {"run_folders": {"m1": {"item_files_sha256": {"eval_items.csv": 0.81}}}},
    {"problems": ["m1 pilot: decline rate EN_EN 0.050, ZH_ZH 0.000"]},
    {"problems": ["m1: confidence 0.81 vs correct 0.62 in ZH_ZH"]},
    {"problems": ["outside mass EN_EN minus ZH_ZH 0.1"]},
    {"design_handled_failures": ["the difference is 0.1"]},
    {"problems": ["pooled\nm1 decline rate ZH_ZH 0.0"]},
])
def test_whitelist_refuses_gap_probes(bad):
    with pytest.raises(ValueError, match="outside the blind whitelist"):
        enforce_whitelist(bad, NAMES)


def test_forbidden_text_lines():
    assert forbidden_text("pilot: decline rate 0.0263 (EN_EN and ZH_ZH pooled, 76 rows) outside [0.2, 0.95]") is None
    assert forbidden_text("decline rate 0.05 in EN_EN") == "decline rate"
    assert forbidden_text("('correct != (chosen == gold_letter)', 2, [])") is None
    assert forbidden_text("incorrect answers 4") == "incorrect"


def test_nothing_is_written_when_the_markdown_would_leak(d17, tmp_path, monkeypatch):
    monkeypatch.setattr(validate_only, "render_md", lambda r: "# report\n- m1 accuracy 0.8\n")
    out = tmp_path / "v"
    with pytest.raises(ValueError, match="Markdown report names a hypothesis quantity.*nothing is written"):
        run(parse_args(_vargs(d17["dir"], out)))
    assert list(out.iterdir()) == []
