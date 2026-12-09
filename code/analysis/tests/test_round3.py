"""Phase 5 round 3 (2026-11-10, before any model output): the analysis decides the gates the runner decides.

1. A4a spelling per model x dataset x condition of the main rows (mean alt_letter_mass not above mean letter_mass, as
   vqa_runner/checks.py spelling_failures): a SLAKE failure stops the analysis; an added-dataset failure leaves
   that model x dataset out (D7). alt_letter_mass is a required raw column; an empty value = no other spelling.
2. Every run folder's summary.json: status complete and no stopping check failure, else the analysis stops; the
   runner's D7 drops (dropped_model_datasets) are left out of the added-dataset results.
"""
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analysis.config import load_study_config
from analysis.loading import load_items, load_run_summaries, load_runs, parse_alt_letter_mass
from analysis.run_analysis import parse_args, run
from analysis.synthetic import ModelSpec, write_dataset
from analysis.validate import SYNTHETIC_LAYOUT, check_rows, check_run_summaries, instrument_gates

B_TEST = 300
RAW_DTYPES = {"item_id": str, "chosen": str, "gold_letter": str, "twin_id": str, "top5_tokens": str}
ADDED = ("worldmedqa_v", "woundcarevqa")   # the added datasets of the synthetic data


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    d = tmp_path_factory.mktemp("round3_base")
    info = write_dataset(d, specs=[ModelSpec("m1"), ModelSpec("m2"), ModelSpec("m3")], n_images=40,
                         n_answerable=400, n_unanswerable=80, with_added=True)
    return d, info


@pytest.fixture(scope="module")
def small(tmp_path_factory):
    d = tmp_path_factory.mktemp("round3_small")
    info = write_dataset(d, specs=[ModelSpec("m1"), ModelSpec("m2")], n_images=40, n_answerable=400,
                         n_unanswerable=80, with_added=True)
    items = load_items(info["items"])
    raw, skips, excluded, _, _ = load_runs(info["runs"])
    # the synthetic layout (one folder holding several run modes) is accepted only as run_analysis.py --synthetic
    settings = {**load_study_config(info["config"]), SYNTHETIC_LAYOUT: True}
    return {"info": info, "items": items, "skips": skips, "excluded": excluded, "rows": check_rows(raw, items),
            "settings": settings, "summaries": load_run_summaries(info["runs"])}


def _copy(base, tmp_path):
    src, _ = base
    dst = tmp_path / "data"
    shutil.copytree(src, dst)
    return dst, [str(dst / "items" / "eval_items.csv"), str(dst / "items" / "eval_items_added.csv")]


def _run(dst, items, out):
    return run(parse_args(["--runs", str(dst / "runs"), "--items", *items, "--config", str(dst / "study_config.json"),
                           "--out", str(out), "--resamples", str(B_TEST), "--synthetic", "--skip-mixed"]))


def _read_raw(run_dir):
    return pd.read_csv(run_dir / "raw_predictions.csv", dtype=RAW_DTYPES, keep_default_na=False)


def _set_alt(run_dir, mask_fn, factor):
    """alt_letter_mass = factor x letter_mass on the selected rows, nothing else changed."""
    raw = _read_raw(run_dir)
    sel = mask_fn(raw)
    lm = pd.to_numeric(raw["letter_mass"])
    raw["alt_letter_mass"] = raw["alt_letter_mass"].astype(str)
    raw.loc[sel, "alt_letter_mass"] = (lm[sel] * factor).map(repr)
    raw.to_csv(run_dir / "raw_predictions.csv", index=False, encoding="utf-8")
    return int(sel.sum())


def _move_mass_to_other_spelling(run_dir, mask_fn, frac):
    """A consistent A4a failure as a real model would show it: the share frac of each selected row's letter mass
    moves to the other spelling (raw letter probabilities scaled by 1 - frac, outside mass = 1 - letter mass,
    alt_letter_mass = the moved mass; renormalised probabilities, choice, ties and confidence unchanged)."""
    raw = _read_raw(run_dir)
    sel = mask_fn(raw)
    keep = 1.0 - frac
    lm = pd.to_numeric(raw["letter_mass"])
    for col in ("p_raw_A", "p_raw_B", "p_raw_C", "p_raw_D"):
        v = pd.to_numeric(raw[col])
        raw[col] = raw[col].astype(str)
        raw.loc[sel, col] = (v[sel] * keep).map(repr)
    new_lm = lm[sel] * keep
    raw["letter_mass"] = raw["letter_mass"].astype(str)
    raw["outside_mass"] = raw["outside_mass"].astype(str)
    raw["alt_letter_mass"] = raw["alt_letter_mass"].astype(str)
    raw.loc[sel, "letter_mass"] = new_lm.map(repr)
    raw.loc[sel, "outside_mass"] = (1.0 - new_lm).map(repr)
    raw.loc[sel, "alt_letter_mass"] = (lm[sel] * frac).map(repr)
    raw.loc[sel, "top5_tokens"] = [json.dumps([{**e, "p": e["p"] * keep} for e in json.loads(t)])
                                   for t in raw.loc[sel, "top5_tokens"]]
    raw.to_csv(run_dir / "raw_predictions.csv", index=False, encoding="utf-8")
    return int(sel.sum())


def _edit_summary(run_dir, **changes):
    p = run_dir / "summary.json"
    s = json.loads(p.read_text(encoding="utf-8"))
    s.update(changes)
    p.write_text(json.dumps(s), encoding="utf-8")


def _gate_rows(S, mk, ds):
    return [f["gate"] for f in S["instrument"]["added_invalid"].get(mk, {}).get(ds, [])]


# ============================================================================================ 1. A4a
def test_valid_synthetic_runs_pass_a4a_and_the_summaries(small):
    rep = instrument_gates(small["rows"], small["skips"], small["items"], small["settings"], small["excluded"],
                           run_summaries=small["summaries"])
    pc = rep["models"]["m1"]["per_condition"]["EN_EN"]
    assert pc["alt_spelling_mass_mean"] == pytest.approx(0.5 * pc["outside_mass_mean"])
    assert pc["alt_spelling_mass_mean"] < pc["letter_mass_mean"]
    assert pc["alt_spelling_rows"] == pc["rows"]
    assert rep["added_invalid"] == {}
    assert set(rep["run_summaries"]) == {"m1", "m2"}
    assert all(v["status"] == "complete" for v in rep["run_summaries"].values())


def test_a4a_on_added_datasets_drops_only_that_model_and_dataset_and_on_slake_stops(base, tmp_path):
    """60% of the letter mass of every added-dataset row of m1 moves to the other spelling. The runner fails A4a in
    each of those groups (and, as always when A4a fails, the outside-mass share) and drops m1 x each added dataset
    (D7); the analysis must do the same, keep m1's SLAKE analysis and the other models' added results. Then the same
    on SLAKE ZH_ZH stops the analysis."""
    dst, items = _copy(base, tmp_path)
    n = _move_mass_to_other_spelling(dst / "runs" / "m1",
                                     lambda r: (r["run_mode"] == "main") & r["dataset"].isin(ADDED), 0.6)
    assert n > 0
    S = _run(dst, items, tmp_path / "out")
    inv = S["instrument"]["added_invalid"]
    assert set(inv) == {"m1"} and set(inv["m1"]) == set(ADDED)
    for ds in ADDED:
        gates = _gate_rows(S, "m1", ds)
        assert any(g.startswith("A4a spelling") for g in gates), gates
        a4a = [g for g in gates if g.startswith("A4a spelling")]
        groups = [k for k in S["instrument"]["models"]["m1"]["added_per_condition"] if k.startswith(ds + ":")]
        assert len(a4a) == len(groups) > 0     # every condition group of the dataset fails A4a
    assert sorted(S["added"]["invalid_runs_left_out"]) == sorted(ADDED)
    assert all(v == ["m1"] for v in S["added"]["invalid_runs_left_out"].values())
    for ds, d in S["added"]["datasets"].items():
        for pair, per in d["pairs"].items():
            assert per["m1"]["status"].startswith("invalid run"), (ds, pair)
            assert "n" in per["m2"] and "n" in per["m3"]
    assert "H1b" in S["per_model"]["m1"] and S["meta"]["models"] == ["m1", "m2", "m3"]
    rep = (tmp_path / "out" / "analysis_report.md").read_text(encoding="utf-8")
    assert "A4a spelling" in rep
    # A4a on a SLAKE group: the run is invalid, the analysis stops
    _move_mass_to_other_spelling(dst / "runs" / "m1", lambda r: (r["run_mode"] == "main") & (r["dataset"] == "slake")
                                 & (r["condition"] == "ZH_ZH"), 0.6)
    with pytest.raises(RuntimeError, match=r"instrument gates failed.*'m1', 'slake', 'A4a spelling"):
        _run(dst, items, tmp_path / "out2")


def test_impossible_other_spelling_mass_is_refused(base, tmp_path):
    """The literal case of the round-3 finding, alt_letter_mass = 2 x letter_mass with the letter mass unchanged,
    cannot come from one distribution: above 1 it is refused when loading; above the outside mass (the other
    spelling's tokens are outside the frozen letters) the row check refuses it."""
    dst, items = _copy(base, tmp_path)
    _set_alt(dst / "runs" / "m1", lambda r: (r["run_mode"] == "main") & r["dataset"].isin(ADDED), 2.0)
    with pytest.raises(ValueError, match=r"alt_letter_mass has \d+ values outside \[0, 1\]"):
        _run(dst, items, tmp_path / "out")
    _set_alt(dst / "runs" / "m1", lambda r: (r["run_mode"] == "main") & r["dataset"].isin(ADDED), 0.5)
    with pytest.raises(RuntimeError, match="alt_letter_mass above outside_mass"):
        _run(dst, items, tmp_path / "out")


def test_a4a_boundary_and_empty_values_follow_the_runner(small):
    """The runner fails a group only when the other spelling's mean is ABOVE the frozen one (equal passes) and
    leaves empty values out of the mean; a group with no value is not decided (no other spelling)."""
    rows = small["rows"].copy()
    g = (rows["model_key"] == "m1") & (rows["run_mode"] == "main") & (rows["dataset"] == "slake") & \
        (rows["condition"] == "EN_ZH")
    lm_mean = rows.loc[g, "letter_mass"].mean()
    rows.loc[g, "alt_letter_mass"] = rows.loc[g, "letter_mass"]    # equal means: passes
    rep = instrument_gates(rows, small["skips"], small["items"], small["settings"], small["excluded"])
    assert rep["models"]["m1"]["per_condition"]["EN_ZH"]["alt_spelling_mass_mean"] == pytest.approx(lm_mean)
    rows.loc[g, "alt_letter_mass"] = rows.loc[g, "letter_mass"] * 1.001   # just above: fails
    with pytest.raises(RuntimeError, match="A4a spelling"):
        instrument_gates(rows, small["skips"], small["items"], small["settings"], small["excluded"])
    # empty values are left out of the mean: one row far above, the rest empty -> fails on that row alone
    rows.loc[g, "alt_letter_mass"] = np.nan
    first = rows.index[g][0]
    rows.loc[first, "alt_letter_mass"] = 0.999
    with pytest.raises(RuntimeError, match="A4a spelling"):
        instrument_gates(rows, small["skips"], small["items"], small["settings"], small["excluded"])
    rows.loc[g, "alt_letter_mass"] = np.nan                        # no other spelling at all: not decided
    rep = instrument_gates(rows, small["skips"], small["items"], small["settings"], small["excluded"])
    pc = rep["models"]["m1"]["per_condition"]["EN_ZH"]
    assert pc["alt_spelling_mass_mean"] is None and pc["alt_spelling_rows"] == 0


def test_a4a_on_one_added_group_goes_to_added_invalid_without_raising(small):
    rows = small["rows"].copy()
    g = (rows["model_key"] == "m2") & (rows["run_mode"] == "main") & (rows["dataset"] == "worldmedqa_v") & \
        (rows["condition"] == "PT_PT")
    assert g.sum() > 0
    rows.loc[g, "alt_letter_mass"] = rows.loc[g, "letter_mass"] * 1.5   # the A4a rule alone (rows already checked)
    rep = instrument_gates(rows, small["skips"], small["items"], small["settings"], small["excluded"])
    assert list(rep["added_invalid"]) == ["m2"] and list(rep["added_invalid"]["m2"]) == ["worldmedqa_v"]
    gates = rep["added_invalid"]["m2"]["worldmedqa_v"]
    assert len(gates) == 1 and gates[0]["gate"].startswith("A4a spelling") and "PT_PT" in gates[0]["gate"]


def test_alt_letter_mass_is_required_and_checked(small, tmp_path):
    src = Path(small["info"]["runs"]) / "m1"
    dst = tmp_path / "runs" / "m1"
    shutil.copytree(src, dst)
    raw = _read_raw(dst)
    raw.drop(columns=["alt_letter_mass"]).to_csv(dst / "raw_predictions.csv", index=False, encoding="utf-8")
    with pytest.raises(ValueError, match="alt_letter_mass"):
        load_runs(tmp_path / "runs")
    with pytest.raises(ValueError, match=r"outside \[0, 1\]"):
        parse_alt_letter_mass(pd.Series(["0.1", "1.5", ""]))
    with pytest.raises(ValueError):
        parse_alt_letter_mass(pd.Series(["0.1", "abc"]))
    got = parse_alt_letter_mass(pd.Series(["0.1", "", " ", "0"]))
    assert got.iloc[0] == 0.1 and np.isnan(got.iloc[1]) and np.isnan(got.iloc[2]) and got.iloc[3] == 0.0
    with pytest.raises(ValueError, match="lack alt_letter_mass"):
        instrument_gates(small["rows"].drop(columns=["alt_letter_mass"]), small["skips"], small["items"],
                         small["settings"])


# ============================================================================================ 2. summary.json
def test_runner_d7_drop_in_summary_is_left_out_of_the_added_results(base, tmp_path):
    """The runner failed a check confined to WoundcareVQA for m2 and recorded the D7 drop in summary.json (a gate the
    analysis would not see in the rows, e.g. decided on the run's own groups): the analysis leaves m2 x woundcarevqa
    out and keeps everything else."""
    dst, items = _copy(base, tmp_path)
    fail = "woundcarevqa:ZH_ZH: tie share 0.0200 (3/150) > 0.01"
    _edit_summary(dst / "runs" / "m2", check_failures=[fail],
                  dropped_model_datasets={"woundcarevqa": {"model_key": "m2", "failures": [fail]}})
    S = _run(dst, items, tmp_path / "out")
    assert {m: sorted(v) for m, v in S["instrument"]["added_invalid"].items()} == {"m2": ["woundcarevqa"]}
    assert _gate_rows(S, "m2", "woundcarevqa") == [f"runner summary.json dropped_model_datasets: m2: {fail}"]
    assert S["added"]["invalid_runs_left_out"] == {"woundcarevqa": ["m2"]}
    wc = S["added"]["datasets"]["woundcarevqa"]["pairs"]["EN-ZH"]
    assert wc["m2"]["status"].startswith("invalid run") and "n" in wc["m1"] and "n" in wc["m3"]
    assert S["instrument"]["run_summaries"]["m2"]["dropped_model_datasets"] == ["woundcarevqa"]
    rep = (tmp_path / "out" / "analysis_report.md").read_text(encoding="utf-8")
    assert "runner D7 drops: m2: ['woundcarevqa']" in rep


@pytest.mark.parametrize("changes,match", [
    ({"status": "incomplete_time_budget"}, "not 'complete'"),
    ({"status": "incomplete"}, "not 'complete'"),
    ({"checks_decided": False}, "checks_decided"),
    ({"check_failures_stopping": ["slake:EN_EN: skip share 0.0300 > 0.01"]}, "check_failures_stopping is not empty"),
    ({"model_key": "m9"}, "model_key"),
    ({"run_modes": ["main"]}, "run mode"),
    ({"dropped_model_datasets": {"slake": {"model_key": "m1", "failures": ["x"]}}}, "names slake"),
    ({"dropped_model_datasets": {"jmmmu": {"model_key": "m2", "failures": ["x"]}}}, r"dropped_model_datasets\["),
    ({"dropped_model_datasets": {"jmmmu": {"model_key": "m1", "failures": []}}}, r"dropped_model_datasets\["),
])
def test_summary_states_that_stop_the_analysis(small, changes, match):
    summ = {k: dict(v) for k, v in small["summaries"].items()}
    summ["m1"].update(changes)
    with pytest.raises(RuntimeError, match=match):
        check_run_summaries(summ, small["rows"], small["settings"])
    with pytest.raises(RuntimeError, match=match):
        instrument_gates(small["rows"], small["skips"], small["items"], small["settings"], small["excluded"],
                         run_summaries=summ)


def test_missing_or_incomplete_summary_files_raise(small, tmp_path):
    summ = {k: v for k, v in small["summaries"].items() if k != "m2"}
    with pytest.raises(RuntimeError, match="no summary.json"):
        check_run_summaries(summ, small["rows"], small["settings"])
    src = Path(small["info"]["runs"]) / "m1"
    dst = tmp_path / "runs" / "m1"
    shutil.copytree(src, dst)
    (dst / "summary.json").unlink()
    with pytest.raises(FileNotFoundError, match="summary.json"):
        load_run_summaries(tmp_path / "runs")
    (dst / "summary.json").write_text(json.dumps({"rows": 1, "skips": 0}), encoding="utf-8")
    with pytest.raises(ValueError, match="lacks the fields"):
        load_run_summaries(tmp_path / "runs")


def test_a_stopped_slake_run_in_runs_is_not_analysed(base, tmp_path):
    """A SLAKE run that the runner stopped (check_failures_stopping) and the user unzipped into runs/ anyway: the
    analysis stops before any statistic; --models can leave that model out as a reduced design."""
    dst, items = _copy(base, tmp_path)
    _edit_summary(dst / "runs" / "m3", check_failures_stopping=["slake:ZH_ZH: tie share 0.0300 (9/300) > 0.01"])
    with pytest.raises(RuntimeError, match=r"run summaries.*m3.*check_failures_stopping"):
        _run(dst, items, tmp_path / "out")
    S = run(parse_args(["--runs", str(dst / "runs"), "--items", *items, "--config", str(dst / "study_config.json"),
                        "--out", str(tmp_path / "out_reduced"), "--resamples", str(B_TEST), "--synthetic",
                        "--skip-mixed", "--models", "m1", "m2"]))
    assert S["meta"]["models"] == ["m1", "m2"]
    assert set(S["instrument"]["run_summaries"]) == {"m1", "m2"}
