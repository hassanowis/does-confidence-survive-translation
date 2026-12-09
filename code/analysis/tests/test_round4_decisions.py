"""Decisions of 2026-11-10 (after the pairing counts, before any model output) and the fp16_control gates.

D12 (user decision): the failed pairing gate min_clean_closed_pairs is accepted; the analysis reads the prep summary,
    checks the gate-acceptance contract (the failed gate keeps status failed and its values and names a decision of
    study_config.json with status exactly 'confirmed by user decision', else the build is a development build), reports
    it, puts the strict_image result next to every primary result and states the power for the real n and J.
D13 (user decision): H3 is descriptive only (intervals, MDE; no p-value, no verdict, no Holm family), read from the
    config; the main-set masked items and the silhouette_cue subset are reported separately.
D14 (orchestrator decision): the pilot gate uses all masked twins (main set, silhouette_cue and flagged).
fp16_control: the instrument gates of the main runs are decided on the 16-bit rows; a failure invalidates the 16-bit
    comparison only.
"""
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analysis.config import dev_config, find_decisions, load_study_config
from analysis.hypotheses import families
from analysis.loading import load_items, load_run_summaries, load_runs
from analysis.power import mde
from analysis.prep_gates import read_prep_gates
from analysis.run_analysis import parse_args, run
from analysis.stats_core import ImageBootstrap, boot_ci
from analysis.synthetic import (SYN_BUNDLE, ModelSpec, summary_d16_fields, write_dataset, write_prep_summary,
                                item_files_sha256, write_run_config)
from analysis.validate import SYNTHETIC_LAYOUT, check_rows, instrument_gates

B_TEST = 200
RAW_DTYPES = {"item_id": str, "chosen": str, "gold_letter": str, "twin_id": str, "top5_tokens": str}
FP = "syn4_equiv"   # the synthetic model with fp16_control rows (synthetic.write_dataset)


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    d = tmp_path_factory.mktemp("round4_data")
    info = write_dataset(d, specs=[ModelSpec("m1"), ModelSpec("m2"), ModelSpec(FP)], n_images=40,
                         n_answerable=400, n_unanswerable=80, with_added=False)
    return d, info


@pytest.fixture(scope="module")
def clean(data, tmp_path_factory):
    d, info = data
    out = tmp_path_factory.mktemp("round4_clean_out")
    S = _run_info(info, d, out)
    return S, out, info


@pytest.fixture(scope="module")
def checked(data):
    _, info = data
    items = load_items(info["items"])
    raw, skips, excluded, _, _ = load_runs(info["runs"])
    # the synthetic layout (one folder holding several run modes) is accepted only as run_analysis.py --synthetic
    return {"items": items, "skips": skips, "excluded": excluded, "rows": check_rows(raw, items),
            "settings": {**load_study_config(info["config"]), SYNTHETIC_LAYOUT: True},
            "summaries": load_run_summaries(info["runs"])}


def _run_info(info, d, out, extra=("--synthetic",), prep=None):
    args = ["--runs", str(Path(d) / "runs"), "--items", *info["items"], "--config", str(Path(d) / "study_config.json"),
            "--out", str(out), "--resamples", str(B_TEST), "--skip-mixed", *extra]
    if prep is not False:
        args += ["--prep-summary", str(prep or (Path(d) / "prep_summary.json"))]
    return run(parse_args(args))


def _copy(data, tmp_path):
    src, info = data
    dst = tmp_path / "data"
    shutil.copytree(src, dst)
    items = [str(dst / "items" / Path(p).name) for p in info["items"]]
    return dst, {**info, "items": items}


def _write_cfg(tmp_path, body):
    p = tmp_path / "c.json"
    p.write_text(json.dumps(body, ensure_ascii=False), encoding="utf-8")
    return p


def _decision(body, did):
    return next(d for d in body["user_decisions"] if d["id"] == did)


def _keys_anywhere(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield k
            yield from _keys_anywhere(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _keys_anywhere(v)


# ============================================================================================ config (D13, D14)
def test_dev_config_reads_d13_and_d14(tmp_path):
    s = load_study_config(_write_cfg(tmp_path, dev_config(1)))
    assert s["h3_mode"]["mode"] == "descriptive" and "h3_mode" in s["h3_mode"]["source"]
    assert s["pilot_rule"]["id"] == "D14" and "pilot_item_set" in s["pilot_rule"]["source"]
    assert s["decisions"]["D12"]["status"] == "confirmed by user decision"


@pytest.mark.parametrize("mutate,match", [
    (lambda b: b["user_decisions"].remove(_decision(b, "D13")), "no decision D13"),
    (lambda b: _decision(b, "D13")["values"].update(h3_mode="confirmatory"), "only the descriptive H3"),
    (lambda b: _decision(b, "D13").update(status="orchestrator decision"), "must be recorded as a user decision"),
    (lambda b: (_decision(b, "D13").pop("values"), _decision(b, "D13").update(topic="H3",
                                                                               what="H3 stays as planned")),
     "names no H3 mode"),
    (lambda b: b["user_decisions"].remove(_decision(b, "D14")), "no decision D14"),
    (lambda b: _decision(b, "D14").update(status="confirmed by user decision"), "orchestrator decision"),
    (lambda b: _decision(b, "D14")["values"].update(pilot_item_set="main-set masked twins only"),
     "all masked twins"),
    (lambda b: b.setdefault("orchestrator_decisions", []).append({**_decision(b, "D14"), "why": "other"}),
     "recorded 2 times in .* with different content"),
])
def test_decision_records_that_raise(tmp_path, mutate, match):
    body = dev_config(1)
    mutate(body)
    with pytest.raises(ValueError, match=match):
        load_study_config(_write_cfg(tmp_path, body))


def test_decision_text_fallback_and_other_lists(tmp_path):
    body = dev_config(1)
    d13 = _decision(body, "D13")
    d13.pop("values")
    d13["what"] = "H3 is DESCRIPTIVE only: n_U = 20 main-set masked items on 15 images"
    d14 = _decision(body, "D14")
    body["user_decisions"].remove(d14)
    d14.pop("values")
    d14["what"] = "the pilot decline-rate gate (0.20-0.95, two models) uses all 38 masked twins"
    body["orchestrator_decisions"] = [d14]       # recorded outside user_decisions: found as well
    s = load_study_config(_write_cfg(tmp_path, body))
    assert "text" in s["h3_mode"]["source"] and s["h3_mode"]["mode"] == "descriptive"
    assert s["pilot_rule"]["source"].startswith("orchestrator_decisions[0]")
    assert set(find_decisions(body, "x")) == {"D12", "D13", "D14", "D15", "D16"}


# ============================================================================================ D12 contract
def test_gate_acceptance_normal(data, checked):
    d, info = data
    rec = read_prep_gates(info["prep_summary"], info["items"][0], checked["settings"])
    assert rec["build"] == "normal" and rec["cleared_by"] == ["D12"] and rec["cleared_for_main_run"] is True
    g = rec["failed_gates"][0]
    assert g["gate"] == "min_clean_closed_pairs" and g["status"] == "FAILED" and g["accepted"]
    assert g["values"] == {"count": 466, "count_buildable": 454, "count_strict_image_subset": 371, "threshold": 500}
    assert [x["id"] for x in g["decisions"]] == ["D12"]


@pytest.mark.parametrize("kwargs,edit,expect", [
    ({"accepted_by": None}, None, "no accepted_by"),
    ({"accepted_by": "D99"}, None, "D99, which study_config.json does not record"),
    ({}, "d12_status", "not exactly 'confirmed by user decision'"),
])
def test_gate_acceptance_development(data, checked, tmp_path, kwargs, edit, expect):
    _, info = data
    p = write_prep_summary(tmp_path / "ps.json", info["items"][0], **kwargs)
    st = checked["settings"]
    if edit == "d12_status":
        st = {**st, "decisions": {**st["decisions"], "D12": {**st["decisions"]["D12"], "status": "user decision"}}}
    rec = read_prep_gates(p, info["items"][0], st)
    assert rec["build"] == "development" and expect in rec["build_reason"]
    assert not rec["failed_gates"][0]["accepted"] and rec["failed_gates"][0]["status"] == "FAILED"


@pytest.mark.parametrize("edit,match", [
    (lambda s: s["gates"]["min_clean_closed_pairs"].update(status="PASSED"), "keeps status 'failed'"),
    (lambda s: s.update(cleared_for_main_run=False), "cleared_for_main_run"),
    (lambda s: s.update(cleared_by=[]), "cleared_for_main_run"),
    (lambda s: s.pop("gates"), "holds no entry"),
    (lambda s: s["bundle"].update(sha256_eval_items="0" * 64), "do not belong to these items"),
    (lambda s: s.pop("bundle"), "sha256_eval_items"),
])
def test_gate_acceptance_contract_breaks_raise(data, checked, tmp_path, edit, match):
    _, info = data
    s = json.loads(Path(info["prep_summary"]).read_text(encoding="utf-8"))
    edit(s)
    p = tmp_path / "ps.json"
    p.write_text(json.dumps(s), encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        read_prep_gates(p, info["items"][0], checked["settings"])


def test_non_synthetic_runs_need_a_normal_build(data, tmp_path):
    d, info = data
    with pytest.raises(ValueError, match="--prep-summary"):
        _run_info(info, d, tmp_path / "o1", extra=(), prep=False)
    dev = write_prep_summary(tmp_path / "dev.json", info["items"][0], accepted_by=None)
    with pytest.raises(RuntimeError, match="development build"):
        _run_info(info, d, tmp_path / "o2", extra=(), prep=dev)
    # a synthetic run on a development summary goes on and says so
    S = _run_info(info, d, tmp_path / "o3", prep=dev)
    assert S["design_deviation_D12"]["prep_gates"]["build"] == "development"
    rep = (tmp_path / "o3" / "analysis_report.md").read_text(encoding="utf-8")
    assert "DEVELOPMENT BUILD" in rep and "**not accepted**" in rep


def test_d12_reported_with_strict_next_to_every_primary_result(clean):
    S, out, info = clean
    rep = (out / "analysis_report.md").read_text(encoding="utf-8")
    assert "## Design deviation: failed pairing gate, accepted by user decision D12" in rep
    assert "count = 466" in rep and "threshold = 500" in rep and "count_strict_image_subset = 371" in rep
    assert "accepted by **D12**" in rep and "Build: **normal**" in rep and "DEVIATING FROM THE DESIGN" in rep
    assert "## Power for the real n and J (recomputed, user decision D12)" in rep
    models = S["meta"]["models"]
    for hyp in ("H1a", "H1b", "H1c", "H2a", "H2b", "H4"):
        assert f"| {hyp}, strict_image (sensitivity) |" in rep
    # one strict_image line under each primary result of each model (H1a, H1b, H1c, H2a, H2b, H4)
    assert rep.count("  - strict_image") + rep.count("strict_image:") >= 6 * len(models)
    stats = json.loads((out / "statistics.json").read_text(encoding="utf-8"))
    d12 = stats["design_deviation_D12"]
    assert d12["prep_gates"]["failed_gates"][0]["values"]["count"] == 466
    for m in models:
        side = d12["primary_results_with_strict_image"][m]
        for test in ("H1a", "H1b", "H1c", "H2a", "H2b", "H4"):
            assert side[test]["main"] is not None and side[test]["strict_image"] is not None
        assert side["H1a"]["main"]["estimate"] == pytest.approx(S["per_model"][m]["H1a"]["difference"])
        st = S["strict_image_sensitivity"]["per_model"][m]
        assert side["H1a"]["strict_image"]["estimate"] == pytest.approx(st["H1a"]["difference"])
        pw = d12["power_recomputed_for_real_n_and_J"][m]
        assert pw["main"]["n"] == S["per_model"][m]["H1a"]["n"] and pw["strict_image"]["n"] == st["n_h1"]
        a = str(S["meta"]["settings"]["alpha"])
        exp = mde(0.158, 3080, 280, 0.1, 0.05)["mde"]
        assert pw["design_plan"]["H1a_H1b"][a]["mde"] == pytest.approx(exp)
    tex = (out / "tables" / "hypotheses_assessment.tex").read_text(encoding="utf-8")
    assert "Strict-image subset" in tex and "sec:res-deviations" in tex and "---" not in tex  # no id (v7-6)


# ============================================================================================ D13 (H3 descriptive)
def test_h3_is_in_no_holm_family_and_has_no_p_value(clean):
    S, out, info = clean
    assert "H3" not in S["families"]["holm"]
    assert "H3" not in (S["strict_image_sensitivity"]["families"] or {}).get("holm", {})
    for m in S["meta"]["models"]:
        for key in ("H3", "H3_silhouette_cue"):
            r = S["per_model"][m][key]
            keys = set(_keys_anywhere(r))
            assert not {k for k in keys if k == "p" or k.startswith("p_") or "mcnemar" in k}, (m, key, keys)
            assert r["decline_EN_ci95"] and r["decline_ZH_ci95"] and r["ci95_boot"]
            assert r["mde"]["planning_values"]["mde"] > 0
        v = S["verdicts"][m]
        assert v["H3"]["decision"] == "not tested" and v["H3"]["verdict"].startswith("descriptive only")
        assert v["H3_silhouette_cue"]["decision"] == "not tested"
        assert S["per_model"][m]["sensitivity"]["H1"]["image_vs_item"]["H3"]["note"].startswith("not computed")
    with pytest.raises(ValueError, match="D13"):
        families({}, {}, [], {"alpha": 0.05, "equivalence_margin": 0.05},
                 include=("H1a", "H1b", "H3"))


def test_h3_subsets_values_and_shared_resamples(clean):
    """The main-set masked items and the silhouette_cue subset are separate; the difference matches the raw rows; the
    interval uses the shared whole-image draws (same seed, same resamples); the MDE is the design formula."""
    S, out, info = clean
    items = load_items(info["items"])
    sl = items[items["dataset"] == "slake"]
    un = sl[sl["kind"] == "unanswerable"]
    main_ids = set(un.loc[un["in_main_set"], "item_id"])
    sil_ids = set(un.loc[un["silhouette_cue"], "item_id"])
    assert main_ids and sil_ids and not (main_ids & sil_ids)
    seed = S["meta"]["seed"]
    boot = ImageBootstrap(sorted(sl["unit"].unique()), B_TEST, seed)
    for m in S["meta"]["models"]:
        raw = pd.read_csv(Path(info["runs"]) / m / "raw_predictions.csv", dtype=RAW_DTYPES, keep_default_na=False)
        raw = raw[(raw["run_mode"] == "main") & raw["condition"].isin(["EN_EN", "ZH_ZH"])]
        for key, ids in (("H3", main_ids), ("H3_silhouette_cue", sil_ids)):
            r = S["per_model"][m][key]
            w = raw[raw["item_id"].isin(ids)].pivot(index="item_id", columns="condition", values="declined").dropna()
            assert r["n"] == len(w)
            diff = (w["ZH_ZH"] - w["EN_EN"]).astype(float)
            assert r["difference"] == pytest.approx(diff.mean(), abs=1e-12)
            units = items.set_index("item_id").loc[w.index, "unit"]
            uidx = boot.unit_index(units)
            present = boot.subset_present(uidx)
            bd = boot.ratio_means(uidx, diff.to_numpy(), resamples=present)[:, 0]
            assert r["ci95_boot"] == pytest.approx(boot_ci(bd), abs=1e-12)
            J = units.nunique()
            assert r["mde"]["planning_values"]["mde"] == pytest.approx(mde(0.158, len(w), J, 0.1, 0.05)["mde"])
            assert r["mde"]["design_plan"]["mde"] == pytest.approx(mde(0.158, 500, 280, 0.1, 0.05)["mde"])


def test_h3_report_and_tables_are_descriptive(clean):
    S, out, info = clean
    rep = (out / "analysis_report.md").read_text(encoding="utf-8")
    assert "## H3 (RQ3): descriptive only (user decision D13)" in rep
    assert "| H3 | descriptive only (user decision D13): no verdict" in rep
    assert "| H3, silhouette_cue subset | descriptive only" in rep
    assert "H3 (descriptive only, D13; no p-value)" in rep
    rq3 = (out / "tables" / "rq3.tex").read_text(encoding="utf-8")
    assert "descriptive only" in rq3 and "MDE" in rq3 and "McNemar" not in rq3 and "Silhouette cue" in rq3
    tex = (out / "tables" / "hypotheses_assessment.tex").read_text(encoding="utf-8")
    assert "Descriptive only" in tex and "D13" not in tex and "not tested" in tex  # no id in tables (v7-6)
    stats = json.loads((out / "statistics.json").read_text(encoding="utf-8"))
    assert stats["meta"]["holm_families_hold"] == ["H1a", "H1b", "H1c", "H2", "H4"]
    assert stats["meta"]["h3_mode"]["mode"] == "descriptive"


def test_h3_mode_must_be_descriptive_in_the_pipeline(data, tmp_path):
    dst, info = _copy(data, tmp_path)
    cfg = json.loads((dst / "study_config.json").read_text(encoding="utf-8"))
    cfg["user_decisions"] = [d for d in cfg["user_decisions"] if d["id"] != "D13"]
    (dst / "study_config.json").write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError, match="no decision D13"):
        _run_info(info, dst, tmp_path / "out")


# ============================================================================================ D14 (pilot item set)
def test_pilot_uses_all_masked_twins(checked):
    rep = instrument_gates(checked["rows"], checked["skips"], checked["items"], checked["settings"],
                           checked["excluded"], run_summaries=checked["summaries"])
    it = checked["items"]
    un = it[(it["dataset"] == "slake") & (it["kind"] == "unanswerable")]
    pr = rep["pilot_rule"]
    assert pr["id"] == "D14" and pr["n_masked_twins"] == len(un) and pr["expected_keys_per_model"] == 2 * len(un)
    assert sum(pr["masked_twins_by_subset"].values()) == len(un)
    assert pr["masked_twins_by_subset"]["silhouette_cue"] == int(un["silhouette_cue"].sum()) > 0
    assert pr["masked_twins_by_subset"]["main_set"] == int(un["in_main_set"].sum())
    for mk, v in rep["pilot"].items():
        assert v["n_items"] == len(un) and v["n_rows"] == 2 * len(un)
        assert set(v["per_subset_descriptive"]) <= {"main_set", "silhouette_cue", "flagged"}
        assert sum(x["rows"] for x in v["per_subset_descriptive"].values()) == v["n_rows"]


def test_pilot_missing_a_silhouette_twin_fails(checked):
    rows = checked["rows"]
    it = checked["items"]
    sil = it.loc[it["silhouette_cue"], "item_id"].iloc[0]
    drop = rows.index[(rows["run_mode"] == "pilot") & (rows["item_id"] == sil) & (rows["model_key"] == "m1")]
    assert len(drop) == 2
    with pytest.raises(RuntimeError, match="D14: the pilot does not cover all"):
        instrument_gates(rows.drop(index=drop), checked["skips"], it, checked["settings"], checked["excluded"])


def test_pilot_rows_in_other_conditions_fail(checked):
    rows = checked["rows"].copy()
    i = rows.index[(rows["run_mode"] == "pilot") & (rows["condition"] == "EN_EN")][0]
    rows.loc[i, "condition"] = "EN_ZH"
    with pytest.raises(RuntimeError, match="conditions other than"):
        instrument_gates(rows, checked["skips"], checked["items"], checked["settings"], checked["excluded"])


def test_pilot_rule_must_be_in_the_settings(checked):
    st = {k: v for k, v in checked["settings"].items() if k != "pilot_rule"}
    with pytest.raises(ValueError, match="pilot rule D14"):
        instrument_gates(checked["rows"], checked["skips"], checked["items"], st, checked["excluded"])


# ============================================================================================ fp16_control gates
def _read_raw(p):
    return pd.read_csv(p, dtype=RAW_DTYPES, keep_default_na=False)


def _move_mass_to_other_spelling(raw, sel, frac):
    """A consistent A4a (and outside-mass) failure: the share frac of each selected row's letter mass moves to the
    other spelling; renormalised probabilities, choice, ties and confidence unchanged."""
    keep = 1.0 - frac
    lm = pd.to_numeric(raw["letter_mass"])
    for col in ("p_raw_A", "p_raw_B", "p_raw_C", "p_raw_D"):
        v = pd.to_numeric(raw[col])
        raw[col] = raw[col].astype(str)
        raw.loc[sel, col] = (v[sel] * keep).map(repr)
    new_lm = lm[sel] * keep
    for col in ("letter_mass", "outside_mass", "alt_letter_mass"):
        raw[col] = raw[col].astype(str)
    raw.loc[sel, "letter_mass"] = new_lm.map(repr)
    raw.loc[sel, "outside_mass"] = (1.0 - new_lm).map(repr)
    raw.loc[sel, "alt_letter_mass"] = (lm[sel] * frac).map(repr)
    raw.loc[sel, "top5_tokens"] = [json.dumps([{**e, "p": e["p"] * keep} for e in json.loads(t)])
                                   for t in raw.loc[sel, "top5_tokens"]]
    return raw


def _split_fp16_folder(dst):
    """Move the fp16_control rows of FP into their own run folder, as the runner writes them (SPEC 5.3)."""
    src = dst / "runs" / FP
    raw = _read_raw(src / "raw_predictions.csv")
    fp = raw["run_mode"] == "fp16_control"
    new = dst / "runs" / f"{FP}_fp16_control"
    new.mkdir()
    raw[fp].to_csv(new / "raw_predictions.csv", index=False, encoding="utf-8")
    raw[~fp].to_csv(src / "raw_predictions.csv", index=False, encoding="utf-8")
    pd.DataFrame(columns=["item_id", "condition", "reason", "run_mode", "model_key"]).to_csv(
        new / "skips.csv", index=False, encoding="utf-8")
    shutil.copy(src / "excluded.csv", new / "excluded.csv")
    summ = json.loads((src / "summary.json").read_text(encoding="utf-8"))
    summ["run_modes"] = sorted(set(summ["run_modes"]) - {"fp16_control"})
    (src / "summary.json").write_text(json.dumps(summ), encoding="utf-8")
    (new / "summary.json").write_text(json.dumps({
        "status": "complete", "run_mode": "fp16_control", "model_key": FP, "checks_decided": True,
        "check_failures": [], "check_failures_stopping": [], "dropped_model_datasets": {},
        **summary_d16_fields(), "gates": {"bundle_content_id": SYN_BUNDLE},
        "item_files_sha256": item_files_sha256(sorted((dst / "items").glob("eval_items*.csv")))}), encoding="utf-8")
    # the runner writes run_config.json in every run folder (its study config hash: run provenance, 2026-11-13)
    sha = hashlib.sha256((dst / "study_config.json").read_bytes()).hexdigest()
    write_run_config(new, "fp16_control", FP, sha)
    return new


def test_fp16_gates_pass_on_valid_rows(clean):
    S, out, info = clean
    g = S["instrument"]["fp16_control"][FP]
    assert g["valid"] and g["failures"] == [] and set(g["gates"]["per_condition"]) == {"EN_EN", "ZH_ZH"}
    items = load_items(info["items"])
    n_ans = int(((items["dataset"] == "slake") & (items["kind"] == "answerable")).sum())
    assert g["gates"]["expected"] == 2 * n_ans
    assert S["fp16_control"]["valid"] and S["fp16_control"]["n_common"] > 0


@pytest.mark.parametrize("kind", ["a4a", "missing_rows"])
def test_failing_fp16_control_invalidates_only_the_16bit_comparison(data, clean, tmp_path, kind):
    S0 = clean[0]
    dst, info = _copy(data, tmp_path)
    f = dst / "runs" / FP / "raw_predictions.csv"
    raw = _read_raw(f)
    sel = (raw["run_mode"] == "fp16_control") & (raw["condition"] == "ZH_ZH")
    if kind == "a4a":
        raw = _move_mass_to_other_spelling(raw, sel, 0.6)
    else:
        raw = raw.drop(index=raw.index[sel][:7])
    raw.to_csv(f, index=False, encoding="utf-8")
    S = _run_info(info, dst, tmp_path / "out")
    g = S["instrument"]["fp16_control"][FP]
    assert not g["valid"]
    gates = [x["gate"] for x in g["failures"]]
    if kind == "a4a":
        assert any(x.startswith("A4a spelling") and "slake:ZH_ZH" in x for x in gates), gates
        assert any("outside-mass ceiling" in x for x in gates), gates
    else:
        assert any("neither predicted nor in skips.csv" in x for x in gates), gates
    assert S["fp16_control"]["valid"] is False and "changes_fp16_minus_nf4" not in S["fp16_control"]
    # the main results are those of the clean run
    for m in S0["meta"]["models"]:
        assert S["per_model"][m]["H1b"]["mean_d"] == S0["per_model"][m]["H1b"]["mean_d"]
        assert S["per_model"][m]["H1a"]["ci95_boot"] == S0["per_model"][m]["H1a"]["ci95_boot"]
        assert S["verdicts"][m]["H1b"] == S0["verdicts"][m]["H1b"]
    rep = (tmp_path / "out" / "analysis_report.md").read_text(encoding="utf-8")
    assert "FAILED its gates" in rep and "the main results are not affected" in rep
    sens = (tmp_path / "out" / "tables" / "sensitivity.tex").read_text(encoding="utf-8")
    assert "invalid: a gate failed" in sens


def test_fp16_in_its_own_folder_and_its_run_summary(data, clean, tmp_path):
    S0 = clean[0]
    dst, info = _copy(data, tmp_path)
    new = _split_fp16_folder(dst)
    S = _run_info(info, dst, tmp_path / "out")
    assert S["fp16_control"]["valid"]
    assert S["fp16_control"]["changes_fp16_minus_nf4"] == S0["fp16_control"]["changes_fp16_minus_nf4"]
    assert S["instrument"]["fp16_control"][FP]["gates"]["run_dirs"] == [new.name]
    # an fp16_control run that the runner stopped invalidates the 16-bit comparison only
    summ = json.loads((new / "summary.json").read_text(encoding="utf-8"))
    summ["check_failures_stopping"] = ["slake:ZH_ZH: tie share 0.0300 (9/300) > 0.01"]
    (new / "summary.json").write_text(json.dumps(summ), encoding="utf-8")
    S2 = _run_info(info, dst, tmp_path / "out2")
    g = S2["instrument"]["fp16_control"][FP]
    assert not g["valid"] and new.name in g["run_summary_problems"]
    assert S2["instrument"]["run_summaries"][new.name]["invalidates"].startswith("the 16-bit comparison only")
    assert S2["fp16_control"]["valid"] is False
    for m in S0["meta"]["models"]:
        assert S2["per_model"][m]["H1b"]["mean_d"] == S0["per_model"][m]["H1b"]["mean_d"]
    # a stopped MAIN run still stops the analysis
    ms = dst / "runs" / "m1" / "summary.json"
    s = json.loads(ms.read_text(encoding="utf-8"))
    s["check_failures_stopping"] = ["slake:ZH_ZH: tie share 0.0300 (9/300) > 0.01"]
    ms.write_text(json.dumps(s), encoding="utf-8")
    with pytest.raises(RuntimeError, match=r"run summaries.*m1.*check_failures_stopping"):
        _run_info(info, dst, tmp_path / "out3")


def test_fp16_skips_count_for_the_fp16_run_only(checked):
    """A skips.csv row of the fp16_control run (run_mode fp16_control) completes the fp16 key set and does not touch
    the main run's skip counts."""
    rows = checked["rows"]
    i = rows.index[(rows["run_mode"] == "fp16_control") & (rows["condition"] == "EN_EN")][0]
    key = rows.loc[i, ["item_id", "condition", "_run_dir", "model_key"]]
    sk = pd.DataFrame([{"item_id": key["item_id"], "condition": key["condition"], "reason": "oom",
                        "run_mode": "fp16_control", "model_key": key["model_key"], "_run_dir": key["_run_dir"]}])
    base = instrument_gates(rows, checked["skips"], checked["items"], checked["settings"], checked["excluded"])
    rep = instrument_gates(rows.drop(index=[i]), pd.concat([checked["skips"], sk], ignore_index=True),
                           checked["items"], checked["settings"], checked["excluded"])
    g = rep["fp16_control"][key["model_key"]]
    assert g["valid"] and g["gates"]["skipped"] == 1
    assert rep["models"][key["model_key"]]["skipped"] == base["models"][key["model_key"]]["skipped"]
    assert np.isclose(g["gates"]["per_condition"]["EN_EN"]["skip_share"],
                      1 / g["gates"]["per_condition"]["EN_EN"]["expected_after_exclusions"])
