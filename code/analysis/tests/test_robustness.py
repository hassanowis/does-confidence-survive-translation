"""Cases that must not stop the whole analysis, and the rules that replace the stop (review findings of 2026-11-09):

- a model that never declines / never changes its answer over the four conditions (no variation in a contrast);
- a sensitivity subset on few images (absent from some shared whole-image resamples);
- a reduced design with --models that leaves out a model whose run failed a gate;
- an instrument-gate failure on an added dataset (SLAKE analysis goes on, that run is left out);
- added items with in_main_set False, and the added module's case_id column as the resampling unit;
- the prep module's key names in study_config.json are cross-checked.
"""
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analysis.config import dev_config, load_study_config
from analysis.run_analysis import parse_args, run
from analysis.sensitivity import h1_summary, h3_summary
from analysis.stats_core import ImageBootstrap, cluster_mean_test, iid_mean_test
from analysis.synthetic import ModelSpec, repin_item_files, write_dataset

PROJECT = Path(__file__).resolve().parents[3]
LET = np.array(list("ABCD"))
B_TEST = 300


# ------------------------------------------------------------------------------------------- unit level
def test_zero_se_raises_by_default_and_reports_on_request():
    x = np.zeros(12)
    g = np.repeat(np.arange(4), 3)
    with pytest.raises(ValueError, match="cluster SE"):
        cluster_mean_test(x, g)
    r = cluster_mean_test(x, g, zero_se="report", what="test")
    assert r["p"] is None and r["t"] is None and r["ci"] is None and r["se"] == 0.0 and r["mean"] == 0.0
    assert r["status"].startswith("no variation") and r["J"] == 4 and r["n"] == 12
    with pytest.raises(ValueError, match="item-level SE"):
        iid_mean_test(x)
    assert iid_mean_test(x, zero_se="report")["p"] is None
    ok = cluster_mean_test(np.r_[np.zeros(11), 1.0], g, zero_se="report")
    assert ok["status"] == "tested" and ok["p"] is not None
    with pytest.raises(ValueError, match="zero_se"):
        cluster_mean_test(x, g, zero_se="ignore")


def _units(n):
    return sorted(f"xmlab{j}" for j in range(n))


def test_two_item_subset_on_two_of_139_images():
    """The real small-mask subset: 2 items on 2 of 139 images, pre-registered 10,000 resamples and seed."""
    units = _units(139)
    boot = ImageBootstrap(units, 10000, 20261109)
    w = pd.DataFrame({"unit": [units[5], units[77]], "declined__EN_EN": [1, 0], "declined__ZH_ZH": [0, 0]})
    uidx = boot.unit_index(w["unit"])
    absent = int(np.sum(boot.counts[:, uidx].sum(axis=1) == 0))
    assert 1000 < absent < 1700  # expected (137/139)^139 * 10000, about 1,330
    # the hypothesis tests keep the hard stop: a resample without items is never silently used there
    with pytest.raises(RuntimeError, match="contain none of the 2 items"):
        boot.ratio_means(uidx, np.array([-1.0, 0.0]))
    r = h3_summary(w, boot)
    assert r["estimated"] and r["n"] == 2 and r["J"] == 2
    assert r["bootstrap"]["resamples_without_subset"] == absent
    assert r["bootstrap"]["resamples_used"] == 10000 - absent
    assert f"{absent} of 10000" in r["status"]
    present = boot.counts[:, uidx].sum(axis=1) > 0
    ref = (boot.counts[present][:, uidx] @ np.array([-1.0, 0.0])) / boot.counts[present][:, uidx].sum(axis=1)
    assert np.isclose(r["ci95_boot"][0], np.quantile(ref, 0.025)) and np.isclose(r["ci95_boot"][1], np.quantile(ref, 0.975))
    # the same for the H1 summary (mean d, accuracy and ECE differences)
    w1 = pd.DataFrame({"unit": [units[5], units[77]], "correct__EN_EN": [1, 0], "correct__ZH_ZH": [0, 0],
                       "confidence__EN_EN": [0.8, 0.6], "confidence__ZH_ZH": [0.7, 0.5]})
    for c in ("EN_EN", "ZH_ZH"):
        w1[f"gap__{c}"] = w1[f"confidence__{c}"] - w1[f"correct__{c}"]
    s = h1_summary(w1, boot, {"ece_bins": 10, "ece_range": (0.25, 1.0)})
    assert s["estimated"] and s["bootstrap"]["resamples_without_subset"] == absent
    assert all(np.isfinite(s["ci95_boot"])) and all(np.isfinite(s["ece_difference_ci95"]))


# ------------------------------------------------------------------------------------------- pipeline level
@pytest.fixture(scope="module")
def base(tmp_path_factory):
    d = tmp_path_factory.mktemp("robust_base")
    info = write_dataset(d, specs=[ModelSpec("m1"), ModelSpec("m2"), ModelSpec("m3")], n_images=40,
                         n_answerable=400, n_unanswerable=80, with_added=True)
    return d, info


def _copy(base, tmp_path):
    src, _ = base
    dst = tmp_path / "data"
    shutil.copytree(src, dst)
    items = [str(dst / "items" / "eval_items.csv"), str(dst / "items" / "eval_items_added.csv")]
    return dst, items


def _run(dst, items, out, extra=()):
    args = parse_args(["--runs", str(dst / "runs"), "--items", *items, "--config", str(dst / "study_config.json"),
                       "--out", str(out), "--resamples", str(B_TEST), "--synthetic", *extra])
    return run(args)


def _always_a(raw, model):
    """Every main SLAKE row of `model` answers A: swap the chosen letter's probabilities with A's (raw and
    renormalised), so the row checks still hold. Correctness then never changes over the conditions and the model
    never declines."""
    sel = np.flatnonzero((raw["model_key"] == model) & (raw["run_mode"] == "main") & (raw["dataset"] == "slake"))
    for pre in ("p_raw_", "p_"):
        P = raw.loc[raw.index[sel], [f"{pre}{L}" for L in LET]].to_numpy(float, copy=True)
        ch = np.searchsorted(LET, raw.loc[raw.index[sel], "chosen"].to_numpy())
        r = np.arange(len(sel))
        a_val = P[r, 0].copy()
        P[r, 0] = P[r, ch]
        P[r, ch] = a_val
        raw.loc[raw.index[sel], [f"{pre}{L}" for L in LET]] = P
    raw.loc[raw.index[sel], "chosen"] = "A"
    raw.loc[raw.index[sel], "confidence"] = raw.loc[raw.index[sel], "p_A"].to_numpy(float)
    raw.loc[raw.index[sel], "correct"] = (raw.loc[raw.index[sel], "gold_letter"] == "A").astype(int).to_numpy()
    raw.loc[raw.index[sel], "declined"] = 0
    return raw


def test_model_that_never_declines_or_changes(base, tmp_path):
    dst, items = _copy(base, tmp_path)
    f = dst / "runs" / "m3" / "raw_predictions.csv"
    raw = pd.read_csv(f, dtype={"item_id": str, "chosen": str, "gold_letter": str, "twin_id": str, "top5_tokens": str},
                      keep_default_na=False)
    _always_a(raw, "m3").to_csv(f, index=False, encoding="utf-8")
    S = _run(dst, items, tmp_path / "out")  # mixed model included: it must cope as well
    m3 = S["per_model"]["m3"]
    # H3 (descriptive only, D13): never declines -> the four-condition decline contrasts are reported as no
    # variation; the difference is 0 with a degenerate interval and no p-value
    f4 = m3["H3"]["four_conditions"]
    assert f4["no_variation"] == ["q", "a", "m"] and f4["a"]["ci95_t"] is None and "p" not in f4["a"]
    assert m3["H3"]["decline_EN"] == 0 and m3["H3"]["difference"] == 0 and m3["H3"]["ci95_boot"] == [0.0, 0.0]
    assert "p_boot" not in m3["H3"] and m3["H3"]["declined_in_one_language_only"] == 0
    # H2 on correctness: undefined, kept in Holm with p = 1 (k unchanged), named in the verdict
    und = S["families"]["undefined_tests_entered_as_p_1"]
    assert und == {"H2a": ["m3|c"], "H2b": ["m3|c"], "H2_interaction": ["m3|c"]}
    H = S["families"]["holm"]
    for fam in ("H2a", "H2b", "H2_interaction"):
        assert H[fam]["m3|c"]["undefined"] and not H[fam]["m3|c"]["reject"] and H[fam]["m3|c"]["k"] == 6
        assert H[fam]["m3|c"]["p_adjusted"] == 1.0
    assert "undefined" in S["verdicts"]["m3"]["H2a"]["verdict"]
    assert m3["H2"]["measures"]["c"]["shares_of_variation"]["share"]["question"] is None
    assert m3["H2"]["measures"]["g"]["q"]["p"] is not None  # the gap still varies
    # H4: agreement answers every item, equal to the baselines at full coverage -> p exactly 1, not rejected
    assert m3["H4"]["k"] == m3["H4"]["n"] and m3["H4"]["p_model"] == 1.0 and not H["H4"]["m3"]["reject"]
    out = tmp_path / "out"
    assert "undef." in (out / "tables" / "rq2.tex").read_text(encoding="utf-8")
    assert "(no variation)" in (out / "tables" / "rq3.tex").read_text(encoding="utf-8")
    rep = (out / "analysis_report.md").read_text(encoding="utf-8")
    assert "Undefined tests (no variation)" in rep
    stats = json.loads((out / "statistics.json").read_text(encoding="utf-8"))
    assert stats["families"]["undefined_tests_entered_as_p_1"]["H2a"] == ["m3|c"]
    assert "fixed_effects" in S["mixed_model"]["m3"]


def test_small_mask_subset_on_two_images(base, tmp_path):
    dst, items = _copy(base, tmp_path)
    p = Path(items[0])
    it = pd.read_csv(p, dtype=str, keep_default_na=False)
    un = it.index[(it["kind"] == "unanswerable") & (it["in_main_set"] == "True")]
    it.loc[un, "masked_frac"] = "0.02"
    img = it.loc[un, "item_id"].str.extract(r"^slake_(xmlab\d+)_")[0]
    first_two = img.drop_duplicates().index[:2]
    it.loc[first_two, "masked_frac"] = "0.008"
    it.to_csv(p, index=False, encoding="utf-8")
    repin_item_files(dst / "runs", items)
    S = _run(dst, items, tmp_path / "out", ["--skip-mixed"])
    for m in ("m1", "m2", "m3"):
        r = S["per_model"][m]["sensitivity"]["H3"]["small_mask"]
        assert r["n"] == 2 and r["J"] == 2 and r["estimated"]
        bi = r["bootstrap"]
        assert bi["resamples_without_subset"] > 0 and bi["resamples_used"] + bi["resamples_without_subset"] == B_TEST
    assert "$^{*}$" in (tmp_path / "out" / "tables" / "sensitivity_h3.tex").read_text(encoding="utf-8")
    assert "absent from some shared resamples" in (tmp_path / "out" / "analysis_report.md").read_text(encoding="utf-8")


def _move_to_skips(run_dir, mask_fn, n_pick, seed=0):
    f = run_dir / "raw_predictions.csv"
    raw = pd.read_csv(f, dtype={"item_id": str, "chosen": str, "gold_letter": str, "twin_id": str, "top5_tokens": str},
                      keep_default_na=False)
    idx = np.flatnonzero(mask_fn(raw))
    pick = np.random.default_rng(seed).choice(idx, size=n_pick, replace=False)
    sk = pd.read_csv(run_dir / "skips.csv", dtype=str, keep_default_na=False)
    new = raw.loc[raw.index[pick], ["item_id", "condition"]].assign(reason="test: CUDA out of memory")
    pd.concat([sk, new], ignore_index=True).to_csv(run_dir / "skips.csv", index=False, encoding="utf-8")
    raw.drop(index=raw.index[pick]).to_csv(f, index=False, encoding="utf-8")


def test_reduced_design_leaves_out_a_failing_model(base, tmp_path):
    dst, items = _copy(base, tmp_path)
    # m2 (a pilot model) skips 3% of its SLAKE ZH_ZH rows: its run is invalid
    _move_to_skips(dst / "runs" / "m2", lambda r: (r["run_mode"] == "main") & (r["dataset"] == "slake")
                   & (r["condition"] == "ZH_ZH"), 15)
    with pytest.raises(RuntimeError, match="instrument gates failed"):
        _run(dst, items, tmp_path / "out_all", ["--skip-mixed"])
    S = _run(dst, items, tmp_path / "out", ["--skip-mixed", "--models", "m1", "m3"])
    assert S["meta"]["models"] == ["m1", "m3"]
    left = S["meta"]["reduced_design"]["models_left_out"]
    assert list(left) == ["m2"] and left["m2"]["rows_by_run_mode"]["main"] > 0 and "pilot" not in left["m2"]["rows_by_run_mode"]
    assert S["meta"]["reduced_design"]["is_reduced"]
    assert "m2" in S["instrument"]["pilot"]  # the study-level pilot gate still saw m2's pilot rows
    assert S["families"]["holm"]["H1a"]["m1"]["k"] == 2
    rep = (tmp_path / "out" / "analysis_report.md").read_text(encoding="utf-8")
    assert "Left out of this reduced design" in rep and "REDUCED DESIGN" in rep
    with pytest.raises(ValueError, match="not among the models"):
        _run(dst, items, tmp_path / "out_bad", ["--skip-mixed", "--models", "m1", "m9"])


def test_added_gate_failure_and_case_id(base, tmp_path):
    dst, items = _copy(base, tmp_path)
    # m1 skips 4% of its WorldMedQA-V PT_PT rows: that run on that dataset is invalid, SLAKE is not touched
    _move_to_skips(dst / "runs" / "m1", lambda r: (r["run_mode"] == "main") & (r["dataset"] == "worldmedqa_v")
                   & (r["condition"] == "PT_PT"), 5)
    # the added module writes case_id (every dataset, one case per item except WoundcareVQA), not cluster_id
    p = Path(items[1])
    ad = pd.read_csv(p, dtype=str, keep_default_na=False)
    ad["case_id"] = np.where(ad["cluster_id"] != "", "woundcarevqa_" + ad["cluster_id"], ad["item_id"])
    ad.drop(columns=["cluster_id"]).to_csv(p, index=False, encoding="utf-8")
    repin_item_files(dst / "runs", items)
    S = _run(dst, items, tmp_path / "out", ["--skip-mixed"])
    inv = S["instrument"]["added_invalid"]
    assert list(inv) == ["m1"] and list(inv["m1"]) == ["worldmedqa_v"]
    assert "skip share" in inv["m1"]["worldmedqa_v"][0]["gate"]
    pair = S["added"]["datasets"]["worldmedqa_v"]["pairs"]["EN-PT"]
    assert pair["m1"]["status"].startswith("invalid run") and "n" in pair["m2"]
    assert S["added"]["invalid_runs_left_out"] == {"worldmedqa_v": ["m1"]}
    assert "m1" in S["per_model"]  # the SLAKE hypotheses for m1 are analysed
    assert S["added"]["datasets"]["woundcarevqa"]["resampling_unit"] == "case (case_id)"
    assert S["added"]["datasets"]["worldmedqa_v"]["resampling_unit"] == "item"
    tex = (tmp_path / "out" / "tables" / "added_datasets.tex").read_text(encoding="utf-8")
    assert "failed an instrument gate" in tex
    rep = (tmp_path / "out" / "analysis_report.md").read_text(encoding="utf-8")
    assert "Added-dataset runs that failed an instrument gate" in rep
    # WoundcareVQA without any case column must still raise
    ad2 = pd.read_csv(p, dtype=str, keep_default_na=False)
    ad2.loc[ad2["dataset"] == "woundcarevqa", "case_id"] = ""
    ad2.to_csv(p, index=False, encoding="utf-8")
    repin_item_files(dst / "runs", items)
    with pytest.raises(ValueError, match="WoundcareVQA items have no cluster_id or case_id"):
        _run(dst, items, tmp_path / "out2", ["--skip-mixed"])


def test_cluster_id_is_authoritative_over_case_id(base, tmp_path):
    """The added module writes cluster_id (WoundcareVQA only) and case_id (every dataset). Where the file has a
    cluster_id column, an empty cluster_id means item-level resampling even if case_id groups items."""
    _, info = base
    ad = pd.read_csv(info["items"][1], dtype=str, keep_default_na=False)
    ad["case_id"] = [f"pair{i // 2}" for i in range(len(ad))]  # groups items two by two, must be ignored
    p = tmp_path / "added.csv"
    ad.to_csv(p, index=False, encoding="utf-8")
    from analysis.loading import load_items
    it = load_items([info["items"][0], str(p)])
    wm = it[it["dataset"] == "worldmedqa_v"]
    wc = it[it["dataset"] == "woundcarevqa"]
    assert (wm["unit_source"] == "item").all() and wm["unit"].nunique() == len(wm)
    assert (wc["unit_source"] == "cluster_id").all() and wc["unit"].nunique() == 40
    assert (it.loc[it["dataset"] == "slake", "unit_source"] == "image").all()


# ------------------------------------------------------------------------------------------- config
def test_prep_key_names_are_crosschecked(tmp_path):
    real = PROJECT / "code" / "config" / "study_config.json"
    if real.is_file():
        from analysis.config import find_decisions
        raw = json.loads(real.read_text(encoding="utf-8"))
        have = find_decisions(raw, real)
        if "D13" in have and "D14" in have:
            s = load_study_config(real)
            assert s["crosschecked_prep_keys"] == {"max_share_above_outside_mass": 0.1, "skip_balance_alpha": 0.05,
                                                   "pilot_decline_min": 0.2, "pilot_decline_max": 0.95}
            assert "ece_range" in s["crosschecked_optional_keys"] and \
                "holm_family_models" in s["crosschecked_optional_keys"]
            assert "none_of_the_above_text" in s["text_keys_checked"] and s["reduced_design_in_config"] is None
            assert s["h3_mode"]["mode"] == "descriptive" and s["pilot_rule"]["id"] == "D14"
        else:
            # until the prep module records D13 and D14 (2026-11-10), the analysis refuses the real config
            with pytest.raises(ValueError, match="no decision D1[34]"):
                load_study_config(real)
    p = tmp_path / "c.json"
    for mutate, match in [
        (lambda b: b.update(skip_balance_alpha=0.10), "disagrees"),
        (lambda b: b.update(pilot_decline_min=0.25), "disagrees"),
        (lambda b: b.update(max_share_above_outside_mass=0.2), "disagrees"),
        (lambda b: b.pop("pilot_decline_max"), "lacks the keys"),
        (lambda b: b.update(ece_range=[0.0, 1.0]), "disagrees"),
        (lambda b: b.update(holm_family_models=4), "disagrees"),
        (lambda b: b.update(none_of_the_above_text={"en": "None of these", "zh": "以上都不是"}), "none_of_the_above_text"),
        (lambda b: b.pop("none_of_the_above_text"), "none of"),
        (lambda b: b.update(option_d_text="Cannot be determined"), "option_d_text"),
    ]:
        body = dev_config(1)
        mutate(body)
        p.write_text(json.dumps(body, ensure_ascii=False), encoding="utf-8")
        with pytest.raises(ValueError, match=match):
            load_study_config(p)
    body = dev_config(1)
    p.write_text(json.dumps(body, ensure_ascii=False), encoding="utf-8")
    assert load_study_config(p)["pilot_decline_range"] == (0.2, 0.95)
