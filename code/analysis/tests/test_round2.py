"""Phase 5 round 2 (2026-11-09, before any model output): the analysis fixes of task B2.

1. <run>/excluded.csv (token ceiling): pre-registered exclusions, not missing rows; counted per model x dataset x
   condition; a key in none of raw_predictions.csv, skips.csv and excluded.csv still makes the run invalid.
2. Bootstrap resamples where AUROC is undefined (one answer class) are dropped for that measure only, counted, and
   the interval is "unreliable" above 1% of the resamples; same seed and same resample rows for every measure.
3. strict_image (D1) and silhouette_cue (D2): required item columns with their rules; the strict-image sensitivity
   analysis (H1a, H1b with TOST, H1c, H2, H4, own power) and the silhouette-cue H3 subset.
4. D7: a gate failure on one added dataset drops only that model x dataset.
"""
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analysis.config import CONDITIONS, load_study_config
from analysis.hypotheses import h1c
from analysis.loading import load_items, load_runs, read_excluded
from analysis.run_analysis import parse_args, run
from analysis.stats_core import (MAX_DROPPED_SHARE, ImageBootstrap, auroc_weighted, boot_ci, boot_p_two_sided,
                                 boot_summary_defined)
from analysis.synthetic import EXCLUDED_HEADER, ModelSpec, repin_item_files, write_dataset
from analysis.validate import _two_prop_p, check_rows, instrument_gates

B_TEST = 300
RAW_DTYPES = {"item_id": str, "chosen": str, "gold_letter": str, "twin_id": str, "top5_tokens": str}
CEILING = 16384


# ============================================================================================ fixtures and helpers
@pytest.fixture(scope="module")
def base(tmp_path_factory):
    d = tmp_path_factory.mktemp("round2_base")
    info = write_dataset(d, specs=[ModelSpec("m1"), ModelSpec("m2"), ModelSpec("m3")], n_images=40,
                         n_answerable=400, n_unanswerable=80, with_added=True)
    return d, info


def _copy(base, tmp_path):
    src, _ = base
    dst = tmp_path / "data"
    shutil.copytree(src, dst)
    return dst, [str(dst / "items" / "eval_items.csv"), str(dst / "items" / "eval_items_added.csv")]


def _run(dst, items, out, extra=("--skip-mixed",)):
    args = parse_args(["--runs", str(dst / "runs"), "--items", *items, "--config", str(dst / "study_config.json"),
                       "--out", str(out), "--resamples", str(B_TEST), "--synthetic", *extra])
    return run(args)


def _read_raw(run_dir):
    return pd.read_csv(run_dir / "raw_predictions.csv", dtype=RAW_DTYPES, keep_default_na=False)


def _move_to_excluded(run_dir, item_ids, model_key, over_first_only=True):
    """Remove every main row of the items from raw_predictions.csv and list them in excluded.csv as the runner does:
    all conditions of the item, reason over_token_ceiling; only the first condition above the ceiling (the runner
    excludes an item in all its conditions when any one exceeds it)."""
    raw = _read_raw(run_dir)
    sel = raw["item_id"].isin(item_ids) & (raw["run_mode"] == "main")
    gone = raw.loc[sel, ["item_id", "condition"]].sort_values(["item_id", "condition"])
    rows = []
    for iid, g in gone.groupby("item_id", sort=True):
        for k, c in enumerate(g["condition"]):
            tok = CEILING + 500 if (k == 0 or not over_first_only) else CEILING - 4000
            rows.append({"item_id": iid, "condition": c, "reason": "over_token_ceiling", "n_input_tokens": tok,
                         "ceiling": CEILING, "run_mode": "main", "model_key": model_key})
    pd.DataFrame(rows, columns=EXCLUDED_HEADER).to_csv(run_dir / "excluded.csv", index=False, encoding="utf-8")
    raw[~sel].to_csv(run_dir / "raw_predictions.csv", index=False, encoding="utf-8")
    return gone


def _move_to_skips(run_dir, mask_fn, n_pick, seed=0):
    raw = _read_raw(run_dir)
    idx = np.flatnonzero(mask_fn(raw))
    pick = np.random.default_rng(seed).choice(idx, size=n_pick, replace=False)
    sk = pd.read_csv(run_dir / "skips.csv", dtype=str, keep_default_na=False)
    new = raw.loc[raw.index[pick], ["item_id", "condition"]].assign(reason="test: CUDA out of memory")
    pd.concat([sk, new], ignore_index=True).to_csv(run_dir / "skips.csv", index=False, encoding="utf-8")
    raw.drop(index=raw.index[pick]).to_csv(run_dir / "raw_predictions.csv", index=False, encoding="utf-8")


def _complete_slake_items(raw, n, kind="answerable", main_only=True, exclude=(), model="m1"):
    """n SLAKE items of the kind with all four main rows of the model present (no skip), in a fixed order."""
    m = raw[(raw["run_mode"] == "main") & (raw["dataset"] == "slake") & (raw["kind"] == kind)
            & (raw["model_key"] == model)]
    if main_only:
        m = m[m["in_main_set"].astype(str) == "True"]
    cnt = m.groupby("item_id").size()
    ids = sorted(i for i in cnt[cnt == 4].index if i not in set(exclude))
    return ids[:n]


# ============================================================================================ 2. dropped resamples
def test_auroc_nan_mode_marks_only_one_class_rows():
    rng = np.random.default_rng(3)
    s = np.round(rng.uniform(0.25, 1, 12), 2)
    y = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0])
    W = rng.integers(0, 3, size=(50, 12))
    W[:5, 10:] = 0  # rows 0-4 hold no negative: one class
    got = auroc_weighted(s, y, W, undefined="nan")
    undef = (W[:, y == 0].sum(axis=1) == 0) | (W[:, y == 1].sum(axis=1) == 0)
    assert np.array_equal(np.isnan(got), undef) and undef[:5].all()
    ok = np.flatnonzero(~undef)
    assert np.allclose(got[ok], auroc_weighted(s, y, W[ok]))
    with pytest.raises(RuntimeError, match="one class"):
        auroc_weighted(s, y, W)
    with pytest.raises(ValueError, match="undefined must be"):
        auroc_weighted(s, y, W, undefined="drop")


def test_boot_summary_threshold_and_counts():
    rng = np.random.default_rng(1)
    v = rng.normal(0.02, 0.01, 10000)
    for n_nan, label in ((0, "reliable"), (100, "reliable"), (101, "unreliable")):
        x = v.copy()
        x[:n_nan] = np.nan
        s = boot_summary_defined(x, 10000)
        bi = s["bootstrap"]
        assert bi["resamples_dropped"] == n_nan and bi["dropped_measure_undefined"] == n_nan
        assert bi["resamples_used"] == 10000 - n_nan and bi["interval_reliability"] == label
        assert s["ci"] == boot_ci(v[n_nan:]) and s["p"] == boot_p_two_sided(v[n_nan:])
    assert MAX_DROPPED_SHARE == 0.01
    # a restricted vector: resamples missing from it count as dropped (without the subset's images)
    s = boot_summary_defined(v[:9950], 10000)
    assert s["bootstrap"]["dropped_without_subset_images"] == 50 and s["bootstrap"]["interval_reliability"] == "reliable"
    s = boot_summary_defined(np.full(20, np.nan), 20)
    assert s["ci"] is None and s["p"] is None and s["status"].startswith("undefined")
    with pytest.raises(ValueError, match="infinite"):
        boot_summary_defined(np.array([0.1, np.inf]))


def _h1_frame(n, wrong_en, wrong_zh, seed=0):
    rng = np.random.default_rng(seed)
    units = [f"xmlab{j:03d}" for j in range(n)]
    cE = np.ones(n, int)
    cE[list(wrong_en)] = 0
    cZ = np.ones(n, int)
    cZ[list(wrong_zh)] = 0
    df = pd.DataFrame({"item_id": [f"it{i}" for i in range(n)], "unit": units,
                       "correct__EN_EN": cE, "correct__ZH_ZH": cZ,
                       "confidence__EN_EN": rng.uniform(0.3, 1, n), "confidence__ZH_ZH": rng.uniform(0.3, 1, n)})
    return df, units


def test_h1c_drops_one_class_resamples_and_keeps_the_shared_rows():
    h1, units = _h1_frame(40, wrong_en=[7], wrong_zh=[3, 20])
    boot = ImageBootstrap(sorted(units), 2000, 20261109)
    uidx = boot.unit_index(h1["unit"])
    res, bd = h1c(h1, boot, uidx)
    C = boot.counts[:, uidx]
    undef_en = C[:, 7] == 0
    undef_zh = (C[:, 3] == 0) & (C[:, 20] == 0)
    undef = undef_en | undef_zh
    bi = res["bootstrap"]
    assert bi["dropped_measure_undefined"] == int(undef.sum()) > 0.01 * 2000
    assert bi["resamples_dropped"] == int(undef.sum()) and bi["interval_reliability"] == "unreliable"
    assert res["bootstrap_EN"]["dropped_measure_undefined"] == int(undef_en.sum())
    assert res["bootstrap_ZH"]["dropped_measure_undefined"] == int(undef_zh.sum())
    assert np.array_equal(np.isnan(bd), undef)
    # independent recomputation on the very same resample rows, one by one, in raise mode
    ref = np.array([auroc_weighted(h1["confidence__ZH_ZH"], h1["correct__ZH_ZH"], C[r][None, :])[0]
                    - auroc_weighted(h1["confidence__EN_EN"], h1["correct__EN_EN"], C[r][None, :])[0]
                    for r in np.flatnonzero(~undef)])
    assert np.allclose(bd[~undef], ref)
    assert res["ci95_boot"] == boot_ci(ref) and res["p_boot"] == boot_p_two_sided(ref)
    assert "dropped" in res["status"] and "unreliable" in res["status"]
    # the point estimate with one class: a hard stop for the primary test, a status for a subset
    h1_all, units2 = _h1_frame(10, wrong_en=[], wrong_zh=[2])
    b2 = ImageBootstrap(sorted(units2), 50, 1)
    with pytest.raises(RuntimeError, match="only one answer class"):
        h1c(h1_all, b2, b2.unit_index(h1_all["unit"]))
    r2, _ = h1c(h1_all, b2, b2.unit_index(h1_all["unit"]), point_undefined="report")
    assert r2["p_boot"] is None and r2["status"].startswith("undefined") and "EN has 10 correct of 10" in r2["status"]


def test_restricted_view_keeps_the_shared_rows():
    boot = ImageBootstrap(sorted(f"u{j:02d}" for j in range(30)), 500, 7)
    mask = boot.subset_present(boot.unit_index(["u03"]))
    view = boot.restricted(mask)
    assert view.B == int(mask.sum()) < 500 and view.parent_B == 500
    assert np.array_equal(view.counts, boot.counts[mask]) and np.array_equal(view.rows, np.flatnonzero(mask))
    with pytest.raises(ValueError, match="keeps no resample"):
        boot.restricted(np.zeros(500, bool))


def test_added_auroc_one_class_resamples_are_dropped_in_the_pipeline(base, tmp_path):
    """WorldMedQA-V: the gold letters are set so that m1 answers every PT item right but one; resamples without
    that item have one class in PT and are dropped for the AUROC difference only (about 37% of them)."""
    dst, items = _copy(base, tmp_path)
    p = Path(items[1])
    ad = pd.read_csv(p, dtype=str, keep_default_na=False)
    raw1 = _read_raw(dst / "runs" / "m1")
    pt = raw1[(raw1["dataset"] == "worldmedqa_v") & (raw1["condition"] == "PT_PT")].set_index("item_id")["chosen"]
    wm_main = ad[(ad["dataset"] == "worldmedqa_v") & (ad["in_main_set"] == "True")]["item_id"].tolist()
    gold = {i: pt[i] for i in ad.loc[ad["dataset"] == "worldmedqa_v", "item_id"]}
    odd = wm_main[5]
    gold[odd] = "ABCD"[("ABCD".index(pt[odd]) + 1) % 4]
    ad.loc[ad["dataset"] == "worldmedqa_v", "gold_letter"] = ad.loc[ad["dataset"] == "worldmedqa_v", "item_id"].map(gold)
    ad.to_csv(p, index=False, encoding="utf-8")
    repin_item_files(dst / "runs", items)
    for mk in ("m1", "m2", "m3"):
        r = _read_raw(dst / "runs" / mk)
        sel = r["dataset"] == "worldmedqa_v"
        r.loc[sel, "gold_letter"] = r.loc[sel, "item_id"].map(gold)
        r.loc[sel, "correct"] = (r.loc[sel, "chosen"] == r.loc[sel, "gold_letter"]).astype(int)
        r.to_csv(dst / "runs" / mk / "raw_predictions.csv", index=False, encoding="utf-8")
    S = _run(dst, items, tmp_path / "out")
    r = S["added"]["datasets"]["worldmedqa_v"]["pairs"]["EN-PT"]["m1"]
    assert r["accuracy"][1] == pytest.approx(1 - 1 / r["n"])
    bi = r["auroc_difference_bootstrap"]
    assert bi["dropped_measure_undefined"] > MAX_DROPPED_SHARE * B_TEST and bi["interval_reliability"] == "unreliable"
    assert 0.25 * B_TEST < bi["dropped_measure_undefined"] < 0.5 * B_TEST
    assert r["auroc_difference_ci95"] is not None
    tex = (tmp_path / "out" / "tables" / "added_datasets.tex").read_text(encoding="utf-8")
    assert "ddagger" in tex and "marked unreliable" in tex
    rep = (tmp_path / "out" / "analysis_report.md").read_text(encoding="utf-8")
    assert "AUROC difference (" in rep and "interval unreliable" in rep


# ============================================================================================ 1. excluded.csv
@pytest.fixture(scope="module")
def small(tmp_path_factory):
    d = tmp_path_factory.mktemp("round2_small")
    info = write_dataset(d, specs=[ModelSpec("m1"), ModelSpec("m2")], n_images=40, n_answerable=400,
                         n_unanswerable=80, with_added=False)
    items = load_items(info["items"])
    raw, skips, excluded, _, _ = load_runs(info["runs"])
    settings = load_study_config(info["config"])
    rows = check_rows(raw, items)
    return {"info": info, "items": items, "raw": raw, "skips": skips, "excluded": excluded, "settings": settings,
            "rows": rows}


def _excl_frame(keys, model="m1", run_dir="m1", tokens=None):
    return pd.DataFrame([{"item_id": i, "condition": c, "reason": "over_token_ceiling",
                          "n_input_tokens": CEILING + 1 if tokens is None else tokens, "ceiling": CEILING,
                          "run_mode": "main", "model_key": model, "_run_dir": run_dir} for i, c in keys])


def _keys_of_items(rows, ids, model="m1"):
    m = rows[(rows["model_key"] == model) & (rows["run_mode"] == "main") & rows["item_id"].isin(ids)]
    return list(zip(m["item_id"], m["condition"])), m.index


def test_synthetic_runs_have_an_empty_excluded_file(small):
    assert len(small["excluded"]) == 0 and list(small["excluded"].columns)[:7] == EXCLUDED_HEADER
    rep = instrument_gates(small["rows"], small["skips"], small["items"], small["settings"], small["excluded"])
    assert rep["excluded_over_token_ceiling"]["total_keys"] == 0
    assert rep["models"]["m1"]["per_condition"]["EN_EN"]["excluded_over_token_ceiling"] == 0


def test_excluded_keys_complete_the_run_and_change_the_skip_denominator(small):
    rows = small["rows"]
    ids = _complete_slake_items(rows.assign(in_main_set=rows["in_main_set"].astype(str)), 6)
    keys, idx = _keys_of_items(rows, ids)
    assert len(keys) == 24
    ex = _excl_frame(keys)
    rep = instrument_gates(rows.drop(index=idx), small["skips"], small["items"], small["settings"], ex)
    pc = rep["models"]["m1"]["per_condition"]
    for c in CONDITIONS:
        assert pc[c]["excluded_over_token_ceiling"] == 6
        assert pc[c]["expected_after_exclusions"] == pc[c]["expected"] - 6
        assert pc[c]["skip_share"] == pc[c]["skipped"] / (pc[c]["expected"] - 6)
    e, z = pc["EN_EN"], pc["ZH_ZH"]
    assert rep["models"]["m1"]["skip_balance_p_EN_EN_vs_ZH_ZH"] == _two_prop_p(
        e["skipped"], e["expected"] - 6, z["skipped"], z["expected"] - 6)
    assert rep["models"]["m1"]["excluded_over_token_ceiling"] == 24 and rep["models"]["m1"]["excluded_items"] == 6
    assert rep["models"]["m2"]["per_condition"]["EN_EN"]["excluded_over_token_ceiling"] == 0
    cnt = rep["excluded_over_token_ceiling"]
    assert cnt["total_keys"] == 24 and cnt["total_items"] == 6
    assert cnt["by_run_mode"]["main"]["m1"]["by_dataset_condition"] == {"slake": {c: 6 for c in CONDITIONS}}
    # the same rows removed WITHOUT excluded.csv: missing rows, the run is invalid
    with pytest.raises(RuntimeError, match="neither predicted nor in skips.csv nor in excluded.csv"):
        instrument_gates(rows.drop(index=idx), small["skips"], small["items"], small["settings"], None)
    # one missing row besides the excluded ones still makes the run invalid
    other = _keys_of_items(rows, _complete_slake_items(rows.assign(in_main_set=rows["in_main_set"].astype(str)), 7)[6:])[1]
    with pytest.raises(RuntimeError, match="neither predicted nor in skips.csv nor in excluded.csv"):
        instrument_gates(rows.drop(index=idx.union(other[:1])), small["skips"], small["items"], small["settings"], ex)


def test_inconsistent_excluded_keys_fire(small):
    rows = small["rows"]
    ids = _complete_slake_items(rows.assign(in_main_set=rows["in_main_set"].astype(str)), 2)
    keys, idx = _keys_of_items(rows, ids)
    ex = _excl_frame(keys)
    with pytest.raises(RuntimeError, match="both predicted and excluded"):
        instrument_gates(rows, small["skips"], small["items"], small["settings"], ex)
    part = [k for k in keys if k[1] != "EN_ZH"]  # excluded in three of its four conditions
    kept = rows.drop(index=idx)
    with pytest.raises(RuntimeError, match="only some of their conditions"):
        instrument_gates(kept, small["skips"], small["items"], small["settings"], _excl_frame(part))
    with pytest.raises(RuntimeError, match="not expected item x condition"):
        instrument_gates(rows, small["skips"], small["items"], small["settings"],
                         _excl_frame([("slake_xmlab99999_0", "EN_EN")]))
    sk = pd.DataFrame([{"item_id": keys[0][0], "condition": keys[0][1], "reason": "oom", "_run_dir": "m1"}])
    with pytest.raises(RuntimeError, match="both skipped and excluded"):
        instrument_gates(kept, pd.concat([small["skips"], sk], ignore_index=True), small["items"], small["settings"],
                         ex)


def test_excluded_ceiling_must_be_the_preregistered_one(small, tmp_path):
    rows = small["rows"]
    keys, idx = _keys_of_items(rows, _complete_slake_items(rows, 1))
    kept, ex = rows.drop(index=idx), _excl_frame(keys)
    st = dict(small["settings"])
    assert st["max_input_tokens"] is None  # the synthetic config has none: reported, not cross-checked
    rep = instrument_gates(kept, small["skips"], small["items"], st, ex)
    assert rep["excluded_over_token_ceiling"]["ceiling_check"]["checked"] is False
    st["max_input_tokens"] = {"m1": CEILING, "m2": CEILING}
    rep = instrument_gates(kept, small["skips"], small["items"], st, ex)
    assert rep["excluded_over_token_ceiling"]["ceiling_check"] == {"checked": True, "rows": 4,
                                                                   "ceilings_seen": [("m1", CEILING)]}
    st["max_input_tokens"] = {"m1": 8192, "m2": 8192}
    with pytest.raises(ValueError, match="differ from the pre-registered max_input_tokens"):
        instrument_gates(kept, small["skips"], small["items"], st, ex)
    st["max_input_tokens"] = {"m2": CEILING}
    with pytest.raises(ValueError, match="model not in max_input_tokens"):
        instrument_gates(kept, small["skips"], small["items"], st, ex)
    # the config key: read when present (D3 values), malformed values raise
    from analysis.config import dev_config
    p = tmp_path / "c.json"
    body = dev_config(1)
    body["config_changes"] = [{"id": "D3", "values": {"max_input_tokens": {"m1": CEILING}}}]
    p.write_text(json.dumps(body), encoding="utf-8")
    assert load_study_config(p)["max_input_tokens"] == {"m1": CEILING}
    body["config_changes"][0]["values"]["max_input_tokens"] = {"m1": "16384"}
    p.write_text(json.dumps(body), encoding="utf-8")
    with pytest.raises(ValueError, match="positive integer"):
        load_study_config(p)


def test_read_excluded_checks_the_file(tmp_path):
    p = tmp_path / "excluded.csv"
    good = pd.DataFrame([{"item_id": "a", "condition": c, "reason": "over_token_ceiling",
                          "n_input_tokens": t, "ceiling": CEILING, "run_mode": "main", "model_key": "m1"}
                         for c, t in (("EN_EN", CEILING + 9), ("ZH_ZH", CEILING - 9))], columns=EXCLUDED_HEADER)
    good.to_csv(p, index=False)
    e = read_excluded(p, "m1")
    assert len(e) == 2 and set(e["_run_dir"]) == {"m1"}
    good.assign(reason="too_slow").to_csv(p, index=False)
    with pytest.raises(ValueError, match="pre-registered"):
        read_excluded(p, "m1")
    good.assign(n_input_tokens=CEILING).to_csv(p, index=False)
    with pytest.raises(ValueError, match="no condition above the token ceiling"):
        read_excluded(p, "m1")
    good.drop(columns=["ceiling"]).to_csv(p, index=False)
    with pytest.raises(ValueError, match="header"):
        read_excluded(p, "m1")
    pd.concat([good, good.iloc[:1]]).to_csv(p, index=False)
    with pytest.raises(ValueError, match="duplicated"):
        read_excluded(p, "m1")
    p.write_bytes(b"")
    assert len(read_excluded(p, "m1")) == 0


def test_excluded_items_in_the_pipeline(base, tmp_path):
    dst, items = _copy(base, tmp_path)
    raw1 = _read_raw(dst / "runs" / "m1")
    ans = _complete_slake_items(raw1, 3)
    una = _complete_slake_items(raw1, 1, kind="unanswerable")
    wm = sorted(raw1.loc[(raw1["dataset"] == "worldmedqa_v") & (raw1["in_main_set"].astype(str) == "True"),
                         "item_id"].unique())[:2]
    gone = _move_to_excluded(dst / "runs" / "m1", ans + una + wm, "m1")
    assert len(gone) == 4 * 4 + 2 * 2
    S = _run(dst, items, tmp_path / "out")
    ins = S["instrument"]
    pc = ins["models"]["m1"]["per_condition"]
    assert all(pc[c]["excluded_over_token_ceiling"] == 4 for c in CONDITIONS)
    assert ins["models"]["m1"]["added_per_condition"]["worldmedqa_v:PT_PT"]["excluded_over_token_ceiling"] == 2
    assert ins["excluded_over_token_ceiling"]["by_run_mode"]["main"]["m1"]["by_dataset_condition"] == {
        "slake": {c: 4 for c in CONDITIONS}, "worldmedqa_v": {"EN_EN": 2, "PT_PT": 2}}
    assert ins["added_invalid"] == {}
    assert S["added"]["datasets"]["worldmedqa_v"]["pairs"]["EN-PT"]["m1"]["excluded_over_token_ceiling"] == 2
    # every excluded item is listed with its reason in excluded_items.csv
    ex = pd.read_csv(tmp_path / "out" / "excluded_items.csv", dtype=str, keep_default_na=False)
    tok = ex[ex["reason"].str.startswith("over_token_ceiling")]
    assert set(tok["model_key"]) == {"m1"} and set(tok["item_id"]) == set(ans + una + wm)
    assert set(tok.loc[tok["set"] == "m1:h1", "item_id"]) == set(ans)
    assert set(tok.loc[tok["set"] == "m1:h3", "item_id"]) == set(una)
    assert S["per_model"]["m1"]["counts"]["excluded_rows_over_token_ceiling"] == len(tok[tok["set"].str.startswith("m1:h")])
    stats = json.loads((tmp_path / "out" / "statistics.json").read_text(encoding="utf-8"))
    assert stats["instrument"]["excluded_over_token_ceiling"]["total_keys"] == 20
    assert "excluded-csv" in [d["id"] for d in stats["meta"]["analysis_deviations"]]
    rep = (tmp_path / "out" / "analysis_report.md").read_text(encoding="utf-8")
    assert "Pre-registered exclusions (token ceiling, excluded.csv)" in rep
    assert "| main | m1 | slake | EN_EN | 4 |" in rep and "| main | m1 | worldmedqa_v | PT_PT | 2 |" in rep
    assert "Token excl." in (tmp_path / "out" / "tables" / "instrument.tex").read_text(encoding="utf-8")


# ============================================================================================ 3. item columns
def _write(df, p):
    df.to_csv(p, index=False, encoding="utf-8")
    return [str(p)]


def test_item_file_needs_the_d1_d2_columns(base, tmp_path):
    _, info = base
    src = pd.read_csv(info["items"][0], dtype=str, keep_default_na=False)
    p = tmp_path / "items.csv"
    for col in ("strict_image", "silhouette_cue"):
        with pytest.raises(ValueError, match=f"lacks the column\\(s\\) \\['{col}'\\]"):
            load_items(_write(src.drop(columns=[col]), p))
    # the added-datasets file carries neither column and loads
    it = load_items([info["items"][0], info["items"][1]])
    add = it[it["dataset"] != "slake"]
    assert len(add) and not add["strict_image"].any() and not add["silhouette_cue"].any()
    sl = it[it["dataset"] == "slake"]
    assert sl["strict_image"].dtype == bool and 0 < sl["strict_image"].sum() < len(sl)
    assert (sl.loc[sl["silhouette_cue"], "kind"] == "unanswerable").all() and sl["silhouette_cue"].sum() > 0
    assert not sl.loc[sl["silhouette_cue"], "in_main_set"].any()


def test_item_file_rules_of_the_d1_d2_columns(base, tmp_path):
    _, info = base
    src = pd.read_csv(info["items"][0], dtype=str, keep_default_na=False)
    p = tmp_path / "items.csv"
    ans0 = src.index[src["kind"] == "answerable"][0]
    un_main = src.index[(src["kind"] == "unanswerable") & (src["in_main_set"] == "True")][0]
    sil = src.index[src["silhouette_cue"] == "True"][0]
    cases = [
        (lambda d: d.assign(silhouette_cue=np.where(d.index == ans0, "True", d["silhouette_cue"])),
         "must be empty or False on answerable"),
        (lambda d: d.assign(in_main_set=np.where(d.index == sil, "True", d["in_main_set"])), "in_main_set True"),
        (lambda d: d.assign(silhouette_cue=np.where(d.index == un_main, "", d["silhouette_cue"])), "not booleans"),
        (lambda d: d.assign(strict_image=np.where(d.index == ans0, "", d["strict_image"])), "not booleans"),
    ]
    for mutate, match in cases:
        with pytest.raises(ValueError, match=match):
            load_items(_write(mutate(src.copy()), p))
    # strict_image is an image-level value: flipping one item of a multi-item image raises
    img = src["item_id"].str.extract(r"^slake_(xmlab\d+)_")[0]
    multi = img.value_counts()
    i = src.index[img == multi.index[0]][0]
    flip = src.copy()
    flip.loc[i, "strict_image"] = "False" if flip.loc[i, "strict_image"] == "True" else "True"
    with pytest.raises(ValueError, match="differs between items of the same image"):
        load_items(_write(flip, p))
    # answerable items may carry an explicit False instead of an empty silhouette_cue
    ok = src.copy()
    ok.loc[ok["kind"] == "answerable", "silhouette_cue"] = "False"
    assert not load_items(_write(ok, p))["silhouette_cue"][ok["kind"] == "answerable"].any()


# ============================================================================================ 3. strict + silhouette
@pytest.fixture(scope="module")
def base_run(base, tmp_path_factory):
    src, info = base
    out = tmp_path_factory.mktemp("round2_base_run") / "out"
    args = parse_args(["--runs", info["runs"], "--items", *info["items"], "--config", info["config"], "--out",
                       str(out), "--resamples", str(B_TEST), "--synthetic", "--skip-mixed"])
    return run(args), out, info


def test_strict_image_sensitivity(base_run):
    S, out, info = base_run
    st = S["strict_image_sensitivity"]
    assert st["status"] == "estimated" and st["tests"] == ["H1a", "H1b", "H1c", "H2", "H4"]
    items = load_items(info["items"])
    for m in S["meta"]["models"]:
        r = st["per_model"][m]
        main = S["per_model"][m]
        assert 0 < r["n_h1"] < main["H1a"]["n"] and r["n_h1"] == main["counts"]["h1_strict_image"]
        assert r["J_h1"] < main["H1a"]["J"] and not r["same_as_main_set"]
        for k in ("H1a", "H1b", "H1c", "H2", "H4", "power"):
            assert k in r
        assert r["H1b"]["tost"]["p_equivalence"] is not None and "H3" not in r["power"]["observed"]
        assert "H1a" in r["power"]["observed"] and "H1b" in r["power"]["observed"]
        # H1a on the subset equals the direct computation from the raw rows of its items
        raw = _read_raw(Path(info["runs"]) / m)
        strict_ids = set(items.loc[(items["dataset"] == "slake") & (items["kind"] == "answerable")
                                   & items["in_main_set"] & items["strict_image"], "item_id"])
        rm = raw[(raw["run_mode"] == "main") & raw["item_id"].isin(strict_ids)
                 & raw["condition"].isin(["EN_EN", "ZH_ZH"])]
        w = rm.pivot(index="item_id", columns="condition", values="correct").dropna()
        assert len(w) == r["n_h1"]
        assert r["H1a"]["difference"] == pytest.approx((w["ZH_ZH"] - w["EN_EN"]).mean(), abs=1e-12)
        assert set(r["divergence_from_main"]) >= {"H1a", "H1b", "H1c"}
    fam = st["families"]["holm"]
    assert set(fam) == {"H1a", "H1b_difference", "H1b_equivalence", "H1c", "H2a", "H2b", "H2_interaction", "H4"}
    assert fam["H1a"][S["meta"]["models"][0]]["k"] == 3
    v = st["verdicts"][S["meta"]["models"][0]]
    assert {"H1a", "H1b", "H1c", "H2a", "H2b", "H4"} <= set(v) and "H3" not in v
    tex = (out / "tables" / "sensitivity_strict_image.tex").read_text(encoding="utf-8")
    assert "\\toprule" in tex and "tab:res-strict-image" in tex and "---" not in tex
    rep = (out / "analysis_report.md").read_text(encoding="utf-8")
    assert "Sensitivity: strict image-level pairing (strict_image = True, user decision D1)" in rep
    stats = json.loads((out / "statistics.json").read_text(encoding="utf-8"))
    assert stats["strict_image_sensitivity"]["per_model"][S["meta"]["models"][0]]["n_h1"] > 0
    assert [d["id"] for d in stats["meta"]["analysis_deviations"]] == [
        "D1-sensitivity", "D2-subset", "excluded-csv", "undefined-resamples", "D7", "A4a-and-run-summaries",
        "D12", "D13", "D14", "fp16-gates", "D16", "D17", "free-generation-not-run",
        "post-unblinding-corrections"]


def test_silhouette_cue_subset(base_run):
    S, out, info = base_run
    items = load_items(info["items"])
    sil_ids = set(items.loc[items["silhouette_cue"], "item_id"])
    assert len(sil_ids) > 0
    for m in S["meta"]["models"]:
        r = S["per_model"][m]["H3_silhouette_cue"]
        c = S["per_model"][m]["counts"]
        assert r["descriptive_only"] and r["in_main_set_false"] and 0 < r["n"] <= len(sil_ids)
        assert c["unanswerable_silhouette_cue_items"] == len(sil_ids) and c["h3_silhouette_cue"] == r["n"]
        assert c["flagged"]["unanswerable_silhouette_cue"] == len(sil_ids)
        assert r["decline_difference"] == pytest.approx(r["decline_ZH"] - r["decline_EN"], abs=1e-12)
        assert set(r["four_conditions"]["decline_rate"]) == set(CONDITIONS)
        # the H3 main set and the flagged-added-back row hold none of them
        un_main = items[(items["dataset"] == "slake") & (items["kind"] == "unanswerable") & items["in_main_set"]]
        assert not (set(un_main["item_id"]) & sil_ids)
        assert S["per_model"][m]["sensitivity"]["H3"]["flagged_added_back"]["n"] <= int(
            ((items["kind"] == "unanswerable") & ~items["silhouette_cue"]).sum())
    assert "Silhouette-cue items" in (out / "tables" / "sensitivity_h3.tex").read_text(encoding="utf-8")
    rep = (out / "analysis_report.md").read_text(encoding="utf-8")
    assert "## H3 (RQ3): descriptive only (user decision D13)" in rep and "silhouette_cue subset (D2)" in rep


def test_strict_subset_equal_to_main_set_reproduces_the_main_tests(base, tmp_path):
    """With every image strict, the subset is the main set: the same resample rows give identical results."""
    dst, items = _copy(base, tmp_path)
    p = Path(items[0])
    it = pd.read_csv(p, dtype=str, keep_default_na=False)
    it["strict_image"] = "True"
    it.to_csv(p, index=False, encoding="utf-8")
    repin_item_files(dst / "runs", items)
    S = _run(dst, items, tmp_path / "out")
    for m in S["meta"]["models"]:
        r, main = S["strict_image_sensitivity"]["per_model"][m], S["per_model"][m]
        assert r["same_as_main_set"] and "bootstrap" in r and r["bootstrap"]["resamples_dropped"] == 0
        assert r["H1a"]["difference"] == main["H1a"]["difference"] and r["H1a"]["p_boot"] == main["H1a"]["p_boot"]
        assert r["H1a"]["ci95_boot"] == main["H1a"]["ci95_boot"]
        assert r["H1b"]["mean_d"] == main["H1b"]["mean_d"] and r["H1b"]["p"] == main["H1b"]["p"]
        assert r["H1b"]["tost"] == main["H1b"]["tost"] and r["H1b"]["ci95_boot"] == main["H1b"]["ci95_boot"]
        assert r["H1c"]["ci95_boot"] == main["H1c"]["ci95_boot"] and r["H1c"]["p_boot"] == main["H1c"]["p_boot"]
        assert r["H4"]["p_model"] == main["H4"]["p_model"]
        assert r["H2"]["measures"]["g"]["q"]["p"] == main["H2"]["measures"]["g"]["q"]["p"]
        assert not any(v["diverges"] for v in r["divergence_from_main"].values() if v)
    assert S["strict_image_sensitivity"]["families"]["readings"] == S["families"]["readings"]


# ============================================================================================ 4. D7
def test_d7_added_gate_failure_drops_only_that_model_and_dataset(base, tmp_path):
    dst, items = _copy(base, tmp_path)
    _move_to_skips(dst / "runs" / "m1", lambda r: (r["run_mode"] == "main") & (r["dataset"] == "worldmedqa_v")
                   & (r["condition"] == "PT_PT"), 5)
    _move_to_skips(dst / "runs" / "m2", lambda r: (r["run_mode"] == "main") & (r["dataset"] == "woundcarevqa")
                   & (r["condition"] == "ZH_ZH"), 6, seed=1)
    S = _run(dst, items, tmp_path / "out")
    inv = S["instrument"]["added_invalid"]
    assert {m: sorted(v) for m, v in inv.items()} == {"m1": ["worldmedqa_v"], "m2": ["woundcarevqa"]}
    assert S["added"]["invalid_runs_left_out"] == {"woundcarevqa": ["m2"], "worldmedqa_v": ["m1"]}
    wm = S["added"]["datasets"]["worldmedqa_v"]["pairs"]["EN-PT"]
    wc = S["added"]["datasets"]["woundcarevqa"]["pairs"]["EN-ZH"]
    assert wm["m1"]["status"].startswith("invalid run") and "n" in wm["m2"] and "n" in wm["m3"]
    assert wc["m2"]["status"].startswith("invalid run") and "n" in wc["m1"] and "n" in wc["m3"]
    # the SLAKE analysis keeps every model, Holm over all three
    assert S["meta"]["models"] == ["m1", "m2", "m3"]
    assert all("H1b" in S["per_model"][m] for m in ("m1", "m2", "m3"))
    assert S["families"]["holm"]["H1a"]["m1"]["k"] == 3
    rep = (tmp_path / "out" / "analysis_report.md").read_text(encoding="utf-8")
    assert "that model's other datasets are kept, user decision D7" in rep
    # a gate failure on SLAKE still stops the analysis
    _move_to_skips(dst / "runs" / "m3", lambda r: (r["run_mode"] == "main") & (r["dataset"] == "slake")
                   & (r["condition"] == "ZH_ZH"), 15, seed=2)
    with pytest.raises(RuntimeError, match="instrument gates failed"):
        _run(dst, items, tmp_path / "out2")
