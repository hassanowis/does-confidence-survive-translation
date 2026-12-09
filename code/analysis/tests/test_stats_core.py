"""Unit tests of the statistical building blocks against hand-worked values and reference implementations.

pytest's own `assert` is used in tests only (the A9 ban applies to pipeline code, where checks must survive -O and
print values; pytest rewrites asserts to show the values)."""
import math

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy import stats
from sklearn.metrics import roc_auc_score
from statsmodels.stats.multitest import multipletests

from analysis.hypotheses import contrasts, shares_of_variation
from analysis.stats_core import (ImageBootstrap, auroc_weighted, boot_p_two_sided, cluster_mean_test, ece_bin_index,
                                 ece_point, ece_resampled, ece_unit_arrays, holm, icc_anova, iid_mean_test,
                                 mcnemar_exact, tost)


# ---------------------------------------------------------------- cluster SE against statsmodels cluster-robust OLS
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_cluster_se_matches_statsmodels(seed):
    rng = np.random.default_rng(seed)
    J = 57
    sizes = rng.integers(1, 15, size=J)
    groups = np.repeat(np.arange(J), sizes)
    x = rng.normal(0.03, 0.4, size=len(groups)) + rng.normal(0, 0.2, size=J)[groups]
    mine = cluster_mean_test(x, groups)
    res = sm.OLS(x, np.ones(len(x))).fit(cov_type="cluster", cov_kwds={"groups": groups}, use_t=True)
    assert math.isclose(mine["mean"], res.params[0], rel_tol=1e-12)
    assert math.isclose(mine["se"], res.bse[0], rel_tol=1e-10)
    assert math.isclose(mine["p"], res.pvalues[0], rel_tol=1e-8)
    assert mine["df"] == J - 1
    lo, hi = res.conf_int()[0]
    assert math.isclose(mine["ci"][0], lo, rel_tol=1e-9) and math.isclose(mine["ci"][1], hi, rel_tol=1e-9)


def test_cluster_se_formula_by_hand():
    x = np.array([1.0, 0.0, 0.0, 1.0, 1.0])
    g = np.array(["a", "a", "b", "c", "c"])
    xbar = 0.6
    T = np.array([1 - xbar + 0 - xbar, 0 - xbar, 2 - 2 * xbar])
    se = math.sqrt(3 / 2 * np.sum(T ** 2)) / 5
    r = cluster_mean_test(x, g)
    assert math.isclose(r["se"], se, rel_tol=1e-12)
    assert r["J"] == 3 and r["df"] == 2


def test_cluster_test_raises_on_constant_and_single_image():
    with pytest.raises(ValueError, match="identical"):
        cluster_mean_test(np.zeros(10), np.repeat([0, 1], 5))
    with pytest.raises(ValueError, match="at least 2 images"):
        cluster_mean_test(np.arange(5.0), np.zeros(5))
    with pytest.raises(ValueError, match="empty"):
        cluster_mean_test(np.array([]), np.array([]))
    with pytest.raises(ValueError, match="non-finite"):
        cluster_mean_test(np.array([1.0, np.nan, 2.0]), np.array([0, 1, 1]))


def test_iid_matches_scipy():
    rng = np.random.default_rng(4)
    x = rng.normal(0.1, 1, 200)
    r = iid_mean_test(x)
    ref = stats.ttest_1samp(x, 0.0)
    assert math.isclose(r["p"], ref.pvalue, rel_tol=1e-10)


# ---------------------------------------------------------------- Holm, hand-worked
def test_holm_hand_worked_five():
    p = {"m1": 0.01, "m2": 0.04, "m3": 0.03, "m4": 0.005, "m5": 0.20}
    h = holm(p, 0.05, ["m1", "m2", "m3", "m4", "m5"])
    # sorted: m4 0.005 < 0.05/5 = 0.01 reject; m1 0.01 < 0.05/4 = 0.0125 reject; m3 0.03 >= 0.05/3 stop
    assert {k for k, v in h.items() if v["reject"]} == {"m4", "m1"}
    assert [h[k]["rank"] for k in ("m4", "m1", "m3", "m2", "m5")] == [1, 2, 3, 4, 5]
    assert math.isclose(h["m4"]["level"], 0.01) and math.isclose(h["m1"]["level"], 0.0125)
    assert math.isclose(h["m3"]["level"], 0.05 / 3) and math.isclose(h["m2"]["level"], 0.025)
    assert h["m3"]["reached"] and not h["m2"]["reached"] and not h["m5"]["reached"]
    adj = {k: v["p_adjusted"] for k, v in h.items()}
    assert adj == pytest.approx({"m4": 0.025, "m1": 0.04, "m3": 0.09, "m2": 0.09, "m5": 0.20})


def test_holm_equal_to_level_does_not_reject():
    # design_v1.tex: the steps stop at the first p-value that is NOT BELOW its level
    h = holm({"a": 0.01, "b": 0.5, "c": 0.6, "d": 0.7, "e": 0.8}, 0.05, list("abcde"))
    assert not h["a"]["reject"]
    h2 = holm({"a": 0.0099999, "b": 0.0125, "c": 0.6, "d": 0.7, "e": 0.8}, 0.05, list("abcde"))
    assert h2["a"]["reject"] and not h2["b"]["reject"]


def test_holm_ten_tests_first_level():
    p = {f"t{i}": v for i, v in enumerate([0.004, 0.0052, 0.001, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.9])}
    h = holm(p, 0.05, list(p.keys()))
    assert math.isclose(h["t2"]["level"], 0.005)      # first level 0.05/10
    assert h["t2"]["reject"] and h["t0"]["reject"]    # 0.001 < 0.005, 0.004 < 0.05/9
    assert h["t1"]["reject"]                           # 0.0052 < 0.05/8 = 0.00625
    assert not h["t3"]["reject"]


@pytest.mark.parametrize("seed", range(5))
def test_holm_matches_statsmodels_on_continuous_p(seed):
    rng = np.random.default_rng(seed)
    p = rng.uniform(0, 0.03, size=10) ** rng.uniform(0.5, 2, size=10)
    names = [f"x{i}" for i in range(10)]
    h = holm(dict(zip(names, p)), 0.05, names)
    rej, padj, _, _ = multipletests(p, alpha=0.05, method="holm")
    assert [h[n]["reject"] for n in names] == list(rej)
    assert np.allclose([h[n]["p_adjusted"] for n in names], padj)


def test_holm_rejects_bad_input():
    with pytest.raises(ValueError):
        holm({}, 0.05)
    with pytest.raises(ValueError):
        holm({"a": float("nan")}, 0.05)
    with pytest.raises(ValueError):
        holm({"a": 0.1}, 0.05, ["b"])


# ---------------------------------------------------------------- TOST
def test_tost_values():
    r = tost(0.0, 0.01, 100, 0.05)
    assert math.isclose(r["p_lower"], stats.t.sf(5.0, 100)) and math.isclose(r["p_upper"], stats.t.cdf(-5.0, 100))
    assert r["p_equivalence"] == max(r["p_lower"], r["p_upper"])
    r2 = tost(0.06, 0.01, 100, 0.05)  # outside the margin: equivalence p large
    assert r2["p_equivalence"] > 0.5
    # equivalence at level a <=> (1 - 2a) t interval inside the margin
    for mean in (0.0, 0.02, 0.03, 0.035):
        r3 = tost(mean, 0.008, 60, 0.05)
        q = stats.t.ppf(0.95, 60)
        inside = (mean - q * 0.008 > -0.05) and (mean + q * 0.008 < 0.05)
        assert (r3["p_equivalence"] < 0.05) == inside


# ---------------------------------------------------------------- McNemar
def test_mcnemar_hand_worked():
    a = np.array([1] * 10 + [0] * 2 + [1] * 30 + [0] * 8)
    b = np.array([0] * 10 + [1] * 2 + [1] * 30 + [0] * 8)
    r = mcnemar_exact(a, b)
    assert r["b_first_only"] == 10 and r["c_second_only"] == 2
    assert math.isclose(r["p"], 2 * (1 + 12 + 66) / 4096, rel_tol=1e-12)
    assert mcnemar_exact(np.ones(5, int), np.ones(5, int))["p"] == 1.0
    with pytest.raises(ValueError):
        mcnemar_exact(np.array([0, 2]), np.array([0, 1]))


# ---------------------------------------------------------------- bootstrap engine
def test_ratio_means_equal_explicit_resample():
    rng = np.random.default_rng(5)
    units = sorted([f"u{i:02d}" for i in range(12)])
    item_units = rng.choice(units, size=50)
    x = rng.normal(size=50)
    bt = ImageBootstrap(units, 30, seed=11)
    uidx = bt.unit_index(item_units)
    rm = bt.ratio_means(uidx, x)[:, 0]
    for b in range(30):
        vals = []
        for j, u in enumerate(units):
            vals.extend(list(x[item_units == u]) * int(bt.counts[b, j]))
        assert math.isclose(rm[b], np.mean(vals), rel_tol=1e-12)
    assert np.all(bt.counts.sum(axis=1) == len(units))


def test_same_seed_same_draws_and_sorted_units():
    a = ImageBootstrap(["a", "b", "c"], 50, 1)
    b = ImageBootstrap(["a", "b", "c"], 50, 1)
    assert np.array_equal(a.counts, b.counts)
    with pytest.raises(ValueError, match="sorted"):
        ImageBootstrap(["b", "a"], 5, 1)


def test_boot_p_two_sided():
    assert boot_p_two_sided(np.array([1.0, 2.0, 3.0, -1.0])) == 0.5
    assert boot_p_two_sided(np.array([1.0, 2.0])) == 0.0
    assert boot_p_two_sided(np.zeros(4)) == 1.0


# ---------------------------------------------------------------- AUROC
@pytest.mark.parametrize("seed", range(4))
def test_auroc_unweighted_matches_sklearn_with_ties(seed):
    rng = np.random.default_rng(seed)
    s = np.round(rng.uniform(0.25, 1, 300), 2)
    y = (rng.uniform(size=300) < s).astype(int)
    assert math.isclose(auroc_weighted(s, y, np.ones((1, 300)))[0], roc_auc_score(y, s), rel_tol=1e-12)


def test_auroc_weighted_equals_expanded_copies():
    rng = np.random.default_rng(9)
    s = np.round(rng.uniform(0.25, 1, 40), 1)
    y = rng.integers(0, 2, 40)
    W = rng.integers(0, 4, size=(6, 40))
    got = auroc_weighted(s, y, W)
    for r in range(6):
        ss = np.repeat(s, W[r])
        yy = np.repeat(y, W[r])
        assert math.isclose(got[r], roc_auc_score(yy, ss), rel_tol=1e-12)


def test_auroc_one_class_raises():
    with pytest.raises(RuntimeError, match="one class"):
        auroc_weighted(np.array([0.3, 0.5]), np.array([1, 1]), np.ones((1, 2)))


# ---------------------------------------------------------------- ECE
def test_ece_bins_and_value():
    assert list(ece_bin_index([0.25, 0.3249, 0.325, 0.999, 1.0])) == [0, 0, 1, 9, 9]
    with pytest.raises(ValueError):
        ece_bin_index([0.2])
    conf = np.array([0.3, 0.3, 0.9, 0.95])
    corr = np.array([1, 0, 1, 1])
    # bin 0: acc 0.5, conf 0.3 -> |0.2| * 2/4; bin 8 (0.85-0.925): acc 1 conf 0.9 -> 0.1/4; bin 9: 0.05/4
    r = ece_point(conf, corr)
    assert math.isclose(r["ece"], (0.4 + 0.1 + 0.05) / 4, rel_tol=1e-12)


def test_ece_resampled_equals_expanded():
    rng = np.random.default_rng(3)
    units = [f"u{i}" for i in range(8)]
    iu = rng.choice(units, 60)
    conf = rng.uniform(0.25, 1, 60)
    corr = (rng.uniform(size=60) < conf).astype(float)
    bt = ImageBootstrap(sorted(units), 20, 2)
    uidx = bt.unit_index(iu)
    D, N = ece_unit_arrays(uidx, bt.J, conf, corr)
    got = ece_resampled(bt.counts, D, N)
    for b in range(20):
        w = bt.counts[b, uidx]
        assert math.isclose(got[b], ece_point(np.repeat(conf, w), np.repeat(corr, w))["ece"], rel_tol=1e-10)


# ---------------------------------------------------------------- contrasts and shares of variation
def test_contrast_identities_and_shares():
    rng = np.random.default_rng(8)
    n = 100
    w = pd.DataFrame({f"gap__{c}": rng.normal(size=n) for c in ("EN_EN", "EN_ZH", "ZH_EN", "ZH_ZH")})
    x, q, a, m, one = contrasts(w, "gap")
    d = x["ZH_ZH"] - x["EN_EN"]
    assert np.allclose(q + a, d)
    assert np.allclose(one["Q_minus_A"], q - a)
    sv = shares_of_variation(q, a, m)
    X = np.column_stack([x[c] for c in ("EN_EN", "EN_ZH", "ZH_EN", "ZH_ZH")])
    within = np.sum((X - X.mean(axis=1, keepdims=True)) ** 2)
    assert math.isclose(sv["ss_within"], within, rel_tol=1e-10)
    assert math.isclose(sum(sv["share"].values()), 1.0, rel_tol=1e-12)
    assert math.isclose(sv["ss"]["question"], n * q.mean() ** 2)


def test_icc_sanity():
    rng = np.random.default_rng(1)
    g = np.repeat(np.arange(200), 5)
    assert abs(icc_anova(rng.normal(size=1000), g)["rho"]) < 0.08
    y = rng.normal(size=200)[g] + 0.3 * rng.normal(size=1000)
    assert icc_anova(y, g)["rho"] > 0.8
