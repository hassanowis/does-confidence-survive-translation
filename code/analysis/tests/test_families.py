"""TOST classes, the H1a condition and Holm families on crafted per-model inputs (no data needed)."""
import numpy as np
import pytest
from scipy import stats

from analysis.hypotheses import families, verdicts
from analysis.stats_core import tost

SETTINGS = {"alpha": 0.05, "equivalence_margin": 0.05}


def _model(mean_d, se, acc_center, p_h1a, df=279, seed=0):
    t = mean_d / se
    p = float(2 * stats.t.sf(abs(t), df))
    q = stats.t.ppf(0.975, df)
    h2 = {x: {c: {"p": 0.5} for c in ("q", "a", "m")} for x in ("c", "g")}
    res = {"H1a": {"p_boot": p_h1a, "mcnemar": {"p": p_h1a}},
           "H1b": {"mean_d": mean_d, "se_cluster": se, "df": df, "p": p, "ci95_t": [mean_d - q * se, mean_d + q * se],
                   "tost": tost(mean_d, se, df, 0.05)},
           "H1c": {"p_boot": 0.5}, "H2": {"measures": h2}, "H3": {"p_boot": 0.5, "mcnemar": {"p": 0.5}},
           "H4": {"p_model": 0.5}}
    boot = np.random.default_rng(seed).normal(acc_center, 0.008, 10000)
    return res, {"H1a": boot}


def test_four_classes_and_h1a_condition():
    spec = {
        "different": (0.10, 0.01, -0.12, 0.0),                    # mu_d far from 0 and outside the margin
        "equivalent_cond": (0.0, 0.01, -0.10, 0.0),               # mu_d ~ 0, accuracy moved by 10 points
        "within": (0.02, 0.003, -0.10, 0.0),                       # both tests reject
        "inconclusive": (0.03, 0.03, 0.0, 0.6),                   # neither rejects
        "equivalent_nocond": (0.0, 0.012, 0.0, 0.7),              # equivalence but accuracy did not move
    }
    per, keep = {}, {}
    for i, (m, (md, se, ac, pa)) in enumerate(spec.items()):
        per[m], keep[m] = _model(md, se, ac, pa, seed=i)
    models = list(spec)
    fam = families(per, keep, models, SETTINGS)
    R = fam["readings"]
    assert R["different"]["H1b_class"] == "different"
    assert R["equivalent_cond"]["H1b_class"] == "equivalent"
    assert R["within"]["H1b_class"] == "different but within the margin"
    assert R["inconclusive"]["H1b_class"] == "inconclusive"
    assert R["equivalent_nocond"]["H1b_class"] == "equivalent"
    assert R["equivalent_cond"]["H1a_condition"] is True
    assert R["equivalent_nocond"]["H1a_condition"] is False
    assert R["different"]["H1b_important"] is True
    assert R["within"]["H1b_important"] is False
    V = verdicts(per, fam, models, SETTINGS)
    assert "the H1a condition holds" in V["equivalent_cond"]["H1b"]["verdict"]
    assert "only that mu_d is small" in V["equivalent_nocond"]["H1b"]["verdict"]
    # the TOST interval check inside families() agrees with the p-value decisions (it raises otherwise)
    for m in models:
        eq = fam["holm"]["H1b_equivalence"][m]
        if eq["reached"]:
            assert R[m]["H1b_tost_interval"]["inside_margin"] == eq["reject"]


def test_h1a_condition_fails_when_holm_interval_reaches_margin():
    # accuracy moved 6 points but its Holm-level interval reaches into (-0.05, 0.05): condition fails
    per, keep = {}, {}
    for i, m in enumerate(["a", "b", "c", "d", "e"]):
        per[m], keep[m] = _model(0.0, 0.01, -0.06 if m == "a" else 0.0, 0.0 if m == "a" else 0.8, seed=i)
    fam = families(per, keep, list("abcde"), SETTINGS)
    r = fam["readings"]["a"]
    assert fam["holm"]["H1a"]["a"]["reject"]
    assert r["H1a_interval_at_holm_level"]["ci"][1] > -0.05
    assert r["H1a_condition"] is False
