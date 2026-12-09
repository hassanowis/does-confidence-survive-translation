"""H4: exact tie averaging against brute-force enumeration, the D-abstains rule, and re-matching in resamples."""
import math

import numpy as np
import pandas as pd
import pytest

from analysis.abstention import MatchedSignal, brute_force_matched_risk, build_signals, h4_analysis
from analysis.stats_core import ImageBootstrap


@pytest.mark.parametrize("seed", range(6))
def test_tie_averaging_matches_brute_force_unweighted(seed):
    rng = np.random.default_rng(seed)
    n = 12
    score = rng.choice([0.4, 0.5, 0.6, 0.7], size=n)  # heavy ties
    err = rng.integers(0, 2, size=n).astype(float)
    elig = rng.uniform(size=n) < 0.85
    sig = MatchedSignal("s", score, err, elig)
    m = int(elig.sum())
    for k in range(1, m + 1):
        got = sig.risk_at([k])[0]
        ref = brute_force_matched_risk(score, err, elig, k)
        assert math.isclose(got, ref, rel_tol=1e-12, abs_tol=1e-12), (k, got, ref)
    cv = sig.curve()
    for k in range(1, m + 1):
        assert math.isclose(cv["risk"][k - 1], brute_force_matched_risk(score, err, elig, k), rel_tol=1e-12)
        assert math.isclose(cv["coverage"][k - 1], k / n)


@pytest.mark.parametrize("seed", range(6))
def test_tie_averaging_matches_brute_force_weighted(seed):
    """Bootstrap weights: copies of an item are tied with each other and with equal scores."""
    rng = np.random.default_rng(100 + seed)
    n = 8
    score = rng.choice([0.3, 0.6, 0.9], size=n)
    err = rng.integers(0, 2, size=n).astype(float)
    elig = np.ones(n, bool)
    elig[0] = False
    sig = MatchedSignal("s", score, err, elig)
    W = rng.integers(0, 3, size=(5, n))
    W[:, 1] = np.maximum(W[:, 1], 1)
    for r in range(5):
        total = int(W[r, elig].sum())
        for k in range(1, total + 1):
            got = sig.risk_at([k], W[r:r + 1])[0]
            ref = brute_force_matched_risk(score, err, elig, k, weights=W[r])
            assert math.isclose(got, ref, rel_tol=1e-12, abs_tol=1e-12), (r, k, got, ref)


def test_coverage_above_eligible_raises():
    sig = MatchedSignal("s", [0.5, 0.6], [0, 1], [True, False])
    with pytest.raises(RuntimeError, match="exceeds the eligible"):
        sig.risk_at([2])
    with pytest.raises(RuntimeError, match="k <= 0"):
        sig.risk_at([0])


def _frame(chE, chZ, gold, PE, PZ):
    df = pd.DataFrame({"gold_letter": gold, "chosen__EN_EN": chE, "chosen__ZH_ZH": chZ})
    for cond, ch, P in (("EN_EN", chE, PE), ("ZH_ZH", chZ, PZ)):
        P = np.asarray(P, float)
        for k, L in enumerate("ABCD"):
            df[f"p_{L}__{cond}"] = P[:, k]
        idx = np.searchsorted(np.array(list("ABCD")), ch)
        df[f"confidence__{cond}"] = P[np.arange(len(P)), idx]
        df[f"correct__{cond}"] = (np.array(ch) == np.array(gold)).astype(int)
    return df


def test_d_counts_as_abstaining_for_every_signal():
    gold = ["A", "A", "B", "C"]
    chE = ["A", "D", "B", "A"]
    chZ = ["A", "D", "C", "A"]
    PE = [[.7, .1, .1, .1], [.1, .1, .1, .7], [.1, .6, .2, .1], [.5, .2, .2, .1]]
    PZ = [[.6, .2, .1, .1], [.1, .1, .2, .6], [.1, .2, .6, .1], [.5, .3, .1, .1]]
    agree, err, sig, info = build_signals(_frame(chE, chZ, gold, PE, PZ), list("ABCD"), 1)
    assert list(agree) == [1, 0, 0, 1]          # both D is not agreement
    assert list(err[[0, 3]]) == [0, 1]
    assert sig["conf_EN"].eligible_idx.tolist() == [0, 2, 3]   # item 1 chose D in EN
    assert sig["conf_ZH"].eligible_idx.tolist() == [0, 2, 3]
    assert sig["meanconf"].eligible_idx.tolist() == [0, 2, 3]  # averaged distribution picks D on item 1
    assert sig["entropy_EN"].eligible_idx.tolist() == [0, 2, 3]


def test_agreement_with_different_correctness_raises():
    df = _frame(["A"], ["A"], ["A"], [[.7, .1, .1, .1]], [[.7, .1, .1, .1]])
    df["correct__ZH_ZH"] = 0
    with pytest.raises(RuntimeError, match="language-independent"):
        build_signals(df, list("ABCD"), 1)


def test_h4_rematches_coverage_in_every_resample():
    rng = np.random.default_rng(2)
    n = 40
    gold = rng.choice(list("ABC"), n)
    chE = np.where(rng.uniform(size=n) < 0.7, gold, rng.choice(list("ABCD"), n))
    chZ = np.where(rng.uniform(size=n) < 0.6, gold, rng.choice(list("ABCD"), n))

    def dist(ch):
        P = rng.dirichlet([1, 1, 1, 1], n) * 0.4
        idx = np.searchsorted(np.array(list("ABCD")), ch)
        P[np.arange(n), idx] += np.round(rng.uniform(0.3, 0.6, n), 1)  # ties across items
        return P / P.sum(axis=1, keepdims=True)

    df = _frame(chE, chZ, gold, dist(chE), dist(chZ))
    units = [f"u{i:02d}" for i in range(10)]
    df["unit"] = rng.choice(units, n)
    bt = ImageBootstrap(sorted(units), 25, 3)
    uidx = bt.unit_index(df["unit"])
    res = h4_analysis(df, bt, uidx, list("ABCD"), 1, return_boot=True)
    agree, err, sig, _ = build_signals(df, list("ABCD"), 1)
    bs = res["_boot"]
    for b in (0, 7, 19):  # each resample: coverage recomputed, both baselines matched again, brute force reference
        w = bt.counts[b, uidx]
        k = int((w * agree).sum())
        assert bs["k"][b] == k
        assert math.isclose(bs["risk_agreement"][b], float((w * agree * err).sum() / k), rel_tol=1e-12)
        for lang in ("EN", "ZH"):
            c = f"{lang}_{lang}"
            ref = brute_force_matched_risk(df[f"confidence__{c}"].to_numpy(), 1 - df[f"correct__{c}"].to_numpy(),
                                           df[f"chosen__{c}"].to_numpy() != "D", k, weights=w)
            assert math.isclose(bs["risk"][f"conf_{lang}"][b], ref, rel_tol=1e-12, abs_tol=1e-12)
    diffE = bs["risk_agreement"] - bs["risk"]["conf_EN"]
    assert res["baselines"]["conf_EN"]["p_one_sided"] == float(np.mean(diffE >= -1e-12))
    # differences of exactly equal risks are only rounding: none lies in (-1e-12, 0) unless the risks are equal
    near = (diffE < 0) & (diffE >= -1e-12)
    assert not near.any() or np.allclose(bs["risk_agreement"][near], bs["risk"]["conf_EN"][near], rtol=0, atol=1e-12)
    assert res["p_model"] == max(res["baselines"]["conf_EN"]["p_one_sided"], res["baselines"]["conf_ZH"]["p_one_sided"])
    assert res["k"] == int(agree.sum())
