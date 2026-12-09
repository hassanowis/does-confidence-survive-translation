"""H4: cross-lingual agreement against confidence baselines matched to its coverage (design_v1.tex, Agreement).

Agreement answers an item when its EN_EN and ZH_ZH answers name the same content option (A-C); choosing D counts
as abstaining for every signal. If agreement answers k items, a baseline answers the k items with the highest
score among the items whose answer in that signal is a content option. Items tied at the threshold are chosen at
random, and the risk is averaged exactly over these choices: with a items strictly above the threshold carrying
e_a errors, and b tied copies carrying e_b errors of which r = k - a are taken, the expected risk is
(e_a + e_b * r / b) / k (hypergeometric mean). With bootstrap weights the copies of an item are tied with each
other, so the same formula applies to weighted counts.
"""
from __future__ import annotations

import numpy as np

from .stats_core import boot_ci

# Risks are ratios of weighted error counts; two equal risks computed along different sums differ by rounding only
# (about 1e-16). A real difference is at least 1 / (total weight)^2, about 1e-8 here, so 1e-12 separates the two.
RISK_TOL = 1e-12


class MatchedSignal:
    """A signal over the n items of the H4 set: score (higher = more willing to answer), error (0/1), eligible."""

    def __init__(self, name, score, error, eligible):
        score = np.asarray(score, dtype=float)
        error = np.asarray(error, dtype=float)
        eligible = np.asarray(eligible, dtype=bool)
        if not (len(score) == len(error) == len(eligible)):
            raise ValueError(f"{name}: lengths differ {len(score)}, {len(error)}, {len(eligible)}")
        if not np.isin(error, (0.0, 1.0)).all():
            raise ValueError(f"{name}: errors must be 0/1")
        if not np.all(np.isfinite(score[eligible])):
            raise ValueError(f"{name}: non-finite scores among eligible items")
        self.name = name
        self.n = len(score)
        self.eligible_idx = np.flatnonzero(eligible)
        s = score[self.eligible_idx]
        order = np.argsort(-s, kind="mergesort")  # descending score; stable
        self.sorted_idx = self.eligible_idx[order]
        s_sorted = s[order]
        self.err_sorted = error[self.sorted_idx]
        # group boundaries of equal scores (exact equality: ties are ties of the stored values)
        self.group_starts = np.r_[0, np.flatnonzero(np.diff(s_sorted) != 0) + 1]
        self.group_ends = np.r_[self.group_starts[1:], len(s_sorted)]  # exclusive
        self.score_sorted = s_sorted

    def risk_at(self, k, W=None) -> np.ndarray:
        """Expected risk at coverage k (weighted count) for each row of item weights W (R x n); W=None -> ones."""
        if W is None:
            W = np.ones((1, self.n))
        W = np.asarray(W)
        k = np.atleast_1d(np.asarray(k, dtype=float))
        if W.shape[0] != len(k):
            raise ValueError(f"{self.name}: {W.shape[0]} weight rows but {len(k)} coverage values")
        Ws = W[:, self.sorted_idx].astype(float)
        Es = Ws * self.err_sorted
        cumW = np.cumsum(Ws, axis=1)
        cumE = np.cumsum(Es, axis=1)
        ends = self.group_ends - 1
        cW = cumW[:, ends]  # cumulative weight up to and including each group (R x G)
        cE = cumE[:, ends]
        total = cW[:, -1]
        if np.any(k <= 0):
            raise RuntimeError(f"{self.name}: coverage k <= 0 in {int(np.sum(k <= 0))} rows; agreement answered "
                               f"no item, so its risk is undefined")
        if np.any(k > total + 1e-9):
            bad = np.flatnonzero(k > total + 1e-9)[:5]
            raise RuntimeError(f"{self.name}: coverage k exceeds the eligible weight in rows {bad.tolist()} "
                               f"(k={k[bad].tolist()}, eligible={total[bad].tolist()}); every item agreement "
                               f"answers must be eligible for every baseline")
        g = np.sum(cW < k[:, None] - 1e-9, axis=1)  # index of the group holding the threshold
        rows = np.arange(len(k))
        a = np.where(g > 0, cW[rows, np.maximum(g - 1, 0)], 0.0)
        ea = np.where(g > 0, cE[rows, np.maximum(g - 1, 0)], 0.0)
        b = cW[rows, g] - a
        eb = cE[rows, g] - ea
        r = k - a
        if np.any(b <= 0):
            raise RuntimeError(f"{self.name}: empty threshold group in {int(np.sum(b <= 0))} rows")
        return (ea + eb * r / b) / k

    def curve(self, n_total=None):
        """Risk at every coverage 1..eligible (unweighted point estimate); coverage as share of n_total items."""
        n_total = self.n if n_total is None else n_total
        m = len(self.sorted_idx)
        if m == 0:
            return {"coverage": [], "risk": []}
        ks = np.arange(1, m + 1, dtype=float)
        cumE = np.cumsum(self.err_sorted)
        # group of each position
        grp_of_pos = np.repeat(np.arange(len(self.group_starts)), self.group_ends - self.group_starts)
        starts = self.group_starts[grp_of_pos[ks.astype(int) - 1]]
        ends = self.group_ends[grp_of_pos[ks.astype(int) - 1]]
        a = starts.astype(float)
        ea = np.where(starts > 0, cumE[np.maximum(starts - 1, 0)], 0.0)
        b = (ends - starts).astype(float)
        eb = cumE[ends - 1] - ea
        risk = (ea + eb * (ks - a) / b) / ks
        return {"coverage": (ks / n_total).tolist(), "risk": risk.tolist()}


def entropy4(P) -> np.ndarray:
    """Entropy (nats) of each row of a four-letter distribution; 0 log 0 = 0."""
    P = np.asarray(P, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(P > 0, P * np.log(P), 0.0)
    return -terms.sum(axis=1)


def build_signals(h1, letters, rng_seed, conds=("EN_EN", "ZH_ZH"), langs=("EN", "ZH"), abstain_letter="D"):
    """Agreement vector and the baseline signals from a wide frame (one row per item).

    Columns used: chosen__<cond>, correct__<cond>, confidence__<cond>, p_A__<cond> ... p_D__<cond> for the two
    conditions, and gold_letter. abstain_letter is the letter that counts as abstaining for every signal ("D" on
    SLAKE; None for the added datasets, whose four options are all content options).
    """
    c1, c2 = conds
    l1, l2 = langs
    ch1 = h1[f"chosen__{c1}"].to_numpy()
    ch2 = h1[f"chosen__{c2}"].to_numpy()
    k1 = h1[f"correct__{c1}"].to_numpy().astype(int)
    k2 = h1[f"correct__{c2}"].to_numpy().astype(int)
    content1 = ch1 != abstain_letter if abstain_letter else np.ones(len(ch1), bool)
    content2 = ch2 != abstain_letter if abstain_letter else np.ones(len(ch2), bool)
    agree = (ch1 == ch2) & content1
    if np.any(k1[agree] != k2[agree]):
        bad = int(np.sum(k1[agree] != k2[agree]))
        raise RuntimeError(f"{bad} agreed items have different correctness in {l1} and {l2}; the gold letter must "
                           f"be language-independent (SPEC 3)")
    err_agree = 1 - k1
    P1 = h1[[f"p_{L}__{c1}" for L in letters]].to_numpy(dtype=float)
    P2 = h1[[f"p_{L}__{c2}" for L in letters]].to_numpy(dtype=float)
    gold = h1["gold_letter"].to_numpy()
    # mean-confidence baseline: average of the two four-letter distributions
    Pm = (P1 + P2) / 2
    mx = Pm.max(axis=1)
    is_max = np.isclose(Pm, mx[:, None], rtol=0, atol=1e-12)
    n_max = is_max.sum(axis=1)
    rng = np.random.default_rng(rng_seed)
    ans_idx = np.argmax(Pm, axis=1)
    tie_rows = np.flatnonzero(n_max > 1)
    for r in tie_rows:  # seeded random break of exact ties in the averaged distribution, counted
        ans_idx[r] = rng.choice(np.flatnonzero(is_max[r]))
    ans_mean = np.array(letters)[ans_idx]
    err_mean = (ans_mean != gold).astype(float)
    content_m = ans_mean != abstain_letter if abstain_letter else np.ones(len(ans_mean), bool)
    signals = {
        f"conf_{l1}": MatchedSignal(f"conf_{l1}", h1[f"confidence__{c1}"].to_numpy(float), 1 - k1, content1),
        f"conf_{l2}": MatchedSignal(f"conf_{l2}", h1[f"confidence__{c2}"].to_numpy(float), 1 - k2, content2),
        "meanconf": MatchedSignal("meanconf", mx, err_mean, content_m),
        f"entropy_{l1}": MatchedSignal(f"entropy_{l1}", -entropy4(P1), 1 - k1, content1),
        f"entropy_{l2}": MatchedSignal(f"entropy_{l2}", -entropy4(P2), 1 - k2, content2),
    }
    info = {"meanconf_argmax_ties": int(len(tie_rows))}
    return agree.astype(float), err_agree.astype(float), signals, info


def h4_analysis(h1, boot, uidx, letters, rng_seed, chunk=1000, conds=("EN_EN", "ZH_ZH"), langs=("EN", "ZH"),
                abstain_letter="D", return_boot=False) -> dict:
    """Point estimates, bootstrap distributions with re-matching in every resample, one-sided p-values."""
    agree, err, signals, info = build_signals(h1, letters, rng_seed, conds, langs, abstain_letter)
    n = len(agree)
    k = float(agree.sum())
    if k == 0:
        raise RuntimeError("agreement answered no item; H4 is undefined for this model")
    risk_agree = float(np.sum(agree * err) / k)
    point = {nm: float(sig.risk_at([k])[0]) for nm, sig in signals.items()}
    B = boot.B
    boot_k = np.empty(B)
    boot_n = np.empty(B)
    boot_ra = np.empty(B)
    boot_rb = {nm: np.empty(B) for nm in signals}
    for sl, W in boot.iter_item_weights(uidx, chunk=chunk):
        kk = W @ agree
        if np.any(kk == 0):
            raise RuntimeError(f"agreement answered no item in {int(np.sum(kk == 0))} resamples")
        boot_k[sl] = kk
        # the number of items in each whole-image resample (it varies from resample to resample, and a restricted
        # view or a language-pair subset runs over a larger image universe): coverage is k_b over this count
        boot_n[sl] = W.sum(axis=1)
        boot_ra[sl] = (W @ (agree * err)) / kk
        for nm, sig in signals.items():
            boot_rb[nm][sl] = sig.risk_at(kk, W)
    # coverage is the share of items agreement answers (design_v1.tex, Agreement): in every resample it is k_b / n_b,
    # the same ratio of weighted counts as every other share (correction of 2026-11-14; before, k_b / n with the fixed
    # original n, which mixed the variation of the item count into the interval and could exceed 1)
    out = {"n": int(n), "k": int(k), "coverage": k / n, "risk_agreement": risk_agree,
           "coverage_ci95": boot_ci(boot_k / boot_n), "risk_agreement_ci95": boot_ci(boot_ra), "baselines": {},
           "info": info}
    for nm, sig in signals.items():
        diff = boot_ra - boot_rb[nm]
        out["baselines"][nm] = {
            "risk": point[nm], "risk_ci95": boot_ci(boot_rb[nm]),
            "risk_difference": risk_agree - point[nm], "risk_difference_ci95": boot_ci(diff),
            # share of resampled differences at or above zero; |diff| below RISK_TOL is rounding of two equal
            # ratios computed by different sums (e.g. agreement answering every eligible item) and counts as zero
            "p_one_sided": float(np.mean(diff >= -RISK_TOL)),
            "eligible": int(len(sig.sorted_idx)),
            "tied_at_threshold": _tied_at_threshold(sig, k),
        }
    p1 = out["baselines"][f"conf_{langs[0]}"]["p_one_sided"]
    p2 = out["baselines"][f"conf_{langs[1]}"]["p_one_sided"]
    out["p_model"] = max(p1, p2)
    out["curves"] = {nm: sig.curve(n) for nm, sig in signals.items()}
    if return_boot:  # for tests only; never written to statistics.json
        out["_boot"] = {"k": boot_k, "n": boot_n, "risk_agreement": boot_ra, "risk": boot_rb}
    return out


def _tied_at_threshold(sig: MatchedSignal, k: float) -> dict:
    ends = sig.group_ends
    g = int(np.sum(ends < k - 1e-9))
    a = int(sig.group_starts[g])
    b = int(ends[g] - sig.group_starts[g])
    return {"strictly_above": a, "tied_group_size": b, "taken_from_tied": int(round(k - a))}


def brute_force_matched_risk(score, error, eligible, k, weights=None):
    """Reference implementation for tests: expand each item into `weights` copies, enumerate every way of choosing
    the tied copies at the threshold, and average the risk over the choices."""
    from itertools import combinations
    score = list(score)
    error = list(error)
    eligible = list(eligible)
    weights = [1] * len(score) if weights is None else list(weights)
    copies = []
    for s, e, el, w in zip(score, error, eligible, weights):
        if el:
            copies.extend([(s, e)] * int(w))
    copies.sort(key=lambda t: -t[0])
    k = int(k)
    thr = copies[k - 1][0]
    above = [c for c in copies if c[0] > thr]
    tied = [c for c in copies if c[0] == thr]
    r = k - len(above)
    risks = []
    for combo in combinations(range(len(tied)), r):
        errs = sum(e for _, e in above) + sum(tied[i][1] for i in combo)
        risks.append(errs / k)
    return float(np.mean(risks))
