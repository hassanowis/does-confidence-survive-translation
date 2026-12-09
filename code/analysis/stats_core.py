"""Statistical building blocks used by every hypothesis (design_v1.tex, "Images as units and Holm's method").

- cluster_mean_test: SE = (1/n) sqrt(J/(J-1) sum_j T_j^2), T_j = sum over image j of (x_i - xbar); t with J-1 df.
- iid_mean_test: the item-level version (SE = sd/sqrt(n), n-1 df), used only for the image-vs-item sensitivity row.
- tost: two one-sided t-tests against +-delta, equivalence p = larger one-sided p.
- holm: step-down, the j-th smallest of k p-values is compared with alpha/(k+1-j) and the steps stop at the first
  p-value that is NOT BELOW its level (strict "<", as design_v1.tex words it).
- mcnemar_exact: exact binomial test on the discordant pairs.
- ImageBootstrap: one fixed matrix of whole-image resample counts (B x J), drawn once with the seed and shared by
  every measure. A resampled statistic over items uses item weight = count of the item's image.
- auroc_weighted, ece arrays: weighted versions so that bootstrap resamples are exact multiset statistics.
- auroc_leave_one_out, jackknife_auroc_difference: the item-level (items as independent) counterpart of the H1c
  image bootstrap for the sensitivity row "item-level instead of image-level tests" (author decision 2026-11-14).
- boot_summary_defined: interval and p-value of a measure over the resamples where it is defined (rule of
  2026-11-09, before any model output): a resample where the measure is undefined (AUROC with only one answer
  class) is dropped for that measure only, the count is recorded, and the interval is marked "unreliable" when more
  than MAX_DROPPED_SHARE of the pre-registered resamples were dropped. The draws themselves never change.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import stats


# ----------------------------------------------------------------------------------------------- mean tests
def _check_vector(x, name):
    x = np.asarray(x, dtype=float)
    if x.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {x.shape}")
    if len(x) == 0:
        raise ValueError(f"{name} is empty: a test on zero items is not a test")
    bad = int((~np.isfinite(x)).sum())
    if bad:
        raise ValueError(f"{name} has {bad} non-finite values out of {len(x)}")
    return x


NO_VARIATION = "no variation: every item has the same value, so the t-test is undefined"


def _zero_se_result(mean, n, J, df, level, what):
    """The result of a mean test whose standard error is 0: estimate kept, test and interval undefined (None)."""
    return {"mean": mean, "se": 0.0, "t": None, "df": int(df), "p": None, "n": int(n), "J": int(J), "sd": 0.0,
            "ci": None, "ci_level": level, "status": f"{NO_VARIATION} ({what}: mean {mean:.6g} on n={n}, J={J})"}


def cluster_mean_test(x, groups, level=0.95, zero_se="raise", what="x") -> dict:
    """Mean of item values with the image-level (cluster) standard error and a t-test with J-1 df.

    zero_se: what to do when the SE is 0 (every item value identical, e.g. a model that never declines in any
    condition). "raise" (default) raises ValueError with the values. "report" returns the mean with se 0,
    t/p/ci None and a `status` naming the case, for descriptive contrasts and for decision tests whose caller
    records the model as undecidable (hypotheses.families enters such a test in Holm as not rejected).
    """
    if zero_se not in ("raise", "report"):
        raise ValueError(f"zero_se must be 'raise' or 'report', got {zero_se!r}")
    x = _check_vector(x, "x")
    groups = np.asarray(groups)
    if len(groups) != len(x):
        raise ValueError(f"x has {len(x)} values but groups has {len(groups)}")
    uniq, inv = np.unique(groups, return_inverse=True)
    J = len(uniq)
    n = len(x)
    if J < 2:
        raise ValueError(f"cluster SE needs at least 2 images, got J={J} for n={n} items ({what})")
    mean = float(x.mean())
    T = np.bincount(inv, weights=x - mean, minlength=J)
    se = math.sqrt(J / (J - 1) * float(np.sum(T ** 2))) / n
    df = J - 1
    if not se > 0:
        if zero_se == "report":
            return _zero_se_result(mean, n, J, df, level, what)
        raise ValueError(f"cluster SE of {what} is {se} (n={n}, J={J}, mean={mean}); every item value is identical "
                         f"within the resolution of the data, the t statistic is undefined")
    t = mean / se
    p = float(2 * stats.t.sf(abs(t), df))
    q = stats.t.ppf(1 - (1 - level) / 2, df)
    return {"mean": mean, "se": se, "t": float(t), "df": int(df), "p": p, "n": int(n), "J": int(J),
            "sd": float(np.std(x, ddof=1)) if n > 1 else float("nan"),
            "ci": [mean - q * se, mean + q * se], "ci_level": level, "status": "tested"}


def iid_mean_test(x, level=0.95, zero_se="raise", what="x") -> dict:
    """Item-level t-test (items treated as independent); only for the image-vs-item sensitivity comparison.
    zero_se as in cluster_mean_test."""
    if zero_se not in ("raise", "report"):
        raise ValueError(f"zero_se must be 'raise' or 'report', got {zero_se!r}")
    x = _check_vector(x, "x")
    n = len(x)
    if n < 2:
        raise ValueError(f"item-level t-test needs n >= 2, got {n} ({what})")
    mean = float(x.mean())
    se = float(np.std(x, ddof=1) / math.sqrt(n))
    df = n - 1
    if not se > 0:
        if zero_se == "report":
            return _zero_se_result(mean, n, n, df, level, what)
        raise ValueError(f"item-level SE of {what} is {se} for n={n}: all values identical")
    t = mean / se
    q = stats.t.ppf(1 - (1 - level) / 2, df)
    return {"mean": mean, "se": se, "t": float(t), "df": int(df), "p": float(2 * stats.t.sf(abs(t), df)),
            "n": int(n), "ci": [mean - q * se, mean + q * se], "ci_level": level, "status": "tested"}


def t_interval(mean, se, df, level):
    q = stats.t.ppf(1 - (1 - level) / 2, df)
    return [float(mean - q * se), float(mean + q * se)]


def tost(mean, se, df, delta) -> dict:
    """Two one-sided tests of H0: mu <= -delta and H0: mu >= +delta. Equivalence p = the larger p."""
    if not se > 0:
        raise ValueError(f"TOST needs se > 0, got {se}")
    if not delta > 0:
        raise ValueError(f"TOST needs delta > 0, got {delta}")
    t_low = (mean + delta) / se
    t_high = (mean - delta) / se
    p_low = float(stats.t.sf(t_low, df))   # rejects mu <= -delta when mean is well above -delta
    p_high = float(stats.t.cdf(t_high, df))  # rejects mu >= +delta when mean is well below +delta
    return {"p_lower": p_low, "p_upper": p_high, "p_equivalence": max(p_low, p_high),
            "t_lower": float(t_low), "t_upper": float(t_high), "delta": float(delta)}


# ----------------------------------------------------------------------------------------------- Holm
def holm(pvalues: dict, alpha: float, order: list | None = None) -> dict:
    """Holm's step-down method.

    pvalues: name -> p. `order` breaks ties between equal p-values (default: insertion order).
    Returns name -> {p, rank, level, reached, reject, p_adjusted, k}. The model ranked j-th of k is tested at
    alpha/(k+1-j); the steps stop at the first p-value that is not below its level.
    """
    if not pvalues:
        raise ValueError("Holm called with no p-values")
    names = list(pvalues.keys()) if order is None else list(order)
    if sorted(names) != sorted(pvalues.keys()):
        raise ValueError(f"Holm order {names} does not match the p-value names {list(pvalues.keys())}")
    for nm in names:
        p = pvalues[nm]
        if p is None or not (0.0 <= float(p) <= 1.0) or math.isnan(float(p)):
            raise ValueError(f"Holm got an invalid p-value {p!r} for {nm!r}")
    k = len(names)
    tie_rank = {nm: i for i, nm in enumerate(names)}
    ranked = sorted(names, key=lambda nm: (float(pvalues[nm]), tie_rank[nm]))
    out = {}
    still = True
    running_max = 0.0
    for j, nm in enumerate(ranked, start=1):
        p = float(pvalues[nm])
        level = alpha / (k + 1 - j)
        reached = still
        reject = reached and (p < level)
        if not reject:
            still = False
        running_max = max(running_max, min(1.0, (k + 1 - j) * p))
        out[nm] = {"p": p, "rank": j, "level": level, "reached": bool(reached), "reject": bool(reject),
                   "p_adjusted": running_max, "k": k}
    return out


# ----------------------------------------------------------------------------------------------- McNemar
def mcnemar_exact(x_first, x_second) -> dict:
    """Exact McNemar test on paired 0/1 outcomes. b = (1, 0) pairs, c = (0, 1) pairs."""
    a = np.asarray(x_first)
    b_ = np.asarray(x_second)
    if a.shape != b_.shape or a.ndim != 1:
        raise ValueError(f"McNemar needs two equal 1-D vectors, got {a.shape} and {b_.shape}")
    if len(a) == 0:
        raise ValueError("McNemar on zero pairs")
    for v, nm in ((a, "first"), (b_, "second")):
        bad = ~np.isin(v, (0, 1))
        if bad.any():
            raise ValueError(f"McNemar {nm} vector has {int(bad.sum())} values outside {{0,1}}: "
                             f"{np.unique(v[bad])[:10]}")
    b = int(np.sum((a == 1) & (b_ == 0)))
    c = int(np.sum((a == 0) & (b_ == 1)))
    if b + c == 0:
        p = 1.0
    else:
        p = float(stats.binomtest(min(b, c), b + c, 0.5, alternative="two-sided").pvalue)
    return {"b_first_only": b, "c_second_only": c, "discordant": b + c, "n": int(len(a)), "p": min(1.0, p)}


# ----------------------------------------------------------------------------------------------- bootstrap
def boot_p_two_sided(boot) -> float:
    """Twice the smaller tail share of the bootstrap distribution about zero (capped at 1)."""
    boot = np.asarray(boot, dtype=float)
    if boot.ndim != 1 or len(boot) == 0:
        raise ValueError(f"bootstrap vector has shape {boot.shape}")
    if not np.all(np.isfinite(boot)):
        raise ValueError(f"bootstrap vector has {int((~np.isfinite(boot)).sum())} non-finite values")
    lo = float(np.mean(boot <= 0))
    hi = float(np.mean(boot >= 0))
    return min(1.0, 2 * min(lo, hi))


def boot_ci(boot, level=0.95):
    boot = np.asarray(boot, dtype=float)
    if not np.all(np.isfinite(boot)):
        raise ValueError(f"bootstrap vector has {int((~np.isfinite(boot)).sum())} non-finite values")
    q = (1 - level) / 2
    lo, hi = np.quantile(boot, [q, 1 - q])
    return [float(lo), float(hi)]


# A bootstrap interval is marked "unreliable" when more than this share of the pre-registered resamples was dropped
# for its measure (undefined there, or holding none of the subset's images). Rule of 2026-11-09 (Phase 5 round 2,
# analysis fix B2), set before any model output.
MAX_DROPPED_SHARE = 0.01


def dropped_resamples_info(n_dropped, B_total, n_undefined=None, n_without_subset=None) -> dict:
    """Count of dropped resamples against the pre-registered total and the reliability label of the interval."""
    if B_total < 1:
        raise ValueError(f"B_total must be >= 1, got {B_total}")
    if not 0 <= n_dropped <= B_total:
        raise ValueError(f"dropped resamples {n_dropped} outside [0, {B_total}]")
    share = n_dropped / B_total
    out = {"resamples_total": int(B_total), "resamples_used": int(B_total - n_dropped),
           "resamples_dropped": int(n_dropped), "dropped_share": float(share),
           "interval_reliability": "unreliable" if share > MAX_DROPPED_SHARE else "reliable",
           "unreliable_above_share": MAX_DROPPED_SHARE}
    if n_undefined is not None:
        out["dropped_measure_undefined"] = int(n_undefined)
    if n_without_subset is not None:
        out["dropped_without_subset_images"] = int(n_without_subset)
    return out


def boot_summary_defined(boot, B_total=None, level=0.95, what="measure") -> dict:
    """Percentile interval and two-sided p of a bootstrap vector over the resamples where the measure is defined.

    NaN marks a resample where the measure is undefined (e.g. AUROC of a resample holding only one answer class);
    those resamples are dropped for this measure only. +-inf is never a valid value and raises. B_total is the
    number of pre-registered resamples the vector stands for (default its length; larger when the vector comes from
    a restricted view that already left out resamples without the subset's images): every resample missing from the
    vector, or NaN in it, counts as dropped. With no defined resample the interval and p are None (status says so).
    """
    boot = np.asarray(boot, dtype=float)
    if boot.ndim != 1:
        raise ValueError(f"bootstrap vector of {what} has shape {boot.shape}")
    if np.any(np.isinf(boot)):
        raise ValueError(f"bootstrap vector of {what} has {int(np.isinf(boot).sum())} infinite values")
    B_total = len(boot) if B_total is None else int(B_total)
    if B_total < len(boot):
        raise ValueError(f"B_total {B_total} is below the length {len(boot)} of the bootstrap vector of {what}")
    ok = ~np.isnan(boot)
    n_undef = int((~ok).sum())
    n_absent = B_total - len(boot)
    info = dropped_resamples_info(n_undef + n_absent, B_total, n_undefined=n_undef, n_without_subset=n_absent)
    if not ok.any():
        return {"ci": None, "p": None, "bootstrap": info,
                "status": f"undefined: {what} is undefined in every one of the {len(boot)} resamples"}
    return {"ci": boot_ci(boot[ok], level), "p": boot_p_two_sided(boot[ok]), "bootstrap": info,
            "status": "estimated" + ("" if info["resamples_dropped"] == 0 else
                                     f"; {info['resamples_dropped']} of {B_total} resamples dropped for {what} "
                                     f"(interval {info['interval_reliability']})")}


class ImageBootstrap:
    """Whole-image resampling counts drawn once: counts[b, j] = times image j appears in resample b.

    Every measure of the analysis uses these same draws. A measure over a subset of items uses the counts of the
    images those items belong to; images outside the subset simply contribute nothing.
    """

    def __init__(self, unit_ids, B: int, seed: int):
        unit_ids = list(unit_ids)
        if len(unit_ids) < 2:
            raise ValueError(f"bootstrap needs at least 2 units, got {len(unit_ids)}")
        if len(set(unit_ids)) != len(unit_ids):
            raise ValueError("bootstrap unit ids are not unique")
        if sorted(unit_ids) != unit_ids:
            raise ValueError("bootstrap unit ids must be passed sorted so the draws are reproducible")
        if B < 1:
            raise ValueError(f"B must be >= 1, got {B}")
        self.unit_ids = unit_ids
        self.index = {u: i for i, u in enumerate(unit_ids)}
        self.J = len(unit_ids)
        self.B = int(B)
        self.seed = int(seed)
        rng = np.random.default_rng(self.seed)
        self.counts = rng.multinomial(self.J, np.full(self.J, 1.0 / self.J), size=self.B).astype(np.int32)
        self.parent_B = self.B                       # pre-registered resamples this object stands for
        self.rows = np.arange(self.B)                # indices of its resamples among the shared draws

    def restricted(self, mask) -> "ImageBootstrap":
        """A view on the same shared draws that keeps only the resamples where mask is True (same rows, same
        order, same unit index). Used for a subset whose images are absent from some resamples; parent_B keeps the
        pre-registered total so that the number left out is always reported."""
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != (self.B,):
            raise ValueError(f"restriction mask has shape {mask.shape}, expected ({self.B},)")
        if not mask.any():
            raise ValueError("restriction mask keeps no resample")
        view = object.__new__(ImageBootstrap)
        view.unit_ids = self.unit_ids
        view.index = self.index
        view.J = self.J
        view.seed = self.seed
        view.counts = self.counts[mask]
        view.B = int(mask.sum())
        view.parent_B = self.parent_B
        view.rows = self.rows[mask]
        return view

    def unit_index(self, units) -> np.ndarray:
        missing = sorted({u for u in units if u not in self.index})
        if missing:
            raise ValueError(f"{len(missing)} units are not in the bootstrap universe, e.g. {missing[:5]}")
        return np.fromiter((self.index[u] for u in units), dtype=np.int64, count=len(units))

    def unit_sums(self, uidx, X) -> np.ndarray:
        """Per-unit sums of the item columns X (n x m) -> J x m."""
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X[:, None]
        out = np.zeros((self.J, X.shape[1]))
        np.add.at(out, uidx, X)
        return out

    def subset_present(self, uidx) -> np.ndarray:
        """Boolean vector of length B: True where the resample holds at least one image of the items uidx."""
        have = np.zeros(self.J, dtype=bool)
        have[np.unique(np.asarray(uidx, dtype=np.int64))] = True
        return (self.counts[:, have] > 0).any(axis=1)

    def ratio_means(self, uidx, X, resamples=None) -> np.ndarray:
        """Resampled item means of the columns of X: B x m (sum of w_i x_i / sum of w_i).

        resamples: optional boolean mask of length B; only those resamples are used (rows of the result). The
        hypothesis tests never pass it, so a resample without items raises there; the descriptive sensitivity rows
        pass subset_present(uidx) and report how many resamples they left out.
        """
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X[:, None]
        if not np.all(np.isfinite(X)):
            raise ValueError(f"resampled means got {int((~np.isfinite(X)).sum())} non-finite item values")
        counts = self.counts
        if resamples is not None:
            resamples = np.asarray(resamples, dtype=bool)
            if resamples.shape != (self.B,):
                raise ValueError(f"resamples mask has shape {resamples.shape}, expected ({self.B},)")
            counts = self.counts[resamples]
        S = self.unit_sums(uidx, X)
        N = np.bincount(uidx, minlength=self.J).astype(float)
        num = counts @ S
        den = counts @ N
        if np.any(den == 0):
            raise RuntimeError(f"{int(np.sum(den == 0))} of {len(den)} resamples contain none of the "
                               f"{len(uidx)} items of this subset (its images are too few for the bootstrap)")
        return num / den[:, None]

    def weighted_sums(self, uidx, X) -> np.ndarray:
        """Resampled sums of the columns of X: B x m."""
        S = self.unit_sums(uidx, X)
        return self.counts @ S

    def iter_item_weights(self, uidx, chunk=1000):
        """Yield (row slice, B_chunk x n item-weight matrix)."""
        for start in range(0, self.B, chunk):
            stop = min(self.B, start + chunk)
            yield slice(start, stop), self.counts[start:stop][:, uidx]


# ----------------------------------------------------------------------------------------------- AUROC
def auroc_weighted(score, label, W, undefined="raise") -> np.ndarray:
    """AUROC of `score` for the 0/1 `label`, ties counted 1/2, for each row of item weights W (R x n).

    With W = ones((1, n)) this is the ordinary Mann-Whitney AUROC. A weighting with only one class present has no
    AUROC: undefined="raise" (default) raises; undefined="nan" returns NaN for those rows (bootstrap resamples, which
    boot_summary_defined then drops for this measure and counts).
    """
    if undefined not in ("raise", "nan"):
        raise ValueError(f"undefined must be 'raise' or 'nan', got {undefined!r}")
    score = np.asarray(score, dtype=float)
    label = np.asarray(label)
    W = np.asarray(W)
    if W.ndim != 2 or W.shape[1] != len(score) or len(label) != len(score):
        raise ValueError(f"AUROC shapes: score {score.shape}, label {label.shape}, W {W.shape}")
    if not np.isin(label, (0, 1)).all():
        raise ValueError(f"AUROC labels must be 0/1, got {np.unique(label)[:10]}")
    if not np.all(np.isfinite(score)):
        raise ValueError("AUROC scores contain non-finite values")
    order = np.argsort(score, kind="mergesort")
    s = score[order]
    y = label[order].astype(float)
    starts = np.r_[0, np.flatnonzero(np.diff(s) != 0) + 1]
    Ws = W[:, order].astype(float)
    pos = Ws * y
    neg = Ws - pos
    P_g = np.add.reduceat(pos, starts, axis=1)
    N_g = np.add.reduceat(neg, starts, axis=1)
    cumN_before = np.cumsum(N_g, axis=1) - N_g
    num = np.sum(P_g * (cumN_before + 0.5 * N_g), axis=1)
    den = P_g.sum(axis=1) * N_g.sum(axis=1)
    if np.any(den == 0):
        if undefined == "raise":
            raise RuntimeError(f"AUROC undefined in {int(np.sum(den == 0))} of {W.shape[0]} weightings: only one "
                               f"class present (n={len(score)}, positives={int(label.sum())})")
        out = np.full(W.shape[0], np.nan)
        ok = den != 0
        out[ok] = num[ok] / den[ok]
        return out
    return num / den


def auroc_leave_one_out(score, label):
    """The AUROC (ties 1/2) of the full sample and of every leave-one-item-out sample, exactly, from the placement
    counts: U = sum over positives of R_i, R_i = negatives below positive i plus half the tied ones, C_j = positives
    above negative j plus half the tied ones; leaving out positive i gives (U - R_i) / ((m - 1) n), leaving out
    negative j gives (U - C_j) / (m (n - 1)). Returns (full AUROC, vector of the n leave-one-out AUROCs); an entry is
    NaN where the leave-one-out sample holds one class only. Deterministic: no random draw."""
    score = np.asarray(score, dtype=float)
    label = np.asarray(label)
    if score.ndim != 1 or label.shape != score.shape:
        raise ValueError(f"AUROC shapes: score {score.shape}, label {label.shape}")
    if not np.isin(label, (0, 1)).all():
        raise ValueError(f"AUROC labels must be 0/1, got {np.unique(label)[:10]}")
    if not np.all(np.isfinite(score)):
        raise ValueError("AUROC scores contain non-finite values")
    y = label.astype(int)
    pos, neg = np.sort(score[y == 1]), np.sort(score[y == 0])
    m, n = len(pos), len(neg)
    if m == 0 or n == 0:
        raise RuntimeError(f"AUROC undefined: only one class present (n={len(score)}, positives={m})")
    lo, hi = np.searchsorted(neg, score, side="left"), np.searchsorted(neg, score, side="right")
    R = lo + 0.5 * (hi - lo)
    lo2, hi2 = np.searchsorted(pos, score, side="left"), np.searchsorted(pos, score, side="right")
    C = (m - hi2) + 0.5 * (hi2 - lo2)
    U = float(R[y == 1].sum())
    loo = np.full(len(score), np.nan)
    if m > 1:
        loo[y == 1] = (U - R[y == 1]) / ((m - 1) * n)
    if n > 1:
        loo[y == 0] = (U - C[y == 0]) / (m * (n - 1))
    return U / (m * n), loo


def jackknife_auroc_difference(score_a, label_a, score_b, label_b) -> dict:
    """Item-level test of the paired AUROC difference b - a (author decision of 2026-11-14 on finding v2-M1: the
    sensitivity analysis 'item-level instead of image-level tests' for H1c, as McNemar's test is for H1a). Each
    language keeps its own labels (correctness differs between EN_EN and ZH_ZH), so DeLong's paired test, which needs
    one set of labels, does not apply; the leave-one-item-out jackknife treats items as independent and needs no
    random draw: SE^2 = (N - 1)/N sum_i (theta_(i) - mean theta_(.))^2 with theta_(i) the difference without item i,
    z = (b - a) / SE, two-sided normal p. A description only; it decides nothing."""
    aA, looA = auroc_leave_one_out(score_a, label_a)
    aB, looB = auroc_leave_one_out(score_b, label_b)
    diff = aB - aA
    loo = looB - looA
    N = len(loo)
    base = {"difference": diff, "n": int(N), "method": "leave-one-item-out jackknife z-test (items as independent; "
                                                        "deterministic, no random draw)"}
    if np.isnan(loo).any():
        return {**base, "se": None, "z": None, "p": None,
                "status": "undefined: a leave-one-out sample holds one answer class only"}
    se = math.sqrt((N - 1) / N * float(np.sum((loo - loo.mean()) ** 2)))
    if not se > 0:
        return {**base, "se": 0.0, "z": None, "p": None, "status": NO_VARIATION}
    z = diff / se
    return {**base, "se": se, "z": float(z), "p": float(2 * stats.norm.sf(abs(z))), "status": "tested"}


# ----------------------------------------------------------------------------------------------- ECE
def ece_bin_index(conf, n_bins=10, lo=0.25, hi=1.0, tol=1e-6) -> np.ndarray:
    """Bin of each confidence on n_bins equal bins of [lo, hi]; left-closed, the last bin closed."""
    conf = np.asarray(conf, dtype=float)
    below = conf < lo - tol
    above = conf > hi + tol
    if below.any() or above.any():
        raise ValueError(f"{int(below.sum())} confidences below {lo} and {int(above.sum())} above {hi}: "
                         f"min {conf.min()}, max {conf.max()}; the chosen letter's probability must lie in "
                         f"[{lo}, {hi}]")
    width = (hi - lo) / n_bins
    idx = np.floor((np.clip(conf, lo, hi) - lo) / width).astype(int)
    return np.clip(idx, 0, n_bins - 1)


def ece_point(conf, correct, n_bins=10, lo=0.25, hi=1.0) -> dict:
    conf = np.asarray(conf, dtype=float)
    correct = np.asarray(correct, dtype=float)
    if len(conf) == 0:
        raise ValueError("ECE on zero items")
    b = ece_bin_index(conf, n_bins, lo, hi)
    n = len(conf)
    cnt = np.bincount(b, minlength=n_bins).astype(float)
    sc = np.bincount(b, weights=correct, minlength=n_bins)
    sp = np.bincount(b, weights=conf, minlength=n_bins)
    ece = float(np.sum(np.abs(sc - sp)) / n)
    with np.errstate(invalid="ignore", divide="ignore"):
        acc = np.where(cnt > 0, sc / cnt, np.nan)
        mconf = np.where(cnt > 0, sp / cnt, np.nan)
    edges = np.linspace(lo, hi, n_bins + 1)
    return {"ece": ece, "n": n, "bins": [
        {"lo": float(edges[k]), "hi": float(edges[k + 1]), "n": int(cnt[k]),
         "accuracy": None if cnt[k] == 0 else float(acc[k]),
         "mean_confidence": None if cnt[k] == 0 else float(mconf[k])} for k in range(n_bins)]}


def ece_unit_arrays(uidx, J, conf, correct, n_bins=10, lo=0.25, hi=1.0):
    """Per-unit, per-bin sums of (correct - confidence) and of counts: J x n_bins arrays (linear in weights)."""
    b = ece_bin_index(conf, n_bins, lo, hi)
    diff = np.asarray(correct, float) - np.asarray(conf, float)
    D = np.zeros((J, n_bins))
    N = np.zeros((J, n_bins))
    np.add.at(D, (uidx, b), diff)
    np.add.at(N, (uidx, b), 1.0)
    return D, N


def ece_resampled(counts, D, N) -> np.ndarray:
    """ECE in each resample from per-unit bin sums: sum_b |sum w (c - p)| / sum w."""
    Dw = counts @ D
    Nw = (counts @ N).sum(axis=1)
    if np.any(Nw == 0):
        raise RuntimeError(f"{int(np.sum(Nw == 0))} resamples contain no items for the ECE")
    return np.abs(Dw).sum(axis=1) / Nw


# ----------------------------------------------------------------------------------------------- ICC
def icc_anova(x, groups) -> dict:
    """One-way ANOVA estimator of the intraclass correlation for unbalanced groups, and the empirical DEFF."""
    x = _check_vector(x, "x")
    groups = np.asarray(groups)
    uniq, inv = np.unique(groups, return_inverse=True)
    J = len(uniq)
    N = len(x)
    if J < 2 or N <= J:
        raise ValueError(f"ICC needs J >= 2 and N > J, got J={J}, N={N}")
    nj = np.bincount(inv, minlength=J).astype(float)
    mj = np.bincount(inv, weights=x, minlength=J) / nj
    grand = x.mean()
    ssb = float(np.sum(nj * (mj - grand) ** 2))
    ssw = float(np.sum((x - mj[inv]) ** 2))
    msb = ssb / (J - 1)
    msw = ssw / (N - J)
    n0 = (N - np.sum(nj ** 2) / N) / (J - 1)
    denom = msb + (n0 - 1) * msw
    rho = float((msb - msw) / denom) if denom > 0 else float("nan")
    return {"rho": rho, "J": int(J), "N": int(N), "n0": float(n0), "msb": msb, "msw": msw}
