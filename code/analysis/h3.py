"""H3 as a description only (user decision D13, 2026-11-10, after the pairing counts and before any model output).

The main set holds n_U = 20 masked (unanswerable) items on 15 images, far below the about 500 that design_v1.tex
planned, so H3 is not tested: no hypothesis verdict, no p-value, no Holm family. For the main-set masked items, and
separately for the silhouette_cue subset (user decision D2), this module reports the decline rates in EN_EN and
ZH_ZH and their difference, each with a 95% whole-image bootstrap interval from the shared draws (same seed, same
resample rows as every other measure), the decline rate in each of the four conditions with its interval, the option
contrast a_i and q_i, m_i of declines with interval only, the counts declined in one language only, and the minimum
detectable difference (power.h3_mde) that shows why no test is made.

A resample that holds none of a subset's images cannot give that subset's mean: it is left out of that subset's
intervals only and counted (the rule of 2026-11-09 for subsets on few images); an interval is "unreliable" when more
than 1% of the pre-registered resamples were left out.
"""
from __future__ import annotations

import numpy as np

from .config import CONDITIONS
from .hypotheses import EN, ZH, _col, contrasts
from .power import h3_mde
from .stats_core import boot_ci, cluster_mean_test, dropped_resamples_info, mcnemar_exact

MODE_NOTE = ("descriptive only (user decision D13, 2026-11-10): estimates with 95% whole-image bootstrap intervals; "
             "no hypothesis test, no p-value, no verdict, in no Holm family")


def _present(boot, uidx):
    present = boot.subset_present(uidx)
    n_empty = int(boot.B - present.sum())
    info = {**dropped_resamples_info(n_empty, int(boot.B), n_without_subset=n_empty),
            "resamples_without_subset": n_empty, "resamples_shared": int(boot.B)}
    return present, info


def h3_descriptive(w2, w4, boot, settings, subset: str) -> dict:
    """Descriptive H3 measures of one subset of masked items. w2: wide table with EN_EN and ZH_ZH; w4: the same
    items with all four conditions (None when absent)."""
    if w2 is None or len(w2) == 0:
        return {"subset": subset, "mode": MODE_NOTE, "n": 0, "status": "no items", "mde": h3_mde(None, settings)}
    n, J = int(len(w2)), int(w2["unit"].nunique())
    dE = _col(w2, "declined", EN).astype(float)
    dZ = _col(w2, "declined", ZH).astype(float)
    diff = dZ - dE
    mc = mcnemar_exact(dE.astype(int), dZ.astype(int))
    mf = w2["masked_frac_num"].astype(float)
    out = {"subset": subset, "mode": MODE_NOTE, "n": n, "J": J,
           "decline_EN": float(dE.mean()), "decline_ZH": float(dZ.mean()), "difference": float(diff.mean()),
           # the counts behind the rates (printed beside the D17 note since the author's decision of 2026-11-14)
           "declined_count_EN": int(dE.sum()), "declined_count_ZH": int(dZ.sum()),
           "declined_EN_only": mc["b_first_only"], "declined_ZH_only": mc["c_second_only"],
           "declined_in_one_language_only": mc["discordant"], "one_language_only_share": mc["discordant"] / n,
           "masked_frac": {"mean": float(mf.mean()), "median": float(mf.median()), "min": float(mf.min()),
                           "max": float(mf.max()),
                           "below_small_mask_cut": int((mf < settings["small_mask_cut"]).sum())},
           "mde": h3_mde(w2, settings),
           "decline_EN_ci95": None, "decline_ZH_ci95": None, "ci95_boot": None}
    if J < 2:
        out["status"] = "estimates only: fewer than 2 images, no interval"
        return out
    uidx = boot.unit_index(w2["unit"])
    present, info = _present(boot, uidx)
    out["bootstrap"] = info
    if present.sum() < 2:
        out["status"] = f"estimates only: {int(present.sum())} of {boot.B} resamples hold its images, no interval"
        return out
    Bm = boot.ratio_means(uidx, np.column_stack([dE, dZ, diff]), resamples=present)
    out["decline_EN_ci95"] = boot_ci(Bm[:, 0])
    out["decline_ZH_ci95"] = boot_ci(Bm[:, 1])
    out["ci95_boot"] = boot_ci(Bm[:, 2])
    out["estimated"] = True
    out["status"] = ("estimated" if info["resamples_without_subset"] == 0 else
                     f"estimated; {info['resamples_without_subset']} of {boot.B} shared resamples hold none of its "
                     f"images and are left out of its intervals (interval {info['interval_reliability']})")
    if w4 is not None and len(w4) and w4["unit"].nunique() >= 2:
        out["four_conditions"] = _four_conditions(w4, boot)
    return out


def _four_conditions(w4, boot) -> dict:
    """Decline rate per condition and the contrasts q, a, m of declines, each with an interval only."""
    units4 = w4["unit"].to_numpy()
    uidx4 = boot.unit_index(w4["unit"])
    present, info = _present(boot, uidx4)
    x, q, a, m, _ = contrasts(w4, "declined")
    res = {"n": int(len(w4)), "J": int(w4["unit"].nunique()), "bootstrap": info,
           "decline_rate": {c: float(v.mean()) for c, v in x.items()},
           "decline_count": {c: int(v.sum()) for c, v in x.items()}}
    if present.sum() >= 2:
        Bm = boot.ratio_means(uidx4, np.column_stack([x[c] for c in CONDITIONS] + [q, a, m]), resamples=present)
        res["decline_rate_ci95"] = {c: boot_ci(Bm[:, j]) for j, c in enumerate(CONDITIONS)}
        boot_cis = {nm: boot_ci(Bm[:, len(CONDITIONS) + j]) for j, nm in enumerate(("q", "a", "m"))}
    else:
        res["decline_rate_ci95"] = None
        boot_cis = {nm: None for nm in ("q", "a", "m")}
    for nm, v in (("q", q), ("a", a), ("m", m)):
        t = cluster_mean_test(v, units4, zero_se="report", what=f"H3 {nm} of declines, four conditions")
        res[nm] = {"mean": t["mean"], "ci95_t": t["ci"], "ci95_boot": boot_cis[nm],
                   "status": "interval only (descriptive, D13)" if t["p"] is not None else t["status"]}
    res["no_variation"] = [nm for nm in ("q", "a", "m") if res[nm]["ci95_t"] is None]
    nota = w4["nota_letter"].to_numpy()
    has = nota != ""
    res["nota_share"] = {c: float(np.mean(has & (_col(w4, "chosen", c) == nota))) for c in CONDITIONS}
    res["refusal_share"] = {c: float(1 - _col(w4, "top_is_letter", c).astype(float).mean()) for c in CONDITIONS}
    res["n_items_with_nota"] = int(has.sum())
    return res


def h3_verdict(h3_res: dict, h3_mode: dict) -> dict:
    """The H3 entry of the verdicts: no verdict (D13), the estimate and interval in words."""
    if h3_mode.get("mode") != "descriptive":
        raise ValueError(f"h3_verdict: the H3 mode read from the config is {h3_mode!r}; only 'descriptive' (D13) is "
                         f"implemented")
    if not h3_res.get("n"):
        est = "no masked main-set items"
    else:
        c = h3_res.get("ci95_boot")
        est = (f"decline difference ZH - EN {100 * h3_res['difference']:+.1f} points"
               + (f" [{100 * c[0]:.1f}, {100 * c[1]:.1f}]" if c is not None else " (no interval)")
               + f" on n_U = {h3_res['n']} items, J_U = {h3_res['J']} images")
        mde = (h3_res.get("mde") or {}).get("planning_values", {}).get("mde")
        if mde is not None:
            est += f"; a test would detect about {100 * mde:.1f} points (power 0.8, alpha 0.05)"
    return {"decision": "not tested", "descriptive": True,
            "verdict": f"descriptive only (user decision D13): no verdict; {est}",
            "mode_source": h3_mode.get("source")}
