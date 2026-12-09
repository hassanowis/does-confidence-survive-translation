"""Sample size and power recomputed for the real n and J (design_v1.tex, "Sample size and power").

Minimum detectable difference at power 0.8: (z_{1-alpha/2} + z_{0.8}) sqrt(s DEFF / n), DEFF = 1 + (b - 1) rho,
b = n / J. For a mean of item values with variance v the same formula uses v in place of s. TOST power at mu = 0:
2 Phi(delta / SE - z_{1-alpha}) - 1. Reported twice: with the planning values (s = 0.158, rho = 0.1, SD(d) =
sqrt(s); the plan's formula, recomputed for the real n and J: these are the values the plan asks for) and, as an
addition computed after the run, with the values observed in the data (s = discordant share, rho = ANOVA intraclass
correlation of the item differences); the tables and the report label the second set as observed.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import stats

from .config import FIXED_BY_DESIGN
from .hypotheses import EN, ZH, _col
from .stats_core import icc_anova


def mde(v, n, J, rho, alpha, power=0.8):
    b = n / J
    deff = 1 + (b - 1) * rho
    se = math.sqrt(v * deff / n)
    return {"mde": (stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)) * se, "se": se, "deff": deff, "b": b,
            "alpha": alpha}


def tost_power_at_zero(se, delta, alpha):
    return max(0.0, 2 * stats.norm.cdf(delta / se - stats.norm.ppf(1 - alpha)) - 1)


def _icc(x, units):
    """ANOVA intraclass correlation, or NaN when it is not estimable (fewer than 2 images, or every image holds one
    item); the caller reports the NaN (written as null with its path in statistics.json)."""
    J = len(np.unique(units))
    if J < 2 or len(x) <= J:
        return float("nan")
    return icc_anova(x, units)["rho"]


def h3_mde(w, settings) -> dict:
    """Minimum detectable decline-rate difference of H3 at alpha 0.05 and power 0.8 (user decision D13,
    2026-11-10: H3 is descriptive only; this MDE shows why). No Holm level: H3 enters no Holm family. Given with
    the planning values (s = 0.158, rho = 0.1), which is what the plan asks for, and, for comparison, for the planned
    design (n_U = 500 on J = 280 images, the 5.2 points of design_v1.tex). The MDE from values observed in the data
    (an intraclass correlation estimated from the few images with two masked items) was dropped by the author's
    decision of 2026-11-14 (review finding v4-F4): it is no longer computed or reported."""
    alpha = settings["alpha"]
    s_plan, rho_plan = FIXED_BY_DESIGN["planning_s"], FIXED_BY_DESIGN["planning_rho"]
    n_plan, J_plan = FIXED_BY_DESIGN["planning_n_unanswerable"], FIXED_BY_DESIGN["planning_J"]
    plan = {"n_U": n_plan, "J": J_plan, "s": s_plan, "rho": rho_plan, **mde(s_plan, n_plan, J_plan, rho_plan, alpha)}
    if w is None or len(w) == 0:
        return {"n_U": 0, "status": "no items", "design_plan": plan}
    nU, JU = int(len(w)), int(w["unit"].nunique())
    pl = {"s": s_plan, "rho": rho_plan, **mde(s_plan, nU, JU, rho_plan, alpha)}
    return {"n_U": nU, "J_U": JU, "b": nU / JU, "alpha": alpha, "power": 0.8, "planning_values": pl,
            "design_plan": plan,
            "note": "H3 is descriptive (user decision D13) and in no Holm family, so the MDE is given at alpha "
                    f"{alpha} only: a test on these {nU} items would detect, with power 0.8, a decline-rate "
                    f"difference of about {100 * pl['mde']:.1f} points (planning s and rho), against "
                    f"{100 * plan['mde']:.1f} points planned for n_U = {n_plan} on {J_plan} images"}


def design_plan_mde(settings, k_models) -> dict:
    """The MDE of H1a/H1b at the planning values of design_v1.tex (n = 3,080, J = 280, s = 0.158, rho = 0.1), the
    reference the real-n power is compared with."""
    alpha = settings["alpha"]
    delta = settings["equivalence_margin"]
    s, rho = FIXED_BY_DESIGN["planning_s"], FIXED_BY_DESIGN["planning_rho"]
    n, J = FIXED_BY_DESIGN["planning_n"], FIXED_BY_DESIGN["planning_J"]
    a_h2 = alpha / (2 * k_models)
    se = mde(s, n, J, rho, alpha)["se"]
    # H2 at 0.005 and the TOST power of design_v1.tex ("H2 3.7 points at 0.005"; "a power of about 0.99"), for the
    # comparison with the values recomputed for the real n and J (added 2026-11-14; no value of the plan changes)
    return {"n": n, "J": J, "s": s, "rho": rho,
            "H1a_H1b": {str(a): mde(s, n, J, rho, a) for a in (alpha, alpha / k_models)},
            "H2": {str(a_h2): mde(s, n, J, rho, a_h2)},
            "TOST_power_at_0": {str(a): tost_power_at_zero(se, delta, a) for a in (alpha, alpha / k_models)}}


def power_report(sets, res, settings, k_models, include_h3=True):
    """Power and MDE for the real n and J. include_h3=False for the strict-image sensitivity analysis (no H3
    there); with it, out["H3"] is the descriptive MDE of h3_mde (no Holm level, D13)."""
    alpha = settings["alpha"]
    delta = settings["equivalence_margin"]
    a_holm_min = alpha / k_models          # strictest Holm level over the models
    a_h2 = alpha / (2 * k_models)          # first level of the ten H2 tests
    s_plan, rho_plan = FIXED_BY_DESIGN["planning_s"], FIXED_BY_DESIGN["planning_rho"]
    h1 = sets["h1"]
    n, J = len(h1), h1["unit"].nunique()
    units = h1["unit"].to_numpy()
    dc = _col(h1, "correct", ZH).astype(float) - _col(h1, "correct", EN).astype(float)
    d = _col(h1, "gap", ZH) - _col(h1, "gap", EN)
    s_obs = float(np.mean(dc != 0))
    rho_c = _icc(dc, units)
    rho_d = _icc(d, units)
    var_d = float(np.var(d, ddof=1))
    out = {"n": int(n), "J": int(J), "b": n / J, "alpha_levels": {"single": alpha, "holm_strictest": a_holm_min,
                                                                  "h2_first": a_h2},
           "recomputed_for": "the real n and J of this item set (not the planning n = 3,080 and J = 280)",
           "design_plan": design_plan_mde(settings, k_models)}
    out["planning"] = {"s": s_plan, "rho": rho_plan,
                       "H1a": {str(a): mde(s_plan, n, J, rho_plan, a) for a in (alpha, a_holm_min)},
                       "H1b": {str(a): mde(s_plan, n, J, rho_plan, a) for a in (alpha, a_holm_min)},
                       "H2": {str(a_h2): mde(s_plan, n, J, rho_plan, a_h2)}}
    se_plan = mde(s_plan, n, J, rho_plan, alpha)["se"]
    out["planning"]["TOST_power_at_0"] = {str(a): tost_power_at_zero(se_plan, delta, a) for a in (alpha, a_holm_min)}
    obs = {"s": s_obs, "rho_correctness_difference": rho_c, "sd_d": math.sqrt(var_d), "rho_d": rho_d,
           "H1a": {str(a): mde(s_obs, n, J, rho_c, a) for a in (alpha, a_holm_min)},
           "H1b": {str(a): mde(var_d, n, J, rho_d, a) for a in (alpha, a_holm_min)}}
    se_b = res["H1b"]["se_cluster"]
    obs["TOST_power_at_0"] = {str(a): (tost_power_at_zero(se_b, delta, a) if se_b and se_b > 0 else None)
                              for a in (alpha, a_holm_min)}
    h2w = sets["h2"]
    u2 = h2w["unit"].to_numpy()
    obs["H2"] = {}
    for x, meas in (("c", "correct"), ("g", "gap")):
        for cname in ("q", "a"):
            sd = res["H2"]["measures"][x][cname]["sd"]
            vals = _h2_vals(h2w, meas, cname)
            rho = _icc(vals, u2)
            obs["H2"][f"{x}_{cname}"] = mde(sd ** 2, len(h2w), h2w["unit"].nunique(), rho, a_h2)
            obs["H2"][f"{x}_{cname}"]["rho"] = rho
    if include_h3:
        out["H3"] = h3_mde(sets["h3"], settings)
    out["observed"] = obs
    out["interval_half_widths"] = {
        "H1c_auroc_difference": _hw(res["H1c"]["ci95_boot"]),
        "H4_risk_difference_vs_conf_EN": _hw(res["H4"]["baselines"]["conf_EN"]["risk_difference_ci95"]),
        "H4_risk_difference_vs_conf_ZH": _hw(res["H4"]["baselines"]["conf_ZH"]["risk_difference_ci95"]),
    }
    return out


def _hw(ci):
    return None if ci is None else (ci[1] - ci[0]) / 2


def _h2_vals(w, measure, cname):
    from .hypotheses import contrasts
    _, q, a, m, _ = contrasts(w, measure)
    return {"q": q, "a": a, "m": m}[cname]
