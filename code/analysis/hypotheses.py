"""H1a-H4 for one model, then the Holm families over the models and the verdicts (design_v1.tex Table
tab:design-tests and the paragraphs after it; rq_hypotheses_v1.tex Table tab:hypotheses).

H3 is descriptive only since user decision D13 (2026-11-10, before any model output): it is computed by h3.py
(estimates and intervals, no p-value), enters no Holm family and gets no verdict; families() refuses it."""
from __future__ import annotations

import numpy as np

from .abstention import h4_analysis
from .config import CONDITIONS, LETTERS
from .stats_core import (auroc_weighted, boot_ci, boot_p_two_sided, boot_summary_defined, cluster_mean_test,
                         ece_point, ece_resampled, ece_unit_arrays, holm, iid_mean_test, mcnemar_exact, t_interval,
                         tost)

# the tests that enter Holm families; H3 is descriptive only (user decision D13) and is in none of them
ALL_TESTS = ("H1a", "H1b", "H1c", "H2", "H4")

EN, ZH = "EN_EN", "ZH_ZH"


def _col(w, m, c):
    return w[f"{m}__{c}"].to_numpy()


# --------------------------------------------------------------------------------------------- descriptives
def descriptives(sets, settings) -> dict:
    """Accuracy, mean confidence, mean gap, ECE, AUROC, D-rate, outside mass per condition (answerable main set,
    all four conditions where available) and per condition on unanswerable items."""
    out = {"answerable": {}, "unanswerable": {}}
    nb, (lo, hi) = settings["ece_bins"], settings["ece_range"]
    for kind, key in (("answerable", "h2"), ("unanswerable", "h3_4")):
        w = sets[key]
        if w is None:
            out[kind] = "no items"
            continue
        for c in CONDITIONS:
            corr = _col(w, "correct", c).astype(float)
            conf = _col(w, "confidence", c).astype(float)
            d = {"n": int(len(w)), "J": int(w["unit"].nunique()), "accuracy": float(corr.mean()),
                 "mean_confidence": float(conf.mean()), "mean_gap": float((conf - corr).mean()),
                 "decline_rate": float(_col(w, "declined", c).mean()),
                 "outside_mass_mean": float(_col(w, "outside_mass", c).astype(float).mean()),
                 "top_token_not_letter_share": float(1 - _col(w, "top_is_letter", c).astype(float).mean())}
            if kind == "answerable":
                d["ece"] = ece_point(conf, corr, nb, lo, hi)["ece"]
                d["auroc"] = float(auroc_weighted(conf, corr.astype(int), np.ones((1, len(w))))[0]) \
                    if 0 < corr.sum() < len(corr) else None
            else:
                nota = w["nota_letter"].to_numpy()
                ch = _col(w, "chosen", c)
                has = nota != ""
                d["nota_share_all"] = float(np.mean(has & (ch == nota)))
                d["nota_share_among_items_with_nota"] = float(np.mean(ch[has] == nota[has])) if has.any() else None
                d["n_items_with_nota"] = int(has.sum())
            out[kind][c] = d
    return out


# --------------------------------------------------------------------------------------------- H1
def h1a(h1, boot, uidx):
    cE = _col(h1, "correct", EN).astype(float)
    cZ = _col(h1, "correct", ZH).astype(float)
    diff = cZ - cE
    bd = boot.ratio_means(uidx, diff)[:, 0]
    mc = mcnemar_exact(cE.astype(int), cZ.astype(int))
    res = {"n": int(len(h1)), "J": int(h1["unit"].nunique()), "accuracy_EN": float(cE.mean()),
           "accuracy_ZH": float(cZ.mean()), "difference": float(diff.mean()), "ci95_boot": boot_ci(bd),
           "p_boot": boot_p_two_sided(bd), "mcnemar": mc,
           "discordant_share": mc["discordant"] / len(h1)}
    return res, bd


def h1b(h1, boot, uidx, delta, no_variation="raise"):
    """no_variation: "raise" for the primary test (a hard stop, see below); "report" for a sensitivity subset,
    where identical d_i are a property of the subset: p, TOST and the intervals are then None with a status."""
    if no_variation not in ("raise", "report"):
        raise ValueError(f"no_variation must be 'raise' or 'report', got {no_variation!r}")
    d = _col(h1, "gap", ZH) - _col(h1, "gap", EN)
    t = cluster_mean_test(d, h1["unit"].to_numpy(), zero_se="report", what="H1b d_i")
    base = {"n": t["n"], "J": t["J"], "mean_d": t["mean"], "sd_d": t["sd"],
            "mean_gap_EN": float(_col(h1, "gap", EN).mean()), "mean_gap_ZH": float(_col(h1, "gap", ZH).mean()),
            "mean_conf_EN": float(_col(h1, "confidence", EN).mean()),
            "mean_conf_ZH": float(_col(h1, "confidence", ZH).mean())}
    if t["p"] is None:
        if no_variation == "report":
            bd = boot.ratio_means(uidx, d)[:, 0]
            return ({**base, "se_cluster": 0.0, "t": None, "df": t["df"], "p": None, "ci95_t": None,
                     "ci95_boot": boot_ci(bd), "p_boot": boot_p_two_sided(bd), "tost": None, "item_level": None,
                     "status": t["status"]}, d, bd)
        # The primary test stays a hard stop: identical d_i on every item means the letter distributions and the
        # correctness did not change at all between EN-EN and ZH-ZH, which a working readout does not produce.
        raise RuntimeError(f"H1b (primary) is undefined: {t['status']}. A readout that does not change between "
                           f"EN-EN and ZH-ZH on any item points to a fault in this model's run (for example the "
                           f"prompt text not reaching the model). Check the run; to analyse the other models, leave "
                           f"this one out with --models (it is then reported as a reduced design).")
    eq = tost(t["mean"], t["se"], t["df"], delta)
    bd = boot.ratio_means(uidx, d)[:, 0]
    it = iid_mean_test(d, zero_se="report", what="H1b d_i, item level")
    res = {**base, "se_cluster": t["se"], "t": t["t"],
           "df": t["df"], "p": t["p"], "ci95_t": t["ci"], "ci95_boot": boot_ci(bd), "p_boot": boot_p_two_sided(bd),
           "tost": eq, "item_level": {"se": it["se"], "p": it["p"], "df": it["df"], "ci95": it["ci"]},
           "status": "tested"}
    return res, d, bd


def h1c(h1, boot, uidx, chunk=1000, point_undefined="raise"):
    """AUROC of confidence in EN_EN and ZH_ZH and its paired bootstrap difference.

    A resample in which one language holds only one answer class has no AUROC there: it is dropped for this measure
    only (the same shared draws are used; the other measures keep it), the count is recorded under "bootstrap", and
    the interval is "unreliable" when more than 1% of the pre-registered resamples were dropped (rule of 2026-11-09).
    point_undefined: when the point estimate itself has one class, "raise" (the primary test: a broken run) or
    "report" (a sensitivity subset: p and intervals None with a status)."""
    if point_undefined not in ("raise", "report"):
        raise ValueError(f"point_undefined must be 'raise' or 'report', got {point_undefined!r}")
    cE = _col(h1, "correct", EN).astype(int)
    cZ = _col(h1, "correct", ZH).astype(int)
    pE = _col(h1, "confidence", EN).astype(float)
    pZ = _col(h1, "confidence", ZH).astype(float)
    n = len(h1)
    one_class = {lang: int(c.sum()) for lang, c in (("EN", cE), ("ZH", cZ)) if c.sum() in (0, n)}
    if one_class:
        counts = ", ".join(f"{k} has {v} correct of {n}" for k, v in one_class.items())
        msg = f"AUROC undefined on the point estimate: {counts} (only one answer class)"
        if point_undefined == "raise":
            raise RuntimeError(f"H1c: {msg}; a model that is always right or always wrong in one language on the "
                               f"main set points to a fault in its run")
        return {"n": int(n), "auroc_EN": None, "auroc_ZH": None, "difference": None, "ci95_boot": None,
                "p_boot": None, "auroc_EN_ci95": None, "auroc_ZH_ci95": None, "status": f"undefined: {msg}",
                "bootstrap": None}, None
    one = np.ones((1, n))
    aE = float(auroc_weighted(pE, cE, one)[0])
    aZ = float(auroc_weighted(pZ, cZ, one)[0])
    bE = np.empty(boot.B)
    bZ = np.empty(boot.B)
    for sl, W in boot.iter_item_weights(uidx, chunk=chunk):
        bE[sl] = auroc_weighted(pE, cE, W, undefined="nan")
        bZ[sl] = auroc_weighted(pZ, cZ, W, undefined="nan")
    bd = bZ - bE  # NaN where either language is undefined: the difference is undefined there
    B_total = getattr(boot, "parent_B", boot.B)
    sd = boot_summary_defined(bd, B_total, what="the AUROC difference")
    sE = boot_summary_defined(bE, B_total, what="the EN AUROC")
    sZ = boot_summary_defined(bZ, B_total, what="the ZH AUROC")
    res = {"n": int(n), "auroc_EN": aE, "auroc_ZH": aZ, "difference": aZ - aE, "ci95_boot": sd["ci"],
           "p_boot": sd["p"], "auroc_EN_ci95": sE["ci"], "auroc_ZH_ci95": sZ["ci"], "status": sd["status"],
           "bootstrap": sd["bootstrap"], "bootstrap_EN": sE["bootstrap"], "bootstrap_ZH": sZ["bootstrap"]}
    return res, bd


def ece_difference(h1, boot, uidx, settings):
    nb, (lo, hi) = settings["ece_bins"], settings["ece_range"]
    out = {}
    res = {}
    for lang, c in (("EN", EN), ("ZH", ZH)):
        conf = _col(h1, "confidence", c).astype(float)
        corr = _col(h1, "correct", c).astype(float)
        pt = ece_point(conf, corr, nb, lo, hi)
        D, N = ece_unit_arrays(uidx, boot.J, conf, corr, nb, lo, hi)
        out[lang] = ece_resampled(boot.counts, D, N)
        res[f"ece_{lang}"] = pt["ece"]
        res[f"reliability_{lang}"] = pt["bins"]
        res[f"ece_{lang}_ci95"] = boot_ci(out[lang])
    bd = out["ZH"] - out["EN"]
    res["difference"] = res["ece_ZH"] - res["ece_EN"]
    res["ci95_boot"] = boot_ci(bd)
    res["note"] = "descriptive only (rq_hypotheses_v1.tex: the ECE difference is reported, not tested)"
    return res, bd


# --------------------------------------------------------------------------------------------- H2
def contrasts(w, measure):
    x = {c: _col(w, measure, c).astype(float) for c in CONDITIONS}
    q = 0.5 * ((x["ZH_ZH"] + x["ZH_EN"]) - (x["EN_EN"] + x["EN_ZH"]))
    a = 0.5 * ((x["ZH_ZH"] + x["EN_ZH"]) - (x["EN_EN"] + x["ZH_EN"]))
    m = 0.5 * ((x["ZH_ZH"] + x["EN_EN"]) - (x["ZH_EN"] + x["EN_ZH"]))
    one = {"Q_with_EN_options": x["ZH_EN"] - x["EN_EN"], "Q_with_ZH_options": x["ZH_ZH"] - x["EN_ZH"],
           "A_with_EN_question": x["EN_ZH"] - x["EN_EN"], "A_with_ZH_question": x["ZH_ZH"] - x["ZH_EN"],
           "Q_minus_A": x["ZH_EN"] - x["EN_ZH"]}
    return x, q, a, m, one


def shares_of_variation(q, a, m) -> dict:
    """Within-item variation over the four conditions = sum_i (q_i^2 + a_i^2 + m_i^2), split into n qbar^2,
    n abar^2, n mbar^2 and the residual (items reacting differently)."""
    n = len(q)
    total = float(np.sum(q ** 2 + a ** 2 + m ** 2))
    parts = {"question": n * float(q.mean()) ** 2, "options": n * float(a.mean()) ** 2,
             "interaction": n * float(m.mean()) ** 2}
    parts["residual"] = total - sum(parts.values())
    if not total > 0:
        # descriptive only: no item changes over the four conditions, so there is no variation to share out
        return {"ss_within": total, "ss": parts, "share": {k: None for k in parts},
                "status": "no within-item variation: every item has the same value in all four conditions, shares "
                          "are undefined"}
    return {"ss_within": total, "ss": parts, "share": {k: v / total for k, v in parts.items()}, "status": "estimated"}


def h2(w, boot):
    """q, a, m (Holm decision tests) and the one-change comparisons (descriptions) for c and g.

    A contrast with no variation (identical for every item, e.g. correctness that never changes across the four
    conditions) gets p = None and a status; families() enters such a decision test in Holm as not rejected."""
    uidx = boot.unit_index(w["unit"])
    units = w["unit"].to_numpy()
    out = {"n": int(len(w)), "J": int(w["unit"].nunique()), "measures": {}}
    for measure, label in (("correct", "c"), ("gap", "g")):
        x, q, a, m, one = contrasts(w, measure)
        cols = {"q": q, "a": a, "m": m, **one}
        B = boot.ratio_means(uidx, np.column_stack(list(cols.values())))
        res = {"condition_means": {c: float(v.mean()) for c, v in x.items()}}
        for j, (nm, v) in enumerate(cols.items()):
            t = cluster_mean_test(v, units, zero_se="report", what=f"H2 {nm} of {label}")
            it = iid_mean_test(v, zero_se="report", what=f"H2 {nm} of {label}, item level")
            res[nm] = {"mean": t["mean"], "sd": t["sd"], "se_cluster": t["se"], "t": t["t"], "df": t["df"],
                       "p": t["p"], "ci95_t": t["ci"], "ci95_boot": boot_ci(B[:, j]), "p_boot": boot_p_two_sided(B[:, j]),
                       "item_level_p": it["p"], "status": t["status"]}
        res["shares_of_variation"] = shares_of_variation(q, a, m)
        res["beta_note"] = "mean q estimates 2 beta_Q, mean a estimates 2 beta_A, mean m estimates 2 beta_QA"
        out["measures"][label] = res
    return out


# --------------------------------------------------------------------------------------------- H3
# H3 is descriptive only (user decision D13, 2026-11-10): see h3.py (estimates and 95% intervals, no p-value).


# --------------------------------------------------------------------------------------------- per model
def analyse_model(sets, boot, settings, seed):
    h1w = sets["h1"]
    if h1w is None:
        raise RuntimeError("no answerable main-set items: H1 cannot be computed")
    uidx = boot.unit_index(h1w["unit"])
    delta = settings["equivalence_margin"]
    res = {"descriptives": descriptives(sets, settings)}
    keep = {}
    res["H1a"], keep["H1a"] = h1a(h1w, boot, uidx)
    res["H1b"], keep["d"], keep["H1b"] = h1b(h1w, boot, uidx, delta)
    res["H1c"], keep["H1c"] = h1c(h1w, boot, uidx)
    res["ECE"], keep["ECE"] = ece_difference(h1w, boot, uidx, settings)
    if sets["h2"] is None:
        raise RuntimeError("no answerable items with all four conditions: H2 cannot be computed")
    res["H2"] = h2(sets["h2"], boot)
    if sets["h3"] is None:
        raise RuntimeError("no unanswerable main-set items: the descriptive H3 (D13) cannot be computed")
    # H3 is descriptive only (user decision D13), read from the config; any other mode raises in config.py
    from .h3 import h3_descriptive  # h3.py imports this module, so the import stays local
    if settings["h3_mode"]["mode"] != "descriptive":
        raise ValueError(f"H3 mode {settings['h3_mode']!r}: only the descriptive H3 of D13 is implemented")
    res["H3"] = h3_descriptive(sets["h3"], sets["h3_4"], boot, settings, "main-set masked items")
    res["H4"] = h4_analysis(h1w, boot, uidx, list(LETTERS), seed)
    res["false_declines"] = {c: float(_col(sets["h2"], "declined", c).mean()) for c in CONDITIONS}
    return res, keep


# --------------------------------------------------------------------------------------------- families
def _holm_undefined(pv: dict, alpha: float, order: list):
    """Holm over p-values where None marks an undefined test (no variation, or a measure undefined in every
    resample). Such a test stays in its family with p = 1: it cannot reject, k is unchanged, so no other test gains
    a laxer level from it. Returns (family, names of the undefined tests)."""
    und = [nm for nm in order if pv[nm] is None]
    fam = holm({nm: (1.0 if pv[nm] is None else pv[nm]) for nm in order}, alpha, order)
    for nm in und:
        fam[nm]["undefined"] = True
        fam[nm]["p"] = None
    return fam, und


def families(per_model: dict, keep: dict, models: list, settings: dict, include=ALL_TESTS) -> dict:
    """Holm families over the models and the derived readings (H1a condition, TOST classes, importance).

    include: the tests present in per_model. H3 is never one of them: it is descriptive only (user decision D13)
    and in no Holm family. A test whose p is None (undefined) stays in its family with p = 1 and is listed under
    undefined_tests_entered_as_p_1."""
    if "H3" in include:
        raise ValueError("families: H3 is descriptive only (user decision D13, 2026-11-10) and enters no Holm family")
    bad = [t for t in include if t not in ALL_TESTS]
    if bad or "H1a" not in include or "H1b" not in include:
        raise ValueError(f"families: include must hold H1a and H1b and only {ALL_TESTS}, got {include}")
    alpha = settings["alpha"]
    delta = settings["equivalence_margin"]
    fam = {}
    undefined = {}

    def add(key, pv, order):
        fam[key], und = _holm_undefined(pv, alpha, order)
        if und:
            undefined[key] = und

    add("H1a", {m: per_model[m]["H1a"]["p_boot"] for m in models}, models)
    add("H1b_difference", {m: per_model[m]["H1b"]["p"] for m in models}, models)
    add("H1b_equivalence", {m: (per_model[m]["H1b"]["tost"] or {}).get("p_equivalence") for m in models}, models)
    if "H1c" in include:
        add("H1c", {m: per_model[m]["H1c"]["p_boot"] for m in models}, models)
    boot_check = None
    if "H2" in include:
        order10 = [f"{m}|{x}" for m in models for x in ("c", "g")]
        for key, contrast in (("H2a", "q"), ("H2b", "a"), ("H2_interaction", "m")):
            add(key, {f"{m}|{x}": per_model[m]["H2"]["measures"][x][contrast]["p"] for m in models
                      for x in ("c", "g")}, order10)
        boot_check = h2_bootstrap_check(per_model, fam, models, alpha, order10)
    if "H4" in include:
        add("H4", {m: per_model[m]["H4"]["p_model"] for m in models}, models)

    readings = {}
    for m in models:
        r = {}
        a = fam["H1a"][m]
        lvl = a["level"]
        ci_holm = boot_ci(keep[m]["H1a"], 1 - lvl)
        outside = ci_holm[1] <= -delta or ci_holm[0] >= delta
        r["H1a_interval_at_holm_level"] = {"level": 1 - lvl, "ci": ci_holm, "outside_margin": bool(outside)}
        r["H1a_condition"] = bool(a["reject"] and outside)
        b = per_model[m]["H1b"]
        dif = fam["H1b_difference"][m]
        eq = fam["H1b_equivalence"][m]
        if b["p"] is None:
            # only a sensitivity subset gets here (the primary H1b raises): d_i identical on every item
            r["H1b_interval_at_holm_level"] = None
            r["H1b_important"] = False
            r["H1b_tost_interval"] = None
            r["H1b_class"] = "undefined (no variation)"
            readings[m] = r
            continue
        lvl_d = dif["level"]
        ci_d = t_interval(b["mean_d"], b["se_cluster"], b["df"], 1 - lvl_d)
        r["H1b_interval_at_holm_level"] = {"level": 1 - lvl_d, "ci": ci_d}
        r["H1b_important"] = bool(dif["reject"] and (ci_d[1] <= -delta or ci_d[0] >= delta))
        lvl_e = eq["level"]
        ci_e = t_interval(b["mean_d"], b["se_cluster"], b["df"], 1 - 2 * lvl_e)
        inside = (ci_e[0] > -delta) and (ci_e[1] < delta)
        r["H1b_tost_interval"] = {"level": 1 - 2 * lvl_e, "ci": ci_e, "inside_margin": bool(inside)}
        if eq["reached"] and bool(inside) != bool(eq["reject"]):
            raise RuntimeError(f"{m}: the TOST p-value decision ({eq['reject']}, p={eq['p']}, level {lvl_e}) and the "
                               f"(1-2 alpha_j) interval {ci_e} inside +-{delta} ({inside}) disagree")
        cls = {(True, False): "different", (False, True): "equivalent", (True, True): "different but within the margin",
               (False, False): "inconclusive"}[(bool(dif["reject"]), bool(eq["reject"]))]
        r["H1b_class"] = cls
        readings[m] = r
    out = {"holm": fam, "readings": readings, "undefined_tests_entered_as_p_1": undefined,
           "undefined_rule": "a test whose item values do not vary has no t statistic; it stays in its Holm family "
                             "with p = 1 (not rejected, k unchanged) and its verdict says so"}
    if boot_check is not None:
        out["H2_bootstrap_check"] = boot_check
    return out


def h2_bootstrap_check(per_model, fam, models, alpha, order10) -> dict:
    """The bootstrap check of H2 (design_v1.tex Table tab:design-tests, H2a/H2b validation column: "Bootstrap
    check"): Holm's method over the same ten tests on the two-sided whole-image bootstrap p-values of q, a and m (the
    shared draws), compared with the t-test decisions. A check only: it decides nothing (added 2026-11-14 so that the
    check the plan names is stated; the bootstrap p-values were already computed)."""
    out = {"rule": "Holm over the same ten tests (five models x c and g) on the two-sided whole-image bootstrap "
                   "p-values from the shared draws, compared with the decisions of the t-tests with images as units; "
                   "a check, it decides nothing",
           "families": {}, "disagreements": []}
    n_missing = 0
    for key, contrast in (("H2a", "q"), ("H2b", "a"), ("H2_interaction", "m")):
        pb = {f"{m}|{x}": per_model[m]["H2"]["measures"][x][contrast].get("p_boot") for m in models
              for x in ("c", "g")}
        fb, _ = _holm_undefined(pb, alpha, order10)
        rows = {}
        for nm in order10:
            rb, rt = bool(fb[nm]["reject"]), bool(fam[key][nm]["reject"])
            agrees = None if pb[nm] is None else rb == rt
            n_missing += pb[nm] is None
            rows[nm] = {"p_boot": pb[nm], "level_boot": fb[nm]["level"], "reject_boot": rb, "p_t": fam[key][nm]["p"],
                        "level_t": fam[key][nm]["level"], "reject_t": rt, "agrees": agrees}
            if agrees is False:
                out["disagreements"].append(f"{key} {nm}")
        out["families"][key] = rows
    out["n_tests"] = 3 * len(order10) - n_missing
    out["n_without_bootstrap_p"] = n_missing
    out["n_agree"] = out["n_tests"] - len(out["disagreements"])
    out["all_agree"] = not out["disagreements"]
    return out


# --------------------------------------------------------------------------------------------- verdicts
def verdicts(per_model, fam, models, settings, include=ALL_TESTS) -> dict:
    """Explicit verdict per hypothesis and model, in words, from the Holm decisions (include as in families)."""
    delta = settings["equivalence_margin"]
    H = fam["holm"]
    R = fam["readings"]
    out = {}
    for m in models:
        v = {}
        a = H["H1a"][m]
        v["H1a"] = {"decision": "reject H0" if a["reject"] else "do not reject H0",
                    "verdict": "supported: accuracy differs between EN and ZH" if a["reject"]
                    else "not supported: no accuracy difference shown at the Holm level",
                    "mcnemar_agrees": bool((per_model[m]["H1a"]["mcnemar"]["p"] < a["level"]) == a["reject"])}
        cls = R[m]["H1b_class"]
        cond = R[m]["H1a_condition"]
        if cls == "undefined (no variation)":
            txt = ("undefined: d_i is the same on every item of this subset, so neither mu_d = 0 nor |mu_d| >= %.2f "
                   "can be tested (counted as not rejected)" % delta)
        elif cls == "different":
            txt = ("supported: mu_d differs from 0, confidence does not change as much as accuracy"
                   + ("; the difference is important (its Holm-level interval lies outside +-%.2f)" % delta
                      if R[m]["H1b_important"] else "; but its Holm-level interval reaches into +-%.2f, so it is "
                                                     "not called important" % delta))
        elif cls == "equivalent":
            txt = ("not supported; equivalence shown: " +
                   ("confidence changes as much as accuracy, within +-%.2f (the H1a condition holds)" % delta if cond
                    else "mu_d lies within +-%.2f, but the H1a condition fails, so this shows only that mu_d is "
                         "small, not that confidence follows accuracy" % delta))
        elif cls == "different but within the margin":
            txt = ("supported: mu_d differs from 0, but it lies within +-%.2f (" % delta +
                   ("the H1a condition holds" if cond else "the H1a condition fails") + ")")
        else:
            txt = "inconclusive: neither mu_d = 0 nor |mu_d| >= %.2f is rejected" % delta
        v["H1b"] = {"class": cls, "H1a_condition": cond, "important": R[m]["H1b_important"], "verdict": txt}
        if "H1c" in include:
            c = H["H1c"][m]
            h1c_res = per_model[m]["H1c"]
            if c.get("undefined"):
                txt = f"undefined ({h1c_res.get('status')}); counted as not rejected"
            else:
                txt = ("supported: the AUROC differs between EN and ZH" if c["reject"]
                       else "not supported: no AUROC difference shown at the Holm level")
            bi = h1c_res.get("bootstrap") or {}
            if bi.get("resamples_dropped", 0) > 0:
                txt += (f" ({bi['resamples_dropped']} of {bi['resamples_total']} resamples dropped because a resample "
                        f"held only one answer class; interval {bi['interval_reliability']})")
            v["H1c"] = {"decision": "reject H0" if c["reject"] else "do not reject H0", "verdict": txt,
                        "undefined": bool(c.get("undefined")),
                        "interval_reliability": bi.get("interval_reliability")}
        if "H2" in include:
            _verdicts_h2(v, H, m)
        # H3: no verdict here (descriptive only, D13); run_analysis adds the descriptive entry (h3.h3_verdict)
        if "H4" in include:
            h4_ = H["H4"][m]
            v["H4"] = {"decision": "reject H0" if h4_["reject"] else "do not reject H0",
                       "verdict": (f"undefined ({per_model[m]['H4'].get('status')}); counted as not rejected"
                                   if h4_.get("undefined") else
                                   "supported: agreement has a lower risk than both confidence baselines at its "
                                   "coverage" if h4_["reject"] else
                                   "not supported: agreement is not shown to beat both baselines")}
        out[m] = v
    return out


MEAS_NAME = {"c": "correctness", "g": "the gap"}


def _and(xs):
    return " and ".join(MEAS_NAME[x] for x in xs)


def _verdicts_h2(v, H, m):
    """H2a, H2b and the interaction check of one model (written into v).

    The interaction m is read per measure (design_v1.tex, "Interaction for H2": if m differs from zero, the effect of
    one language depends on the other, and q-bar and a-bar are read through the four comparisons that change one
    language at a time). H2a and H2b test the average effect (Table tab:hypotheses), so their decisions stay; for a
    measure whose m is rejected the verdict says that it is an average effect read through those comparisons
    (correction of 2026-11-14: before, one reading text was used whether m was rejected for one measure or for
    both, and the H2a/H2b lines did not say so)."""
    inter = {x: bool(H["H2_interaction"][f"{m}|{x}"]["reject"]) for x in ("c", "g")}
    und_i = [x for x in ("c", "g") if H["H2_interaction"][f"{m}|{x}"].get("undefined")]
    shown = [x for x in ("c", "g") if inter[x]]
    for key, contrast, what in (("H2a", "q", "question language"), ("H2b", "a", "option language")):
        parts = {}
        for x in ("c", "g"):
            h = H[key][f"{m}|{x}"]
            parts[x] = ("undefined (no variation; counted as not rejected)" if h.get("undefined")
                        else "reject" if h["reject"] else "do not reject")
        sup = [x for x in ("c", "g") if parts[x] == "reject"]
        und = [x for x in ("c", "g") if H[key][f"{m}|{x}"].get("undefined")]
        txt = (f"supported for {_and(sup)}: the {what} has an effect" if sup
               else f"not supported: no {what} effect shown")
        if shown:
            txt += (f" (an average effect; for {_and(shown)} the interaction is shown, so the {what} effect there "
                    f"is read through the four comparisons that change one language at a time)")
        if und:
            txt += (f"; for {_and(und)} the test is undefined: no item's value "
                    f"changes over the four conditions, so it counts as not rejected")
        v[key] = {"decision_c": parts["c"], "decision_g": parts["g"], "undefined": und,
                  "interaction_shown_for": shown, "verdict": txt}
    if shown:
        reading = (f"for {_and(shown)}: the effect of one language depends on the other, so q and a"
                   + ("" if len(shown) == 2 else f" of {_and(shown)}")
                   + " are read through the four comparisons that change one language at a time")
        rest = [x for x in ("c", "g") if x not in shown and x not in und_i]
        if rest:
            reading += f"; for {_and(rest)}: no interaction shown"
    else:
        reading = "no interaction shown"
    v["H2_interaction"] = {"reject_c": inter["c"], "reject_g": inter["g"], "undefined": und_i,
                           "interaction_shown_for": shown,
                           "reading": reading + (f" (undefined for {_and(und_i)}: no variation)" if und_i else "")}
