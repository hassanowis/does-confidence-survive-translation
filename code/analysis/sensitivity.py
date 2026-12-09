"""Validation and sensitivity analyses (design_v1.tex, "Validation and sensitivity analyses").

Each analysis reports its n and its main estimate (mean d, or the decline-rate difference for unanswerable items)
with an interval, and whether it diverges from the primary result: opposite sign, or outside the primary interval.

Since the author's decision of 2026-11-14 on the review's open point v2-M1 (the plan's design table names
"Sensitivity analyses" as the validation of H1c), every H1 row and the 16-bit control also give the AUROC difference
ZH_ZH - EN_EN of H1c with its 95% whole-image bootstrap interval from the shared draws and its own divergence flag
(the same rule, against the main-set H1c estimate and its bootstrap interval), and the item-level row adds H1c. The
H1c decisions stay those of the main set.
"""
from __future__ import annotations

import numpy as np

from .hypotheses import EN, ZH, _col, h1c
from .measures import wide_table
from .stats_core import (auroc_weighted, boot_ci, cluster_mean_test, dropped_resamples_info, ece_point,
                         ece_resampled, ece_unit_arrays, iid_mean_test, jackknife_auroc_difference, mcnemar_exact)

CLOSED = ("binary_closed", "nonbinary_closed")


def _diverges(est, primary_est, primary_ci):
    if est is None:
        return None
    opposite = (est * primary_est) < 0
    outside = est < primary_ci[0] or est > primary_ci[1]
    return {"diverges": bool(opposite or outside), "opposite_sign": bool(opposite), "outside_primary_ci": bool(outside)}


def _present_resamples(boot, uidx):
    """The shared resamples that hold at least one image of this subset, and the count of those that hold none.

    A subset on few images (e.g. the small-mask subset: 2 items on 2 of 139 images) is absent from some of the
    shared whole-image resamples; its resampled mean is undefined there. Those resamples are left out of this
    row's interval only, and their number is reported with the row (statistics.json, tables, report)."""
    present = boot.subset_present(uidx)
    return present, int(boot.B - present.sum())


def _boot_info(boot, present, n_empty):
    used = int(present.sum())
    rel = dropped_resamples_info(n_empty, int(boot.B), n_without_subset=n_empty)
    info = {"resamples_used": used, "resamples_without_subset": n_empty, "resamples_shared": int(boot.B),
            "dropped_share": rel["dropped_share"], "interval_reliability": rel["interval_reliability"]}
    note = ("estimated" if n_empty == 0 else
            f"estimated; {n_empty} of {boot.B} shared resamples hold none of its images, so its bootstrap interval "
            f"uses the other {used} (interval {rel['interval_reliability']})")
    return info, note


AUROC_KEYS = ("auroc_EN", "auroc_ZH", "difference", "ci95_boot", "p_boot", "status", "bootstrap")


def auroc_point(w) -> dict:
    """The H1c AUROC of confidence in EN_EN and ZH_ZH and their difference ZH - EN on these items, point estimates
    only (a descriptive row), or the reason why the AUROC is undefined (one answer class in a language)."""
    out = {"auroc_EN": None, "auroc_ZH": None, "difference": None, "ci95_boot": None, "p_boot": None}
    aurocs = {}
    for lang, c in (("EN", EN), ("ZH", ZH)):
        corr = _col(w, "correct", c).astype(int)
        if 0 < corr.sum() < len(corr):
            aurocs[lang] = float(auroc_weighted(_col(w, "confidence", c).astype(float), corr,
                                                np.ones((1, len(w))))[0])
    if len(aurocs) < 2:
        return {**out, "status": "undefined: only one answer class in a language (no AUROC)"}
    return {**out, "auroc_EN": aurocs["EN"], "auroc_ZH": aurocs["ZH"], "difference": aurocs["ZH"] - aurocs["EN"],
            "status": "descriptive only (point estimate, no interval)"}


def auroc_summary(w, boot, present, n_empty) -> dict:
    """The H1c AUROC difference ZH_ZH - EN_EN of a sensitivity row with its 95% whole-image bootstrap interval and
    bootstrap p from the shared draws (hypotheses.h1c, the function of the main H1c): a subset whose images are absent
    from some resamples uses the restricted view of the same draws, and those resamples count as dropped (with the
    resamples where the AUROC is undefined), as on the strict-image subset. Author decision of 2026-11-14 (v2-M1)."""
    view = boot if n_empty == 0 else boot.restricted(present)
    res, _ = h1c(w, view, view.unit_index(w["unit"]), point_undefined="report")
    return {k: res.get(k) for k in AUROC_KEYS}


def h1_summary(w, boot, settings, descriptive_only=False):
    """n, J, mean d (cluster t interval and bootstrap interval), accuracy difference, ECE difference and (since the
    author's decision of 2026-11-14) the H1c AUROC difference with its bootstrap interval under "auroc"."""
    if w is None or len(w) == 0:
        return {"n": 0, "status": "no items"}
    n, J = int(len(w)), int(w["unit"].nunique())
    d = _col(w, "gap", ZH) - _col(w, "gap", EN)
    acc = _col(w, "correct", ZH).astype(float) - _col(w, "correct", EN).astype(float)
    nb, (lo, hi) = settings["ece_bins"], settings["ece_range"]
    eE = ece_point(_col(w, "confidence", EN).astype(float), _col(w, "correct", EN).astype(float), nb, lo, hi)["ece"]
    eZ = ece_point(_col(w, "confidence", ZH).astype(float), _col(w, "correct", ZH).astype(float), nb, lo, hi)["ece"]
    out = {"n": n, "J": J, "mean_d": float(d.mean()), "accuracy_difference": float(acc.mean()),
           "ece_difference": eZ - eE}
    if descriptive_only or J < 2:
        out["status"] = "descriptive only" + (" (fewer than 2 images)" if J < 2 else "")
        out["auroc"] = auroc_point(w)
        return out
    uidx = boot.unit_index(w["unit"])
    present, n_empty = _present_resamples(boot, uidx)
    if present.sum() < 2:
        out["status"] = f"descriptive only (only {int(present.sum())} of {boot.B} resamples hold its images)"
        out["bootstrap"] = _boot_info(boot, present, n_empty)[0]
        out["auroc"] = auroc_point(w)
        return out
    t = cluster_mean_test(d, w["unit"].to_numpy(), zero_se="report", what="sensitivity mean d")
    B = boot.ratio_means(uidx, np.column_stack([d, acc]), resamples=present)
    eces = []
    for c in (EN, ZH):
        D, N = ece_unit_arrays(uidx, boot.J, _col(w, "confidence", c).astype(float),
                               _col(w, "correct", c).astype(float), nb, lo, hi)
        eces.append(ece_resampled(boot.counts[present], D, N))
    info, note = _boot_info(boot, present, n_empty)
    out.update({"status": note, "estimated": True, "bootstrap": info, "ci95_t": t["ci"], "p": t["p"],
                "t_test_status": t["status"], "ci95_boot": boot_ci(B[:, 0]),
                "accuracy_difference_ci95": boot_ci(B[:, 1]), "ece_difference_ci95": boot_ci(eces[1] - eces[0])})
    out["auroc"] = auroc_summary(w, boot, present, n_empty)
    return out


def h3_summary(w, boot):
    """A descriptive H3 sensitivity row: decline difference with its interval, no p-value (H3 is descriptive only,
    user decision D13)."""
    if w is None or len(w) == 0:
        return {"n": 0, "status": "no items"}
    n, J = int(len(w)), int(w["unit"].nunique())
    diff = _col(w, "declined", ZH).astype(float) - _col(w, "declined", EN).astype(float)
    out = {"n": n, "J": J, "decline_difference": float(diff.mean())}
    if J < 2:
        out["status"] = "descriptive only (fewer than 2 images)"
        return out
    uidx = boot.unit_index(w["unit"])
    present, n_empty = _present_resamples(boot, uidx)
    if present.sum() < 2:
        out["status"] = f"descriptive only (only {int(present.sum())} of {boot.B} resamples hold its images)"
        out["bootstrap"] = _boot_info(boot, present, n_empty)[0]
        return out
    B = boot.ratio_means(uidx, diff, resamples=present)[:, 0]
    info, note = _boot_info(boot, present, n_empty)
    out.update({"status": note, "estimated": True, "bootstrap": info, "ci95_boot": boot_ci(B)})
    return out


def run_sensitivity(sets, per_model_res, boot, settings):
    h1 = sets["h1"]
    prim = per_model_res["H1b"]
    prim_ci = prim["ci95_t"]
    ceiling = settings["max_outside_mass"]
    rows = {}
    rows["primary"] = h1_summary(h1, boot, settings)
    rows["natively_closed"] = h1_summary(h1[h1["item_type"].isin(CLOSED)], boot, settings)
    rows["no_list"] = h1_summary(h1[~h1["is_list"].astype(bool)], boot, settings)
    lst = h1[h1["is_list"].astype(bool)]
    below = len(lst) < settings["list_stratum_descriptive_below"]
    rows["list_only"] = h1_summary(lst, boot, settings, descriptive_only=below)
    rows["list_only"]["below_descriptive_floor"] = bool(below)
    rows["flagged_added_back"] = h1_summary(sets["h1_flag"], boot, settings)
    om_ok = (_col(h1, "outside_mass", EN).astype(float) <= ceiling) & (_col(h1, "outside_mass", ZH).astype(float) <= ceiling)
    rows["outside_mass_removed"] = h1_summary(h1[om_ok], boot, settings)
    rows["outside_mass_removed"]["removed"] = int((~om_ok).sum())
    prim_c = per_model_res["H1c"]
    for k, v in rows.items():
        if k != "primary":
            v["divergence"] = _diverges(v.get("mean_d"), prim["mean_d"], prim_ci)
            # the same rule for the H1c AUROC difference, against the main-set H1c estimate and its bootstrap
            # interval (author decision of 2026-11-14, v2-M1); "divergence" above stays the one of mean d
            v["divergence_auroc"] = (None if prim_c.get("ci95_boot") is None or "auroc" not in v else
                                     _diverges((v["auroc"] or {}).get("difference"), prim_c["difference"],
                                               prim_c["ci95_boot"]))
    # image-level against item-level tests
    d = _col(h1, "gap", ZH) - _col(h1, "gap", EN)
    it = iid_mean_test(d, zero_se="report", what="H1b d_i, item level")
    cE = _col(h1, "correct", EN).astype(int)
    cZ = _col(h1, "correct", ZH).astype(int)
    h2m = per_model_res["H2"]["measures"]
    jk = jackknife_auroc_difference(_col(h1, "confidence", EN).astype(float), cE,
                                    _col(h1, "confidence", ZH).astype(float), cZ)
    rows["image_vs_item"] = {
        "H1a": {"image_bootstrap_p": per_model_res["H1a"]["p_boot"], "item_mcnemar_p": mcnemar_exact(cE, cZ)["p"]},
        "H1b": {"image_cluster_p": prim["p"], "image_cluster_se": prim["se_cluster"], "item_iid_p": it["p"],
                "item_iid_se": it["se"],
                "se_ratio_cluster_over_item": prim["se_cluster"] / it["se"] if it["se"] > 0 else None},
        # H1c: the image-level test is the paired whole-image bootstrap; its item-level counterpart is the
        # leave-one-item-out jackknife z-test (no random draw; author decision of 2026-11-14, v2-M1)
        "H1c": {"image_bootstrap_p": prim_c.get("p_boot"), "item_jackknife_p": jk["p"], "item_jackknife_se": jk["se"],
                "item_jackknife_z": jk["z"], "difference": jk["difference"], "method": jk["method"],
                "status": jk["status"]},
        "H2": {f"{x}_{c}": {"image_cluster_p": h2m[x][c]["p"], "item_iid_p": h2m[x][c]["item_level_p"]}
               for x in ("c", "g") for c in ("q", "a", "m")},
        "H3": {"note": "not computed: H3 is descriptive only (user decision D13), with no test at the image or the "
                       "item level"},
    }
    # H3 sensitivity
    h3w = sets["h3"]
    h3prim = per_model_res["H3"]
    h3rows = {"primary": h3_summary(h3w, boot), "flagged_added_back": h3_summary(sets["h3_flag"], boot),
              "small_mask": h3_summary(h3w[h3w["masked_frac_num"] < settings["small_mask_cut"]], boot)}
    om3 = (_col(h3w, "outside_mass", EN).astype(float) <= ceiling) & (_col(h3w, "outside_mass", ZH).astype(float) <= ceiling)
    h3rows["outside_mass_removed"] = h3_summary(h3w[om3], boot)
    h3rows["outside_mass_removed"]["removed"] = int((~om3).sum())
    for k, v in h3rows.items():
        if k != "primary":
            v["divergence"] = (None if h3prim.get("ci95_boot") is None else
                               _diverges(v.get("decline_difference"), h3prim["difference"], h3prim["ci95_boot"]))
    return {"H1": rows, "H3": h3rows}


def item_level_holm(per_model, fam, models, alpha) -> dict:
    """The sensitivity analysis 'item-level instead of image-level tests' (design_v1.tex, Validation and
    sensitivity analyses) states whether it diverges from the primary result. Its estimates equal the primary ones,
    so what can differ is the decision: Holm's method over the models on the item-level p-values (McNemar for H1a,
    the item-level t-test for H1b), compared with the image-level Holm decisions of the main analysis. A description
    only; it decides nothing (added 2026-11-14)."""
    from .stats_core import holm  # noqa: local, as the other helpers of this module
    pv = {"H1a": {m: per_model[m]["sensitivity"]["H1"]["image_vs_item"]["H1a"]["item_mcnemar_p"] for m in models},
          "H1b": {m: per_model[m]["sensitivity"]["H1"]["image_vs_item"]["H1b"]["item_iid_p"] for m in models}}
    fam_key = {"H1a": "H1a", "H1b": "H1b_difference", "H1c": "H1c"}
    # H1c (the leave-one-item-out jackknife p against the image bootstrap): added when every model has it and the
    # families hold H1c (author decision of 2026-11-14, v2-M1)
    if "H1c" in fam["holm"] and all("H1c" in per_model[m]["sensitivity"]["H1"]["image_vs_item"] for m in models):
        pv["H1c"] = {m: per_model[m]["sensitivity"]["H1"]["image_vs_item"]["H1c"]["item_jackknife_p"] for m in models}
    out = {m: {} for m in models}
    for t, p in pv.items():
        if any(v is None for v in p.values()):
            for m in models:
                out[m][t] = {"p_item": p[m], "reject_item": None, "reject_image": bool(fam["holm"][fam_key[t]][m]["reject"]),
                             "differs": None, "note": "an item-level p-value is undefined (no variation)"}
            continue
        h = holm(p, alpha, models)
        for m in models:
            ri, rm = bool(h[m]["reject"]), bool(fam["holm"][fam_key[t]][m]["reject"])
            out[m][t] = {"p_item": p[m], "level_item": h[m]["level"], "reject_item": ri, "reject_image": rm,
                         "differs": ri != rm}
    return out


def silhouette_subset(sets, boot, settings):
    """User decision D2 (2026-11-09): masked twins whose question asks about the masked organ's position, side, size
    or shape (silhouette_cue True) can still be answered from the black mask outline, so they are out of the main
    set. Since user decision D13 (2026-11-10) H3 is descriptive for every subset: this subset gets the same
    measures as the main-set masked items (h3.h3_descriptive: decline rates EN_EN and ZH_ZH and their difference,
    each with a 95% whole-image bootstrap interval over the shared resamples that hold its images, the four
    conditions, the MDE), reported separately and never pooled with them."""
    from .h3 import h3_descriptive  # h3.py imports hypotheses, which this module imports: keep the import local
    w = sets.get("h3_silhouette")
    if w is None or len(w) == 0:
        return {"n": 0, "status": "no silhouette_cue items in the item file", "descriptive_only": True}
    out = h3_descriptive(w, sets.get("h3_silhouette_4"), boot, settings, "silhouette_cue masked items (D2)")
    out["descriptive_only"] = True
    out["decline_difference"] = out["difference"]
    out["in_main_set_false"] = bool((~w["in_main_set"].astype(bool)).all())
    out["note"] = ("descriptive subset (user decisions D2 and D13): the black mask outline can answer a question "
                   "about the organ's position, size or shape, so these items are out of the main set and reported "
                   "on their own")
    return out


def fp16_divergence(fp, main_res) -> dict:
    """Whether the 16-bit control (bfloat16 weights, its own EN_EN against its own ZH_ZH) diverges from the main
    (4-bit NF4) result by the rule of every sensitivity analysis: mean d against the main H1b estimate and its t
    interval (the comparison tables.py made before, now kept in statistics.json), and the H1c AUROC difference against
    the main H1c estimate and its bootstrap interval (author decision of 2026-11-14, v2-M1)."""
    r16 = (fp or {}).get("fp16") or {}
    c = main_res["H1c"]
    return {"mean_d": _diverges(r16.get("mean_d"), main_res["H1b"]["mean_d"], main_res["H1b"]["ci95_t"]),
            "auroc_difference": (None if c.get("ci95_boot") is None else
                                 _diverges((r16.get("auroc") or {}).get("difference"), c["difference"],
                                           c["ci95_boot"]))}


def fp16_control(rows_all, items, sets_nf4, boot, settings, model_key, pre_excluded=None):
    """MedGemma-4B in 16-bit on the answerable items in EN_EN and ZH_ZH against its 4-bit main run. pre_excluded:
    the 16-bit run's excluded.csv keys (token ceiling), so that their items are listed with that reason."""
    fp = rows_all[(rows_all["run_mode"] == "fp16_control") & (rows_all["model_key"] == model_key)]
    if len(fp) == 0:
        return None
    h1 = sets_nf4["h1"]
    w16, excl = wide_table(fp, items, h1["item_id"], ["EN_EN", "ZH_ZH"], f"{model_key}:fp16_control",
                           pre_excluded=pre_excluded)
    common = h1[h1["item_id"].isin(w16["item_id"])].sort_values("item_id").reset_index(drop=True)
    w16 = w16.sort_values("item_id").reset_index(drop=True)
    if len(common) == 0 or len(common) != len(w16) or \
            not (common["item_id"].to_numpy() == w16["item_id"].to_numpy()).all():
        raise RuntimeError(f"fp16 control: item sets do not line up ({len(common)} main items vs {len(w16)} 16-bit)")
    s4 = h1_summary(common, boot, settings)
    s16 = h1_summary(w16, boot, settings)
    uidx = boot.unit_index(common["unit"])
    nb, (lo, hi) = settings["ece_bins"], settings["ece_range"]
    out = {"model_key": model_key, "n_common": int(len(common)), "n_main_h1": int(len(h1)),
           "missing_in_fp16": int(len(h1) - len(common)), "exclusions": excl.to_dict("records")[:20],
           "nf4": s4, "fp16": s16, "changes_fp16_minus_nf4": {}}
    cols = {}
    for c, lang in ((EN, "EN"), (ZH, "ZH")):
        cols[f"accuracy_{lang}"] = _col(w16, "correct", c).astype(float) - _col(common, "correct", c).astype(float)
    d4 = _col(common, "gap", ZH) - _col(common, "gap", EN)
    d16 = _col(w16, "gap", ZH) - _col(w16, "gap", EN)
    cols["mean_d"] = d16 - d4
    B = boot.ratio_means(uidx, np.column_stack(list(cols.values())))
    for j, (k, v) in enumerate(cols.items()):
        out["changes_fp16_minus_nf4"][k] = {"estimate": float(v.mean()), "ci95_boot": boot_ci(B[:, j])}
    for c, lang in ((EN, "EN"), (ZH, "ZH")):
        e16 = ece_point(_col(w16, "confidence", c).astype(float), _col(w16, "correct", c).astype(float), nb, lo, hi)["ece"]
        e4 = ece_point(_col(common, "confidence", c).astype(float), _col(common, "correct", c).astype(float), nb, lo, hi)["ece"]
        D16, N16 = ece_unit_arrays(uidx, boot.J, _col(w16, "confidence", c).astype(float),
                                   _col(w16, "correct", c).astype(float), nb, lo, hi)
        D4, N4 = ece_unit_arrays(uidx, boot.J, _col(common, "confidence", c).astype(float),
                                 _col(common, "correct", c).astype(float), nb, lo, hi)
        bd = ece_resampled(boot.counts, D16, N16) - ece_resampled(boot.counts, D4, N4)
        out["changes_fp16_minus_nf4"][f"ece_{lang}"] = {"estimate": e16 - e4, "ci95_boot": boot_ci(bd)}
    return out
