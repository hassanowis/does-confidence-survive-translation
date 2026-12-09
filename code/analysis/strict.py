"""Sensitivity analysis on the strict-image subset (user decision D1 of 2026-11-09, before any model output).

The pairing rule was relaxed (option A): an image enters when both languages have the same number of questions and
the same content_type sequence, and a position pair whose EN and ZH answer_type differ is excluded on its own. The
item files mark with strict_image the images that also pass the ORIGINAL image-level rule of design_v1.tex (equal
counts and the same content_type AND answer_type sequences). This module repeats H1a, H1b (with TOST), H1c, H2 and
H4 on the answerable main-set items of those images, with its own Holm families over the models, its own verdicts
and its own power and minimum detectable differences. It is a sensitivity analysis: the confirmatory decisions are
those of the main set.

Resampling: the same shared whole-image draws as every other measure (same seed, same resample rows). A resample
that holds none of the subset's images cannot give a subset mean; such resamples are left out of this analysis only
(a restricted view of the shared draws), their number is reported, and an interval is "unreliable" when more than
1% of the pre-registered resamples were dropped (rule of 2026-11-09).
"""
from __future__ import annotations

from .abstention import h4_analysis
from .config import LETTERS
from .hypotheses import EN, ZH, h1a, h1b, h1c, h2
from .power import power_report
from .sensitivity import _diverges
from .stats_core import dropped_resamples_info

STRICT_TESTS = ("H1a", "H1b", "H1c", "H2", "H4")


def strict_sets(sets) -> dict:
    """The answerable main-set wide tables restricted to strict_image True (h1: EN_EN and ZH_ZH; h2: four
    conditions)."""
    out = {}
    for name in ("h1", "h2"):
        w = sets[name]
        if "strict_image" not in w.columns:
            raise ValueError(f"the {name} table has no strict_image column; the item file must carry it (D1)")
        out[name] = w[w["strict_image"].astype(bool)].reset_index(drop=True)
    return out


def strict_image_analysis(sets, boot, settings, seed, k_models) -> tuple[dict, dict | None]:
    """Per-model results on the strict-image subset. Returns (result, keep) where keep holds the bootstrap vector of
    the H1a difference for the Holm-level reading (None when the subset cannot be analysed)."""
    ss = strict_sets(sets)
    s1, s2 = ss["h1"], ss["h2"]
    main_h1 = sets["h1"]
    out = {"subset": "strict_image True: images that pass the original image-level pairing rule (equal question "
                     "counts and the same content_type and answer_type sequences), answerable main-set items",
           "n_h1": int(len(s1)), "J_h1": int(s1["unit"].nunique()) if len(s1) else 0, "n_h2": int(len(s2)),
           "J_h2": int(s2["unit"].nunique()) if len(s2) else 0, "n_main_h1": int(len(main_h1)),
           "J_main_h1": int(main_h1["unit"].nunique()),
           "share_of_main_h1": len(s1) / len(main_h1) if len(main_h1) else None,
           "same_as_main_set": bool(len(s1) == len(main_h1))}
    if len(s1) == 0 or len(s2) == 0:
        out["status"] = "not analysed: no strict-image item in the H1 or H2 set"
        return out, None
    if out["J_h1"] < 2 or out["J_h2"] < 2:
        out["status"] = f"not analysed: the subset holds fewer than 2 images (H1 J={out['J_h1']}, H2 J={out['J_h2']})"
        return out, None
    # one restricted view of the shared draws for every measure of this subset
    present = boot.subset_present(boot.unit_index(s1["unit"])) & boot.subset_present(boot.unit_index(s2["unit"]))
    n_absent = int(boot.B - present.sum())
    if present.sum() < 2:
        out["status"] = f"not analysed: only {int(present.sum())} of {boot.B} resamples hold its images"
        return out, None
    view = boot if n_absent == 0 else boot.restricted(present)
    out["bootstrap"] = dropped_resamples_info(n_absent, int(boot.B), n_without_subset=n_absent)
    uidx = view.unit_index(s1["unit"])
    delta = settings["equivalence_margin"]
    res, keep = {}, {}
    res["H1a"], keep["H1a"] = h1a(s1, view, uidx)
    res["H1b"], keep["d"], keep["H1b"] = h1b(s1, view, uidx, delta, no_variation="report")
    res["H1c"], keep["H1c"] = h1c(s1, view, uidx, point_undefined="report")
    res["H2"] = h2(s2, view)
    agree = (s1[f"chosen__{EN}"] == s1[f"chosen__{ZH}"]) & (s1[f"chosen__{EN}"] != "D")
    if agree.any():
        h4 = h4_analysis(s1, view, uidx, list(LETTERS), seed)
        h4.pop("curves")
        res["H4"] = h4
    else:
        res["H4"] = {"p_model": None, "status": "undefined: agreement answers no item of the subset", "n": len(s1),
                     "k": 0}
    res["power"] = power_report({"h1": s1, "h2": s2}, _power_view(res), settings, k_models, include_h3=False)
    out.update(res)
    out["status"] = "estimated" + ("" if n_absent == 0 else
                                   f"; {n_absent} of {boot.B} shared resamples hold none of its images and are left "
                                   f"out of its intervals (interval {out['bootstrap']['interval_reliability']})")
    return out, keep


def _power_view(res):
    """power_report reads H1b se, H1c interval and the H4 baselines; an undefined H4 has no baselines."""
    if "baselines" in res["H4"]:
        return res
    none = {"risk_difference_ci95": None}
    return {**res, "H4": {"baselines": {"conf_EN": none, "conf_ZH": none}}}


def _one(res, fam_holm, readings, m, test):
    """The estimate, interval, p and Holm decision of one test of one model (None when not available)."""
    if res is None or test not in res and not test.startswith("H2"):
        return None
    H = fam_holm or {}

    def holm_of(key, name):
        h = H.get(key, {}).get(name)
        return None if h is None else {"reject": bool(h["reject"]), "level": h.get("level"),
                                       "undefined": bool(h.get("undefined", False))}

    if test == "H1a":
        a = res["H1a"]
        return {"measure": "accuracy difference ZH_ZH - EN_EN", "estimate": a["difference"], "ci95": a["ci95_boot"],
                "p": a["p_boot"], "holm": holm_of("H1a", m), "n": a["n"], "J": a["J"]}
    if test == "H1b":
        b = res["H1b"]
        return {"measure": "mean d", "estimate": b["mean_d"], "ci95": b["ci95_t"], "p": b["p"],
                "p_tost": (b.get("tost") or {}).get("p_equivalence"), "holm": holm_of("H1b_difference", m),
                "holm_equivalence": holm_of("H1b_equivalence", m), "n": b["n"], "J": b["J"],
                "class": (readings or {}).get(m, {}).get("H1b_class")}
    if test == "H1c":
        c = res["H1c"]
        return {"measure": "AUROC difference ZH - EN", "estimate": c.get("difference"), "ci95": c.get("ci95_boot"),
                "p": c.get("p_boot"), "holm": holm_of("H1c", m)}
    if test in ("H2a", "H2b", "H2_interaction"):
        cn = {"H2a": "q", "H2b": "a", "H2_interaction": "m"}[test]
        if "H2" not in res:
            return None
        return {x: {"measure": f"mean {cn} of {x}", "estimate": res["H2"]["measures"][x][cn]["mean"],
                    "ci95": res["H2"]["measures"][x][cn]["ci95_t"], "p": res["H2"]["measures"][x][cn]["p"],
                    "holm": holm_of(test, f"{m}|{x}")} for x in ("c", "g")}
    if test == "H4":
        h = res["H4"]
        base = h.get("baselines") or {}
        return {"measure": "risk of agreement minus each confidence baseline at its coverage",
                "risk_difference_vs_conf_EN": (base.get("conf_EN") or {}).get("risk_difference"),
                "risk_difference_vs_conf_EN_ci95": (base.get("conf_EN") or {}).get("risk_difference_ci95"),
                "risk_difference_vs_conf_ZH": (base.get("conf_ZH") or {}).get("risk_difference"),
                "risk_difference_vs_conf_ZH_ci95": (base.get("conf_ZH") or {}).get("risk_difference_ci95"),
                "p": h.get("p_model"), "holm": holm_of("H4", m)}
    raise ValueError(f"unknown test {test}")


def primary_with_strict(per_model, fam, strict, models) -> dict:
    """Every primary (main-set) result next to its strict_image sensitivity result (user decision D12: the strict
    subset is reported beside every primary result). {model: {test: {"main": ..., "strict_image": ...}}}.
    H2_interaction (the m check, tested with its own Holm family) stands here too since 2026-11-14. Since the
    author's decision of 2026-11-14 (H4-3) the divergence rule also covers m ({"c": ..., "g": ...}) and H4
    ({"EN": ..., "ZH": ...}, one entry per risk difference); before, both were null."""
    sfam = strict.get("families") or {}
    out = {}
    cn_of = {"H2a": "q", "H2b": "a", "H2_interaction": "m"}
    for m in models:
        sm = strict["per_model"].get(m) or {}
        sres = sm if "H1a" in sm else None
        dv = sm.get("divergence_from_main") or {}
        row = {}
        for test in ("H1a", "H1b", "H1c", "H2a", "H2b", "H2_interaction", "H4"):
            row[test] = {"main": _one(per_model[m], fam["holm"], fam["readings"], m, test),
                         "strict_image": (_one(sres, sfam.get("holm"), sfam.get("readings"), m, test) if sres else
                                          {"status": sm.get("status", "not analysed")}),
                         "diverges": (dv.get(test) if test in ("H1a", "H1b", "H1c")
                                      else {x: dv.get(f"H2_{x}_{cn_of[test]}") for x in ("c", "g")}
                                      if test in cn_of else {lang: dv.get(f"H4_{lang}") for lang in ("EN", "ZH")})}
        row["n_J"] = {"main": {"n": per_model[m]["H1a"]["n"], "J": per_model[m]["H1a"]["J"]},
                      "strict_image": {"n": sm.get("n_h1"), "J": sm.get("J_h1"),
                                       "share_of_main": sm.get("share_of_main_h1")}}
        out[m] = row
    return out


def divergence_from_main(strict_res, main_res) -> dict:
    """Whether the strict-subset estimates diverge from the main ones: opposite sign, or outside the main 95%
    interval (the rule of every sensitivity analysis of design_v1.tex). Since the author's decision of 2026-11-14 on
    the review's open point H4-3 the same rule also covers the H2 interaction m (against the main m and its t
    interval) and the two H4 risk differences, agreement minus the EN and minus the ZH confidence baseline (against
    the main risk difference and its bootstrap interval); before, these had no divergence entry."""
    if strict_res.get("H1a") is None:
        return {}
    out = {"H1a": _diverges(strict_res["H1a"]["difference"], main_res["H1a"]["difference"],
                            main_res["H1a"]["ci95_boot"]),
           "H1b": _diverges(strict_res["H1b"]["mean_d"], main_res["H1b"]["mean_d"], main_res["H1b"]["ci95_t"])}
    if strict_res["H1c"].get("difference") is not None and main_res["H1c"].get("ci95_boot") is not None:
        out["H1c"] = _diverges(strict_res["H1c"]["difference"], main_res["H1c"]["difference"],
                               main_res["H1c"]["ci95_boot"])
    for x in ("c", "g"):
        for cn in ("q", "a", "m"):
            sm = strict_res["H2"]["measures"][x][cn]
            mm = main_res["H2"]["measures"][x][cn]
            if mm["ci95_t"] is not None:
                out[f"H2_{x}_{cn}"] = _diverges(sm["mean"], mm["mean"], mm["ci95_t"])
    sb = (strict_res.get("H4") or {}).get("baselines") or {}
    mb = (main_res.get("H4") or {}).get("baselines") or {}
    for lang in ("EN", "ZH"):
        s, mn = sb.get(f"conf_{lang}") or {}, mb.get(f"conf_{lang}") or {}
        if s.get("risk_difference") is not None and mn.get("risk_difference_ci95") is not None:
            out[f"H4_{lang}"] = _diverges(s["risk_difference"], mn["risk_difference"], mn["risk_difference_ci95"])
    return out


# plain names of the divergence keys for the tables and the report (final verifier's finding final-m2)
DIVERGENCE_NAMES = {"H1a": ("H1a", "H1a"), "H1b": ("H1b", "H1b"), "H1c": ("H1c", "H1c")}
for _x, _meas in (("c", "correctness"), ("g", "gap")):
    for _cn in ("q", "a", "m"):
        DIVERGENCE_NAMES[f"H2_{_x}_{_cn}"] = (f"H2 {_cn} ({_meas})", f"H2 $\\bar {_cn}$ ({_meas})")
for _lang in ("EN", "ZH"):
    DIVERGENCE_NAMES[f"H4_{_lang}"] = (f"H4 Delta {_lang}", f"H4 $\\Delta$ {_lang}")


def divergence_label(key: str, tex: bool = False) -> str:
    """'H2 q (correctness)' (report) or 'H2 $\\bar q$ (correctness)' (LaTeX) for the key 'H2_c_q'."""
    plain, latex = DIVERGENCE_NAMES.get(key, (key, key))
    return latex if tex else plain
