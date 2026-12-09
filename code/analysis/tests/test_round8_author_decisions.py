"""The author's decisions of 2026-11-14 on the review's open points, and three presentation fixes of the final
verifier. They add or remove reported quantities only: no test, threshold, Holm family, margin, definition, seed or
draw changes, and no existing p-value, Holm decision or verdict.

1. v2-M1: every H1 sensitivity analysis and the 16-bit control give the H1c AUROC difference ZH - EN with its
   whole-image bootstrap interval from the shared draws and its own divergence flag; the item-level row adds H1c (a
   leave-one-item-out jackknife z-test, no random draw).
2. H4-3: on the strict_image subset the divergence rule also covers H4 (EN and ZH risk differences) and m.
3. v4-F3: the observed D17 decline counts stand beside every D17 note (from the rows, never hard-coded).
4. v4-F4: the H3 MDE from observed values is dropped; the planning-value MDE stays.
5. F3: the free-generation analysis is not carried out (no run generated text; the author's decision, no new run).
6. v7-6: no decision id in a LaTeX table; a plain statement and a pointer to Section~\\ref{sec:res-deviations}.
final-m1: rq2.tex names the narrow H2 decisions; final-m2: plain names in the strict divergence lists; final-m3: the
16-bit changes in points, no signed zero, readable reliability bin counts.

Synthetic data only; no row of any real run is read here.
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analysis import figures
from analysis.hypotheses import h1c
from analysis.loading import load_items, load_runs
from analysis.report import _ci, _fmt, _pts, _sg
from analysis.sensitivity import _diverges, h1_summary, item_level_holm
from analysis.stats_core import (ImageBootstrap, auroc_leave_one_out, auroc_weighted,
                                 jackknife_auroc_difference)
from analysis.strict import divergence_from_main, divergence_label
from analysis.tables import DEV_REF, _table, narrow_h2, narrow_h2_note, p_and_level, tex_label

from test_round4_decisions import FP, clean, data  # noqa: F401  (fixtures: synthetic data with a 16-bit control)
from test_round5_d16_d17 import d17, full  # noqa: F401  (fixtures: synthetic D12 + D17 data, a full analysis)

LETTERS = list("ABCD")
SETTINGS = {"ece_bins": 10, "ece_range": (0.25, 1.0)}


def _frame(n_images=30, seed=11, min_items=1, max_items=8):
    """A wide H1 frame (EN_EN, ZH_ZH) on images with unequal item counts; confidences rounded so that ties occur."""
    rng = np.random.default_rng(seed)
    sizes = rng.integers(min_items, max_items + 1, n_images)
    unit = np.repeat([f"img{j:03d}" for j in range(n_images)], sizes)
    n = len(unit)
    df = {"unit": unit, "item_id": [f"i{i}" for i in range(n)]}
    for c in ("EN_EN", "ZH_ZH"):
        conf = np.round(rng.uniform(0.25, 1.0, n), 2)
        df[f"confidence__{c}"] = conf
        df[f"correct__{c}"] = (rng.uniform(size=n) < conf).astype(int)
        df[f"gap__{c}"] = conf - df[f"correct__{c}"]
    return pd.DataFrame(df)


# ============================================================================================ 1. item-level H1c
def test_leave_one_out_auroc_equals_brute_force_with_ties():
    rng = np.random.default_rng(3)
    for n in (5, 40, 211):
        s = np.round(rng.uniform(0.25, 1, n), 1)          # many ties
        y = rng.integers(0, 2, n)
        y[:2] = (0, 1)
        full_auc, loo = auroc_leave_one_out(s, y)
        brute = auroc_weighted(s, y, np.ones((n, n)) - np.eye(n), undefined="nan")
        assert full_auc == pytest.approx(auroc_weighted(s, y, np.ones((1, n)))[0], abs=1e-12)
        assert np.array_equal(np.isnan(loo), np.isnan(brute))
        assert np.nanmax(np.abs(loo - brute)) < 1e-12


def test_jackknife_difference_follows_its_formula_and_needs_no_draw():
    rng = np.random.default_rng(5)
    n = 300
    sA, yA = rng.uniform(0.25, 1, n), rng.integers(0, 2, n)
    sB, yB = sA + rng.normal(0, 0.1, n), np.where(rng.uniform(size=n) < 0.85, yA, 1 - yA)   # own labels per language
    jk = jackknife_auroc_difference(sA, yA, sB, yB)
    W = np.ones((n, n)) - np.eye(n)
    th = auroc_weighted(sB, yB, W) - auroc_weighted(sA, yA, W)
    se = np.sqrt((n - 1) / n * np.sum((th - th.mean()) ** 2))
    assert jk["se"] == pytest.approx(se, rel=1e-10)
    assert jk["difference"] == pytest.approx(auroc_weighted(sB, yB, np.ones((1, n)))[0]
                                             - auroc_weighted(sA, yA, np.ones((1, n)))[0], abs=1e-12)
    assert jk["z"] == pytest.approx(jk["difference"] / se)
    assert jk == jackknife_auroc_difference(sA, yA, sB, yB)            # deterministic
    # a language with a single item of one class: a leave-one-out sample holds one class only, no p
    y1 = np.zeros(n, int)
    y1[0] = 1
    assert jackknife_auroc_difference(sA, y1, sB, yB)["p"] is None


def test_item_level_holm_adds_h1c():
    models = ["m1", "m2", "m3"]
    pm = {m: {"sensitivity": {"H1": {"image_vs_item": {"H1a": {"item_mcnemar_p": 0.5}, "H1b": {"item_iid_p": 0.5},
                                                       "H1c": {"item_jackknife_p": pc}}}}}
          for m, pc in zip(models, (0.001, 0.04, 0.5))}
    rej = {m: {"reject": m == "m1"} for m in models}
    fam = {"holm": {"H1a": rej, "H1b_difference": rej, "H1c": {"m1": {"reject": True}, "m2": {"reject": True},
                                                               "m3": {"reject": False}}}}
    out = item_level_holm(pm, fam, models, 0.05)
    assert out["m1"]["H1c"]["reject_item"] and not out["m1"]["H1c"]["differs"]
    # m2: item-level p 0.04 is not below its level 0.025, the image-level test rejected
    assert not out["m2"]["H1c"]["reject_item"] and out["m2"]["H1c"]["differs"]
    # without H1c in the families (an older layout) the item-level H1c is left out
    fam2 = {"holm": {"H1a": rej, "H1b_difference": rej}}
    assert "H1c" not in item_level_holm(pm, fam2, models, 0.05)["m1"]


# ============================================================================================ 1. AUROC in each row
def test_h1_summary_auroc_is_h1c_on_the_shared_draws():
    w = _frame()
    boot = ImageBootstrap(sorted(w["unit"].unique()), 400, 20261109)
    r = h1_summary(w, boot, SETTINGS)
    ref, _ = h1c(w, boot, boot.unit_index(w["unit"]))
    for k in ("auroc_EN", "auroc_ZH", "difference", "ci95_boot", "p_boot"):
        assert r["auroc"][k] == ref[k], k
    # a subset on few images: absent from some resamples, so the restricted view of the same draws, counted
    sub = w[w["unit"].isin(sorted(w["unit"].unique())[:3])].reset_index(drop=True)
    rs = h1_summary(sub, boot, SETTINGS)
    present = boot.subset_present(boot.unit_index(sub["unit"]))
    n_empty = int((~present).sum())
    assert n_empty > 0 and rs["bootstrap"]["resamples_without_subset"] == n_empty
    view = boot.restricted(present)
    ref2, _ = h1c(sub, view, view.unit_index(sub["unit"]), point_undefined="report")
    assert rs["auroc"]["ci95_boot"] == ref2["ci95_boot"] and rs["auroc"]["p_boot"] == ref2["p_boot"]
    assert rs["auroc"]["bootstrap"]["dropped_without_subset_images"] == n_empty
    # a descriptive row (the list-valued stratum below its floor): point estimates only, like mean d
    rd = h1_summary(sub, boot, SETTINGS, descriptive_only=True)
    assert rd["auroc"]["difference"] == pytest.approx(rs["auroc"]["difference"])
    assert rd["auroc"]["ci95_boot"] is None and rd["auroc"]["status"].startswith("descriptive only")


def test_sensitivity_rows_carry_the_auroc_difference_and_its_divergence(full):
    S, out = full
    stats = json.loads((out / "statistics.json").read_text(encoding="utf-8"))
    tex = (out / "tables" / "sensitivity.tex").read_text(encoding="utf-8")
    rep = (out / "analysis_report.md").read_text(encoding="utf-8")
    assert "$\\Delta$AUROC [95\\% CI] & Div. &" in tex and "[95\\% CI] & Div. & $\\Delta$AUROC" in tex
    for m in stats["meta"]["models"]:
        pm = stats["per_model"][m]
        main_c = pm["H1c"]
        rows = pm["sensitivity"]["H1"]
        # the primary row repeats the main H1c exactly (same function, same draws)
        assert rows["primary"]["auroc"]["difference"] == main_c["difference"]
        assert rows["primary"]["auroc"]["ci95_boot"] == main_c["ci95_boot"]
        assert rows["primary"]["auroc"]["p_boot"] == main_c["p_boot"]
        for k in ("natively_closed", "no_list", "list_only", "flagged_added_back", "outside_mass_removed"):
            r = rows[k]
            if not r["n"]:
                continue
            exp = _diverges(r["auroc"]["difference"], main_c["difference"], main_c["ci95_boot"])
            assert r["divergence_auroc"] == exp, (m, k)
            # the mean d flag is unchanged and still its own
            assert r["divergence"] == _diverges(r["mean_d"], pm["H1b"]["mean_d"], pm["H1b"]["ci95_t"])
        # item level: the jackknife of the main H1 items, and its Holm decision beside the image-level one
        iv = rows["image_vs_item"]
        assert iv["H1c"]["image_bootstrap_p"] == main_c["p_boot"] and 0 <= iv["H1c"]["item_jackknife_p"] <= 1
        assert iv["holm"]["H1c"]["reject_image"] == stats["families"]["holm"]["H1c"][m]["reject"]
    # the report names the estimate that diverges, so that "H1" is not ambiguous
    assert "Sensitivity analyses that diverge from the primary result: H1b mean d: " in rep
    assert "; H1c AUROC difference: " in rep and "H1 sensitivity analyses (mean d in points" in rep
    assert "a leave-one-item-out jackknife z-test of the AUROC difference for H1c" in rep
    h3tex = (out / "tables" / "sensitivity_h3.tex").read_text(encoding="utf-8")
    assert "H1c image & H1c item" in h3tex and "leave-one-item-out jackknife" in h3tex


def test_16bit_control_auroc_and_divergence(clean):
    S, out, info = clean
    fp = S["fp16_control"]
    assert fp["valid"] and fp["model_key"] == FP
    r16, main = fp["fp16"], S["per_model"][FP]
    assert r16["auroc"]["ci95_boot"] is not None
    dv = fp["divergence_from_main"]
    assert dv["mean_d"] == _diverges(r16["mean_d"], main["H1b"]["mean_d"], main["H1b"]["ci95_t"])
    assert dv["auroc_difference"] == _diverges(r16["auroc"]["difference"], main["H1c"]["difference"],
                                               main["H1c"]["ci95_boot"])
    tex = (out / "tables" / "sensitivity.tex").read_text(encoding="utf-8")
    line = next(x for x in tex.splitlines() if x.startswith("16-bit control"))
    assert line.count(" & ") == 8 and "[" in line.split(" & ")[5]
    rep = (out / "analysis_report.md").read_text(encoding="utf-8")
    sec = rep[rep.index("## 16-bit control"):]
    sec = sec[:sec.index("\n## ")]
    # the changes are given in points (ECE stays a proportion, labelled), the bfloat16 run's own AUROC difference
    assert re.search(r"accuracy EN [+-]?\d+\.\d points \[", sec) and "(a proportion)" in sec
    assert "The bfloat16 run on its own" in sec and "H1c AUROC difference" in sec
    assert "accuracy_EN +0." not in sec and "accuracy_EN -0." not in sec


# ============================================================================================ 2. strict H4 and m
def _strict_like(m_c, m_g, dEN, dZH, ciEN=None, ciZH=None):
    h2 = {x: {cn: {"mean": v, "ci95_t": [v - 0.01, v + 0.01]} for cn, v in (("q", 0.0), ("a", 0.0), ("m", mv))}
          for x, mv in (("c", m_c), ("g", m_g))}
    return {"H1a": {"difference": 0.0, "ci95_boot": [-0.01, 0.01]}, "H1b": {"mean_d": 0.0, "ci95_t": [-0.01, 0.01]},
            "H1c": {"difference": 0.0, "ci95_boot": [-0.01, 0.01]}, "H2": {"measures": h2},
            "H4": {"baselines": {"conf_EN": {"risk_difference": dEN, "risk_difference_ci95": ciEN},
                                 "conf_ZH": {"risk_difference": dZH, "risk_difference_ci95": ciZH}}}}


def test_strict_divergence_covers_h4_and_m():
    main = _strict_like(0.02, -0.01, 0.079, -0.0037, ciEN=[0.060, 0.098], ciZH=[-0.0124, 0.0066])
    # ZH Delta changes sign (as InternVL3-8B in the review), EN Delta inside; m of correctness outside its interval
    strict = _strict_like(0.05, -0.01, 0.07, 0.0059)
    dv = divergence_from_main(strict, main)
    assert dv["H4_ZH"]["diverges"] and dv["H4_ZH"]["opposite_sign"]
    assert not dv["H4_EN"]["diverges"]
    assert dv["H2_c_m"]["diverges"] and not dv["H2_g_m"]["diverges"]
    # both Deltas outside the main intervals (as LLaVA-Med in the review)
    dv2 = divergence_from_main(_strict_like(0.02, -0.01, 0.0576, -0.0521), main)
    assert dv2["H4_EN"]["outside_primary_ci"] and dv2["H4_ZH"]["outside_primary_ci"]
    assert divergence_label("H2_c_q") == "H2 q (correctness)" and divergence_label("H2_g_a") == "H2 a (gap)"
    assert divergence_label("H4_ZH") == "H4 Delta ZH" and divergence_label("H2_g_m", tex=True) == "H2 $\\bar m$ (gap)"


def test_strict_outputs_show_h4_and_m_with_plain_names(full):
    S, out = full
    stats = json.loads((out / "statistics.json").read_text(encoding="utf-8"))
    tex = (out / "tables" / "sensitivity_strict_image.tex").read_text(encoding="utf-8")
    rep = (out / "analysis_report.md").read_text(encoding="utf-8")
    side = stats["design_deviation_D12"]["primary_results_with_strict_image"]
    for m in stats["meta"]["models"]:
        sm = stats["strict_image_sensitivity"]["per_model"][m]
        dv = sm["divergence_from_main"]
        for lang in ("EN", "ZH"):
            mb = stats["per_model"][m]["H4"]["baselines"][f"conf_{lang}"]
            exp = _diverges(sm["H4"]["baselines"][f"conf_{lang}"]["risk_difference"], mb["risk_difference"],
                            mb["risk_difference_ci95"])
            assert dv[f"H4_{lang}"] == exp and side[m]["H4"]["diverges"][lang] == exp
        for x in ("c", "g"):
            mm = stats["per_model"][m]["H2"]["measures"][x]["m"]
            if mm["ci95_t"] is not None:
                exp = _diverges(sm["H2"]["measures"][x]["m"]["mean"], mm["mean"], mm["ci95_t"])
                assert dv[f"H2_{x}_m"] == exp and side[m]["H2_interaction"]["diverges"][x] == exp
    assert "E. Estimates that diverge from the main set" in tex
    assert not re.search(r"H2\\_[cg]\\_[qam]|H4\\_(EN|ZH)", tex)              # no raw ids (final-m2)
    assert not re.search(r"\bH2_[cg]_[qam]\b|\bH4_(EN|ZH)\b", rep[rep.index("## Sensitivity: strict"):])
    assert "the interaction m for correctness and the gap, and the two H4 risk differences" in rep
    assert "H4 on the subset against the main set" in rep


# ============================================================================================ 3. D17 counts
def _recount_declines(d17, mk, subset):
    """An independent recount from the item file and the main run's raw rows: declines (option D) per condition on
    the masked items of a subset, over the items that have a row in every condition."""
    d = Path(d17["dir"])
    items = load_items([str(d / "items" / "eval_items.csv")])
    raw, _, _, _, _ = load_runs(d / "runs")
    un = items[(items["dataset"] == "slake") & (items["kind"] == "unanswerable")]
    sel = un[un["in_main_set"].astype(bool)] if subset == "main" else un[un["silhouette_cue"].astype(bool)]
    r = raw[(raw["model_key"] == mk) & (raw["run_mode"] == "main") & raw["item_id"].isin(sel["item_id"])]
    wide = r.pivot_table(index="item_id", columns="condition", values="chosen", aggfunc="first")
    return wide


def test_d17_counts_are_computed_from_the_rows(d17, full):
    S, out = full
    stats = json.loads((out / "statistics.json").read_text(encoding="utf-8"))
    od = stats["design_deviation_D17"]["observed_declines"]
    assert list(od) == ["m2"]
    v = od["m2"]
    h3, sil = stats["per_model"]["m2"]["H3"], stats["per_model"]["m2"]["H3_silhouette_cue"]
    wide = _recount_declines(d17, "m2", "main").dropna(subset=["EN_EN", "ZH_ZH"])
    assert v["main_set_masked"]["n"] == h3["n"] == len(wide)
    assert v["main_set_masked"]["EN_EN"] == int((wide["EN_EN"] == "D").sum())
    assert v["main_set_masked"]["ZH_ZH"] == int((wide["ZH_ZH"] == "D").sum())
    ws = _recount_declines(d17, "m2", "silhouette").dropna()
    assert v["silhouette_cue"]["n"] == len(ws)
    assert v["silhouette_cue"]["per_condition"] == {c: int((ws[c] == "D").sum()) for c in
                                                   ("EN_EN", "EN_ZH", "ZH_EN", "ZH_ZH")}
    assert v["silhouette_cue"]["per_condition"] == {c: round(r * sil["four_conditions"]["n"]) for c, r in
                                                   sil["four_conditions"]["decline_rate"].items()}
    pil = stats["instrument"]["pilot"]["m2"]
    assert v["pilot_all_masked_twins"] == {"rows": pil["n_rows"], "declined": pil["n_declined"],
                                           "pooled": "EN_EN and ZH_ZH pooled over all masked twins (D14)"}
    sent = (f"{v['main_set_masked']['EN_EN']} of {v['main_set_masked']['n']} main-set masked items in EN--EN and "
            f"{v['main_set_masked']['ZH_ZH']} of {v['main_set_masked']['n']} in ZH--ZH; {pil['n_declined']} of "
            f"{pil['n_rows']} answers in the pilot")
    for t in ("rq3", "hypotheses_assessment", "sensitivity_h3"):
        tex = (out / "tables" / f"{t}.tex").read_text(encoding="utf-8")
        assert "Observed declines of m2: " + sent in tex, t
        assert "silhouette-cue items in EN--EN, EN--ZH, ZH--EN and ZH--ZH" in tex, t
    rq3 = (out / "tables" / "rq3.tex").read_text(encoding="utf-8")
    assert "its near-zero decline rate is a finding" in rq3            # the recorded D17 wording is kept
    rep = (out / "analysis_report.md").read_text(encoding="utf-8")
    assert "Beside the D17 note (the recorded D17 wording is kept; counts from the rows): Observed declines of m2: " \
           in rep
    assert rep.count("EN-ZH comparison not interpreted (floor; D17).** Observed declines (counts from the rows): ") \
        == 3


# ============================================================================================ 4. H3 MDE
def _keys(o, path=""):
    if isinstance(o, dict):
        for k, v in o.items():
            yield f"{path}.{k}"
            yield from _keys(v, f"{path}.{k}")
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from _keys(v, f"{path}[{i}]")


def test_observed_value_h3_mde_is_dropped(full):
    S, out = full
    stats = json.loads((out / "statistics.json").read_text(encoding="utf-8"))
    assert not [k for k in _keys(stats) if k.endswith(".observed_values")]
    for m in stats["meta"]["models"]:
        assert stats["per_model"][m]["H3"]["mde"]["planning_values"]["mde"] > 0
        assert stats["design_deviation_D12"]["power_recomputed_for_real_n_and_J"][m]["H3_main_set"][
            "planning_values"]["mde"] > 0
    rep = (out / "analysis_report.md").read_text(encoding="utf-8")
    assert "with the observed ones" not in rep and "(observed values:" not in rep
    assert "For H3 only the planning-value MDE is given" in rep


# ============================================================================================ 5. free generation
def test_free_generation_stays_not_carried_out_by_the_authors_decision(full):
    S, out = full
    rep = (out / "analysis_report.md").read_text(encoding="utf-8")
    sec = rep[rep.index("## Secondary analysis not carried out"):]
    sec = sec[:sec.index("\n## ")]
    assert "**not carried out**" in sec and "No study run generated text" in sec
    assert "On 2026-11-14 the author decided not to make a new run for it" in sec and "open user" not in sec
    dev = {d["id"]: d for d in S["meta"]["analysis_deviations"]}
    assert "decided not to make a new run" in dev["free-generation-not-run"]["what"]
    assert "still open" not in dev["free-generation-not-run"]["what"]


# ============================================================================================ 6. no decision ids
def test_no_decision_id_in_any_table(full, clean):
    for outdir in (full[1], clean[1]):
        tabs = {p.stem: p.read_text(encoding="utf-8") for p in (Path(outdir) / "tables").glob("*.tex")}
        for name, tex in tabs.items():
            assert not re.search(r"\bD\d{1,2}\b", tex), name
            assert "user decision" not in tex, name
        for name in ("hypotheses_assessment", "power", "rq3", "sensitivity_h3"):
            assert DEV_REF in tabs[name], name
    assert DEV_REF in (Path(full[1]) / "tables" / "instrument.tex").read_text(encoding="utf-8")   # D12 and D17 gates
    # the Markdown report keeps the ids
    rep = (Path(full[1]) / "analysis_report.md").read_text(encoding="utf-8")
    assert "user decision D12" in rep and "D17" in rep
    assert tex_label("not interpreted (floor; D17)") == "not interpreted (floor)"
    with pytest.raises(ValueError, match="decision id"):
        _table("A caption (user decision D13).", "tab:x", [(None, "l", ["a"], [["b"]])])


# ============================================================================================ final-m1 narrow H2
def test_narrow_h2_decisions_note():
    lv = lambda j: 0.05 / (10 + 1 - j)                                      # noqa: E731
    H = {"H2a": {"m1|c": {"p": 0.0067, "level": lv(4), "reached": True, "reject": True},
                 "m1|g": {"p": 0.0010, "level": lv(1), "reached": True, "reject": True}},
         "H2b": {"m1|c": {"p": 0.0080, "level": lv(4), "reached": True, "reject": False},
                 "m1|g": {"p": 0.0090, "level": lv(5), "reached": False, "reject": False}},
         "H2_interaction": {"m1|c": {"p": 0.5, "level": 0.05, "reached": True, "reject": False},
                            "m1|g": {"p": None, "level": 0.05, "reached": True, "reject": False, "undefined": True}}}
    rows = narrow_h2(H, ["m1"])
    # 0.0067 against 0.00714 (rejected) and 0.0080 against 0.00714 (not rejected, within 1.2) are narrow; 0.0010 is
    # far below its level; a test Holm did not reach and an undefined test are left out
    assert [(r["family"], r["measure"]) for r in rows] == [("H2a", "c"), ("H2b", "c")]
    note = narrow_h2_note(H, ["m1"], {"m1": "M1"})
    assert "M1, $\\bar q$ of $c$: $p = 0.0067$ against 0.0071, rejected" in note
    assert "M1, $\\bar a$ of $c$: $p = 0.0080$ against 0.0071, not rejected" in note
    assert narrow_h2_note({"H2a": {}, "H2b": {}, "H2_interaction": {}}, ["m1"], {"m1": "M1"}) == ""


def test_rq2_carries_the_narrow_note_when_there_is_one(full):
    S, out = full
    rq2 = (out / "tables" / "rq2.tex").read_text(encoding="utf-8")
    rows = narrow_h2(S["families"]["holm"], S["meta"]["models"])
    assert ("Narrow decisions" in rq2) == bool(rows)
    for r in rows:
        ps, ls = p_and_level(r["p"], r["level"])
        assert f"$p = {ps}$ against {ls}" in rq2
    # a p that rounds to its level at four decimals gets more decimals (0.00707 against 0.00714, rejected)
    assert p_and_level(0.0070715, 0.05 / 7) == ("0.00707", "0.00714")
    assert p_and_level(0.0067, 0.05 / 7) == ("0.0067", "0.0071")


# ============================================================================================ final-m3
def test_no_negative_zero_in_the_report_and_tables(full, clean):
    assert _pts(-0.00001) == "0.0" and _pts(0.0123) == "+1.2" and _pts(-0.0123) == "-1.2"
    assert _pts(0.0) == "+0.0"                    # a signed zero keeps its '+', as the stored verdict texts do
    assert _ci([-0.0001, 0.014]) == "[0.0, 1.4]" and _sg(-0.0002) == "0.000" and _sg(0.0123) == "+0.012"
    assert _fmt(-0.00004, "+.4f") == "0.0000"
    for outdir in (full[1], clean[1]):
        rep = (Path(outdir) / "analysis_report.md").read_text(encoding="utf-8")
        assert not re.search(r"(?<![\w.])-0\.0+(?![\d])", rep)
        for p in (Path(outdir) / "tables").glob("*.tex"):
            assert not re.search(r"\$-\$0\.0+(?![\d])", p.read_text(encoding="utf-8")), p.name


def test_reliability_counts_above_the_axes_and_readable(monkeypatch):
    kept = []
    monkeypatch.setattr(figures, "_save", lambda fig, out_dir, name: kept.append(fig) or [])
    bins = [{"lo": 0.25 + 0.075 * k, "hi": 0.325 + 0.075 * k, "n": n, "accuracy": None if n == 0 else 0.99}
            for k, n in enumerate([0, 3, 12, 40, 95, 160, 210, 300, 640, 1782])]
    pm = {m: {"ECE": {"reliability_EN": bins, "reliability_ZH": bins, "ece_EN": 0.1, "ece_ZH": 0.1}}
          for m in ("m1", "m2")}
    figures.reliability(pm, ["m1", "m2"], {"m1": "M1", "m2": "M2"}, Path("."))
    fig = kept[0]
    for ax in fig.axes:
        counts = [t for t in ax.texts if t.get_text().isdigit()]
        assert [t.get_text() for t in counts] == [str(b["n"]) for b in bins]   # every bin, zeros included
        for t in counts:
            assert t.get_transform() == ax.get_xaxis_transform() and t.get_position()[1] > 1.0   # above the axes
            assert t.get_fontsize() >= 6.5
