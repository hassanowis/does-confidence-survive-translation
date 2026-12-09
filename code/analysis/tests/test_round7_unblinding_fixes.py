"""Corrections after the first full analysis of the main runs (2026-11-14, after the unblinding). Each restores what
the pre-registered plan (design_v1.tex Sections III-IV, code/SPEC.md section 7, the recorded decisions) already
requires; no method, threshold, family, margin, definition, seed or draw changes.

- H4: the bootstrap interval of agreement's coverage is the percentile interval of k_b / n_b (the resample's item
  count), the same ratio as every other share; before, k_b / n with the fixed n (too wide, could exceed 1).
- H2: the interaction m is read per measure, the H2a/H2b verdicts of a measure with a rejected m say that they are
  average effects, and the four one-change comparisons are printed; the bootstrap check of H2 is stated.
- H3 (D13): a, q and m of declines carry their whole-image bootstrap intervals in rq3.tex and the report; m is shown.
- Power (D12): the plan's formula with the planning values at the real n and J (H1a, H1b, H2 at 0.005, TOST power)
  and the H1c and H4 half-widths, beside the observed-input values, which are labelled.
- The instrument caption and the report no longer say that every gate passed; the D12 and D17 failures are named.
- Presentation: bootstrap p-values of 0 (below 2/B two-sided, 1/B one-sided), four decimals, SD(d) in points, the D17
  dagger in every H3 table, plain lists, item-level Holm decisions, the free-generation analysis stated as not done.

Synthetic data only; no row of any real run is read here.
"""
import json

import numpy as np
import pandas as pd
import pytest

from analysis.abstention import h4_analysis
from analysis.hypotheses import _verdicts_h2, h2_bootstrap_check
from analysis.power import design_plan_mde, mde
from analysis.report import _holm_txt, _pb
from analysis.sensitivity import item_level_holm
from analysis.stats_core import ImageBootstrap, boot_ci, holm
from analysis.tables import added_table, ci_pts, failed_gates_sentence, pts, pval

from test_round5_d16_d17 import d17, full  # noqa: F401  (fixtures: synthetic D12 + D17 data, a full analysis)

LETTERS = list("ABCD")


# ============================================================================================ H4 coverage interval
def _h1_frame(n_images=30, seed=3):
    """A wide H1 frame on images with unequal item counts (1 to 9 items each)."""
    rng = np.random.default_rng(seed)
    sizes = rng.integers(1, 10, n_images)
    unit = np.repeat([f"img{j:03d}" for j in range(n_images)], sizes)
    n = len(unit)
    gold = rng.choice(list("ABC"), n)
    df = {"unit": unit, "gold_letter": gold, "item_id": [f"i{i}" for i in range(n)]}
    for c in ("EN_EN", "ZH_ZH"):
        P = rng.dirichlet(np.ones(4) * 0.6, n)
        ch = np.array(LETTERS)[P.argmax(axis=1)]
        for k, L in enumerate(LETTERS):
            df[f"p_{L}__{c}"] = P[:, k]
        df[f"chosen__{c}"] = ch
        df[f"correct__{c}"] = (ch == gold).astype(int)
        df[f"confidence__{c}"] = P.max(axis=1)
    return pd.DataFrame(df)


def test_h4_coverage_interval_is_k_over_the_resample_item_count():
    h1 = _h1_frame()
    units = sorted(h1["unit"].unique())
    boot = ImageBootstrap(units, 400, 20261109)
    uidx = boot.unit_index(h1["unit"])
    res = h4_analysis(h1, boot, uidx, LETTERS, 1, return_boot=True)
    kb, nb = res["_boot"]["k"], res["_boot"]["n"]
    # n_b varies over the whole-image resamples, so k_b / n is not the coverage of a resample
    assert nb.min() < res["n"] < nb.max()
    assert res["coverage_ci95"] == pytest.approx(boot_ci(kb / nb), abs=1e-12)
    agree = ((h1["chosen__EN_EN"] == h1["chosen__ZH_ZH"]) & (h1["chosen__EN_EN"] != "D")).to_numpy(float)
    assert res["coverage_ci95"] == pytest.approx(boot_ci(boot.ratio_means(uidx, agree)[:, 0]), abs=1e-12)
    lo, hi = res["coverage_ci95"]
    assert 0 <= lo <= res["coverage"] <= hi <= 1
    # the old interval (fixed n) is wider here
    old = boot_ci(kb / res["n"])
    assert (old[1] - old[0]) > (hi - lo)


def test_h4_coverage_interval_on_a_subset_of_a_larger_image_universe():
    """As on the strict_image subset and the added-dataset pairs: the draws run over more images than the subset."""
    h1 = _h1_frame(n_images=40, seed=5)
    units = sorted(h1["unit"].unique())
    boot = ImageBootstrap(units, 300, 7)
    sub = h1[h1["unit"].isin(units[:28])].reset_index(drop=True)
    uidx = boot.unit_index(sub["unit"])
    res = h4_analysis(sub, boot, uidx, LETTERS, 1, return_boot=True)
    agree = ((sub["chosen__EN_EN"] == sub["chosen__ZH_ZH"]) & (sub["chosen__EN_EN"] != "D")).to_numpy(float)
    assert res["coverage_ci95"] == pytest.approx(boot_ci(boot.ratio_means(uidx, agree)[:, 0]), abs=1e-12)
    assert 0 <= res["coverage_ci95"][0] <= res["coverage_ci95"][1] <= 1
    # the point estimate, risks and p-values do not depend on the change (they were ratios within each resample)
    for nm, b in res["baselines"].items():
        assert 0 <= b["p_one_sided"] <= 1


def test_design_plan_values_of_the_plan():
    """design_v1.tex, Sample size and power: with n = 3,080, J = 280, s = 0.158, rho = 0.1, five models: H1a and H1b
    2.8 / 3.5 points, H2 3.7 points at 0.005, TOST power about 0.99 (at Holm's strictest level 0.01)."""
    dp = design_plan_mde({"alpha": 0.05, "equivalence_margin": 0.05}, 5)
    assert 100 * dp["H1a_H1b"]["0.05"]["mde"] == pytest.approx(2.8, abs=0.05)
    assert 100 * dp["H1a_H1b"]["0.01"]["mde"] == pytest.approx(3.5, abs=0.05)
    assert 100 * dp["H2"]["0.005"]["mde"] == pytest.approx(3.7, abs=0.05)
    assert dp["TOST_power_at_0"]["0.01"] == pytest.approx(0.99, abs=0.005)


# ============================================================================================ H2 interaction reading
def _H(inter_c, inter_g, q=(True, True), a=(True, True), m="m1"):
    def fam(rc, rg):
        return {f"{m}|c": {"reject": rc}, f"{m}|g": {"reject": rg}}
    return {"H2a": fam(*q), "H2b": fam(*a), "H2_interaction": fam(inter_c, inter_g)}


def test_interaction_reading_names_the_measure():
    v = {}
    _verdicts_h2(v, _H(False, True), "m1")
    r = v["H2_interaction"]["reading"]
    assert r.startswith("for the gap: the effect of one language depends on the other, so q and a of the gap are read "
                        "through the four comparisons that change one language at a time")
    assert r.endswith("; for correctness: no interaction shown")
    assert v["H2_interaction"]["interaction_shown_for"] == ["g"]
    for key, what in (("H2a", "question language"), ("H2b", "option language")):
        t = v[key]["verdict"]
        assert t.startswith(f"supported for correctness and the gap: the {what} has an effect")
        assert f"(an average effect; for the gap the interaction is shown, so the {what} effect there" in t
        assert v[key]["decision_c"] == v[key]["decision_g"] == "reject"   # the decisions do not change


def test_interaction_reading_both_and_none():
    v = {}
    _verdicts_h2(v, _H(True, True, q=(False, False)), "m1")
    assert v["H2_interaction"]["reading"].startswith("for correctness and the gap: the effect of one language depends")
    assert "no interaction shown" not in v["H2_interaction"]["reading"]
    assert v["H2a"]["verdict"].startswith("not supported: no question language effect shown (an average effect; for "
                                          "correctness and the gap the interaction is shown")
    v = {}
    _verdicts_h2(v, _H(False, False), "m1")
    assert v["H2_interaction"]["reading"] == "no interaction shown"
    assert "average effect" not in v["H2a"]["verdict"] and "average effect" not in v["H2b"]["verdict"]


def test_h2_bootstrap_check_compares_holm_decisions():
    models = ["m1", "m2"]
    order = [f"{m}|{x}" for m in models for x in ("c", "g")]
    p_t = {"q": [0.001, 0.2, 0.004, 0.9], "a": [0.5, 0.5, 0.5, 0.5], "m": [0.0001, 0.3, 0.3, 0.3]}
    p_b = {"q": [0.0002, 0.25, 0.03, 0.8], "a": [0.5, 0.5, 0.5, 0.5], "m": [0.0002, 0.3, 0.3, 0.3]}
    per_model = {m: {"H2": {"measures": {x: {} for x in ("c", "g")}}} for m in models}
    for cn in ("q", "a", "m"):
        for nm, pt, pb in zip(order, p_t[cn], p_b[cn]):
            m, x = nm.split("|")
            per_model[m]["H2"]["measures"][x][cn] = {"p": pt, "p_boot": pb}
    fam = {key: holm(dict(zip(order, p_t[cn])), 0.05, order)
           for key, cn in (("H2a", "q"), ("H2b", "a"), ("H2_interaction", "m"))}
    chk = h2_bootstrap_check(per_model, fam, models, 0.05, order)
    assert chk["n_tests"] == 12
    # q of m2|c: t p 0.004 rejects (level 0.0167 at rank 2), bootstrap p 0.03 does not
    assert chk["disagreements"] == ["H2a m2|c"] and not chk["all_agree"] and chk["n_agree"] == 11
    assert chk["families"]["H2a"]["m1|c"]["agrees"] and chk["families"]["H2a"]["m1|c"]["reject_boot"]


# ============================================================================================ p-values and notes
def test_bootstrap_p_formatting():
    assert pval(0.0, 10000) == "$<$0.0002"              # two-sided: twice the smaller tail share
    assert pval(0.0, 10000, sided=1) == "$<$0.0001"     # one-sided (H4)
    assert pval(0.0172, 10000) == "0.0172" and pval(0.0166, 10000) == "0.0166"   # four decimals
    assert pval(3e-7) == "$<$0.0001" and pval(None) == "n/a"
    assert _pb(0.0, 10000).startswith("< 0.0002 ") and _pb(0.0, 10000, 1).startswith("< 0.0001 ")
    assert _pb(0.0172, 10000) == "0.0172"


def test_holm_note_when_a_bootstrap_p_is_within_one_monte_carlo_se_of_its_level():
    h = {"level": 0.05 / 3, "reject": False, "p_adjusted": 0.0516}
    near = _holm_txt(h, 0.0172, 10000)
    assert near.startswith("Holm level 0.0167, reject False") and "Monte Carlo standard error" in near
    assert "Holm-adjusted p 0.0516" in near
    assert "Monte Carlo" not in _holm_txt({**h, "reject": True}, 0.0004, 10000)
    assert "Monte Carlo" not in _holm_txt(h)                     # a t-test p: no note


# ============================================================================================ failed gates, item level
def test_failed_gates_sentence_names_both_accepted_failures():
    S = {"design_deviation_D12": {"prep_gates": {"failed_gates": [
            {"gate": "min_clean_closed_pairs", "values": {"count": 466, "threshold": 500}, "accepted_by": ["D12"]}]}},
         "design_deviation_D17": {"pilot_gates": [
             {"gate": "pilot_decline_rate:medgemma_4b", "accepted_by": ["D17"],
              "values": {"model_key": "medgemma_4b", "decline_rate": 2 / 76, "rows": 76, "n_declined": 2,
                         "range": [0.2, 0.95]}}]}}
    t = failed_gates_sentence(S, {"medgemma_4b": "MedGemma-4B"})
    assert t.startswith(" Two other gates of the design failed and were accepted as reported deviations: ")
    assert "466 clean natively closed pairs against the unchanged threshold of 500; user decision D12" in t
    assert "pilot decline-rate gate of MedGemma-4B (2 of 76 masked answers declined, 0.026, outside the range 0.20 " \
           "to 0.95; user decision D17)" in t
    assert failed_gates_sentence({}, {}) == ""


def test_item_level_holm_decisions():
    models = ["m1", "m2", "m3"]
    pm = {m: {"sensitivity": {"H1": {"image_vs_item": {"H1a": {"item_mcnemar_p": p1}, "H1b": {"item_iid_p": p2}}}}}
          for m, p1, p2 in zip(models, (0.001, 0.03, 0.5), (0.001, 0.02, 0.9))}
    fam = {"holm": {"H1a": {"m1": {"reject": True}, "m2": {"reject": True}, "m3": {"reject": False}},
                    "H1b_difference": {"m1": {"reject": True}, "m2": {"reject": True}, "m3": {"reject": False}}}}
    out = item_level_holm(pm, fam, models, 0.05)
    assert out["m1"]["H1a"]["reject_item"] and not out["m1"]["H1a"]["differs"]
    # m2: item-level p 0.03 is not below its Holm level 0.025, the image-level test rejected: the decisions differ
    assert not out["m2"]["H1a"]["reject_item"] and out["m2"]["H1a"]["differs"]
    assert out["m2"]["H1b"]["reject_item"] and not out["m2"]["H1b"]["differs"]
    assert not out["m3"]["H1b"]["reject_item"] and not out["m3"]["H1b"]["differs"]


def test_added_caption_in_plain_words():
    r = {"n": 10, "accuracy_difference": 0.1, "accuracy_difference_ci95": [0.0, 0.2], "ece_difference": 0.01,
         "ece_difference_ci95": [0.0, 0.02], "mean_gap_difference": 0.0, "mean_gap_difference_ci95": [-0.1, 0.1]}
    S = {"added": {"status": "estimated", "datasets": {"woundcarevqa": {
        "labelled_not_in_main_set": True, "block": "not in main set, reported separately (study_zh_wording)",
        "pairs": {"EN-ZH": {"m1": r}}}}}}
    tex = added_table(S, {"m1": "M1"})
    assert "WoundcareVQA, because the Chinese wording of its closed-form items is the study's own" in tex
    assert "not in main set, reported separately (" not in tex and "study\\_zh\\_wording" not in tex


# ============================================================================================ full synthetic analysis
def test_full_analysis_outputs_follow_the_plan(full):
    S, out = full
    models = S["meta"]["models"]
    names = S["meta"]["display_names"]
    stats = json.loads((out / "statistics.json").read_text(encoding="utf-8"))
    tabs = {p.stem: p.read_text(encoding="utf-8") for p in (out / "tables").glob("*.tex")}
    rep = (out / "analysis_report.md").read_text(encoding="utf-8")
    pm = stats["per_model"]

    # H4 coverage interval: a share in [0, 1] around the point estimate (main set and strict_image subset)
    for m in models:
        for r in (pm[m]["H4"], stats["strict_image_sensitivity"]["per_model"][m]["H4"]):
            lo, hi = r["coverage_ci95"]
            assert 0 <= lo <= r["coverage"] <= hi <= 1

    # H3 (D13): a, q and m of declines with their bootstrap intervals in rq3.tex; m shown
    assert "$\\bar m$ of declines" in tabs["rq3"]
    for m in models:
        f = pm[m]["H3"]["four_conditions"]
        for nm in ("a", "q", "m"):
            if nm in f["no_variation"]:
                assert f"{pts(f[nm]['mean'])} (no variation)" in tabs["rq3"]
            else:
                assert f"{pts(f[nm]['mean'])} {ci_pts(f[nm]['ci95_boot'])}" in tabs["rq3"]
    assert "question contrast q" in rep and "interaction m" in rep

    # D17 dagger in every H3 table (m2's pilot gate failed and was accepted)
    for t in ("rq3", "hypotheses_assessment", "sensitivity_h3"):
        # no decision id in a table since the author's decision of 2026-11-14 (v7-6): the label reads
        # "not interpreted (floor)" and the note points to the deviations subsection
        assert "\\dagger" in tabs[t] and "not interpreted (floor)" in tabs[t] and "D17" not in tabs[t], t
    assert "['" not in stats["design_deviation_D17"]["statement"]
    assert "masked items of m2 is not interpreted (floor; D17)" in stats["design_deviation_D17"]["statement"]

    # instrument caption and report: no claim that every gate passed; the failed gates named (D12, D17)
    assert "Every gate of the design passed" not in tabs["instrument"]
    assert "Every instrument gate passed on SLAKE" in tabs["instrument"]
    assert "other gates of the design failed and were accepted as reported deviations" in tabs["instrument"]
    assert "Section~\\ref{sec:res-deviations}" in tabs["instrument"] and "D12" not in tabs["instrument"]  # v7-6
    assert "All gates passed on SLAKE" not in rep and "All instrument gates passed on SLAKE" in rep
    assert "statistics.json" not in tabs["instrument"] and "statistics.json" not in tabs["rq2"]

    # power (D12): the plan's formula with the planning values at the real n and J, the observed ones labelled
    assert "A. The design's formula with its planning values" in tabs["power"]
    assert "B. Computed after the run from the observed values" in tabs["power"]
    for m in models:
        pw = pm[m]["power"]
        h2k = list(pw["planning"]["H2"].keys())[0]
        assert h2k == str(0.05 / (2 * len(models))) and f"& {pts(pw['planning']['H2'][h2k]['mde'])} &" in tabs["power"]
        blk = stats["design_deviation_D12"]["power_recomputed_for_real_n_and_J"][m]["main"]
        assert {"MDE_H1b_planning_values", "MDE_H2_planning_values", "TOST_power_at_0_planning_values",
                "TOST_power_at_0_observed", "interval_half_widths_H1c_H4"} <= set(blk)
        assert "TOST_power_at_0" not in blk
        assert blk["MDE_H1b_planning_values"] == pw["planning"]["H1b"]
        st = stats["design_deviation_D12"]["power_recomputed_for_real_n_and_J"][m]["strict_image"]
        assert {"MDE_H1b_planning_values", "MDE_H2_planning_values", "TOST_power_at_0_planning_values"} <= set(st)
    dp = pm[models[0]]["power"]["design_plan"]
    k = len(models)
    assert dp["H2"][str(0.05 / (2 * k))]["mde"] == pytest.approx(mde(0.158, 3080, 280, 0.1, 0.05 / (2 * k))["mde"])
    assert "MDE H1a = H1b plan." in tabs["sensitivity_strict_image"]
    assert "Observed values (after the run)" in rep and "Half-widths of the 95% intervals" in rep

    # H2: per-measure reading, strict interaction row, one-change comparisons, bootstrap check
    assert "| H2 interaction, strict_image (sensitivity) |" in rep
    assert "the four comparisons that change one language at a time" in rep
    bc = stats["families"]["H2_bootstrap_check"]
    assert bc["n_tests"] == 3 * 2 * len(models) and "**Bootstrap check of H2**" in rep
    for m in models:
        assert "H2_interaction" in stats["design_deviation_D12"]["primary_results_with_strict_image"][m]
        assert "interaction_shown_for" in stats["verdicts"][m]["H2a"]

    # presentation: SD(d) in points, no '0.0e+00' bootstrap p, item-level Holm, the free-generation analysis stated
    for m in models:
        assert f"& {pts(pm[m]['H1b']['sd_d'])} &" in tabs["rq1"]
        assert pm[m]["sensitivity"]["H1"]["image_vs_item"]["holm"]["H1a"]["differs"] in (True, False)
    assert "Holm differs" in tabs["sensitivity_h3"]
    assert "0.0e+00" not in rep
    assert "## Secondary analysis not carried out" in rep
    ids = [d["id"] for d in stats["meta"]["analysis_deviations"]]
    assert "free-generation-not-run" in ids and "post-unblinding-corrections" in ids
    assert "(sd " not in rep
    _ = names
