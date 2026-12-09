"""End to end: write a synthetic dataset in the SPEC format, run the full CLI pipeline (reduced resamples), and check
that the planted effects and the verdict pattern are recovered."""
import json
from pathlib import Path

import numpy as np
import pytest

from analysis.run_analysis import parse_args, run
from analysis.synthetic import write_dataset

TOL_SE = 4.0  # an estimate must lie within 4 standard errors of the planted (design) value


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    d = tmp_path_factory.mktemp("syn")
    info = write_dataset(d, seed=20261109)
    out = d / "out"
    args = parse_args(["--runs", info["runs"], "--items", *info["items"], "--config", info["config"], "--out", str(out),
                       "--resamples", "300", "--synthetic", "--skip-mixed"])
    S = run(args)
    return S, info["truth"], out


def _se_from_ci(ci):
    return (ci[1] - ci[0]) / (2 * 1.96)


def test_planted_effects_recovered(result):
    S, truth, _ = result
    rows = []
    for m, t in truth.items():
        dt = t["design"]
        pm = S["per_model"][m]
        checks = {
            "accuracy_difference": (pm["H1a"]["difference"], dt["accuracy_difference_ZH_minus_EN"],
                                    _se_from_ci(pm["H1a"]["ci95_boot"])),
            "mu_d": (pm["H1b"]["mean_d"], dt["mu_d"], pm["H1b"]["se_cluster"]),
            "decline_difference": (pm["H3"]["difference"], dt["decline_difference_ZH_minus_EN"],
                                   _se_from_ci(pm["H3"]["ci95_boot"])),
        }
        for x, lab in (("c", "c"), ("g", "g")):
            for cn in ("q", "a", "m"):
                r = pm["H2"]["measures"][x][cn]
                checks[f"{cn}_{lab}"] = (r["mean"], dt[f"{cn}_{lab}"], r["se_cluster"])
        f = pm["H3"]["four_conditions"]
        for cn in ("q", "a"):
            checks[f"{cn}_decline"] = (f[cn]["mean"], dt[f"{cn}_decline"], _se_from_ci(f[cn]["ci95_t"]))
        for k, (est, planted, se) in checks.items():
            rows.append((m, k, est, planted, se, abs(est - planted) / se))
    for r in rows:
        print(f"{r[0]:12s} {r[1]:22s} est {r[2]:+.4f} planted {r[3]:+.4f} se {r[4]:.4f} z {r[5]:.2f}")
    bad = [r for r in rows if r[5] > TOL_SE]
    assert not bad, bad


def test_verdict_pattern(result):
    S, _, _ = result
    H = S["families"]["holm"]
    R = S["families"]["readings"]
    # H1a: accuracy changes only where planted
    assert not H["H1a"]["syn1_null"]["reject"] and not H["H1a"]["syn5_h4h3"]["reject"]
    assert all(H["H1a"][m]["reject"] for m in ("syn2_gap08", "syn3_qonly", "syn4_equiv"))
    # H1b classes
    assert R["syn2_gap08"]["H1b_class"] == "different"
    assert R["syn3_qonly"]["H1b_class"] == "different"
    assert R["syn4_equiv"]["H1b_class"] == "equivalent" and R["syn4_equiv"]["H1a_condition"]
    assert R["syn1_null"]["H1b_class"] == "equivalent" and not R["syn1_null"]["H1a_condition"]
    # H2: question effect without option effect in syn3; both in syn2; interaction on c in syn2 only
    assert H["H2a"]["syn3_qonly|c"]["reject"] and H["H2a"]["syn3_qonly|g"]["reject"]
    assert not H["H2b"]["syn3_qonly|c"]["reject"] and not H["H2b"]["syn3_qonly|g"]["reject"]
    assert H["H2b"]["syn2_gap08|c"]["reject"] and H["H2b"]["syn2_gap08|g"]["reject"]
    assert H["H2_interaction"]["syn2_gap08|c"]["reject"]
    assert not any(H["H2a"][f"syn1_null|{x}"]["reject"] or H["H2b"][f"syn1_null|{x}"]["reject"] for x in "cg")
    # H3 is descriptive only (user decision D13): no Holm family, no verdict; the 95% intervals of the decline
    # difference lie below zero where a decline effect is planted (syn5: -15 points, syn3: -10 points)
    assert "H3" not in H
    for m in ("syn5_h4h3", "syn3_qonly"):
        assert S["per_model"][m]["H3"]["ci95_boot"][1] < 0
    assert all(S["verdicts"][m]["H3"]["decision"] == "not tested" for m in S["meta"]["models"])
    # H4: agreement beats both baselines only for the model with independent errors and weak confidence
    assert H["H4"]["syn5_h4h3"]["reject"]
    assert not H["H4"]["syn1_null"]["reject"]


def test_outputs_written(result):
    S, _, out = result
    stats = json.loads((out / "statistics.json").read_text(encoding="utf-8"))
    assert stats["meta"]["synthetic"] is True and stats["meta"]["reduced_resamples"] is True
    for t in ("rq1", "rq2", "rq3", "rq4", "hypotheses_assessment", "sensitivity", "sensitivity_h3", "power", "instrument",
              "descriptives", "added_datasets"):
        text = (out / "tables" / f"{t}.tex").read_text(encoding="utf-8")
        assert "\\toprule" in text and "---" not in text
    for f in ("reliability", "d_distribution", "risk_coverage", "contrasts"):
        assert (out / "figures" / f"{f}.pdf").stat().st_size > 1000
    rep = (out / "analysis_report.md").read_text(encoding="utf-8")
    assert "SYNTHETIC DATA" in rep
    assert stats["fp16_control"]["n_common"] > 0
    assert stats["added"]["datasets"]["woundcarevqa"]["resampling_unit"] == "case (cluster_id)"
    assert stats["added"]["datasets"]["worldmedqa_v"]["resampling_unit"] == "item"
    # WoundcareVQA (all items out of the main set) is its own labelled block; the 2 flagged WorldMedQA-V items leave
    wc = stats["added"]["datasets"]["woundcarevqa"]
    assert wc["labelled_not_in_main_set"] and "study_zh_wording" in wc["block"] and wc["n_items"] == 200
    assert stats["added"]["datasets"]["worldmedqa_v"]["n_items"] == 118
    assert stats["added"]["not_in_main_set_excluded"]["worldmedqa_v"] == {"n": 2, "reason": "duplicate_options"}
    assert "reported separately, not in the main set" in rep and "study_zh_wording" in rep
    assert "dagger" in (out / "tables" / "added_datasets.tex").read_text(encoding="utf-8")
    # every exclusion is listed: SLAKE item x set rows per model plus the flagged added items
    ex = (out / "excluded_items.csv").read_text(encoding="utf-8").splitlines()
    total = sum(S["per_model"][m]["counts"]["excluded_rows"] for m in S["meta"]["models"])
    total += sum(v["n"] for v in stats["added"]["not_in_main_set_excluded"].values())
    assert len(ex) - 1 == total
    # q - a is tabled and reported (H2b validation column)
    assert "ZH--EN $-$ EN--ZH" in (out / "tables" / "rq2.tex").read_text(encoding="utf-8")
    assert "q - a (ZH-EN minus EN-ZH" in rep
