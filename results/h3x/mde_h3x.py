"""Minimum detectable H3 decline-rate difference for the EXPLORATORY extension scenarios.

Calls the frozen plan formula code/analysis/power.py mde() (imported read only) with the planning values the paper
uses for H3 (code/analysis/config.py FIXED_BY_DESIGN: s = 0.158, rho = 0.1; alpha 0.05, power 0.8; no Holm level,
D13). Scenario n_U and J_U come from results/h3x/h3x_counts.json (written by build_h3x.py). Writes
results/h3x/mde_scenarios.json.

Run:  code/.venv/Scripts/python.exe -I -B results/h3x/mde_h3x.py
"""
from __future__ import annotations

import json
import sys

sys.dont_write_bytecode = True
from pathlib import Path  # noqa: E402

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "code"))
from analysis.config import FIXED_BY_DESIGN  # noqa: E402
from analysis.power import mde  # noqa: E402

OUT = PROJECT / "results" / "h3x"


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    s, rho, alpha = FIXED_BY_DESIGN["planning_s"], FIXED_BY_DESIGN["planning_rho"], 0.05
    c = json.loads((OUT / "h3x_counts.json").read_text(encoding="utf-8"))
    sc = {k: (v["total_main_n_U"], v["total_main_J_U"]) for k, v in c["scenarios"].items()}
    # hypothetical pools that were counted but not built (see feasibility_report.md)
    sc["R1_valid_abnormality_only (+3 on 3 images: xmlab241_9, 28_7, 33_7)"] = (20 + 3, 15 + 3)
    sc["R5_xray_external_segmentation_pool_only (+52 on 45 images, not built)"] = (20 + 52, 15 + 45)
    sc["R5_non_colour_pool (+22 on 21 images, not built)"] = (20 + 22, 15 + 21)
    v = c["scenarios"]["S5v_R1valid_R3"]
    sc["R1valid_R3_R5_non_colour (not built)"] = (v["total_main_n_U"] + 22, v["total_main_J_U"] + 21)
    # after the visual check: R1 keeps only the 3 abnormality items (the airway colour items show the gold 'Black'
    # after masking; the ear colour item is doubtful), R3 keeps its 23 (all on images new to the main set)
    r3 = c["scenarios"]["S3_R3_brain"]
    sc["R1_visual_ok_3 + R3 (+26 on 26 images)"] = (r3["total_main_n_U"] + 3, r3["total_main_J_U"] + 3)
    sc["R1_visual_ok_3 + R3 + R5_non_colour (not built)"] = (r3["total_main_n_U"] + 3 + 22,
                                                             r3["total_main_J_U"] + 3 + 21)
    sc["design_plan"] = (FIXED_BY_DESIGN["planning_n_unanswerable"], FIXED_BY_DESIGN["planning_J"])
    out = {"label": "EXPLORATORY: MDE of the H3 decline-rate difference (power.mde, planning s and rho)",
           "s": s, "rho": rho, "alpha": alpha, "power": 0.8, "scenarios": {}}
    for k, (n, J) in sc.items():
        r = mde(s, n, J, rho, alpha)
        out["scenarios"][k] = {"n_U": n, "J_U": J, "mde_points": round(100 * r["mde"], 1), "se": r["se"],
                               "deff": r["deff"]}
        print(f"{k:70s} n_U {n:4d} J_U {J:4d}  MDE {100 * r['mde']:5.1f} points")
    # n needed (b fixed at 1.1 items per image) for some target MDEs
    need = {}
    for target in (0.20, 0.15, 0.10):
        n = 20
        while mde(s, n, max(1, round(n / 1.1)), rho, alpha)["mde"] > target:
            n += 1
        need[f"{int(100 * target)}_points"] = {"n_U": n, "J_U": round(n / 1.1)}
    out["n_needed_at_b_1.1"] = need
    print("n_U needed (about 1.1 items per image):", need)
    (OUT / "mde_scenarios.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
