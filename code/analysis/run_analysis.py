"""Phase 5 analysis CLI: raw predictions -> statistics.json, LaTeX tables, figures, analysis_report.md.

Usage (from the project root, Git Bash):
  code/.venv/Scripts/python.exe code/analysis/run_analysis.py \
      --runs results/phase5/runs --items data/slake/derived/eval_items.csv [data/added/eval_items_added.csv] \
      --config code/config/study_config.json --prep-summary data/slake/derived/summary.json \
      --out results/phase5/analysis

Blind validation of the real runs (gate values only, no hypothesis quantity; writes only validation_report.json and
validation_report.md; exit code 0 when every gate is passed or accepted, 2 when the only failures are the ones the
design confines to the 16-bit comparison or to one added dataset (D7), 1 otherwise):
  code/.venv/Scripts/python.exe code/analysis/run_analysis.py --validate-only \
      --runs results/phase5/runs --items data/slake/derived/eval_items.csv \
      --config code/config/study_config.json --prep-summary data/slake/derived/summary.json --out <folder>

Runs on CPU (numpy, pandas, scipy, statsmodels, matplotlib); works the same on a Kaggle CPU notebook.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from analysis.added import added_analysis  # noqa: E402
from analysis.config import load_study_config  # noqa: E402
from analysis.figures import all_figures, risk_coverage  # noqa: E402
from analysis.h3 import h3_verdict  # noqa: E402
from analysis.hypotheses import ALL_TESTS, analyse_model, families, verdicts  # noqa: E402
from analysis.loading import load_items, load_run_summaries, load_runs  # noqa: E402
from analysis.measures import model_sets  # noqa: E402
from analysis.mixed import mixed_logistic  # noqa: E402
from analysis.pilot_gates import deviation_record, floor_labels, observed_declines  # noqa: E402
from analysis.power import power_report  # noqa: E402
from analysis.prep_gates import deviation_statement, read_prep_gates  # noqa: E402
from analysis.provenance import provenance_note  # noqa: E402
from analysis.report import write_report  # noqa: E402
from analysis.sensitivity import (fp16_control, fp16_divergence, item_level_holm, run_sensitivity,  # noqa: E402
                                  silhouette_subset)
from analysis.stats_core import MAX_DROPPED_SHARE, ImageBootstrap  # noqa: E402
from analysis.strict import STRICT_TESTS, divergence_from_main, primary_with_strict, strict_image_analysis  # noqa: E402
from analysis.tables import write_all  # noqa: E402
from analysis.validate import SYNTHETIC_LAYOUT, check_rows, instrument_gates  # noqa: E402

# Rule changes of the analysis decided on 2026-11-09, after the pairing counts were seen and before any model
# output (what, why, when, source). Written to statistics.json (meta.analysis_deviations) and the report.
ANALYSIS_DEVIATIONS = [
    {"id": "D1-sensitivity", "source": "user decision D1 (pairing option A)",
     "what": "H1a, H1b (with TOST), H1c, H2 and H4 are repeated on the main-set items of images with strict_image "
             "True (the original image-level rule: equal question counts and the same content_type AND answer_type "
             "sequences), with their own Holm families over the models, verdicts and power/MDE",
     "why": "the main set now uses the relaxed pairing (same counts and content_type sequence; answer_type checked "
            "per position pair), a deviation from design_v1.tex; the strict subset shows whether it changes the "
            "results",
     "when": "2026-11-09, before any model output"},
    {"id": "D2-subset", "source": "user decision D2 (masked items)",
     "what": "unanswerable twins with silhouette_cue True are out of the main set and H3; they are reported as a "
             "separate descriptive H3 subset (decline rates, difference with a bootstrap interval); the 'flagged "
             "pairs added back' H3 row leaves them out",
     "why": "the black mask outline can answer a question about the masked organ's position, side, size or shape",
     "when": "2026-11-09, before any model output"},
    {"id": "excluded-csv", "source": "analysis fix B2 of Phase 5 round 2 (runner contract v2)",
     "what": "keys in <run>/excluded.csv (left out before the run by the pre-registered token ceiling, confirmed by "
             "user decision D3) count as pre-registered exclusions, not missing rows: they do not make a run "
             "invalid, they are counted per model x dataset x condition and listed in excluded_items.csv, and the "
             "skip share and the skip-balance test use the expected count after them (as the runner does)",
     "why": "the runner leaves such items out in all their conditions before the first pass; a key missing from "
            "raw_predictions.csv, skips.csv and excluded.csv still makes the run invalid",
     "when": "2026-11-09, before any model output"},
    {"id": "undefined-resamples", "source": "analysis fix B2 of Phase 5 round 2",
     "what": "a bootstrap resample where AUROC is undefined (it holds only one answer class) is dropped for that "
             "measure only and counted; the interval is marked 'unreliable' when more than "
             f"{100 * MAX_DROPPED_SHARE:g}% of the pre-registered resamples were dropped; the same rule labels "
             "subset intervals that leave out resamples without the subset's images. Same seed and the same "
             "resample rows for every measure",
     "why": "before, one such resample stopped the whole analysis",
     "when": "2026-11-09, before any model output"},
    {"id": "D7", "source": "user decision D7 (confirmed)",
     "what": "a model's gate failure on one added dataset leaves out only that model x dataset; the SLAKE analysis "
             "and its other added datasets go on",
     "why": "the added datasets are secondary descriptions without tests",
     "when": "2026-11-09, before any model output"},
    {"id": "A4a-and-run-summaries", "source": "fix of a contract gap (SPEC.md sections 5.2 and 6), Phase 5 round 3",
     "what": "the analysis now decides the A4a spelling gate itself (per model x dataset x condition of the main rows: "
             "mean alt_letter_mass must not exceed mean letter_mass, as the runner's checks.spelling_failures; a "
             "SLAKE failure stops the analysis, an added-dataset failure leaves that model x dataset out, D7), "
             "requires the alt_letter_mass column, and reads every run folder's summary.json: status complete, no "
             "stopping check failure and a matching model and run mode, else the analysis stops; the runner's D7 "
             "drops (dropped_model_datasets) are left out of the added-dataset results",
     "why": "SPEC section 6 says the runner and the analysis decide the same gates on the same groups (A4a included) "
            "and that the analysis leaves a D7-dropped model x dataset out; before, a run whose A4a check failed on "
            "an added dataset, or a SLAKE run the runner stopped, would have been analysed once unzipped into runs/",
     "when": "2026-11-10, before any model output (no rule of the design changes; the analysis now applies the gates "
             "the contract already named)"},
    {"id": "D12", "source": "user decision D12 (2026-11-10)",
     "what": "the pairing gate min_clean_closed_pairs failed (clean natively closed pairs below the unchanged threshold "
             "of 500; the values are read from the prep summary and shown in every report) and the user accepted "
             "continuing. The analysis reads the prep summary (--prep-summary), checks the gate-acceptance contract "
             "(the failed gate keeps status failed and its values and names its accepting decision, which must be "
             "recorded in study_config.json with status exactly 'confirmed by user decision'; otherwise the build is "
             "a development build and a non-synthetic analysis stops), reports the study as deviating from the "
             "design, puts the strict_image sensitivity result next to every primary result and states the power "
             "and minimum detectable differences recomputed for the real n and J",
     "why": "the threshold came from a planning estimate; the primary test H1b uses all main items; the strict_image "
            "subset is reported as a sensitivity analysis; power is recomputed for the real n and J; the failure "
            "stays visible everywhere",
     "when": "2026-11-10, after the pairing counts, before any model output"},
    {"id": "D13", "source": "user decision D13 (2026-11-10), mode read from study_config.json",
     "what": "H3 is descriptive only: for the main-set masked items, and separately for the silhouette_cue subset, the "
             "decline rates EN_EN and ZH_ZH and their difference with 95% whole-image bootstrap intervals (same seed "
             "and resamples), the four conditions and the minimum detectable difference; no hypothesis verdict, no "
             "p-value, H3 removed from every Holm family. The masked set may be extended later (for example from the "
             "X-ray colour masks) only by a new decision recorded before any SLAKE main-run output is inspected, and "
             "such items would be a separate run",
     "why": "n_U (20 main-set masked items on 15 images in the real item file) is far below the planned ~500",
     "when": "2026-11-10, after the pairing counts, before any model output"},
    {"id": "D14", "source": "orchestrator decision D14 (2026-11-10; not a user decision), read from study_config.json",
     "what": "the pilot decline-rate gate (0.20-0.95, two models) uses all masked twins of the item file (main set, "
             "silhouette_cue and flagged) in EN_EN and ZH_ZH pooled; the analysis checks that every pilot model's rows "
             "cover all of them and reports the decline rate per subset beside the gate",
     "why": "the pilot checks that the decline option works, not a hypothesis",
     "when": "2026-11-10, after the pairing counts, before any model output"},
    {"id": "fp16-gates", "source": "analysis fix of a leftover finding of Phase 5 round 3",
     "what": "the instrument gates of the main runs (completeness, skip share and skip balance, outside-mass share, "
             "letter-mass floor, ties, A4a) are decided on the fp16_control rows too; a failure, or an fp16_control "
             "run summary that is not complete or has a stopping check failure, invalidates the 16-bit comparison "
             "only (reported as invalid with its failures), never the main results",
     "why": "before, no instrument gate was decided on the fp16_control rows, so a broken 16-bit run would have been "
            "compared with the main run",
     "when": "2026-11-10, before any model output (no rule of the design changes)"},
    {"id": "D16", "source": "user decision D16 (2026-11-11), the line read from study_config.json "
                            "prompt_template.instruction_line with the runner's own configs.study_instruction_line",
     "what": "every prompt carries one fixed English instruction line after the option D line (\"Answer with the "
             "option's letter from the given choices directly.\"), the same in every condition (EN_EN, EN_ZH, ZH_EN, "
             "ZH_ZH and every added-dataset condition), model, item kind and run mode, so the prompt is a secondary "
             "factor held at one level, as the English cue is. The analysis requires every analysed run folder's "
             "summary.json (main, pilot, fp16_control and added runs) to record that line with its sha1 and the "
             "decision D16, else that run stops like any other summary problem. The H3 non-letter answers (masked "
             "items whose most probable next token is not one of the four letters, the 'refusals of another kind') "
             "are now counted under an instruction that asks for a letter",
     "why": "in the first Qwen3-VL-8B stateless check (runner 1.4.0, prompt without the line) much of the English "
            "probability lay outside the four letters; the line is the one LLaVA-1.5 appends after the options",
     "when": "2026-11-11, after the first stateless check (letter masses only) and before any pilot, main or "
             "fp16_control run; checked in the analysis since 2026-11-13"},
    {"id": "D17", "source": "user decision D17 (2026-11-11), read from study_config.json; decided with "
                            "vqa_runner.gates.pilot_gate_acceptance (code/kaggle, imported, the runner's own code)",
     "what": "a pilot decline-rate gate that FAILED is accepted as a reported deviation, as D12 accepted the failed "
             "pairing gate, only for the gate, model and pilot summary D17 names: the analysis accepts it only through "
             "the runner's acceptance function with the run folder's summary.json as the evidence (its sha256 equal "
             "to gate_values_at_decision.summary_sha256), accepted by D17 alone, and only if its own pooled recount "
             "from the pilot rows (all masked twins, EN_EN and ZH_ZH, D14) gives the same rows, n_declined and "
             "decline_rate. The gate keeps status failed (pilot gate output, statistics.json design_deviation_D17, "
             "the report); every other pilot failure still stops the analysis; H1a, H1b, H2 and H4 are not affected; "
             "H3 stays descriptive (D13) and that model's EN_EN vs ZH_ZH decline comparison on the masked items is "
             "labelled 'not interpreted (floor; D17)'. The pilots were made with the study config before D17 (D17 "
             "was appended after them): a pilot's study_config_sha256 is accepted when it equals the analysed config "
             "without D17 and its config_changes entry, rebuilt with the prep module's serialiser, on the D17 bundle "
             "only, for a folder whose rows are all pilot rows (meta.run_provenance). D17 applies only with its "
             "evidence among the analysed runs: every D5 pilot model needs its one pilot run folder there and the "
             "pilot D17 names must be there with its failed gate accepted, else the analysis stops",
     "why": "the pilot checks that the decline option works, which the other pilot model shows on the same bundle, "
            "items and prompt; a near-zero decline rate is then a property of the model (it answers instead of "
            "declining), not a broken instrument",
     "when": "2026-11-11, after the pilots and before any main, fp16_control or added run; implemented in the "
             "analysis on 2026-11-13, before any statistic of the main runs was computed"},
    {"id": "free-generation-not-run", "source": "omission found in the review after the first full analysis of the "
                                                "main runs (2026-11-14); not a recorded decision",
     "what": "the planned secondary analysis of stated confidence on a free-generation sample (design_v1.tex, "
             "Validation and sensitivity analyses: 'Two secondary analyses enter no test: stated confidence on a "
             "free-generation sample ... and a mixed-effects logistic model') was not carried out. No study run "
             "generated text: every run read the letter probabilities from one forward pass (max_new_tokens 0 in the "
             "study config and in every run folder), and the runner has no run mode for such a sample, so no input of "
             "this analysis holds a stated confidence. The mixed-effects logistic model is the only secondary analysis "
             "done. On 2026-11-14 the author decided not to make a new run for it, so it stays not carried out",
     "why": "the gap dates from the Phase 5 build of the runner, before any model output; it is stated so that the "
            "results do not imply that the analysis was done; the author decided on 2026-11-14 against a new run",
     "when": "noticed on 2026-11-14, after the first full analysis of the main runs; decided by the author on "
             "2026-11-14"},
    {"id": "post-unblinding-corrections", "source": "review of the first full analysis of the main runs "
                                                    "(2026-11-14); results/phase5/analysis_corrections.md",
     "what": "after the first full analysis, the analysis was corrected only where it did not follow the "
             "pre-registered plan (design_v1.tex Sections III-IV, code/SPEC.md section 7, the recorded decisions): the "
             "bootstrap interval of agreement's coverage (H4) now divides each resample's agreed count by that "
             "resample's item count (k_b / n_b, as every other share; before, by the fixed n); the H3 contrasts of "
             "declines a, q and m are printed with their whole-image bootstrap intervals (D13) and m is shown; the H2 "
             "interaction is read per measure and the four one-change comparisons are printed; the power section "
             "and tables give the plan's formula with the planning values at the real n and J (MDE H1a, H1b, H2 at "
             "0.005, TOST power, the H1c and H4 half-widths) beside the values computed from the observed inputs, "
             "which are labelled as such; captions and report lines no longer claim that every gate passed; the "
             "remaining changes are presentation only. No method, threshold, family, margin, definition, seed or "
             "draw changed, and no p-value, Holm decision or verdict changed; the only reported numbers that changed "
             "are the coverage intervals of H4 (statistics.json only). After the review the author decided the "
             "points the plan did not settle (2026-11-14): the H1c AUROC difference with its bootstrap interval and a "
             "divergence flag in every H1 sensitivity analysis and the 16-bit control, with an item-level "
             "(leave-one-item-out jackknife) counterpart; the divergence rule also for H4 and the interaction m on the "
             "strict_image subset; the observed D17 decline counts beside the D17 note; the H3 MDE from observed "
             "values dropped (the planning-value MDE stays); the free-generation analysis not run; plain pointers "
             "instead of decision ids in the LaTeX tables. These add or remove reported quantities only; no test, "
             "threshold, family, margin, definition, seed, draw, p-value, Holm decision or verdict changed",
     "why": "to restore what the plan and SPEC section 7 already require; every change, with the numbers before and "
            "after, is listed in results/phase5/analysis_corrections.md, and the first output is kept unchanged in "
            "results/phase5/_work_final_analysis/analysis_v1/ (the corrected output before the author's decisions in "
            "results/phase5/_work_final_analysis/analysis_v2/)",
     "when": "2026-11-14, after the first full analysis of the main runs (the unblinding); the author's decisions "
             "on the open points later the same day"},
]

DISPLAY = [("qwen3-vl", "Qwen3-VL-8B"), ("qwen3_vl", "Qwen3-VL-8B"), ("internvl3", "InternVL3-8B"),
           ("llava-med", "LLaVA-Med"), ("llava_med", "LLaVA-Med"), ("medgemma", "MedGemma-4B"),
           ("llava-v1.6", "LLaVA-NeXT-7B"), ("llava-next", "LLaVA-NeXT-7B"), ("llava_next", "LLaVA-NeXT-7B")]
ORDER = ["Qwen3-VL-8B", "InternVL3-8B", "LLaVA-NeXT-7B", "MedGemma-4B", "LLaVA-Med"]


def display_name(model_key, model_ids):
    hay = (model_key + " " + " ".join(model_ids)).lower()
    for pat, name in DISPLAY:
        if pat in hay:
            return name
    return model_key


def sanitize(obj, path="", nan_paths=None):
    """numpy -> python; NaN/inf -> None with the path recorded (never silently)."""
    if nan_paths is None:
        nan_paths = []
    if isinstance(obj, dict):
        return {str(k): sanitize(v, f"{path}.{k}", nan_paths) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize(v, f"{path}[{i}]", nan_paths) for i, v in enumerate(obj)]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        if not math.isfinite(f):
            nan_paths.append(path)
            return None
        return f
    if isinstance(obj, np.ndarray):
        return sanitize(obj.tolist(), path, nan_paths)
    return obj


def reduce_to_models(raw, skips, wanted, excluded=None):
    """--models: keep the named models' rows (and skips and excluded.csv keys) BEFORE any row check or instrument
    gate, so that a model whose run is invalid can be left out of a reduced design. Pilot rows are kept for every
    model, because the pilot gate is a study-level stop rule (design_v1.tex: "or the study stops"). Every model left
    out is recorded with its row counts; nothing about it is checked or analysed. Returns (raw, skips, excluded,
    models left out)."""
    if excluded is None:
        excluded = pd.DataFrame(columns=["item_id", "condition", "run_mode", "model_key", "_run_dir"])
    if not wanted:
        return raw, skips, excluded, {}
    main_keys = sorted(raw.loc[raw["run_mode"] == "main", "model_key"].unique())
    unknown = sorted(set(wanted) - set(main_keys))
    if unknown:
        raise ValueError(f"--models names {unknown}, not among the models with main runs {main_keys}")
    drop = ~raw["model_key"].isin(wanted) & (raw["run_mode"] != "pilot")
    excl_models = {}
    for mk, g in raw[drop].groupby("model_key", sort=True):
        by_mode = g["run_mode"].value_counts().sort_index()
        excl_models[mk] = {"rows_by_run_mode": {k: int(v) for k, v in by_mode.items()},
                           "run_dirs": sorted(g["_run_dir"].unique().tolist()),
                           "note": "left out of this reduced design by --models; its rows were neither checked nor "
                                   "analysed (pilot rows, if any, stay in the study-level pilot gate)"}
    raw = raw[~drop].reset_index(drop=True)
    if len(skips) and "model_key" in skips.columns:
        # a row with an empty model_key is matched to a model by its run folder later (validate._skips_with_run_mode)
        keep_sk = (skips["model_key"].isin(wanted) | (skips["model_key"].fillna("") == "")
                   | (skips.get("run_mode", "") == "pilot"))
        for mk, g in skips[~keep_sk].groupby("model_key", sort=True):
            excl_models.setdefault(mk, {"rows_by_run_mode": {}, "run_dirs": [], "note": "skips only"})
            excl_models[mk]["skips_left_out"] = int(len(g))
        skips = skips[keep_sk].reset_index(drop=True)
    # without a model_key column, skips are matched to a model by its run folders, so the others are never used
    if len(excluded):
        keep_ex = excluded["model_key"].isin(wanted) | (excluded["run_mode"] == "pilot")
        for mk, g in excluded[~keep_ex].groupby("model_key", sort=True):
            excl_models.setdefault(mk, {"rows_by_run_mode": {}, "run_dirs": [], "note": "excluded.csv keys only"})
            excl_models[mk]["excluded_keys_left_out"] = int(len(g))
        excluded = excluded[keep_ex].reset_index(drop=True)
    return raw, skips, excluded, excl_models


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True, help="directory holding <model_key>/raw_predictions.csv")
    ap.add_argument("--items", required=True, nargs="+", help="eval_items.csv and optionally eval_items_added.csv")
    ap.add_argument("--config", required=True, help="study_config.json")
    ap.add_argument("--prep-summary", default=None,
                    help="the prep module's summary.json (data/slake/derived/summary.json): its pairing gates and their "
                         "acceptance (user decision D12) are checked and reported. Required unless --synthetic")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--models", nargs="*", default=None,
                    help="analyse only these model keys (reduced design, labelled as such). The other models' rows "
                         "are dropped before any check, so an invalid run can be left out; their pilot rows stay in "
                         "the study-level pilot gate.")
    ap.add_argument("--resamples", type=int, default=None,
                    help="DEVELOPMENT ONLY: override the pre-registered number of bootstrap resamples")
    ap.add_argument("--skip-mixed", action="store_true", help="skip the secondary mixed-effects logistic model")
    ap.add_argument("--synthetic", action="store_true", help="label every output as synthetic data")
    ap.add_argument("--validate-only", action="store_true",
                    help="BLIND validation (2026-11-13): loading, every run-summary check (D16 line, D17 pilot "
                         "acceptance, provenance), the instrument gates, A4a, the pilot gate and the prep gate (D12); "
                         "writes only validation_report.json and validation_report.md into --out, with gate values "
                         "only (no hypothesis quantity); exit code 0 when every gate is passed or accepted, 2 when the "
                         "only failures are design-handled (fp16_control invalid, an added dataset left out by D7), "
                         "1 otherwise")
    return ap.parse_args(argv)


def _power_block(p, with_half_widths=False) -> dict:
    """design_deviation_D12.power_recomputed_for_real_n_and_J of one item set: the plan's formula with the planning
    values (s = 0.158, rho = 0.1, SD(d) = sqrt(s)) at the real n and J, which the plan asks for, and beside it the
    values computed after the run from the observed s, rho, SD(d) and cluster SE (labelled observed)."""
    pl, ob = p["planning"], p["observed"]
    out = {"MDE_H1a_planning_values": pl["H1a"], "MDE_H1b_planning_values": pl["H1b"],
           "MDE_H2_planning_values": pl["H2"], "TOST_power_at_0_planning_values": pl["TOST_power_at_0"],
           "MDE_H1a_observed": ob["H1a"], "MDE_H1b_observed": ob["H1b"], "MDE_H2_observed": ob.get("H2"),
           "TOST_power_at_0_observed": ob["TOST_power_at_0"]}
    if with_half_widths:
        out["interval_half_widths_H1c_H4"] = p["interval_half_widths"]
    return out


def decisions_reported(settings) -> dict:
    """The recorded text of the decisions this analysis depends on and that change no analysis rule of its own:
    D15 (stateless part 2 reported, not a stop rule; the analysis reads no stateless check), D16 (the instruction
    line) and D17 (the failed pilot gate accepted)."""
    out = {}
    notes = {"D15": "part 2 of the stateless check is a reported result, not a stop rule; the analysis reads no "
                    "stateless check (the kaggle module and make_bundle.py decide the stateless evidence)",
             "D16": "the instruction line is read from the study config and every analysed run summary must record it",
             "D17": "the failed pilot decline-rate gate of the model it names is accepted (design_deviation_D17)"}
    for did in ("D15", "D16", "D17"):
        d = settings["decisions"].get(did)
        out[did] = ({k: d.get(k) for k in ("id", "date", "status", "timing", "topic", "what", "why")}
                    | {"for_this_analysis": notes[did]} if d is not None
                    else {"id": did, "status": "not recorded in the study config", "for_this_analysis": notes[did]})
    out["D16"]["instruction_line"] = settings["instruction_line"]
    return out


def run(args):
    if getattr(args, "validate_only", False):
        from analysis.validate_only import run_validate_only
        return run_validate_only(args)
    t0 = time.perf_counter()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    settings = load_study_config(args.config)
    # synthetic development folders may hold several run modes (summary.json run_modes); real folders hold one
    settings[SYNTHETIC_LAYOUT] = bool(args.synthetic)
    B_pre = settings["bootstrap_resamples"]
    B = B_pre if args.resamples is None else int(args.resamples)
    items = load_items(args.items)
    # the pairing gates of the prep summary and their acceptance (gate-acceptance contract, user decision D12)
    slake_files = sorted(items.loc[items["dataset"] == "slake", "_source_file"].unique())
    if args.prep_summary is None:
        if not args.synthetic:
            raise ValueError("--prep-summary (data/slake/derived/summary.json) is required: the analysis reports the "
                             "pairing gates and their acceptance (user decision D12, 2026-11-10) and refuses results "
                             "of a development build")
        prep = {"status": "not given (synthetic development run without a prep summary)", "build": "not checked",
                "failed_gates": []}
    else:
        if len(slake_files) != 1:
            raise ValueError(f"the prep summary belongs to one SLAKE item file; the item files hold SLAKE items from "
                             f"{slake_files}")
        prep = read_prep_gates(args.prep_summary, slake_files[0], settings)
        if prep["build"] != "normal" and not args.synthetic:
            raise RuntimeError(f"the prep summary {args.prep_summary} marks a development build ({prep['build_reason']}); "
                               f"the runner refuses main runs on such a bundle, so these runs cannot be analysed as "
                               f"study results")
        prep["statement"] = deviation_statement(prep)
    raw, skips, excluded, prov, other_modes = load_runs(args.runs)
    run_summaries = load_run_summaries(args.runs)
    raw, skips, excluded, excluded_models = reduce_to_models(raw, skips, args.models, excluded)
    rows = check_rows(raw, items)
    # the summaries of the run folders whose rows are analysed (after --models) are checked in instrument_gates
    instrument = instrument_gates(rows, skips, items, settings, excluded=excluded, run_summaries=run_summaries)
    instrument["rows_by_run_mode"].update(other_modes)
    # excluded.csv keys of each model's main run (pre-registered exclusions), for the exclusion lists
    ex_main = excluded[excluded["run_mode"] == "main"] if len(excluded) else excluded
    pre_excluded = {mk: set(zip(g["item_id"], g["condition"])) for mk, g in ex_main.groupby("model_key")} \
        if len(ex_main) else {}
    instrument["rows_not_analysed_here"] = ("repro and stateless_check rows are counted here and analysed by the "
                                            "kaggle module's own checks, not by this analysis")
    main = rows[rows["run_mode"] == "main"]
    keys = sorted(main["model_key"].unique())
    names = {k: display_name(k, sorted(main.loc[main["model_key"] == k, "model_id"].unique())) for k in keys}
    if len(set(names.values())) != len(names):
        names = {k: k for k in keys}
    models = sorted(keys, key=lambda k: (ORDER.index(names[k]) if names[k] in ORDER else len(ORDER), k))
    slake = items[items["dataset"] == "slake"]
    if len(slake) == 0:
        raise RuntimeError("the item files hold no SLAKE item; the hypotheses are tested on SLAKE only")
    units = sorted(slake["unit"].unique())
    boot = ImageBootstrap(units, B, settings["seed"])
    per_model, keep, d_by_model, excl_frames = {}, {}, {}, []
    sets_by_model = {}
    strict_pm, strict_keep = {}, {}
    for m in models:
        rm = main[(main["model_key"] == m) & (main["dataset"] == "slake")]
        ms = model_sets(rm, items, m, pre_excluded=pre_excluded.get(m))
        sets = ms["sets"]
        res, kp = analyse_model(sets, boot, settings, settings["seed"])
        res["sensitivity"] = run_sensitivity(sets, res, boot, settings)
        res["power"] = power_report(sets, res, settings, len(models))
        res["H3_silhouette_cue"] = silhouette_subset(sets, boot, settings)
        strict_pm[m], strict_keep[m] = strict_image_analysis(sets, boot, settings, settings["seed"], len(models))
        strict_pm[m]["divergence_from_main"] = divergence_from_main(strict_pm[m], res)
        ex = ms["exclusions"]
        exl = ex[ex["item_id"] != ""]
        res["counts"] = {
            "answerable_main_items": int(((slake["kind"] == "answerable") & slake["in_main_set"]).sum()),
            "unanswerable_main_items": int(((slake["kind"] == "unanswerable") & slake["in_main_set"]).sum()),
            "answerable_main_items_strict_image": int(((slake["kind"] == "answerable") & slake["in_main_set"]
                                                       & slake["strict_image"]).sum()),
            "unanswerable_silhouette_cue_items": int(slake["silhouette_cue"].sum()),
            "h1": int(len(sets["h1"])), "h1_J": int(sets["h1"]["unit"].nunique()), "h2": int(len(sets["h2"])),
            "h3": int(len(sets["h3"])), "h3_J": int(sets["h3"]["unit"].nunique()),
            "h1_strict_image": strict_pm[m]["n_h1"], "h1_strict_image_J": strict_pm[m]["J_h1"],
            "h3_silhouette_cue": 0 if sets["h3_silhouette"] is None else int(len(sets["h3_silhouette"])),
            "excluded_rows": int(len(exl)), "flagged": ms["flagged_counts"],
            "excluded_by_set": exl.groupby("set").size().to_dict(),
            "excluded_rows_over_token_ceiling": int(exl["reason"].str.startswith("over_token_ceiling").sum())}
        per_model[m] = res
        keep[m] = kp
        d_by_model[m] = kp["d"]
        sets_by_model[m] = sets
        excl_frames.append(ex.assign(model_key=m))
    # Holm families over the tested hypotheses only; H3 is descriptive (D13) and enters none of them
    fam = families(per_model, keep, models, settings, include=ALL_TESTS)
    ver = verdicts(per_model, fam, models, settings, include=ALL_TESTS)
    # sensitivity 'item-level instead of image-level tests': whether Holm on the item-level p-values decides otherwise
    for m, v in item_level_holm(per_model, fam, models, settings["alpha"]).items():
        per_model[m]["sensitivity"]["H1"]["image_vs_item"]["holm"] = v
    # D17: the model whose failed pilot decline-rate gate was accepted has its EN_EN vs ZH_ZH decline comparison on the
    # masked items (H3, descriptive) labelled as not interpreted (floor); nothing about the other models changes
    h3_labels = floor_labels(instrument["pilot"])
    for m in models:
        ver[m]["H3"] = h3_verdict(per_model[m]["H3"], settings["h3_mode"])
        ver[m]["H3_silhouette_cue"] = h3_verdict(per_model[m]["H3_silhouette_cue"], settings["h3_mode"])
        if m in h3_labels:
            for key in ("H3", "H3_silhouette_cue"):
                per_model[m][key]["interpretation"] = h3_labels[m]
                ver[m][key]["interpretation"] = h3_labels[m]
                ver[m][key]["verdict"] += f"; {h3_labels[m]}"
    strict = {"rule": "user decision D1 (2026-11-09): sensitivity analysis on the images that pass the original "
                      "image-level pairing rule (strict_image True); H1a, H1b with TOST, H1c, H2 and H4 repeated with "
                      "their own Holm families over the models; the confirmatory decisions are those of the main set",
              "tests": list(STRICT_TESTS), "per_model": strict_pm}
    not_done = [m for m in models if strict_keep[m] is None]
    if not_done:
        strict["families"] = None
        strict["verdicts"] = None
        strict["status"] = (f"Holm families not computed: the subset could not be analysed for {not_done} "
                            f"({'; '.join(strict_pm[m]['status'] for m in not_done)})")
    else:
        strict["families"] = families(strict_pm, strict_keep, models, settings, include=STRICT_TESTS)
        strict["verdicts"] = verdicts(strict_pm, strict["families"], models, settings, include=STRICT_TESTS)
        strict["status"] = "estimated"
    fp = None
    fp_models = sorted(rows.loc[rows["run_mode"] == "fp16_control", "model_key"].unique())
    if len(fp_models) > 1:
        raise RuntimeError(f"fp16_control rows for several models {fp_models}; the design runs it for MedGemma-4B only")
    if fp_models:
        if fp_models[0] not in models:
            raise RuntimeError(f"fp16_control model {fp_models[0]} has no main run among {models}")
        fpg = instrument["fp16_control"][fp_models[0]]
        if not fpg["valid"]:
            # a failing 16-bit control invalidates the 16-bit comparison only (decision of 2026-11-10)
            fp = {"model_key": fp_models[0], "status": "invalid: the 16-bit control failed an instrument gate or its "
                                                       "run summary is not valid; the 16-bit comparison is not "
                                                       "reported (the main results are not affected)",
                  "valid": False, "failures": fpg["failures"], "run_summary_problems": fpg["run_summary_problems"]}
        else:
            ex_fp = excluded[(excluded["run_mode"] == "fp16_control") & (excluded["model_key"] == fp_models[0])] \
                if len(excluded) else excluded
            fp = fp16_control(rows, items, sets_by_model[fp_models[0]], boot, settings, fp_models[0],
                              pre_excluded=set(zip(ex_fp["item_id"], ex_fp["condition"])))
            fp["divergence_from_main"] = fp16_divergence(fp, per_model[fp_models[0]])
            fp["valid"] = True
            fp["status"] = "estimated: every instrument gate passed on the fp16_control rows"
    mixed = {}
    if not args.skip_mixed:
        for m in models:
            mixed[m] = mixed_logistic(sets_by_model[m]["h2"])
    added = added_analysis(rows, items, settings, B, settings["seed"], models, invalid=instrument["added_invalid"],
                           pre_excluded=pre_excluded)
    # curves go to a CSV, not into statistics.json
    curve_rows = []
    for m in models:
        for sig, cv in per_model[m]["H4"]["curves"].items():
            curve_rows.extend({"model_key": m, "signal": sig, "coverage": c, "risk": r}
                              for c, r in zip(cv["coverage"], cv["risk"]))
    figs = all_figures(per_model, d_by_model, models, names, settings, out / "figures")
    if added.get("status") == "estimated":
        for ds, d in added["datasets"].items():
            for pair, per in d["pairs"].items():
                ok = [m for m in models if isinstance(per.get(m), dict) and "curves" in per[m]]
                if ok:
                    l1, l2 = pair.split("-")
                    pm_like = {m: {"H4x": {**per[m]["agreement"], "curves": per[m]["curves"]}} for m in ok}
                    figs[f"added_{ds}_{pair}"] = risk_coverage(pm_like, ok, names, out / "figures",
                                                               name=f"risk_coverage_{ds}_{pair}", h4_key="H4x",
                                                               langs=(l1, l2))
                    for m in ok:
                        for sig, cv in per[m].pop("curves").items():
                            curve_rows.extend({"model_key": m, "signal": f"{ds}:{pair}:{sig}", "coverage": c,
                                               "risk": r} for c, r in zip(cv["coverage"], cv["risk"]))
    for m in models:
        per_model[m]["H4"].pop("curves")
    pd.DataFrame(curve_rows).to_csv(out / "risk_coverage_curves.csv", index=False)
    if isinstance(added, dict) and "_exclusions" in added:
        excl_frames.extend(added.pop("_exclusions"))
    excl = pd.concat(excl_frames, ignore_index=True)
    excl.to_csv(out / "excluded_items.csv", index=False)
    notes = [
        "Holm: the j-th smallest of k p-values is compared with alpha/(k+1-j); a p-value equal to its level does not "
        "reject (design_v1.tex: the steps stop at the first p-value that is not below its level).",
        f"Bootstrap p-values are shares of {B} resamples. A two-sided bootstrap p is twice the smaller tail share, so "
        f"its smallest value above 0 is 2/{B}: a two-sided p of 0 is written below {2 / B:g}; a one-sided p (H4) of 0 "
        f"is written below {1 / B:g}. Bootstrap p-values are printed with four decimals (their resolution is "
        f"{1 / B:g}); where a Holm decision rests on a bootstrap p within one Monte Carlo standard error of its Holm "
        f"level, the report says so (the plan fixes one seed, so the decision stands as reported).",
        "Two-sided bootstrap p = twice the smaller tail share about zero; intervals are percentile intervals.",
        "H4 thresholds are set on the evaluation items, so H4 compares signals and is not a deployable rule.",
        "The bootstrap draws whole images from every SLAKE image in the item file once; each measure uses the counts "
        "of the images its items belong to (same draws for all measures).",
        "Refusal = the most probable next token is not one of the four frozen letter tokens (from top5_tokens).",
        "The mixed-effects model is fitted by variational Bayes (statsmodels BinomialBayesMixedGLM) and enters no test; "
        "the value beside each coefficient is its mean-field variational posterior SD, not a standard error.",
        "A test whose item values do not vary (e.g. a model whose correctness never changes over the four "
        "conditions, or that never declines) has no t statistic. In the descriptive H3 measures and the descriptive "
        "comparisons it is reported as 'no variation'. In a Holm family (H2) it stays in the family with p = 1: it "
        "cannot reject and "
        "the number of tests k is unchanged, so no other test gains from it; its verdict says so. H1b (primary) "
        "with no variation stops the analysis, because a readout that never changes points to a broken run.",
        "Sensitivity rows use the shared resamples. A subset on few images (e.g. the small-mask subset) is absent "
        "from some resamples; its interval uses only the resamples that hold at least one of its images, and the "
        "number left out is reported with the row.",
        "H1 sensitivity analyses (author decision of 2026-11-14): each row gives mean d with its divergence flag and "
        "the H1c AUROC difference ZH_ZH - EN_EN with its 95% whole-image bootstrap interval from the shared draws and "
        "its own divergence flag (opposite sign, or outside the main-set H1c bootstrap interval); the list-valued "
        "stratum below its floor gives point estimates only, as for mean d. The 16-bit control compares its own "
        "ZH_ZH and EN_EN (bfloat16) with the main result. Item-level H1c: a leave-one-item-out jackknife z-test of "
        "the AUROC difference (items as independent, no random draw; each language keeps its own correctness "
        "labels, so DeLong's paired test does not apply). The H1c decisions are those of the main set.",
        "Added datasets: a gate failure on an added dataset leaves that model's run on that dataset out of the "
        "added-dataset results (SLAKE gate failures stop the analysis); in_main_set False items are left out of "
        "their dataset's block and listed, and a dataset with only such items is reported as its own labelled block.",
        "Token ceiling: keys in excluded.csv were left out before the run by the pre-registered token ceiling; they "
        "are pre-registered exclusions (counted per model x dataset x condition, listed in excluded_items.csv), not "
        "missing rows, and the skip share uses the expected count after them.",
        f"Undefined measures in a resample (AUROC when a resample holds only one answer class) are dropped for that "
        f"measure only and counted; an interval is 'unreliable' when more than {100 * MAX_DROPPED_SHARE:g}% of the "
        f"pre-registered resamples were dropped. Its p-value is the share among the resamples kept.",
        "Strict-image sensitivity (D1): H1a, H1b (TOST), H1c, H2 and H4 repeated on the main-set items of images with "
        "strict_image True, with their own Holm families; a resample without any of these images is left out of "
        "this analysis only and counted.",
        "Silhouette-cue masked items (D2) are out of the main set, reported as a separate descriptive H3 subset with "
        "the same measures; the H3 'flagged pairs added back' row leaves them out.",
        "H3 is descriptive only (user decision D13, mode read from study_config.json: "
        f"{settings['h3_mode']['source']}): estimates with 95% whole-image bootstrap intervals for the main-set "
        "masked items and, separately, the silhouette_cue subset; no p-value, no verdict, no Holm family; the "
        "minimum detectable difference at alpha 0.05 shows why. The Holm families hold H1a, H1b, H1c, H2 and H4.",
        "Power and minimum detectable differences are recomputed for the real n and J of the item file (H1 set, "
        "strict-image subset and H3 subsets), not for the planning values n = 3,080 and J = 280 (user decision D12).",
        "Pilot gate (orchestrator decision D14, read from study_config.json: "
        f"{settings['pilot_rule']['source']}): all masked twins of the item file (main set, silhouette_cue and "
        "flagged) in EN_EN and ZH_ZH pooled; every pilot model must cover all of them.",
        "16-bit control: the instrument gates of the main runs are decided on the fp16_control rows; a failure "
        "invalidates the 16-bit comparison only.",
        "Instruction line (user decision D16): every analysed run folder's summary.json records the study config's "
        "line, its sha1 and D16 (checked); the line is the same in every condition, so the prompt is held at one "
        "level.",
        "Pilot gate acceptance (user decision D17): a failed pilot decline-rate gate counts only through the runner's "
        "own vqa_runner.gates.pilot_gate_acceptance on the pilot run folder's summary.json, accepted by D17, with "
        "the analysis's own pooled recount equal to D17's values; it keeps status failed (design_deviation_D17). "
        "Every D5 pilot model needs its one pilot run folder among the analysed runs, and D17 needs the pilot it names "
        "among them with its failed gate accepted; otherwise the analysis stops.",
        "Run provenance (meta.run_provenance): every analysed run folder's run_config.json study_config_sha256 equals "
        "the analysed config, or, for a pilot on the D17 bundle, that config without D17 and its config_changes entry "
        "(rebuilt with the prep serialiser; a pilot is a folder whose rows are all pilot rows and whose summary says "
        "pilot); every run summary's item_files_sha256 names the analysed item files with equal sha256; "
        + provenance_note(instrument["run_provenance"] if isinstance(instrument["run_provenance"], dict)
                          else {})["note"] + ".",
        "Run folders read: only the top-level raw_predictions.csv, skips.csv, excluded.csv, summary.json and "
        "run_config.json of each folder under the runs directory; workers/, workers_merged/, task_workers.csv and "
        "kaggle_notebook_log.txt are never read. A missing fp16_control run leaves the 16-bit comparison out ('no "
        "fp16_control rows'); a missing added run gives 'no rows for this model' for that model in the added block.",
    ]
    if B != B_pre:
        notes.append(f"REDUCED RESAMPLES: {B} instead of the pre-registered {B_pre}.")
    reduced = {"models_requested": list(args.models) if args.models else None,
               "models_left_out": excluded_models,
               "reduced_design_in_config": settings["reduced_design_in_config"],
               "is_reduced": len(models) != settings["holm_models_planned"]}
    if excluded_models:
        notes.append(f"REDUCED DESIGN: models left out by --models: {sorted(excluded_models)}; study_config.json "
                     f"reduced_design is {settings['reduced_design_in_config']!r}.")
    side = primary_with_strict(per_model, fam, strict, models)
    d12 = {"decision": "user decision D12 (2026-11-10): the failed pairing gate is accepted; the study is reported as "
                       "deviating from the design",
           "prep_gates": prep,
           "statement": prep.get("statement", prep.get("status")),
           "real_n_and_J": {"answerable_main_items": int(((slake["kind"] == "answerable") & slake["in_main_set"]).sum()),
                            "answerable_main_items_strict_image": int(((slake["kind"] == "answerable")
                                                                       & slake["in_main_set"]
                                                                       & slake["strict_image"]).sum()),
                            "J_main": int(slake.loc[(slake["kind"] == "answerable") & slake["in_main_set"],
                                                    "unit"].nunique()),
                            "J_main_strict_image": int(slake.loc[(slake["kind"] == "answerable") & slake["in_main_set"]
                                                                 & slake["strict_image"], "unit"].nunique()),
                            "masked_main_items": int(((slake["kind"] == "unanswerable") & slake["in_main_set"]).sum()),
                            "masked_main_J": int(slake.loc[(slake["kind"] == "unanswerable") & slake["in_main_set"],
                                                           "unit"].nunique()),
                            "masked_silhouette_cue_items": int(slake["silhouette_cue"].sum()),
                            "masked_all": int((slake["kind"] == "unanswerable").sum())},
           # the plan's formula with its planning values (s = 0.158, rho = 0.1, SD(d) = sqrt(s)) at the real n and J
           # are the values the plan asks for; the *_observed values are an addition computed after the run from the
           # observed s, rho, SD(d) and cluster SE (labels of 2026-11-14)
           "power_recomputed_for_real_n_and_J": {
               m: {"main": {k: per_model[m]["power"][k] for k in ("n", "J", "b", "alpha_levels")}
                   | _power_block(per_model[m]["power"], with_half_widths=True),
                   "strict_image": ({k: strict_pm[m]["power"][k] for k in ("n", "J", "b")}
                                    | _power_block(strict_pm[m]["power"])
                                    if "power" in strict_pm[m] else strict_pm[m].get("status")),
                   "H3_main_set": per_model[m]["H3"]["mde"],
                   "H3_silhouette_cue": per_model[m]["H3_silhouette_cue"].get("mde"),
                   "design_plan": per_model[m]["power"]["design_plan"]}
               for m in models},
           "primary_results_with_strict_image": side}
    run_prov = instrument["run_provenance"]
    S = {"meta": {"synthetic": bool(args.synthetic), "runs_dir": str(args.runs), "item_files": [str(p) for p in args.items],
                  "config_path": settings["config_path"], "seed": settings["seed"], "bootstrap_resamples": B,
                  "bootstrap_resamples_preregistered": B_pre, "reduced_resamples": B != B_pre,
                  "bootstrap_units": boot.J, "raw_files": prov, "models": models, "display_names": names,
                  "holm_models_planned": settings["holm_models_planned"], "reduced_design": reduced,
                  "settings": {k: v for k, v in settings.items() if not k.startswith("_")},
                  "notes": notes, "analysis_deviations": ANALYSIS_DEVIATIONS,
                  "max_dropped_resample_share": MAX_DROPPED_SHARE, "prep_summary": args.prep_summary,
                  "holm_families_hold": list(ALL_TESTS), "h3_mode": settings["h3_mode"],
                  "pilot_rule": settings["pilot_rule"],
                  "study_config_sha256": settings["config_sha256"],
                  "study_config_before_d17": settings["config_provenance"]["pre_d17"],
                  "run_provenance": run_prov,
                  "runner_versions": provenance_note(run_prov if isinstance(run_prov, dict) else {}),
                  "user_decisions_reported": decisions_reported(settings),
                  "h3_floor_labels": h3_labels},
         "design_deviation_D12": d12,
         "design_deviation_D17": deviation_record(instrument["pilot"], settings),
         "instrument": instrument, "per_model": per_model, "families": fam, "verdicts": ver, "fp16_control": fp,
         "mixed_model": mixed, "added": added, "strict_image_sensitivity": strict}
    # the observed decline counts beside the D17 note (author decision of 2026-11-14, finding v4-F3)
    S["design_deviation_D17"]["observed_declines"] = observed_declines(per_model, instrument["pilot"], h3_labels)
    S["meta"]["runtime_seconds_before_outputs"] = time.perf_counter() - t0
    tables = write_all(S, models, names, out / "tables", B)
    S["meta"]["tables"] = tables
    S["meta"]["figures"] = figs
    S["meta"]["runtime_seconds"] = time.perf_counter() - t0
    write_report(S, models, names, out / "analysis_report.md")
    nan_paths = []
    clean = sanitize(S, "", nan_paths)
    clean["meta"]["non_finite_values_written_as_null"] = nan_paths
    with open(out / "statistics.json", "w", encoding="utf-8") as fh:
        json.dump(clean, fh, indent=1, ensure_ascii=False, allow_nan=False)
    return S


def main(argv=None) -> int:
    args = parse_args(argv)
    S = run(args)
    if args.validate_only:
        print(f"validate-only: {S['result']}; {len(S['problems'])} problem(s), "
              f"{len(S['design_handled_failures'])} design-handled failure(s); exit code {S['exit_code']}; "
              f"outputs in {args.out}")
        for p in S["problems"]:
            print(f"  problem: {p}")
        for p in S["design_handled_failures"]:
            print(f"  design-handled failure: {p}")
        return S["exit_code"]
    print(f"analysis done: {len(S['meta']['models'])} models, {S['meta']['bootstrap_resamples']} resamples, "
          f"{S['meta']['runtime_seconds']:.1f} s; outputs in {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
