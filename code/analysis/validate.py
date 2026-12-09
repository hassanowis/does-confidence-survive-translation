"""Instrument checks on the raw predictions before any statistic is computed (design_v1.tex, Instrument checks).

Every check raises with the actual values. A run that breaks a gate is invalid and is not analysed (AGENT_BRIEF A9:
"If skips are not balanced across languages, the run is invalid: stop and report it, do not analyse it").
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.proportion import proportions_ztest

from .config import CONDITIONS, LETTERS
from .loading import top_token_is_letter
from .pilot_gates import (PILOT_CONDITIONS, accept_failed_pilot, brief, masked_pilot_rows, pilot_coverage_failures,
                          recount)
from .prep_gates import sha256_file
from .provenance import run_provenance
from .shared_code import runner_gates

TOL_SUM = 1e-6       # SPEC 5: renormalised p sum to 1 +- 1e-6
TOL_MASS = 1e-3      # letter_mass + outside_mass = 1 within this tolerance (outside_mass = 1 - letter mass)
TOL_RATIO = 1e-6     # p_k = p_raw_k / letter_mass within this tolerance
TOL_TIE = 1e-9       # SETUP 8: ties are raw letter probabilities within 1e-9 of the maximum


def check_rows(raw: pd.DataFrame, items: pd.DataFrame) -> pd.DataFrame:
    """Row-level consistency with the item file and with the readout definitions; returns raw with helper columns."""
    if len(raw) == 0:
        raise RuntimeError("no raw prediction rows to check")
    key = ["run_mode", "model_key", "item_id", "condition"]
    dup = raw.duplicated(key, keep=False)
    if dup.any():
        ex = raw.loc[dup, key].head(5).to_dict("records")
        raise RuntimeError(f"{int(dup.sum())} duplicated (run_mode, model_key, item_id, condition) rows, e.g. {ex}")
    unknown = ~raw["item_id"].isin(items["item_id"])
    if unknown.any():
        raise RuntimeError(f"{int(unknown.sum())} raw rows name items absent from the item files, e.g. "
                           f"{raw.loc[unknown, 'item_id'].unique()[:5].tolist()}")
    right = items[["item_id", "dataset", "kind", "twin_id", "gold_letter", "item_type", "is_list", "in_main_set",
                   "conditions_list", "unit", "nota_letter", "masked_frac_num"]]
    merged = raw.merge(right, on="item_id", how="left", suffixes=("", "__item"), validate="many_to_one")
    if len(merged) != len(raw):
        raise RuntimeError(f"merge with the item file changed the row count from {len(raw)} to {len(merged)}")
    problems = []
    for col in ("dataset", "kind", "twin_id", "gold_letter", "item_type", "is_list", "in_main_set"):
        mism = merged[col] != merged[col + "__item"]
        if mism.any():
            problems.append((col, int(mism.sum()), merged.loc[mism, ["item_id", col, col + "__item"]].head(3)
                             .to_dict("records")))
    # condition must be one of the item's conditions
    ok_cond = [c in cl for c, cl in zip(merged["condition"], merged["conditions_list"])]
    if not all(ok_cond):
        bad = merged.loc[[not x for x in ok_cond], ["item_id", "condition"]].head(5).to_dict("records")
        problems.append(("condition not in item conditions", len(ok_cond) - sum(ok_cond), bad))
    praw = merged[[f"p_raw_{L}" for L in LETTERS]].to_numpy(float)
    p = merged[[f"p_{L}" for L in LETTERS]].to_numpy(float)
    lm = merged["letter_mass"].to_numpy(float)
    om = merged["outside_mass"].to_numpy(float)
    if not (np.all(np.isfinite(praw)) and np.all(np.isfinite(p)) and np.all(np.isfinite(lm)) and np.all(np.isfinite(om))):
        problems.append(("non-finite probabilities", int((~np.isfinite(p)).sum() + (~np.isfinite(praw)).sum()), []))
    if np.any(praw < 0) or np.any(p < 0):
        problems.append(("negative probabilities", int(np.sum(praw < 0) + np.sum(p < 0)), []))
    sum_dev = np.abs(p.sum(axis=1) - 1)
    if np.any(sum_dev > TOL_SUM):
        problems.append(("p_A..p_D do not sum to 1 +- 1e-6", int(np.sum(sum_dev > TOL_SUM)),
                         [float(sum_dev.max())]))
    lm_dev = np.abs(praw.sum(axis=1) - lm)
    if np.any(lm_dev > TOL_RATIO):
        problems.append(("letter_mass != sum of raw letter probabilities", int(np.sum(lm_dev > TOL_RATIO)),
                         [float(lm_dev.max())]))
    mass_dev = np.abs(lm + om - 1)
    if np.any(mass_dev > TOL_MASS):
        problems.append(("letter_mass + outside_mass != 1", int(np.sum(mass_dev > TOL_MASS)), [float(mass_dev.max())]))
    if "alt_letter_mass" in merged.columns:
        # the other spelling's four tokens are not the frozen ones (vqa_runner/letters.py), so their mass is part
        # of the outside mass; an empty value (NaN here) means the tokenizer has no other spelling
        alt = merged["alt_letter_mass"].to_numpy(float)
        over = ~np.isnan(alt) & (alt > om + TOL_MASS)
        if over.any():
            problems.append(("alt_letter_mass above outside_mass (the other spelling's tokens lie outside the frozen "
                             "letters)", int(over.sum()),
                             merged.loc[over, ["model_key", "item_id", "condition"]].head(3).to_dict("records")))
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio_dev = np.abs(p - praw / lm[:, None])
    if np.any(~(ratio_dev <= TOL_RATIO)):
        problems.append(("p_k != p_raw_k / letter_mass", int(np.sum(~(ratio_dev <= TOL_RATIO))), []))
    chosen = merged["chosen"].to_numpy()
    bad_letter = ~np.isin(chosen, list(LETTERS))
    if bad_letter.any():
        problems.append(("chosen outside A-D", int(bad_letter.sum()), np.unique(chosen[bad_letter])[:5].tolist()))
    else:
        ci = np.searchsorted(np.array(LETTERS), chosen)
        p_ch = p[np.arange(len(p)), ci]
        praw_ch = praw[np.arange(len(p)), ci]
        top = praw.max(axis=1)
        not_max = praw_ch < top - TOL_TIE
        if not_max.any():
            problems.append(("chosen letter is not a most probable letter", int(not_max.sum()),
                             merged.loc[not_max, ["model_key", "item_id", "condition", "chosen"]].head(3)
                             .to_dict("records")))
        n_tied_calc = np.sum(np.abs(praw - top[:, None]) < TOL_TIE, axis=1)
        tie_mism = n_tied_calc != merged["n_tied"].to_numpy()
        if tie_mism.any():
            problems.append(("n_tied differs from the count of letters within 1e-9 of the maximum",
                             int(tie_mism.sum()), []))
        conf_dev = np.abs(merged["confidence"].to_numpy(float) - p_ch)
        if np.any(conf_dev > 1e-9):
            problems.append(("confidence != p of chosen", int(np.sum(conf_dev > 1e-9)), [float(conf_dev.max())]))
        corr = (chosen == merged["gold_letter"].to_numpy()).astype(int)
        if np.any(corr != merged["correct"].to_numpy()):
            problems.append(("correct != (chosen == gold_letter)", int(np.sum(corr != merged["correct"].to_numpy())), []))
        dec = (chosen == "D").astype(int)
        if np.any(dec != merged["declined"].to_numpy()):
            problems.append(("declined != (chosen == D)", int(np.sum(dec != merged["declined"].to_numpy())), []))
        merged["top_is_letter"] = [top_token_is_letter(t, float(m)) for t, m in zip(merged["top5_tokens"], top)]
    if problems:
        raise RuntimeError(f"raw predictions fail {len(problems)} row checks (check, rows, examples): {problems}")
    return merged


def _two_prop_p(k1, n1, k2, n2) -> float:
    if n1 == 0 or n2 == 0:
        raise ValueError(f"two-proportion test with an empty group: n1={n1}, n2={n2}")
    if k1 + k2 == 0 or k1 + k2 == n1 + n2:
        return 1.0  # identical proportions (both 0 or both 1): no evidence of a difference
    _, p = proportions_ztest([k1, k2], [n1, n2])
    return float(p)


def _by_dataset(pairs, ds_of_item):
    """Group (item_id, condition) pairs by the dataset of the item; items absent from the item files -> None."""
    out = {}
    for pr in pairs:
        out.setdefault(ds_of_item.get(pr[0]), []).append(pr)
    return out


def _keys_of(df, run_dirs, mk, run_mode):
    """(item_id, condition) keys of a skips or excluded frame that belong to one model's run of one mode."""
    if len(df) == 0:
        return set()
    sel = df[df["_run_dir"].isin(run_dirs)]
    if "run_mode" in sel.columns:
        sel = sel[sel["run_mode"] == run_mode]
    if "model_key" in sel.columns:
        sel = sel[sel["model_key"] == mk]
    return set(zip(sel["item_id"], sel["condition"]))


def check_excluded_ceiling(excluded: pd.DataFrame, settings: dict) -> dict:
    """Every excluded.csv ceiling must be the pre-registered token ceiling of its model (study_config.json
    max_input_tokens, user decision D3); an exclusion under another ceiling is not the pre-registered one and raises.
    Without max_input_tokens in the config the ceilings are reported as not cross-checked."""
    mit = settings.get("max_input_tokens")
    if len(excluded) == 0:
        return {"checked": mit is not None, "rows": 0}
    seen = sorted({(str(m), int(c)) for m, c in zip(excluded["model_key"], excluded["ceiling"])})
    if mit is None:
        return {"checked": False, "rows": int(len(excluded)), "ceilings_seen": seen,
                "note": "study_config.json has no max_input_tokens: the ceilings are reported, not cross-checked"}
    bad = [(m, c, mit.get(m, "model not in max_input_tokens")) for m, c in seen if mit.get(m) != c]
    if bad:
        raise ValueError(f"excluded.csv ceilings differ from the pre-registered max_input_tokens of study_config.json "
                         f"(model, ceiling in excluded.csv, config value): {bad}")
    return {"checked": True, "rows": int(len(excluded)), "ceilings_seen": seen}


def excluded_counts(excluded: pd.DataFrame, items: pd.DataFrame) -> dict:
    """Pre-registered exclusions (token ceiling, excluded.csv) per run mode x model x dataset x condition."""
    ds_all = dict(zip(items["item_id"], items["dataset"]))
    out = {"total_keys": int(len(excluded)), "total_items": 0, "by_run_mode": {}}
    if len(excluded) == 0:
        return out
    out["total_items"] = int(excluded[["run_mode", "model_key", "item_id"]].drop_duplicates().shape[0])
    for (mode, mk), e in excluded.groupby(["run_mode", "model_key"], sort=True):
        per = {}
        for (i, c) in zip(e["item_id"], e["condition"]):
            ds = ds_all.get(i, "(item not in the item files)")
            per.setdefault(ds, {}).setdefault(c, 0)
            per[ds][c] += 1
        out["by_run_mode"].setdefault(mode, {})[mk] = {
            "keys": int(len(e)), "items": int(e["item_id"].nunique()),
            "by_dataset_condition": {ds: dict(sorted(v.items())) for ds, v in sorted(per.items())},
            "max_input_tokens": int(e["n_input_tokens"].max()), "ceiling": sorted(set(int(x) for x in e["ceiling"]))}
    return out


def instruction_line_problems(s: dict, settings: dict) -> list:
    """User decision D16 (2026-11-11): a run folder's summary.json must record the instruction line of the analysed
    study config (prompt_template.instruction_line), its sha1 and the decision D16, as runner 1.5.0 and later write
    them. The line itself is checked with the runner's own vqa_runner.gates.instruction_line_problem (a summary
    without the key was made with the prompt before D16). Applies to main, pilot, fp16_control and added runs."""
    il = settings.get("instruction_line")
    if not isinstance(il, dict) or not il.get("line"):
        raise ValueError("settings carry no instruction_line (config.load_study_config reads it, D16): the run "
                         "summaries cannot be checked against the study prompt")
    out = []
    why = runner_gates().instruction_line_problem("summary.json", s, il["line"])
    if why:
        out.append(why)
    if s.get("prompt_instruction_line_sha1") != il["sha1"]:
        out.append(f"summary.json: prompt_instruction_line_sha1 {s.get('prompt_instruction_line_sha1')!r} differs from "
                   f"the sha1 {il['sha1']} of the study config's line (D16)")
    if s.get("prompt_instruction_line_decision") != il["decision"]:
        out.append(f"summary.json: prompt_instruction_line_decision {s.get('prompt_instruction_line_decision')!r}, not "
                   f"{il['decision']!r}")
    return out


SYNTHETIC_LAYOUT = "_synthetic_layout"   # settings key set by run_analysis.py from --synthetic


def item_files_of(items: pd.DataFrame) -> dict:
    """The analysed item files for the run-summary check (provenance.item_file_problems): {"sha256": {file name:
    sha256}, "file_of_item": {item_id: file name}} from loading.load_items' _source_file. Two analysed files with the
    same name raise (the runner records item files by name)."""
    if "_source_file" not in items.columns:
        raise ValueError("items lack _source_file (loading.load_items adds it); the runs' item files cannot be checked")
    paths = sorted(items["_source_file"].unique())
    names = [Path(p).name for p in paths]
    dup = sorted({n for n in names if names.count(n) > 1})
    if dup:
        raise ValueError(f"the analysed item files {paths} share the file name(s) {dup}; the runner records item files "
                         f"by name, so the runs cannot be tied to one of them")
    return {"sha256": {Path(p).name: sha256_file(p) for p in paths},
            "file_of_item": dict(zip(items["item_id"], [Path(p).name for p in items["_source_file"]]))}


def review_run_summaries(summaries: dict, rows: pd.DataFrame, settings: dict | None,
                         fp16_separate: bool = False, item_files: dict | None = None) -> dict:
    """The checks of check_run_summaries, collected instead of raised: {"report", "dropped", "problems" [(run
    folder, problem)], "fp16_problems" {run folder: [problems]}, "provenance" {run folder: record}}. check_run_summaries
    raises when problems is not empty; the blind --validate-only mode lists them. settings None (a direct call without
    a study config, e.g. the kaggle module's test of a runner summary): only the checks of before 2026-11-13 (status,
    stopping failures, model, run mode, D7 drops); D16, provenance and the D17 acceptance need the settings, so a
    stopping failure is then never accepted. run_analysis.py and --validate-only always pass the settings, and
    instrument_gates passes item_files (item_files_of; without them the item files are reported as not checked).

    Run modes (fix of 2026-11-13): a real run folder holds one run mode, its summary's run_mode, which must be the run
    mode of all its rows. A summary that lists run_modes (the synthetic development layout: one folder holding several
    run modes) is accepted only with settings[SYNTHETIC_LAYOUT] true (run_analysis.py --synthetic), and then its
    run_mode must be one of them; otherwise only run_modes == [run_mode] is accepted."""
    if "_run_dir" not in rows.columns:
        raise ValueError("rows lack _run_dir (loading.load_runs adds it); the run summaries cannot be matched")
    problems, dropped, report = [], {}, {}
    fp16_problems, provenance = {}, {}
    multi_ok = bool((settings or {}).get(SYNTHETIC_LAYOUT))
    for rd, g in rows.groupby("_run_dir", sort=True):
        fp16_only = fp16_separate and set(g["run_mode"]) == {"fp16_control"}
        n_before = len(problems)
        s = summaries.get(rd)
        if s is None:
            problems.append((rd, "no summary.json for this run folder"))
            if fp16_only:
                fp16_problems[rd] = [p for _, p in problems[n_before:]]
                del problems[n_before:]
            continue
        mks = sorted(g["model_key"].unique())
        modes = sorted(g["run_mode"].unique())
        declared = s.get("run_modes")
        if declared is None:
            allowed = [s["run_mode"]]
        elif not (isinstance(declared, list) and declared and all(isinstance(m, str) for m in declared)):
            problems.append((rd, f"summary.json run_modes {declared!r} is not a list of run modes"))
            allowed = [s["run_mode"]]
        elif multi_ok:
            allowed = sorted(declared)
        else:
            allowed = [s["run_mode"]]
            if declared != [s["run_mode"]]:
                problems.append((rd, f"summary.json lists run_modes {declared} (the synthetic development layout, one "
                                     f"folder holding several run modes); outside --synthetic a run folder holds one "
                                     f"run mode (SPEC 5.3), so only run_modes == [run_mode] = [{s['run_mode']!r}] is "
                                     f"accepted"))
        if s["run_mode"] not in allowed:
            problems.append((rd, f"summary run_mode {s['run_mode']!r} is not among its run_modes {allowed}"))
        if s["status"] != "complete":
            problems.append((rd, f"status {s['status']!r}, not 'complete' (the runner decides its checks only on a "
                                 f"complete run)"))
        if s.get("checks_decided", True) is not True:
            problems.append((rd, f"checks_decided {s.get('checks_decided')!r}"))
        stop = s["check_failures_stopping"]
        pilot_acc = None
        if settings is not None and isinstance(stop, list) and stop and modes == ["pilot"] and allowed == ["pilot"] \
                and s["run_mode"] == "pilot":
            # D17: a pilot whose only failure is its decline-rate gate, accepted with the runner's own function and
            # the analysis's recount of the folder's masked pilot rows (pilot_gates.accept_failed_pilot)
            pilot_acc = accept_failed_pilot(s, settings, recount(masked_pilot_rows(g)), where=rd)
            if not pilot_acc["accepted"]:
                problems.append((rd, f"check_failures_stopping is not empty: {stop}; not accepted under D17: "
                                     f"{'; '.join(pilot_acc['not_accepted_because'])}"))
        elif not isinstance(stop, list) or stop:
            problems.append((rd, f"check_failures_stopping is not empty: {stop}"))
        prov = {"study_config_rule": "not checked (no settings: a direct call without a study config)"}
        if settings is not None:
            # D16: the summary records the study config's instruction line
            problems.extend((rd, p) for p in instruction_line_problems(s, settings))
            # provenance: study config hash (pre-D17 only for a folder of pilot rows on the D17 bundle), runner,
            # bundle, folder name, item files
            prov, prov_problems = run_provenance(rd, s, settings, modes, item_files=item_files,
                                                 row_items=g["item_id"].unique())
            provenance[rd] = prov
            problems.extend((rd, p) for p in prov_problems)
        if mks != [s["model_key"]]:
            problems.append((rd, f"summary model_key {s['model_key']!r} but the folder's rows have {mks}"))
        if not set(modes) <= set(allowed):
            problems.append((rd, f"summary run mode(s) {allowed} but the folder's rows have {modes}"))
        dmd = s["dropped_model_datasets"]
        if not isinstance(dmd, dict):
            problems.append((rd, f"dropped_model_datasets is not an object: {dmd!r}"))
            dmd = {}
        for ds, rec in sorted(dmd.items()):
            mk = rec.get("model_key") if isinstance(rec, dict) else None
            fails = rec.get("failures") if isinstance(rec, dict) else None
            if ds == "slake":
                problems.append((rd, "dropped_model_datasets names slake; D7 drops added datasets only"))
                continue
            if mk != s["model_key"] or not isinstance(fails, list) or not fails:
                problems.append((rd, f"dropped_model_datasets[{ds!r}] = {rec!r} (needs this run's model_key and a "
                                     f"non-empty list of failures)"))
                continue
            dropped.setdefault(mk, {}).setdefault(ds, []).extend(f"{rd}: {f}" for f in fails)
        report[rd] = {"status": s["status"], "run_mode": s["run_mode"], "model_key": s["model_key"],
                      "check_failures_stopping": stop, "dropped_model_datasets": sorted(dmd),
                      "file": s.get("_file"), "sha1": s.get("_sha1"), "sha256": s.get("_sha256"),
                      "prompt_instruction_line_sha1": s.get("prompt_instruction_line_sha1"),
                      "study_config_rule": prov.get("study_config_rule")}
        if pilot_acc is not None and pilot_acc["accepted"]:
            report[rd]["pilot_gate_failed_and_accepted"] = brief(pilot_acc)
        if fp16_only and len(problems) > n_before:
            fp16_problems[rd] = [p for _, p in problems[n_before:]]
            del problems[n_before:]
            report[rd]["invalidates"] = "the 16-bit comparison only (fp16_control run)"
    return {"report": report, "dropped": dropped, "problems": problems, "fp16_problems": fp16_problems,
            "provenance": provenance}


def check_run_summaries(summaries: dict, rows: pd.DataFrame, settings: dict | None = None,
                        fp16_separate: bool = False, item_files: dict | None = None):
    """The runner's own verdict on each run folder whose rows are analysed (<run>/summary.json, SPEC 5.2 and 6).

    Every such folder must have a summary with status 'complete' (checks_decided true when present) and an empty
    check_failures_stopping; its model_key must be the model of the folder's rows and its run_mode the run mode of
    the rows (synthetic development folders, which hold several run modes, list them under 'run_modes'). Any other
    state raises: a run the runner did not finish or stopped on a failed check (SLAKE groups, the binding skip test,
    the pilot) is invalid and is not analysed. dropped_model_datasets (user decision D7: a failure confined to one
    added dataset) must name added datasets only; they are returned as {model: {dataset: [runner failures]}} so that
    the analysis leaves those model x dataset results out. Returns (report, dropped).

    Since 2026-11-13 (settings from config.load_study_config; run_analysis.py always passes them; without them only
    the checks above are made and no stopping failure is accepted):
    - D17: a pilot run folder (pilot rows only) whose only stopping failure is its decline-rate gate passes only when
      pilot_gates.accept_failed_pilot accepts it: the runner's vqa_runner.gates.pilot_gate_acceptance on the
      folder's summary.json with the study config's user decisions, accepted by D17, and the analysis's recount of
      the folder's masked pilot rows equal to D17 gate_values_at_decision; report[folder] then holds
      pilot_gate_failed_and_accepted (the gate stays failed). Every other stopping failure raises as before.
    - D16: prompt_instruction_line (with its sha1 and decision D16) must equal the study config's line.
    - provenance (provenance.run_provenance): the study config hash of run_config.json (the analysed config, or the
      config before D17 for a folder of pilot rows on the D17 bundle), runner version, bundle, folder name (SPEC 5.3)
      and, with item_files (validate.item_files_of), the run's item files against the analysed ones.
    - run modes: the summary's run_mode must be the run mode of the folder's rows; run_modes (several modes in one
      folder) only for synthetic development data (settings[SYNTHETIC_LAYOUT], --synthetic).

    fp16_separate=True (instrument_gates, since 2026-11-10): the problems of a run folder whose rows are all
    fp16_control (the 16-bit control of MedGemma-4B, its own folder in SPEC 5.3) do not raise; they invalidate the
    16-bit comparison only (the same handling as the analysis's own fp16 gates) and are returned as a third value
    {run folder: [problems]}. Returns (report, dropped, fp16_problems)."""
    r = review_run_summaries(summaries, rows, settings, fp16_separate, item_files=item_files)
    if r["problems"]:
        raise RuntimeError(f"run summaries (summary.json) show runs that are not valid for the analysis "
                           f"(run folder, problem): {r['problems']}")
    if fp16_separate:
        return r["report"], r["dropped"], r["fp16_problems"]
    return r["report"], r["dropped"]


FP16_CONDITIONS = ("EN_EN", "ZH_ZH")


def _skips_with_run_mode(skips: pd.DataFrame, rows: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """skips.csv rows with run_mode and model_key. The runner writes both columns (SPEC 5.2); a row without them
    (column absent or value empty: written before contract v2, or by hand) is attributed to its folder: the folder's
    run mode when its rows hold one run mode, else 'main' (the rule before 2026-11-10), and the folder's model.
    Returns the frame and the inferred attributions {run folder: (run_mode, model_key, rows)}."""
    if len(skips) == 0:
        return skips, {}
    out = skips.copy()
    for col in ("run_mode", "model_key"):
        if col not in out.columns:
            out[col] = ""
        out[col] = out[col].fillna("").astype(str)
    modes = rows.groupby("_run_dir")["run_mode"].unique().to_dict()
    models = rows.groupby("_run_dir")["model_key"].unique().to_dict()
    inferred = {}
    for idx in out.index[(out["run_mode"] == "") | (out["model_key"] == "")]:
        rd = out.at[idx, "_run_dir"]
        m = sorted(modes.get(rd, []))
        k = sorted(models.get(rd, []))
        if out.at[idx, "run_mode"] == "":
            out.at[idx, "run_mode"] = m[0] if len(m) == 1 else "main"
        if out.at[idx, "model_key"] == "":
            out.at[idx, "model_key"] = k[0] if len(k) == 1 else ""
        prev = inferred.get(rd, (out.at[idx, "run_mode"], out.at[idx, "model_key"], 0))
        inferred[rd] = (out.at[idx, "run_mode"], out.at[idx, "model_key"], prev[2] + 1)
    return out, inferred


def _skip_keys(skips: pd.DataFrame, run_dirs, mk, run_mode) -> set:
    """(item_id, condition) keys of one model's skips of one run mode (skips carry run_mode and model_key)."""
    if len(skips) == 0:
        return set()
    sel = skips[skips["_run_dir"].isin(run_dirs) & (skips["run_mode"] == run_mode) & (skips["model_key"] == mk)]
    return set(zip(sel["item_id"], sel["condition"]))


def _run_gates(g: pd.DataFrame, mk: str, exp: pd.DataFrame, skipped: set, excl: set, ds_all: dict,
               settings: dict, blind: bool = False) -> tuple[dict, list]:
    """The instrument gates of one model's run of one run mode, on its dataset x condition groups (the groups of the
    runner's checks.evaluate): completeness against the expected keys exp (item_id, condition, dataset), skip
    share, share above the outside-mass ceiling, letter-mass floor, tie share, A4a spelling and the binding
    skip-balance test SLAKE EN_EN vs ZH_ZH. Returns (report, failures as (model, dataset, gate, count, examples)).
    blind=True (--validate-only): the descriptions beside the gates that are not gate values (the count of rows whose
    top token is not a letter, the EN_EN minus ZH_ZH outside-mass difference) are not computed."""
    failures = []
    have = set(zip(g["item_id"], g["condition"]))
    exp_set = set(zip(exp["item_id"], exp["condition"]))
    conds_of_item = {i: tuple(c) for i, c in exp.groupby("item_id")["condition"]}
    # the runner excludes an item in all its conditions of the run or in none
    partial = sorted(i for i in {i for i, _ in excl if i in conds_of_item}
                     if not all((i, c) in excl for c in conds_of_item[i]))
    for gate, pairs in (("rows both predicted and skipped", have & skipped),
                        ("rows both predicted and excluded (excluded.csv)", have & excl),
                        ("rows both skipped and excluded (excluded.csv)", skipped & excl),
                        ("expected item x condition neither predicted nor in skips.csv nor in excluded.csv",
                         exp_set - have - skipped - excl),
                        ("predicted rows that are not expected item x condition of this run mode", have - exp_set),
                        ("skips.csv rows that are not expected item x condition", skipped - exp_set),
                        ("excluded.csv rows that are not expected item x condition", excl - exp_set),
                        ("items excluded (excluded.csv) in only some of their conditions",
                         {(i, c) for i in partial for c in conds_of_item[i] if (i, c) in excl})):
        for ds, prs in sorted(_by_dataset(pairs, ds_all).items(), key=lambda kv: str(kv[0])):
            failures.append((mk, ds, gate, len(prs), sorted(prs)[:3]))
    rep = {"rows": int(len(g)), "expected": int(len(exp_set)), "skipped": int(len(skipped)),
           "excluded_over_token_ceiling": int(len(excl & exp_set)),
           "excluded_items": int(len({i for i, _ in excl & exp_set})),
           "model_id": sorted(g["model_id"].unique().tolist()),
           "revision": sorted(g["revision"].astype(str).unique().tolist()),
           "precision": sorted(g["precision"].unique().tolist()), "per_condition": {}, "added_per_condition": {}}
    # gates per dataset x condition (SLAKE under per_condition, added datasets under added_per_condition), and the
    # two-proportion test of skips EN_EN vs ZH_ZH on SLAKE
    ds_of_item = dict(zip(exp["item_id"], exp["dataset"]))
    for (ds, cond), exp_dc in exp.groupby(["dataset", "condition"], sort=True):
        n_exp = int(len(exp_dc))
        n_skip = sum(1 for (i, c) in skipped if c == cond and ds_of_item.get(i) == ds)
        n_excl = sum(1 for (i, c) in excl if c == cond and ds_of_item.get(i) == ds)
        n_eff = n_exp - n_excl  # expected after the pre-registered exclusions (the skip share's denominator)
        gc = g[(g["condition"] == cond) & (g["dataset"] == ds)]
        if n_exp == 0:
            continue
        om = gc["outside_mass"].to_numpy(float)
        lm = gc["letter_mass"].to_numpy(float)
        alt = gc["alt_letter_mass"].to_numpy(float)
        alt = alt[~np.isnan(alt)]
        above = int(np.sum(om > settings["max_outside_mass"]))
        ties = int(np.sum(gc["n_tied"].to_numpy() > 1))
        pc = {"expected": n_exp, "excluded_over_token_ceiling": n_excl, "expected_after_exclusions": n_eff,
              "letter_mass_mean": float(lm.mean()) if len(lm) else None,
              "alt_spelling_mass_mean": float(alt.mean()) if len(alt) else None,
              "alt_spelling_rows": int(len(alt)),
              "rows": int(len(gc)), "skipped": n_skip, "skip_share": n_skip / n_eff if n_eff else None,
              "outside_mass_mean": float(om.mean()) if len(om) else None,
              "outside_mass_median": float(np.median(om)) if len(om) else None,
              "outside_mass_p95": float(np.quantile(om, 0.95)) if len(om) else None,
              "above_ceiling": above, "above_ceiling_share": above / len(gc) if len(gc) else None,
              "letter_mass_min": float(lm.min()) if len(lm) else None,
              "ties": ties, "tie_share": ties / len(gc) if len(gc) else None}
        if not blind:
            pc["top_token_not_letter"] = int(np.sum(gc["top_is_letter"].to_numpy() == 0))
        if ds == "slake":
            rep["per_condition"][cond] = pc
        else:
            rep["added_per_condition"][f"{ds}:{cond}"] = pc
        grp = f"{ds}:{cond}"
        if pc["skip_share"] is not None and pc["skip_share"] > settings["max_skip_share"]:
            failures.append((mk, ds, f"skip share {pc['skip_share']:.4f} in {grp} above "
                                     f"{settings['max_skip_share']}", n_skip, []))
        if len(gc) and pc["above_ceiling_share"] > settings["max_share_above_outside_mass"]:
            failures.append((mk, ds, f"share above outside-mass ceiling {pc['above_ceiling_share']:.4f} in {grp} "
                                     f"above {settings['max_share_above_outside_mass']}", above, []))
        if len(gc) and pc["letter_mass_min"] < settings["min_letter_mass"]:
            failures.append((mk, ds, f"letter mass {pc['letter_mass_min']:.3g} in {grp} below "
                                     f"{settings['min_letter_mass']}",
                             int(np.sum(lm < settings['min_letter_mass'])), []))
        if len(gc) and pc["tie_share"] > settings["max_tie_share"]:
            failures.append((mk, ds, f"tie share {pc['tie_share']:.4f} in {grp} above {settings['max_tie_share']}",
                             ties, []))
        # A4a: the frozen spelling must carry at least the mean mass of the other spelling (runner: checks.py
        # spelling_failures; letter mass over every row of the group, the other spelling over rows with a value)
        if pc["alt_spelling_mass_mean"] is not None and pc["letter_mass_mean"] is not None and \
                pc["alt_spelling_mass_mean"] > pc["letter_mass_mean"]:
            failures.append((mk, ds, f"A4a spelling: the other letter spelling carries more mass on average "
                                     f"({pc['alt_spelling_mass_mean']:.4g}) than the frozen one "
                                     f"({pc['letter_mass_mean']:.4g}) in {grp} over {len(gc)} rows",
                             int(len(gc)), []))
    if "EN_EN" in rep["per_condition"] and "ZH_ZH" in rep["per_condition"]:
        e, z = rep["per_condition"]["EN_EN"], rep["per_condition"]["ZH_ZH"]
        if e["expected_after_exclusions"] == 0 or z["expected_after_exclusions"] == 0:
            failures.append((mk, "slake", "no SLAKE EN_EN or ZH_ZH key left after the token-ceiling exclusions",
                             0, []))
        else:
            p_skip = _two_prop_p(e["skipped"], e["expected_after_exclusions"], z["skipped"],
                                 z["expected_after_exclusions"])
            rep["skip_balance_p_EN_EN_vs_ZH_ZH"] = p_skip
            if p_skip < settings["skip_balance_test_alpha"]:
                failures.append((mk, "slake", f"skip rates differ between EN_EN and ZH_ZH (two-proportion "
                                              f"p={p_skip:.4g})", e["skipped"] + z["skipped"], []))
        if not blind and e["outside_mass_mean"] is not None and z["outside_mass_mean"] is not None:
            rep["outside_mass_mean_EN_EN_minus_ZH_ZH"] = e["outside_mass_mean"] - z["outside_mass_mean"]
    return rep, failures


def _failure_records(fails) -> list:
    return [{"dataset": ds, "gate": gate, "count": int(cnt), "examples": [list(e) for e in ex]}
            for _, ds, gate, cnt, ex in fails]


def fp16_gates(rows, skips, excluded, items, settings, summary_problems, blind: bool = False) -> dict | str:
    """The instrument gates of the 16-bit control (fp16_control, MedGemma-4B in bf16, D4), decided as for the main
    runs (the runner's checks.evaluate decides the same on the same groups): completeness against every answerable
    SLAKE item in EN_EN and ZH_ZH (the runner's fp16_control task list) after excluded.csv, skip share, the binding
    skip-balance test, outside-mass share, letter-mass floor, tie share and A4a. A failure, or a run summary of an
    fp16_control folder that is not complete or has a stopping check failure, invalidates the 16-bit comparison
    only: the main results are not touched (decision of 2026-11-10, leftover finding of Phase 5 round 3)."""
    fp = rows[rows["run_mode"] == "fp16_control"]
    if len(fp) == 0 and not summary_problems:
        return "no fp16_control rows in the runs directory"
    ds_all = dict(zip(items["item_id"], items["dataset"]))
    ans = items[(items["dataset"] == "slake") & (items["kind"] == "answerable")]
    exp = pd.DataFrame([(i, c, "slake") for i in ans["item_id"] for c in FP16_CONDITIONS],
                       columns=["item_id", "condition", "dataset"])
    out = {}
    for mk, g in fp.groupby("model_key", sort=True):
        run_dirs = sorted(g["_run_dir"].unique())
        skipped = _skip_keys(skips, run_dirs, mk, "fp16_control")
        excl = _keys_of(excluded, run_dirs, mk, "fp16_control")
        rep, fails = _run_gates(g, mk, exp, skipped, excl, ds_all, settings, blind=blind)
        rep["run_dirs"] = run_dirs
        sp = {rd: summary_problems[rd] for rd in run_dirs if rd in summary_problems}
        out[mk] = {"gates": rep, "failures": _failure_records(fails), "run_summary_problems": sp,
                   "valid": not fails and not sp}
    # an fp16_control folder whose summary is not valid but whose rows were all left out cannot occur (the folder is
    # found through its rows); every summary problem belongs to one of the models above
    orphan = sorted(set(summary_problems) - {rd for v in out.values() for rd in v["gates"]["run_dirs"]})
    if orphan:
        raise RuntimeError(f"fp16_control run-summary problems for folders without fp16 rows: {orphan}")
    return out


def pilot_gate(rows, skips, excluded, items, settings, run_summaries=None) -> tuple[dict, dict]:
    """The pilot decline-rate gate (design_v1.tex: two models, decline rate in [0.20, 0.95], else the study stops),
    on the item set of orchestrator decision D14 (2026-11-10, read from the config as settings["pilot_rule"]): ALL
    masked twins of the item file (main set, silhouette_cue and flagged), EN_EN and ZH_ZH pooled, because the pilot
    checks that the decline option works, not a hypothesis. Each pilot model's rows, pilot skips and pilot
    excluded.csv keys must cover every masked twin in both conditions; rows of other items or other conditions, a
    missing key or a rate outside the range raise. Returns (per model, the rule with the item-set counts).

    D17 (user decision, 2026-11-11): a rate outside the range is accepted only when run_summaries (loading.
    load_run_summaries) holds the model's single pilot run folder and pilot_gates.accept_failed_pilot accepts it
    (the runner's pilot_gate_acceptance on that summary.json, accepted by D17, and this function's own pooled recount
    equal to D17 gate_values_at_decision). The model's entry then keeps its pooled rate with gate_status 'failed',
    accepted_by ['D17'] and the acceptance record; a passing model has gate_status 'passed'.

    Coverage (fix of 2026-11-13, pilot_gates.pilot_coverage_failures): every model of study_config.json pilot_models
    (D5) needs its pilot rows in exactly one run folder of the analysed runs, pilot rows of another model are refused,
    and a confirmed decision accepting a failed pilot gate (D17) needs that model's failed and accepted gate among
    them; leaving a pilot folder out of --runs therefore stops the analysis instead of skipping the pilot gate."""
    pil, rule_out, pfail = pilot_gate_review(rows, skips, excluded, items, settings, run_summaries)
    if pfail:
        raise RuntimeError(f"pilot gate failed (design: the study stops): {pfail}")
    return pil, rule_out


def pilot_gate_review(rows, skips, excluded, items, settings, run_summaries=None,
                      blind: bool = False) -> tuple[dict, dict, list]:
    """pilot_gate with its failures collected instead of raised: (per model, rule, failures). blind=True
    (--validate-only): only the pooled rate (the gate value) is computed, no per-condition or per-subset rate."""
    rule = settings.get("pilot_rule")
    if not isinstance(rule, dict) or rule.get("id") != "D14":
        raise ValueError(f"settings carry no pilot rule D14 (config.read_pilot_rule): {rule!r}")
    lo, hi = settings["pilot_decline_range"]
    sl_un = items[(items["dataset"] == "slake") & (items["kind"] == "unanswerable")]
    subset_of = {r.item_id: ("main_set" if r.in_main_set else "silhouette_cue" if r.silhouette_cue else "flagged")
                 for r in sl_un.itertuples(index=False)}
    by_subset = {s: sum(1 for v in subset_of.values() if v == s) for s in ("main_set", "silhouette_cue", "flagged")}
    exp = {(i, c) for i in subset_of for c in PILOT_CONDITIONS}
    rule_out = {**{k: rule.get(k) for k in ("id", "status", "date", "source", "item_set")},
                "n_masked_twins": len(subset_of), "masked_twins_by_subset": by_subset,
                "conditions": list(PILOT_CONDITIONS), "expected_keys_per_model": len(exp),
                "range": [lo, hi]}
    pilot = rows[rows["run_mode"] == "pilot"]
    pil, pfail = {}, []
    for mk, g in pilot.groupby("model_key", sort=True):
        run_dirs = sorted(g["_run_dir"].unique())
        have = set(zip(g["item_id"], g["condition"]))
        sk = _skip_keys(skips, run_dirs, mk, "pilot")
        ex = _keys_of(excluded, run_dirs, mk, "pilot")
        not_twin = sorted({i for i, _ in have if i not in subset_of})
        bad_cond = sorted({k for k in have if k[1] not in PILOT_CONDITIONS})
        missing = sorted(exp - have - sk - ex)
        if not_twin:
            pfail.append((mk, f"pilot rows of {len(not_twin)} items that are not masked SLAKE twins, e.g. "
                              f"{not_twin[:3]}"))
        if bad_cond:
            pfail.append((mk, f"{len(bad_cond)} pilot rows in conditions other than {PILOT_CONDITIONS}, e.g. "
                              f"{bad_cond[:3]}"))
        if missing:
            miss_sub = {s: sum(1 for i, _ in missing if subset_of[i] == s) for s in by_subset}
            pfail.append((mk, f"D14: the pilot does not cover all {len(subset_of)} masked twins in EN_EN and ZH_ZH: "
                              f"{len(missing)} keys neither predicted, skipped nor excluded (by subset {miss_sub}), "
                              f"e.g. {missing[:3]}"))
        un = g[g["item_id"].isin(list(subset_of)) & g["condition"].isin(list(PILOT_CONDITIONS))]
        if len(un) == 0:
            pfail.append((mk, "pilot rows hold no masked twin in EN_EN or ZH_ZH"))
            continue
        counted = recount(un)
        rate = counted["decline_rate"]
        pil[mk] = {"n_rows": int(len(un)), "n_items": int(un["item_id"].nunique()), "decline_rate": rate,
                   "n_declined": counted["n_declined"],
                   "skipped_keys": int(len(sk)), "excluded_keys": int(len(ex)),
                   "item_set": "all masked twins (D14)", "gate_status": "passed", "accepted_by": [],
                   "run_dirs": run_dirs}
        if not blind:
            # descriptions beside the gate (never in the blind --validate-only mode: per-condition and per-subset
            # decline rates are not gate values)
            sub = un.assign(_subset=un["item_id"].map(subset_of))
            pil[mk]["per_condition"] = {c: float(x["declined"].mean()) for c, x in un.groupby("condition")}
            pil[mk]["per_subset_descriptive"] = {s: {"items": int(x["item_id"].nunique()), "rows": int(len(x)),
                                                     "decline_rate": float(x["declined"].mean())}
                                                 for s, x in sub.groupby("_subset", sort=True)}
        if not (lo <= rate <= hi):
            pil[mk]["gate_status"] = "failed"
            line = (f"pilot decline rate {rate:.3f} outside [{lo}, {hi}] (EN_EN and ZH_ZH pooled over {len(un)} rows "
                    f"of all {len(subset_of)} masked twins, D14)")
            if run_summaries is None:
                pfail.append((mk, line + "; no run summaries given, so no acceptance (D17) can be checked"))
            elif len(run_dirs) != 1:
                pfail.append((mk, line + f"; the pilot rows lie in {len(run_dirs)} run folders {run_dirs}, D17 "
                                         f"accepts one pilot run folder's summary.json"))
            else:
                acc = accept_failed_pilot(run_summaries.get(run_dirs[0]), settings, counted, where=run_dirs[0])
                if acc["accepted"]:
                    pil[mk]["accepted_by"] = list(acc["accepted_by"])
                    pil[mk]["acceptance"] = brief(acc)
                else:
                    pfail.append((mk, line + f"; not accepted under D17: {'; '.join(acc['not_accepted_because'])}"))
    # D5 and D17 coverage (fix of 2026-11-13): every pilot model has its one pilot run folder among the analysed runs
    # and a confirmed decision that accepts a failed pilot gate has its evidence among them; a model that already
    # failed above is not listed twice
    dirs_by_model = {mk: sorted(g["_run_dir"].unique()) for mk, g in pilot.groupby("model_key", sort=True)}
    failed = {m for m, _ in pfail}
    pfail.extend((m, t) for m, t in pilot_coverage_failures(pil, dirs_by_model, settings) if m not in failed)
    rule_out["pilot_models"] = settings.get("pilot_models")
    return pil, rule_out, pfail


def instrument_gates(rows: pd.DataFrame, skips: pd.DataFrame, items: pd.DataFrame, settings: dict,
                     excluded: pd.DataFrame | None = None, run_summaries: dict | None = None,
                     collect: bool = False, blind: bool = False) -> dict:
    """Completeness against the item file, skip balance, outside mass, letter mass and tie gates per model.

    A failure on SLAKE (or one that cannot be tied to an added dataset) raises: that run is invalid and the
    hypotheses, which are tested on SLAKE only, cannot be analysed. A failure on an added dataset makes that model's
    run on that dataset invalid: it is recorded under "added_invalid" (model -> dataset -> failures), left out of
    the added-dataset results and named in the report, and the SLAKE analysis goes on (the added datasets are
    secondary descriptions without tests; design_v1.tex, Added datasets; user decision D7 of 2026-11-09). Returns
    the instrument report.

    excluded: the runs' excluded.csv rows (loading.read_excluded): keys left out before the run by the pre-registered
    token ceiling. They complete the expected set like predicted rows (they are pre-registered exclusions, not
    missing rows) and are counted per model x dataset x condition; as in the runner (vqa_runner/checks.py) the
    skip share and the skip-balance test use the expected count after these exclusions. A missing key that is in
    none of raw_predictions.csv, skips.csv and excluded.csv still makes the run invalid.

    A4a spelling (SPEC 6, decided as in the runner's checks.spelling_failures): per model x dataset x condition of
    the main rows, the mean alt_letter_mass (rows with a value; empty = no other spelling) must not exceed the mean
    letter_mass of the group. A SLAKE failure raises; an added-dataset failure goes to added_invalid (D7).

    run_summaries (loading.load_run_summaries): the runner's summary.json of each run folder, checked by
    check_run_summaries (status complete, no stopping check failure, else this raises); its dropped_model_datasets
    (D7) are merged into added_invalid. run_analysis always passes them; without them the report says so.

    fp16_control (since 2026-11-10): the same gates are decided on the 16-bit control (fp16_gates); a failure, or
    an fp16_control folder whose summary is not valid, invalidates the 16-bit comparison only (report key
    "fp16_control", "valid" per model), never the main results.

    Pilot (orchestrator decision D14, read from the config as settings["pilot_rule"]): the decline-rate gate uses
    all masked twins of the item file (main set, silhouette_cue and flagged) in EN_EN and ZH_ZH pooled; every pilot
    model's rows (with its pilot skips and excluded.csv keys) must cover all of them, else the pilot gate fails. A
    failed pilot gate is accepted only under D17 (pilot_gate, with the run summaries).

    collect=True (the blind --validate-only mode, 2026-11-13): the gate failures, the run-summary problems, the
    token-ceiling check and the pilot gate's failures are listed under report["problems"] instead of raised (the
    same checks, the same messages; the caller exits non-zero when the list is not empty). Malformed input still
    raises. blind=True (also --validate-only): only gate values are computed (no per-condition or per-subset pilot
    decline rate, no EN_EN minus ZH_ZH outside-mass difference, no count of rows whose top token is not a letter).
    """
    report = {}
    collected = []
    main = rows[rows["run_mode"] == "main"]
    if len(main) == 0:
        raise RuntimeError("no rows with run_mode == 'main'")
    if "alt_letter_mass" not in main.columns:
        raise ValueError("the main rows lack alt_letter_mass (SPEC 5.1, contract v2): the A4a spelling gate cannot "
                         "be decided")
    if main["alt_letter_mass"].dtype.kind != "f":
        raise ValueError(f"alt_letter_mass must be parsed to float (loading.parse_alt_letter_mass), got dtype "
                         f"{main['alt_letter_mass'].dtype}")
    provenance = None
    if run_summaries is not None:
        rv = review_run_summaries(run_summaries, rows, settings, fp16_separate=True, item_files=item_files_of(items))
        if rv["problems"]:
            msg = (f"run summaries (summary.json) show runs that are not valid for the analysis (run folder, "
                   f"problem): {rv['problems']}")
            if not collect:
                raise RuntimeError(msg)
            collected.append(msg)
        summary_report, summary_dropped, fp16_summary_problems = rv["report"], rv["dropped"], rv["fp16_problems"]
        provenance = rv["provenance"]
    else:
        summary_report, summary_dropped, fp16_summary_problems = None, {}, {}
    excl_cols = ["item_id", "condition", "reason", "n_input_tokens", "ceiling", "run_mode", "model_key", "_run_dir"]
    if excluded is None:
        excluded = pd.DataFrame(columns=excl_cols)
    missing_cols = [c for c in excl_cols if c not in excluded.columns]
    if len(excluded) and missing_cols:
        raise ValueError(f"excluded keys lack the columns {missing_cols} (loading.read_excluded adds them); columns "
                         f"present: {list(excluded.columns)}")
    try:
        ceiling_check = check_excluded_ceiling(excluded, settings)
    except ValueError as e:
        if not collect:
            raise
        collected.append(str(e))
        ceiling_check = {"checked": True, "failed": str(e)}
    expected = items[["item_id", "conditions_list", "dataset"]].explode("conditions_list").rename(
        columns={"conditions_list": "condition"})
    ds_all = dict(zip(items["item_id"], items["dataset"]))
    skips, skips_inferred = _skips_with_run_mode(skips, rows)
    failures = []      # (model, dataset or None, gate, count, examples)
    for mk, g in main.groupby("model_key", sort=True):
        run_dirs = sorted(g["_run_dir"].unique())
        skipped = _skip_keys(skips, run_dirs, mk, "main")
        excl = _keys_of(excluded, run_dirs, mk, "main")
        # a dataset whose every item was excluded (or skipped) has no predicted row but is still part of the run
        datasets_run = sorted(set(g["dataset"]) | {ds_all[i] for i, _ in skipped | excl if i in ds_all})
        exp = expected[expected["dataset"].isin(datasets_run)]
        rep, fails = _run_gates(g, mk, exp, skipped, excl, ds_all, settings, blind=blind)
        rep["rows_main"] = rep.pop("rows")
        rep["datasets"] = datasets_run
        failures.extend(fails)
        report[mk] = rep
    # the 16-bit control: the same gates; a failure invalidates the 16-bit comparison only (never raises here)
    fp16 = fp16_gates(rows, skips, excluded, items, settings, fp16_summary_problems, blind=blind)
    hard = [f for f in failures if f[1] in ("slake", None)]
    if hard:
        msg = (f"instrument gates failed, the run is invalid and is not analysed "
               f"(model, dataset, gate, count, examples): {hard}")
        if not collect:
            raise RuntimeError(msg)
        collected.append(msg)
        failures = [f for f in failures if f[1] not in ("slake", None)]
    added_invalid = {}
    for mk, ds, gate, cnt, ex in failures:
        added_invalid.setdefault(mk, {}).setdefault(ds, []).append({"gate": gate, "count": int(cnt),
                                                                     "examples": [list(e) for e in ex]})
    # D7 drops the runner recorded in summary.json (the same rule, decided on the run's own groups)
    for mk, per in summary_dropped.items():
        for ds, fails in per.items():
            for f in fails:
                added_invalid.setdefault(mk, {}).setdefault(ds, []).append(
                    {"gate": f"runner summary.json dropped_model_datasets: {f}", "count": 0, "examples": []})
    # pilot decline-rate gate (two models), when pilot rows are present; item set by orchestrator decision D14; a
    # failed gate is accepted only under D17 with the run summaries (pilot_gate)
    pil, pilot_rule, pfail = pilot_gate_review(rows, skips, excluded, items, settings, run_summaries, blind=blind)
    if pfail:
        msg = f"pilot gate failed (design: the study stops): {pfail}"
        if not collect:
            raise RuntimeError(msg)
        collected.append(msg)
    other = {m: int((rows["run_mode"] == m).sum()) for m in ("pilot", "fp16_control", "repro", "stateless_check")}
    out = {"models": report, "pilot": pil if pil else "no pilot rows found in the runs directory",
           "pilot_rule": pilot_rule,
           "run_provenance": (provenance if provenance is not None else
                              "not given: the runs' run_config.json were not checked (a direct call)"),
           "fp16_control": fp16,
           "fp16_control_rule": "the gates of the main runs (completeness against every answerable SLAKE item in "
                                "EN_EN and ZH_ZH after excluded.csv, skip share, skip-balance test, outside-mass "
                                "share, letter-mass floor, tie share, A4a) decided on the fp16_control rows; a "
                                "failure or an invalid fp16_control run summary invalidates the 16-bit comparison "
                                "only, never the main results (2026-11-10)",
           "skips_run_mode_inferred": {rd: {"run_mode": m, "model_key": k, "rows": n}
                                       for rd, (m, k, n) in skips_inferred.items()},
           "rows_by_run_mode": {"main": int(len(main)), **other},
           "added_invalid": added_invalid,
           "added_invalid_rule": "a gate failure on an added dataset makes that model's run on that dataset invalid: "
                                 "it is left out of the added-dataset results; SLAKE gate failures stop the analysis "
                                 "(user decision D7, 2026-11-09). The gates include A4a (alt_letter_mass); the "
                                 "runner's own D7 drops (summary.json dropped_model_datasets) are merged in",
           "a4a_spelling_rule": "per model x dataset x condition of the main rows: mean alt_letter_mass (rows with a "
                                "value) must not exceed the mean letter_mass, as in the runner "
                                "(vqa_runner/checks.py spelling_failures); per-group means under per_condition "
                                "and added_per_condition",
           "run_summaries": (summary_report if summary_report is not None else
                             "not given: the runs' summary.json were not checked (a direct call; run_analysis.py "
                             "always passes them)"),
           "excluded_over_token_ceiling": {**excluded_counts(excluded, items), "ceiling_check": ceiling_check},
           "excluded_rule": "keys in excluded.csv (left out before the run by the pre-registered token ceiling, in "
                            "all conditions of the item) are pre-registered exclusions, not missing rows: they do "
                            "not make a run invalid and the skip share uses the expected count after them; a key "
                            "missing from raw_predictions.csv, skips.csv and excluded.csv makes the run invalid"}
    if collect:
        out["problems"] = collected
    return out
