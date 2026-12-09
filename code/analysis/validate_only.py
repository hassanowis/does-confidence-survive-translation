"""Blind validation of the runs (run_analysis.py --validate-only, 2026-11-13).

Runs, on the given run folders, everything the analysis checks before any statistic: loading (top-level files of
each folder only), the row checks, every run-summary check (status, stopping failures with the D17 pilot acceptance,
the D16 instruction line, the run provenance with the item files), the instrument gates (completeness, skip share and
skip-balance test, outside-mass share, letter-mass floor, ties, A4a), the fp16_control gates, the pilot gate with the
D5 coverage and the D17 acceptance, and the prep gate (D12). It writes ONLY validation_report.json and
validation_report.md into --out, holding gate values and no hypothesis quantity. Both are built and checked before
either file is written (enforce_whitelist, forbidden_text): every key of the JSON must be in ALLOWED_KEYS, or be a
name of a known kind under a NAME_PARENTS key (a run folder present, a model of the config or the runs, a decision
id, a dataset:condition group of the item files, a run mode, an analysed item file, a runner version), with the leaf
type LEAF_TYPES fixes for the count-only maps; no key may match FORBIDDEN_KEY and no line of any text (JSON string or
Markdown) may name a hypothesis quantity (forbidden_text). The pilot gate's per-condition and per-subset decline
rates are left out; only the pooled rate per pilot model (a gate value) with its status is shown. The row checks
recompute each row's correct, declined and confidence for consistency only; none of them is summarised or shown.

Result and exit code: 'passed' (0) when every gate is passed or accepted; 'passed with design-handled failures' (2)
when nothing stops the analysis but a failure is one the design confines (an invalid fp16_control run invalidates the
16-bit comparison only; an added-dataset gate failure or a runner D7 drop leaves that model x dataset out), each
listed under design_handled_failures; 'failed' (1) with every problem listed (the same messages the full analysis
raises) otherwise.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from .config import CONDITIONS, load_study_config
from .loading import RUN_MODES, load_items, load_run_summaries, load_runs
from .prep_gates import read_prep_gates, sha256_file
from .provenance import provenance_note
from .validate import SYNTHETIC_LAYOUT, check_rows, instrument_gates

REPORT_JSON = "validation_report.json"
REPORT_MD = "validation_report.md"
READ_FILES = ("raw_predictions.csv", "skips.csv", "excluded.csv", "summary.json", "run_config.json")
RESULT_PASSED = "passed"
RESULT_DESIGN = "passed with design-handled failures"
RESULT_FAILED = "failed"

ALLOWED_KEYS = {
    # report frame
    "mode", "result", "exit_code", "problems", "design_handled_failures", "inputs", "runs_dir", "item_files", "file",
    "sha256", "rows", "models_requested", "models_left_out", "config", "study_config_before_d17", "applicable", "why",
    "serialiser", "removed", "user_decisions", "config_changes_index", "bundle_content_id", "instruction_line",
    "line", "sha1", "decision", "decisions", "id", "status", "date", "prep_gate", "build", "build_reason",
    "cleared_for_main_run", "cleared_by", "prep_summary", "prep_summary_sha256", "slake_item_file",
    "slake_item_file_sha256", "gates", "gate", "values", "count", "count_buildable", "count_buildable_at_decision",
    "count_strict_image_subset", "threshold", "accepted_by", "accepted",
    # run folders and provenance
    "run_folders", "run_mode", "model_key", "checks_decided", "check_failures_stopping", "dropped_model_datasets",
    "prompt_instruction_line", "prompt_instruction_line_sha1", "prompt_instruction_line_decision", "runner_version",
    "bundle_content_ids", "study_config_sha256", "study_config_rule", "session_hours", "n_sessions", "summary_sha256",
    "run_config_sha256", "folder_name_expected", "item_files_rule", "raw_rows", "raw_sha1", "skips_rows",
    "excluded_rows", "files_read", "files_not_read", "pilot_gate_failed_and_accepted", "failure", "evidence",
    "summary_file", "recount", "decline_rate_pooled", "n_declined", "range", "item_files_sha256",
    "expected_run_folders", "present", "not_run_yet", "other_folders", "rule", "runner_versions",
    "runner_version_note", "note", "rows_by_run_mode", "skips_run_mode_inferred", "pilot_models",
    # instrument gates (values of the gates only)
    "instrument_gates", "rows_main", "expected", "skipped", "excluded_over_token_ceiling", "excluded_items",
    "model_id", "revision", "precision", "datasets", "groups", "expected_after_exclusions", "skip_share",
    "outside_mass_mean", "outside_mass_p95", "above_ceiling", "above_ceiling_share", "letter_mass_min", "ties",
    "tie_share", "a4a", "letter_mass_mean", "alt_spelling_mass_mean", "alt_spelling_rows",
    "skip_balance_p_EN_EN_vs_ZH_ZH", "gate_failures", "fp16_control", "valid", "run_dirs", "run_summary_problems",
    "added_invalid", "pilot_gate", "pilot_rule", "n_rows", "n_items", "gate_status", "skipped_keys", "excluded_keys",
    "acceptance", "n_masked_twins", "masked_twins_by_subset", "main_set", "silhouette_cue", "flagged", "conditions",
    "expected_keys_per_model", "item_set", "total_keys", "total_items", "by_run_mode", "keys", "items",
    "by_dataset_condition", "max_input_tokens", "ceiling", "ceiling_check", "checked", "ceilings_seen", "failed",
}
# keys whose children are names, one kind per level: the names must be known (enforce_whitelist's names argument)
NAME_PARENTS = {"run_folders": ("folder",), "instrument_gates": ("model",), "groups": ("group",),
                "fp16_control": ("model",), "pilot_gate": ("model",), "decisions": ("decision",),
                "by_run_mode": ("run_mode", "model"), "by_dataset_condition": ("dataset", "condition"),
                "added_invalid": ("model", "dataset"), "runner_versions": ("version",),
                "item_files_sha256": ("item_file",), "skips_run_mode_inferred": ("folder",),
                "rows_by_run_mode": ("run_mode",), "run_summary_problems": ("folder",)}
SHA256 = re.compile(r"^[0-9a-f]{64}$")
# the value under the last name level of a count-only, hash or list map
LEAF_TYPES = {"by_dataset_condition": "int", "rows_by_run_mode": "int", "item_files_sha256": "sha256",
              "runner_versions": "folders", "skips_run_mode_inferred": "inferred", "run_summary_problems": "texts"}
NAME_KEY = re.compile(r"^[A-Za-z0-9_.:\-]+$")
FORBIDDEN_KEY = re.compile(r"accura|correct|confid|(^|_)ece($|_)|auroc|brier|coverage|risk|per_condition|per_subset|"
                           r"per_group|minus|diff|gap|mean_d($|_)|refus|top_token", re.I)
FORBIDDEN_TEXT = re.compile(r"\b(accuracy|auroc|brier|ece|mean_confidence|confidence|overconfidence|(in)?correct\w*|"
                            r"per_condition|per_subset|per_group|risk|coverage|calibration|minus|differences?)\b",
                            re.I)
# a decline rate in a text is a gate value only when the same line says it is the pooled one
DECLINE_RATE_TEXT = re.compile(r"\bdecline rates?\b", re.I)
# the names of two row-consistency checks (validate.check_rows): a check, never a value
ROW_CHECK_NAMES = ("confidence != p of chosen", "correct != (chosen == gold_letter)")


def forbidden_text(s: str) -> str | None:
    """The first word of a line of s that names a hypothesis quantity, or None. A decline rate is allowed only on a
    line that says 'pooled' (the pilot gate value); the names of the row-consistency checks are allowed."""
    for line in str(s).splitlines() or [str(s)]:
        t = line
        for ph in ROW_CHECK_NAMES:
            t = t.replace(ph, "")
        m = FORBIDDEN_TEXT.search(t)
        if m:
            return m.group(0)
        m = DECLINE_RATE_TEXT.search(t)
        if m and "pooled" not in t.lower():
            return m.group(0)
    return None


def _leaf_ok(kind: str, v, names: dict) -> bool:
    if kind == "int":
        return isinstance(v, int) and not isinstance(v, bool)
    if kind == "sha256":
        return isinstance(v, str) and bool(SHA256.match(v))
    if kind == "folders":
        return isinstance(v, list) and all(isinstance(x, str) and x in names.get("folder", ()) for x in v)
    if kind == "inferred":
        return (isinstance(v, dict) and set(v) == {"run_mode", "model_key", "rows"}
                and v["run_mode"] in names.get("run_mode", ()) and v["model_key"] in set(names.get("model", ())) | {""}
                and isinstance(v["rows"], int) and not isinstance(v["rows"], bool))
    if kind == "texts":
        return isinstance(v, list) and all(isinstance(x, str) for x in v)
    return False


def enforce_whitelist(obj, names: dict | None = None) -> None:
    """Raise ValueError (with every offending path) unless every key is allowed, or is a known name of its kind under
    a NAME_PARENTS key with the leaf type LEAF_TYPES fixes, and no key or text line names a hypothesis quantity.
    names: {kind: set of known names} for the kinds of NAME_PARENTS (folder, model, group, decision, run_mode,
    dataset, condition, version, item_file); a kind without a set accepts no name."""
    names = names or {}
    bad = []

    def walk(o, p, kinds, parent):
        if isinstance(o, dict):
            for k, v in o.items():
                k = str(k)
                q = f"{p}.{k}" if p else k
                if kinds:
                    if not NAME_KEY.match(k) or FORBIDDEN_KEY.search(k) or k not in names.get(kinds[0], ()):
                        bad.append((q, f"not a known {kinds[0]} name"))
                    if len(kinds) == 1 and parent in LEAF_TYPES:
                        if not _leaf_ok(LEAF_TYPES[parent], v, names):
                            bad.append((q, f"value {v!r:.80} is not of the type {LEAF_TYPES[parent]} of {parent}"))
                        walk(v, q, (), None)
                        continue
                    walk(v, q, kinds[1:], parent)
                    continue
                if k not in ALLOWED_KEYS or FORBIDDEN_KEY.search(k):
                    bad.append((q, "key not in the whitelist"))
                walk(v, q, NAME_PARENTS.get(k, ()), k)
        elif isinstance(o, list):
            for i, v in enumerate(o):
                walk(v, f"{p}[{i}]", (), None)
        elif isinstance(o, str) and forbidden_text(o):
            bad.append((p, f"text names a hypothesis quantity: {forbidden_text(o)!r}"))

    walk(obj, "", (), None)
    if bad:
        raise ValueError(f"the validate-only report would hold {len(bad)} key(s) or text(s) outside the blind "
                         f"whitelist, e.g. {bad[:10]}")


def report_names(settings: dict, items, raw, present: list, summaries: dict, provs: dict) -> dict:
    """The known names the report may use as keys (enforce_whitelist): run folders present, models of the config,
    the runs and D5, decision ids, datasets, conditions and dataset:condition groups of the item files, run modes,
    analysed item files and those the summaries name, runner versions of the run configs."""
    conds = set(CONDITIONS)
    groups = {f"slake:{c}" for c in CONDITIONS}
    for ds, cl in zip(items["dataset"], items["conditions_list"]):
        for c in cl:
            conds.add(c)
            groups.add(f"{ds}:{c}")
    models = set(settings.get("max_input_tokens") or {}) | set(raw["model_key"].unique()) \
        | set(settings.get("pilot_models") or [])
    files = {Path(p).name for p in items["_source_file"].unique()}
    for s in summaries.values():
        if isinstance(s.get("item_files_sha256"), dict):
            files |= {n for n in s["item_files_sha256"] if isinstance(n, str) and n.endswith(".csv")}
    return {"folder": set(present), "model": {str(m) for m in models}, "decision": set(settings["decisions"]),
            "dataset": set(items["dataset"].unique()), "condition": conds, "group": groups,
            "run_mode": set(RUN_MODES) | {f"{m}_excluded_keys" for m in RUN_MODES},
            "item_file": files, "version": {str(r.get("runner_version")) for r in provs.values()}}


# ------------------------------------------------------------------------------------------------ projections
GROUP_KEYS = ("expected", "excluded_over_token_ceiling", "expected_after_exclusions", "rows", "skipped", "skip_share",
              "outside_mass_mean", "outside_mass_p95", "above_ceiling", "above_ceiling_share", "letter_mass_min",
              "ties", "tie_share")


def _groups(rep: dict) -> dict:
    out = {}
    for name, block, prefix in (("per_condition", rep.get("per_condition") or {}, "slake:"),
                                ("added_per_condition", rep.get("added_per_condition") or {}, "")):
        for g, pc in block.items():
            out[f"{prefix}{g}"] = {**{k: pc.get(k) for k in GROUP_KEYS},
                                   "a4a": {k: pc.get(k) for k in ("letter_mass_mean", "alt_spelling_mass_mean",
                                                                  "alt_spelling_rows")}}
    return out


def _gates(rep: dict) -> dict:
    keep = ("rows_main", "rows", "expected", "skipped", "excluded_over_token_ceiling", "excluded_items", "model_id",
            "revision", "precision", "datasets", "run_dirs", "skip_balance_p_EN_EN_vs_ZH_ZH")
    return {**{k: rep[k] for k in keep if k in rep}, "groups": _groups(rep)}


def _values(v: dict | None) -> dict | None:
    if not isinstance(v, dict):
        return None
    out = {k: v.get(k) for k in ("model_key", "rows", "n_declined", "range", "summary_sha256", "bundle_content_id",
                                 "item_files_sha256") if k in v}
    if "decline_rate" in v:
        out["decline_rate_pooled"] = v["decline_rate"]
    return out


def _acceptance(a: dict | None) -> dict | None:
    if not isinstance(a, dict):
        return None
    return {"gate": a.get("gate"), "model_key": a.get("model_key"), "status": a.get("status"),
            "values": _values(a.get("values")), "failure": a.get("failure"), "accepted_by": a.get("accepted_by"),
            "decisions": {i: {"id": d.get("id"), "status": d.get("status"), "date": d.get("date")}
                          for i, d in (a.get("decisions") or {}).items()},
            "evidence": a.get("evidence"), "summary_sha256": a.get("summary_sha256"),
            "recount": _values(a.get("recount"))}


def _pilot(pil) -> dict | str:
    if not isinstance(pil, dict):
        return str(pil)
    return {mk: {"n_rows": v["n_rows"], "n_items": v["n_items"], "n_declined": v.get("n_declined"),
                 "decline_rate_pooled": v["decline_rate"], "gate_status": v.get("gate_status"),
                 "accepted_by": v.get("accepted_by"), "skipped_keys": v["skipped_keys"],
                 "excluded_keys": v["excluded_keys"], "run_dirs": v.get("run_dirs"),
                 "acceptance": _acceptance(v.get("acceptance"))} for mk, v in pil.items()}


def _fp16(fp) -> dict | str:
    if not isinstance(fp, dict):
        return "not run yet" if "no fp16_control rows" in str(fp) else str(fp)
    return {mk: {"valid": v["valid"], "gates": _gates(v["gates"]),
                 "gate_failures": [f"{f['dataset']}: {f['gate']} ({f['count']})" for f in v["failures"]],
                 "run_summary_problems": {rd: [str(x) for x in ps] for rd, ps in v["run_summary_problems"].items()}}
            for mk, v in fp.items()}


def _expected_folders(settings: dict, present: list, main_models: list) -> dict:
    """The run folders the design plans (SPEC 5.3), those present and those not run yet."""
    raw = settings.get("_study_config") or {}
    mit = settings.get("max_input_tokens")
    models = sorted(mit) if isinstance(mit, dict) else sorted(main_models)
    d4 = next((d for d in raw.get("user_decisions") or [] if isinstance(d, dict) and d.get("id") == "D4"), None)
    fp16 = (d4.get("values") or {}).get("model_key") if isinstance(d4, dict) and isinstance(d4.get("values"), dict) \
        else None
    want = [m for m in models] + [f"{m}_added" for m in models]
    want += [f"{m}_pilot" for m in (settings.get("pilot_models") or [])]
    if fp16:
        want.append(f"{fp16}_fp16_control")
    return {"present": sorted(present), "not_run_yet": sorted(set(want) - set(present)),
            "other_folders": sorted(set(present) - set(want)),
            "rule": "SPEC 5.3: <model_key> (main), <model_key>_added, <model_key>_pilot for the D5 pilot models, "
                    "<model_key>_fp16_control for the D4 model; study models from study_config.json max_input_tokens "
                    "(D3)"}


def _folder_files(runs_dir: Path, rd: str) -> tuple[list, list]:
    names = sorted(p.name + ("/" if p.is_dir() else "") for p in (runs_dir / rd).iterdir())
    read = [n for n in names if n in READ_FILES]
    return read, [n for n in names if n not in READ_FILES]


def run_validate_only(args) -> dict:
    """The blind validation; returns the report (with result, exit_code, problems and design_handled_failures) after
    writing it. Both files are built and checked (whitelist, text rule) before either is written."""
    from .run_analysis import reduce_to_models, sanitize

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    problems, design = [], []
    rep = {"mode": "validate-only (blind): gate values only; no statistic of any hypothesis is computed or shown",
           "result": None, "exit_code": None, "problems": problems, "design_handled_failures": design}
    settings = load_study_config(args.config)
    # synthetic development folders may hold several run modes (summary.json run_modes); real folders hold one
    settings[SYNTHETIC_LAYOUT] = bool(getattr(args, "synthetic", False))
    items = load_items(args.items)
    rep["inputs"] = {"runs_dir": str(args.runs), "models_requested": list(args.models) if args.models else None,
                     "item_files": [{"file": str(p), "sha256": sha256_file(p)} for p in args.items],
                     "config": {"file": str(args.config), "sha256": settings["config_sha256"]}}
    pre = settings["config_provenance"]["pre_d17"]
    rep["study_config_before_d17"] = {k: pre.get(k) for k in ("applicable", "why", "sha256", "bundle_content_id",
                                                              "serialiser", "removed") if k in pre}
    rep["instruction_line"] = {k: settings["instruction_line"][k] for k in ("line", "sha1", "decision")}
    rep["decisions"] = {i: {"id": i, "status": d.get("status"), "date": d.get("date")}
                        for i, d in sorted(settings["decisions"].items(), key=lambda kv: int(kv[0][1:]))}
    # prep gate (D12)
    slake_files = sorted(items.loc[items["dataset"] == "slake", "_source_file"].unique())
    if args.prep_summary is None:
        problems.append("--prep-summary (data/slake/derived/summary.json) is required: the prep gate (D12) is part "
                        "of the validation")
    elif len(slake_files) != 1:
        problems.append(f"the prep summary belongs to one SLAKE item file; the item files hold SLAKE items from "
                        f"{slake_files}")
    else:
        pg = read_prep_gates(args.prep_summary, slake_files[0], settings)
        rep["prep_gate"] = {k: pg[k] for k in ("build", "build_reason", "cleared_for_main_run", "cleared_by",
                                               "prep_summary", "prep_summary_sha256", "slake_item_file",
                                               "slake_item_file_sha256")}
        rep["prep_gate"]["gates"] = [{"gate": g["gate"], "status": g["status"], "values": g["values"],
                                      "accepted_by": g["accepted_by"], "accepted": g["accepted"],
                                      "problems": g["problems"]} for g in pg["failed_gates"]]
        if pg["build"] != "normal":
            problems.append(f"prep gate: development build ({pg['build_reason']})")
    # runs: top-level files only
    runs_dir = Path(args.runs)
    raw, skips, excluded, prov, other_modes = load_runs(runs_dir)
    summaries = load_run_summaries(runs_dir)
    raw_all = raw
    raw, skips, excluded, left_out = reduce_to_models(raw, skips, args.models, excluded)
    rep["inputs"]["models_left_out"] = sorted(left_out)
    present = sorted(Path(p["file"]).parent.name for p in prov)
    rep["expected_run_folders"] = _expected_folders(
        settings, present, raw.loc[raw["run_mode"] == "main", "model_key"].unique().tolist())
    rows, provs = None, {}
    try:
        rows = check_rows(raw, items)
    except (RuntimeError, ValueError) as e:
        problems.append(f"row checks: {e}")
    folders = {}
    for p in prov:
        rd = Path(p["file"]).parent.name
        read, not_read = _folder_files(runs_dir, rd)
        s = summaries.get(rd) or {}
        folders[rd] = {"run_mode": s.get("run_mode"), "model_key": s.get("model_key"), "status": s.get("status"),
                       "checks_decided": s.get("checks_decided"),
                       "check_failures_stopping": [str(x) for x in s.get("check_failures_stopping") or []],
                       "dropped_model_datasets": sorted(s.get("dropped_model_datasets") or {}),
                       "prompt_instruction_line": s.get("prompt_instruction_line"),
                       "prompt_instruction_line_sha1": s.get("prompt_instruction_line_sha1"),
                       "prompt_instruction_line_decision": s.get("prompt_instruction_line_decision"),
                       "raw_rows": p["rows"], "raw_sha1": p["sha1"], "skips_rows": p.get("skips_rows"),
                       "excluded_rows": p.get("excluded_rows"), "files_read": read, "files_not_read": not_read}
    if rows is not None:
        ins = instrument_gates(rows, skips, items, settings, excluded=excluded, run_summaries=summaries, collect=True,
                               blind=True)
        problems.extend(ins["problems"])
        provs = ins["run_provenance"] if isinstance(ins["run_provenance"], dict) else {}
        for rd, pr in provs.items():
            folders.setdefault(rd, {}).update({k: pr.get(k) for k in (
                "runner_version", "bundle_content_ids", "study_config_sha256", "study_config_rule", "session_hours",
                "n_sessions", "summary_sha256", "run_config_sha256", "folder_name_expected", "item_files_rule",
                "item_files_sha256") if k in pr})
        for rd, r in (ins["run_summaries"] if isinstance(ins["run_summaries"], dict) else {}).items():
            if "pilot_gate_failed_and_accepted" in r:
                folders[rd]["pilot_gate_failed_and_accepted"] = _acceptance(r["pilot_gate_failed_and_accepted"])
        note = provenance_note(provs)
        rep["runner_versions"] = note["runner_versions"]
        rep["runner_version_note"] = note["note"]
        rep["instrument_gates"] = {mk: _gates(r) for mk, r in ins["models"].items()}
        rep["fp16_control"] = _fp16(ins["fp16_control"])
        rep["pilot_gate"] = _pilot(ins["pilot"])
        pr = ins["pilot_rule"]
        rep["pilot_rule"] = {k: pr.get(k) for k in ("id", "status", "date", "item_set", "n_masked_twins",
                                                    "masked_twins_by_subset", "conditions",
                                                    "expected_keys_per_model", "range", "pilot_models")}
        rep["added_invalid"] = {mk: {ds: [{"gate": f["gate"], "count": f["count"]} for f in fl]
                                     for ds, fl in per.items()} for mk, per in ins["added_invalid"].items()}
        # failures the design confines (they do not stop the analysis, but they are not passed or accepted either)
        if isinstance(rep["fp16_control"], dict):
            for mk, v in rep["fp16_control"].items():
                if not v["valid"]:
                    design.append(f"fp16_control {mk}: invalid, so the 16-bit comparison is not reported (the main "
                                  f"results are not affected; decision of 2026-11-10): gate failures "
                                  f"{v['gate_failures'] or 'none'}; run summary problems "
                                  f"{v['run_summary_problems'] or 'none'}")
        for mk, per in sorted(rep["added_invalid"].items()):
            for ds, fl in sorted(per.items()):
                design.append(f"added dataset {ds} of {mk}: left out of the added-dataset results (D7): "
                              f"{[f['gate'] for f in fl]}")
        ex = ins["excluded_over_token_ceiling"]
        rep["excluded_over_token_ceiling"] = ex
        rep["rows_by_run_mode"] = {**ins["rows_by_run_mode"], **other_modes}
        rep["skips_run_mode_inferred"] = ins["skips_run_mode_inferred"]
    rep["run_folders"] = folders
    if problems:
        rep["result"], rep["exit_code"] = RESULT_FAILED, 1
    elif design:
        rep["result"], rep["exit_code"] = RESULT_DESIGN, 2
    else:
        rep["result"], rep["exit_code"] = RESULT_PASSED, 0
    nan_paths = []
    clean = sanitize(rep, "", nan_paths)
    # both files are built and checked before either is written
    enforce_whitelist(clean, report_names(settings, items, raw_all, present, summaries, provs))
    js = json.dumps(clean, indent=1, ensure_ascii=False, allow_nan=False) + "\n"
    md = render_md(clean)
    bad = forbidden_text(md)
    if bad:
        raise ValueError(f"the validate-only Markdown report names a hypothesis quantity: {bad!r}; nothing is written")
    (out / REPORT_JSON).write_text(js, encoding="utf-8", newline="\n")
    (out / REPORT_MD).write_text(md, encoding="utf-8", newline="\n")
    return clean


def _fmt(x, nd=4):
    if x is None:
        return "n/a"
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return str(x)
    return f"{x:,}" if isinstance(x, int) else f"{x:.{nd}g}"


def render_md(r: dict) -> str:
    """The Markdown twin of the JSON report (the same values, gate values only)."""
    L = ["# Validate-only report (blind)", "",
         f"**Result: {r['result']}** (exit code {r['exit_code']}). {r['mode']}.", ""]
    L.append("## Problems (they stop the analysis)")
    dh = r.get("design_handled_failures") or []
    L.extend([f"- {p}" for p in r["problems"]]
             or ["- none that stops the analysis; see the design-handled failures below" if dh
                 else "- none: every gate is passed or accepted"])
    L.append("")
    L.append("## Design-handled failures (exit code 2 when there is no problem above)")
    L.extend([f"- {p}" for p in dh] or ["- none"])
    L.append("")
    inp = r.get("inputs") or {}
    L.append("## Inputs")
    L.append(f"- Runs directory: {inp.get('runs_dir')}; models requested: {inp.get('models_requested') or 'all'}; "
             f"left out: {inp.get('models_left_out') or 'none'}")
    for f in inp.get("item_files") or []:
        L.append(f"- Item file {f['file']} (sha256 {f['sha256']})")
    L.append(f"- Study config {inp.get('config', {}).get('file')} (sha256 {inp.get('config', {}).get('sha256')})")
    pre = r.get("study_config_before_d17") or {}
    L.append(f"- Study config before D17 (pilot runs): " + (f"sha256 {pre.get('sha256')}, bundle "
                                                             f"{pre.get('bundle_content_id')}; {pre.get('serialiser')}"
                                                             if pre.get("applicable") else f"not derived: {pre.get('why')}"))
    il = r.get("instruction_line") or {}
    L.append(f"- Instruction line (D16): \"{il.get('line')}\" (sha1 {il.get('sha1')})")
    L.append("- Decisions: " + ", ".join(f"{i} ({d['status']}, {d['date']})" for i, d in (r.get("decisions") or {}).items()))
    L.append("")
    pg = r.get("prep_gate")
    if pg:
        L.append("## Prep gate (D12)")
        for g in pg["gates"]:
            L.append(f"- {g['gate']}: status {g['status']}, values {g['values']}, accepted by {g['accepted_by']} "
                     f"({'accepted' if g['accepted'] else 'NOT accepted'})")
        L.append(f"- Build: {pg['build']} ({pg['build_reason']}); cleared_for_main_run {pg['cleared_for_main_run']}, "
                 f"cleared_by {pg['cleared_by']}")
        L.append("")
    L.append("## Run folders")
    ef = r.get("expected_run_folders") or {}
    L.append(f"- Present: {ef.get('present')}; not run yet: {ef.get('not_run_yet')}; other: {ef.get('other_folders')}")
    if r.get("runner_versions"):
        L.append(f"- Runner versions: {r['runner_versions']}. Note: {r.get('runner_version_note')}")
    L.append("")
    L.append("| Folder | Mode | Model | Status | Runner | Bundle | Study config rule | Line sha1 | Rows | Hours |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for rd, f in (r.get("run_folders") or {}).items():
        L.append(f"| {rd} | {f.get('run_mode')} | {f.get('model_key')} | {f.get('status')} | {f.get('runner_version')} "
                 f"| {', '.join(f.get('bundle_content_ids') or [])} | {f.get('study_config_rule')} | "
                 f"{f.get('prompt_instruction_line_sha1')} | {_fmt(f.get('raw_rows'))} | "
                 f"{_fmt(f.get('session_hours'), 3)} |")
    for rd, f in (r.get("run_folders") or {}).items():
        a = f.get("pilot_gate_failed_and_accepted")
        if a:
            v = a.get("values") or {}
            L.append(f"- {rd}: pilot gate {a['gate']} status **{a['status']}**, accepted by {a['accepted_by']} "
                     f"(pooled decline rate {v.get('decline_rate_pooled')}, {v.get('n_declined')} of {v.get('rows')}, "
                     f"range {v.get('range')}; summary sha256 {a.get('summary_sha256')}; recount {a.get('recount')})")
        L.append(f"- {rd}: files read {f.get('files_read')}; not read {f.get('files_not_read')}; item files "
                 f"{f.get('item_files_sha256')} ({f.get('item_files_rule')})")
    L.append("")
    pil = r.get("pilot_gate")
    if pil is not None:
        L.append("## Pilot gate (D14 item set, EN_EN and ZH_ZH pooled; D17)")
        if isinstance(pil, dict):
            for mk, v in pil.items():
                L.append(f"- {mk}: pooled decline rate {v['decline_rate_pooled']} ({v['n_declined']} of {v['n_rows']} "
                         f"rows, {v['n_items']} items), gate **{v['gate_status']}**"
                         + (f", accepted by {v['accepted_by']}" if v.get("accepted_by") else ""))
        else:
            L.append(f"- {pil}")
        L.append("")
    ig = r.get("instrument_gates")
    if ig is not None:
        L.append("## Instrument gates per model (main rows)")
        L.append("| Model | Group | Rows | Skipped | Skip share | Outside >0.30 share | Letter mass min | Tie share | "
                 "A4a other / frozen |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        for mk, g in ig.items():
            for grp, x in g["groups"].items():
                a = x["a4a"]
                L.append(f"| {mk} | {grp} | {_fmt(x['rows'])} | {_fmt(x['skipped'])} | {_fmt(x['skip_share'])} | "
                         f"{_fmt(x['above_ceiling_share'])} | {_fmt(x['letter_mass_min'])} | {_fmt(x['tie_share'])} | "
                         f"{_fmt(a['alt_spelling_mass_mean'])} / {_fmt(a['letter_mass_mean'])} |")
        for mk, g in ig.items():
            L.append(f"- {mk}: skip-balance test p (SLAKE EN_EN vs ZH_ZH) {_fmt(g.get('skip_balance_p_EN_EN_vs_ZH_ZH'))}")
        L.append("")
        L.append("## fp16_control")
        fp = r.get("fp16_control")
        if isinstance(fp, dict):
            for mk, v in fp.items():
                L.append(f"- {mk}: valid {v['valid']}; failures {v['gate_failures'] or 'none'}; run summary problems "
                         f"{v['run_summary_problems'] or 'none'}")
        else:
            L.append(f"- {fp}")
        L.append("")
        L.append(f"## Added-dataset gate failures (D7)\n- {r.get('added_invalid') or 'none'}")
        L.append("")
    return "\n".join(L) + "\n"
