"""Prediction runs: main, pilot, fp16_control (SPEC.md section 5).

One forward pass per item x condition, each a separate call. Rows are appended and flushed one by one; a session
that reaches its time budget stops cleanly and the next session resumes by comparing item x condition keys.
Before the first pass of an item, every condition of that item in the run is encoded; an item over the model's
pre-registered token ceiling is excluded in all its conditions (excluded.csv), never skipped at run time.
The A4a spelling check is decided on the first passes of every session and again on the complete run; the other
run-level checks (checks.py) are decided when the last key is done.

User decision D7 applies to the early A4a check too (2026-11-10): an early failure confined to one ADDED dataset
drops that model x dataset at once (written to early_dropped_datasets.json, kept across sessions, listed in
summary.json dropped_model_datasets with stage 'early_spelling_check'); its remaining passes are not run and the run
continues with the other datasets; completeness and the run-level checks then cover the other datasets. An early
failure on SLAKE, or with D7 absent, still stops the run.

Since runner 1.4.0 (2026-11-10, the two-GPU split) run_predictions is written as stages (plan_run, open_run_dir,
load_scorer, resolve_run_letters, write_run_config, load_run_state, run_items, finish_run) that it calls in the same
order with the same statements as before, so the single-worker path is unchanged. multigpu.py calls the same stages:
each worker process runs plan_run .. run_items on its share of the items (writing into <run dir>/workers/w<i>/), and
the parent merges the worker files and calls finish_run on the merged files, so the run-level checks are the same
code on the same rows.
"""
from __future__ import annotations

import json
import os
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import __version__
from .checks import condition_stats, evaluate, expected_by_group, spelling_failures, split_failures_by_scope
from .configs import load_json, load_models_config, load_study_values, model_entry, pilot_item_rule, sha256_file
from .constants import (DATASETS, EXCLUDED_COLUMNS, INSTRUCTION_LINE, INSTRUCTION_LINE_DECISION, OUTPUT_COLUMNS,
                        PREDICTION_MODES, SKIP_COLUMNS)
from .env import environment_check, gpu_check, installed_versions
from .gates import check_bundle_gates, check_input_limits_status, check_pilot_items
from .io_utils import AppendCSV, JsonlLog, load_done, load_excluded, read_rows, read_skips, write_json
from .items import build_tasks, images_for, read_item_files
from .letters import compare_frozen, resolve_letter_ids
from .prompt import instruction_record, render, sha1_text, single_turn_messages
from .readout import make_row, probs_from_logits, readout

EARLY_DROPS_FILE = "early_dropped_datasets.json"
# the list of runner 1.3.0, unchanged; a split session's task_workers.csv travels with its workers/ folder
# (multigpu._copy_shards), not with these files
RESUME_FILES = ["raw_predictions.csv", "skips.csv", "excluded.csv", "run_log.jsonl", "run_config.json",
                "letter_ids.json", "summary.json", "timing.json", "raw_predictions.csv.cut_tail.txt",
                "skips.csv.cut_tail.txt", "excluded.csv.cut_tail.txt", EARLY_DROPS_FILE, "early_spelling_check.json"]


@dataclass
class RunArgs:
    mode: str
    model_key: str
    bundle: str
    out_root: str
    item_files: list
    study_config: str
    models_config: str
    tag: str = ""
    datasets: list = field(default_factory=list)
    resume_from: str = ""          # "", "auto", "require", or a directory holding a previous session's files
    resume_search_root: str = "/kaggle/input"
    max_hours: float = -1.0        # < 0: take models.json runtime.session_hours_budget
    session_start: float = -1.0    # epoch seconds when the Kaggle session started (< 0: now)
    local_smoke: bool = False      # CPU, tiny test models, environment pins reported but not enforced
    hf_token: str | None = None
    gate_override: str = ""        # a written reason to run main/fp16_control without the gate evidence (recorded)
    # multigpu.run_session sets it: the N_GPUS setting and the workers of this session, recorded in run_config.json
    # sessions[], summary.json and the check reports under "multi_gpu". None (every other caller): nothing recorded.
    n_gpus_record: dict | None = None


def run_dir_for(args: RunArgs) -> Path:
    name = args.mode + (f"_{args.tag}" if args.tag else "")
    return Path(args.out_root) / args.model_key / name


def precision_for(mode: str, entry: dict, models_cfg: dict, local_smoke: bool) -> str:
    if local_smoke:
        return "fp32_cpu"
    if mode == "fp16_control":
        return models_cfg["runtime"]["fp16_control_precision"]
    return "nf4"


def check_model_for_mode(args: RunArgs, models_cfg: dict, entry: dict, mode: str, required_key: str) -> None:
    """A mode tied to one study model (fp16_control: MedGemma-4B; repro: the model of the published figure).
    Local smoke tests run it on the tiny test model of the same family."""
    if args.mode != mode:
        return
    if args.local_smoke:
        fam = models_cfg["models"][required_key]["family"]
        if entry["family"] != fam:
            raise ValueError(f"smoke {mode}: needs a test model of family {fam!r}, got {entry['family']!r}")
        return
    if args.model_key != required_key:
        raise ValueError(f"{mode} runs only {required_key!r} (models.json), not {args.model_key!r}")


def find_resume_dir(args: RunArgs, run_name: str):
    """'' : start fresh. A path: that folder (must hold raw_predictions.csv). 'auto': the one earlier session under
    resume_search_root, or None (printed). 'require': like auto, but raise when none is found."""
    if args.resume_from in ("", None):
        print("[resume] RESUME_FROM is empty: starting fresh", flush=True)
        return None
    if args.resume_from not in ("auto", "require"):
        p = Path(args.resume_from)
        if not (p / "raw_predictions.csv").is_file():
            raise FileNotFoundError(f"resume_from {p} has no raw_predictions.csv")
        print(f"[resume] continuing the session in {p}", flush=True)
        return p
    root = Path(args.resume_search_root)
    hits = []
    if root.is_dir():
        hits = sorted({c.parent for c in root.glob(f"**/{args.model_key}/{run_name}/raw_predictions.csv")})
    if len(hits) > 1:
        raise RuntimeError(f"several previous sessions found under {root}: {[str(h) for h in hits]}; set "
                           f"RESUME_FROM to the one to continue")
    if not hits:
        if args.resume_from == "require":
            raise FileNotFoundError(f"RESUME_FROM = 'require' but no earlier session of {args.model_key}/{run_name} "
                                    f"is under {root}: add the previous version's output as input (runbook part D)")
        print(f"[resume] no earlier session found under {root} for {args.model_key}/{run_name}, starting fresh",
              flush=True)
        return None
    print(f"[resume] continuing the earlier session found in {hits[0]}", flush=True)
    return hits[0]


# runner 1.5.0 (D16, 2026-11-11): prompt_instruction_line joins the identity, so a session never continues a run made
# with another prompt (a run_config.json of runner 1.4.0 lacks the key and the resume is refused)
IDENTITY_KEYS = ["run_mode", "model_key", "model_id", "revision", "precision", "quantisation", "library_pins",
                 "pinned_library_versions_installed", "letter_ids", "spelling", "chat_template_sha1",
                 "item_files_sha256", "study_values", "runner_version", "image_preprocessing", "n_tasks", "cue",
                 "input_limits_applied", "logits_method", "prompt_instruction_line"]


def _identity(cfg: dict) -> dict:
    return {k: cfg[k] for k in IDENTITY_KEYS}


def group_tasks_by_item(tasks):
    order, by = [], {}
    for t in tasks:
        if t.item.item_id not in by:
            order.append(t.item.item_id)
            by[t.item.item_id] = []
        by[t.item.item_id].append(t)
    return order, by


@dataclass
class RunPlan:
    """Everything a prediction session decides before a model is loaded: configs, items, tasks, gates, limits."""
    t_session: float
    models_cfg: dict
    entry: dict
    study: dict
    rules: dict
    seed: int
    precision: str
    budget_h: float
    env_report: dict
    gpu: dict
    bundle: Path
    item_paths: list
    items: list
    tasks: list
    task_report: dict
    task_keys: set
    dataset_of_item: dict
    item_files_sha256: dict
    gate_rec: dict
    limits_rec: dict
    il: dict
    max_pixels: int
    ceiling: int
    scope: object


def plan_run(args: RunArgs, worker_env: dict | None = None, worker_gate_rec: dict | None = None,
             probe_bf16: bool = True) -> RunPlan:
    """The start of run_predictions, up to the token ceiling. A worker process of a split session (multigpu.py) passes
    the environment report and the gate record its parent already decided and printed (worker_env,
    worker_gate_rec); it skips the pilot's item check and its print, which the parent made. Everything else is
    decided again from the same files. probe_bf16=False: the parent of a split session (env.gpu_check)."""
    t_session = args.session_start if args.session_start > 0 else time.time()
    if args.mode not in PREDICTION_MODES:
        raise ValueError(f"run_predictions serves {PREDICTION_MODES}, not {args.mode!r}")
    models_cfg = load_models_config(args.models_config)
    entry = model_entry(models_cfg, args.model_key, allow_test_models=args.local_smoke)
    check_model_for_mode(args, models_cfg, entry, "fp16_control", models_cfg["runtime"]["fp16_control_model_key"])
    study = load_study_values(args.study_config, models_cfg, smoke=args.local_smoke)
    rules = {k: study[k] for k in ("min_letter_mass", "max_outside_mass", "max_tie_share", "max_skip_share",
                                   "max_share_above_outside_mass", "skip_balance_test_alpha",
                                   "pilot_decline_range")}
    seed = study["seed"]
    precision = precision_for(args.mode, entry, models_cfg, args.local_smoke)
    budget_h = args.max_hours if args.max_hours > 0 else models_cfg["runtime"]["session_hours_budget"]

    env_report = environment_check(models_cfg, strict=not args.local_smoke) if worker_env is None else worker_env
    gpu = gpu_check(models_cfg, require=not args.local_smoke) if probe_bf16 else \
        gpu_check(models_cfg, require=not args.local_smoke, probe_bf16=False)

    bundle = Path(args.bundle)
    item_paths = [Path(p) if Path(p).is_absolute() else bundle / p for p in args.item_files]
    items = read_item_files(item_paths, bundle)
    # D14: the pilot's item rule comes from models.json pilot, with the decision record of study_config.json
    pilot_rec = pilot_item_rule(models_cfg, args.study_config, args.local_smoke) if args.mode == "pilot" else None
    tasks, task_report = build_tasks(items, args.mode, args.datasets or None,
                                     pilot_rule=pilot_rec["item_rule"] if pilot_rec else None)
    if pilot_rec:
        task_report["pilot_rule"] = pilot_rec
    task_keys = {t.key for t in tasks}
    dataset_of_item = {it.item_id: it.dataset for it in items}
    item_files_sha256 = {str(p.name): sha256_file(p) for p in item_paths}

    slake_in_added = sorted({t.item.item_id for t in tasks if args.tag == "added" and t.item.dataset == "slake"})
    if slake_in_added:
        raise ValueError(f"RUN_TAG 'added' writes <model>/{args.mode}_added, the run of the added datasets only, but "
                         f"{len(slake_in_added)} SLAKE items are selected (e.g. {slake_in_added[:3]}); set DATASETS to "
                         f"the added datasets (runbook part C)")
    if worker_gate_rec is None:
        gate_rec = check_bundle_gates(bundle, args.mode, args.model_key, models_cfg, item_files_sha256,
                                      args.gate_override, pilot_models=study.get("pilot_models"),
                                      study_config_path=args.study_config)
    else:
        gate_rec = worker_gate_rec
    if pilot_rec and worker_gate_rec is None:
        task_report["pilot_items_check"] = check_pilot_items(bundle, task_report, args.local_smoke)
        print(f"[pilot] D14: every masked twin: {task_report['unanswerable_items']} unanswerable items "
              f"({task_report['unanswerable_in_main_set']} main set, {task_report['unanswerable_silhouette_cue']} "
              f"silhouette_cue, {task_report['unanswerable_out_of_main_set_not_silhouette_cue']} other flagged), "
              f"{task_report['tasks']} passes", flush=True)
    limits_rec = check_input_limits_status(models_cfg, {t.item.dataset for t in tasks}, args.local_smoke)
    il = models_cfg["input_limits"]
    max_pixels = il["max_image_pixels"]
    if args.model_key not in il["max_input_tokens"]:
        raise ValueError(f"models.json input_limits.max_input_tokens has no ceiling for {args.model_key}")
    ceiling = int(il["max_input_tokens"][args.model_key])
    return RunPlan(t_session=t_session, models_cfg=models_cfg, entry=entry, study=study, rules=rules, seed=seed,
                   precision=precision, budget_h=budget_h, env_report=env_report, gpu=gpu, bundle=bundle,
                   item_paths=item_paths, items=items, tasks=tasks, task_report=task_report, task_keys=task_keys,
                   dataset_of_item=dataset_of_item, item_files_sha256=item_files_sha256, gate_rec=gate_rec,
                   limits_rec=limits_rec, il=il, max_pixels=max_pixels, ceiling=ceiling,
                   scope=study.get("added_failure_scope"))


def open_run_dir(args: RunArgs, copied_from=None):
    """The run folder; when it has no raw_predictions.csv yet, the earlier session's files are copied in (resume).
    Returns (run dir, resumed_from or None, the earlier session's folder or None). copied_from (only a single-worker
    session after a split one, multigpu.prepare_single_after_split): the earlier session whose files that function
    already copied in; it is recorded as resumed_from."""
    rdir = run_dir_for(args)
    rdir.mkdir(parents=True, exist_ok=True)
    pred_path = rdir / "raw_predictions.csv"
    resumed_from, src = None, None
    if not pred_path.exists():
        src = find_resume_dir(args, rdir.name)
        if src is not None:
            for name in RESUME_FILES:
                if (src / name).is_file():
                    shutil.copy2(src / name, rdir / name)
            resumed_from = str(src)
    elif copied_from is not None:
        resumed_from = str(copied_from)
        print(f"[resume] continuing the session in {copied_from} (its files were copied into {rdir} and its worker "
              f"files consolidated)", flush=True)
    else:
        print(f"[resume] {pred_path} already exists in this session's output: continuing it", flush=True)
    return rdir, resumed_from, src


def load_scorer(args: RunArgs, plan: RunPlan, log: JsonlLog, local_files_only: bool = False):
    """Seeds, the model at the pinned commit, the scorer; logs model_loaded. local_files_only (a worker of a split
    session): the weights come from the cache the parent filled, without the token and without the network."""
    import torch

    torch.manual_seed(plan.seed)
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    from .models import Scorer, load

    if local_files_only:
        model, processor, device, dtype, load_info = load(plan.entry, plan.models_cfg, plan.precision, args.model_key,
                                                          token=None, local_files_only=True)
    else:
        model, processor, device, dtype, load_info = load(plan.entry, plan.models_cfg, plan.precision, args.model_key,
                                                          token=args.hf_token)
    scorer = Scorer(model, processor, plan.entry, device, dtype)
    log.write({"event": "model_loaded", **{k: v for k, v in load_info.items() if k != "quantization_config"}})
    return scorer, processor, load_info


def resolve_run_letters(args: RunArgs, plan: RunPlan, processor, scorer, log: JsonlLog, compare_path: Path,
                        write_path: Path):
    """Letter ids once per model, from the first task's real prompt; frozen in letter_ids.json. compare_path: the
    run's letter_ids.json of an earlier session (compared when it exists); write_path: where this session writes
    them (the same file in a single-worker session, which then writes it only when it is new)."""
    tasks = plan.tasks
    msgs0, _ = single_turn_messages(tasks[0].item, tasks[0].condition)
    rendered0 = render(processor, msgs0, scorer.chat_template)
    letters = resolve_letter_ids(processor.tokenizer, rendered0)
    first_of_condition = {}
    for t in tasks:
        if t.condition not in first_of_condition:
            first_of_condition[t.condition] = t
    for cond, t in first_of_condition.items():  # the context check on the first task of every condition
        m, _ = single_turn_messages(t.item, t.condition)
        other = resolve_letter_ids(processor.tokenizer, render(processor, m, scorer.chat_template))
        compare_frozen(other, letters, f"condition {cond}, item {t.item.item_id}")
    letters["context_checked_on"] = {c: t.item.item_id for c, t in first_of_condition.items()}
    expected = plan.entry["letter_ids"]
    if expected["status"] == "confirmed":
        compare_frozen(letters, expected, f"models.json expected letter ids of {args.model_key}")
    letters["models_json_expected"] = expected
    if compare_path.exists():
        with open(compare_path, encoding="utf-8") as fh:
            compare_frozen(letters, json.load(fh), "resume: letter_ids.json of the earlier session")
        if Path(write_path) != Path(compare_path):
            write_json(write_path, letters)
    else:
        write_json(write_path, letters)
    log.write({"event": "letter_ids", "letter_ids": letters["letter_ids"], "spelling": letters["spelling"],
               "alt_letter_ids": letters["alt_letter_ids"]})
    return letters, rendered0


def run_config_record(args: RunArgs, plan: RunPlan, letters: dict, scorer, processor, load_info: dict,
                      rendered0: str):
    """(cfg, extra): the identity part of run_config.json (compared on resume) and the rest, without sessions."""
    from .models import nf4_dtypes

    models_cfg, entry, precision, study, il = plan.models_cfg, plan.entry, plan.precision, plan.study, plan.il
    chat_template_text = scorer.chat_template if scorer.chat_template is not None else processor.chat_template
    pins = models_cfg["libraries"]["pins"]
    if precision == "nf4":
        quant = dict(models_cfg["quantisation"]["nf4"])
        quant.pop("per_model", None)
        quant.update({"applied_dtypes": nf4_dtypes(models_cfg, args.model_key)})
    elif precision in models_cfg["quantisation"]:
        quant = {"precision": precision, **models_cfg["quantisation"][precision]}
    else:
        quant = precision
    cfg = {
        "run_mode": args.mode, "model_key": args.model_key, "model_id": entry["model_id"],
        "revision": entry["revision"], "precision": precision, "quantisation": quant,
        "library_pins": pins, "pinned_library_versions_installed": installed_versions(list(pins)),
        "letter_ids": letters["letter_ids"], "spelling": letters["spelling"],
        "chat_template_sha1": sha1_text(chat_template_text if isinstance(chat_template_text, str) else
                                        json.dumps(chat_template_text, sort_keys=True)),
        "item_files_sha256": plan.item_files_sha256,
        "study_values": {k: v for k, v in study.items() if not k.startswith("_")},
        "runner_version": __version__, "image_preprocessing": entry["image_preprocessing"],
        "n_tasks": len(plan.tasks), "cue": "Answer:",
        "input_limits_applied": {"max_image_pixels": plan.max_pixels, "max_input_tokens": plan.ceiling,
                                 "resize": il["resize"], "over_ceiling_rule": il["over_ceiling_rule"]},
        "logits_method": models_cfg["quantisation"]["logits"]["method"],
        "prompt_instruction_line": INSTRUCTION_LINE,
    }
    extra = {
        "prompt_instruction_line_sha1": sha1_text(INSTRUCTION_LINE),
        "prompt_instruction_line_decision": INSTRUCTION_LINE_DECISION,
        "model_entry": entry, "seed": plan.seed, "study_config": study["_source"],
        "study_config_sha256": study["_sha256"], "task_report": plan.task_report,
        "template_rendering_first_task": rendered0, "chat_template": chat_template_text,
        "letter_resolution": letters, "temperature": "none: no generation, one forward pass (logits only)",
        "max_new_tokens": 0, "determinism": {"torch_manual_seed": plan.seed, "cudnn_deterministic": True,
                                             "cudnn_benchmark": False,
                                             "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG")},
        "tie_rule": "letters within 1e-9 of the top raw probability are tied; the choice among them is drawn "
                    "with random.Random(sha256(seed|item_id|condition|tie))",
        "rules": plan.rules, "runtime": models_cfg["runtime"], "input_limits": il,
        "logits": models_cfg["quantisation"]["logits"],
    }
    return cfg, extra


def check_resume_identity(cfg: dict, old: dict) -> None:
    missing_keys = [k for k in _identity(cfg) if k not in old]
    if missing_keys:
        raise RuntimeError(f"resume: the earlier run_config.json lacks {missing_keys} (another runner version)")
    a, b = _identity(cfg), _identity(old)
    diff = {k: {"earlier": b[k], "now": a[k]} for k in a if json.dumps(a[k], sort_keys=True) !=
            json.dumps(b[k], sort_keys=True)}
    if diff:
        raise RuntimeError(f"resume: this session differs from the earlier one in {sorted(diff)}: {diff}")


def session_record(args: RunArgs, plan: RunPlan, resumed_from, load_info: dict) -> dict:
    rec = {"started": plan.t_session, "resumed_from": resumed_from, "environment": plan.env_report, "gpu": plan.gpu,
           "load_info": load_info, "gates": plan.gate_rec, "input_limits_status": plan.limits_rec}
    if args.n_gpus_record is not None:
        rec["multi_gpu"] = args.n_gpus_record
    return rec


def write_run_config(args: RunArgs, plan: RunPlan, letters: dict, scorer, processor, load_info: dict,
                     rendered0: str, resumed_from, compare_path: Path, write_path: Path,
                     keep_sessions: bool = True) -> dict:
    """run_config.json: the identity is compared with compare_path's (an earlier session) when it exists, and this
    session's record is appended to its sessions (keep_sessions) or starts a new list (a worker's own file)."""
    cfg, extra = run_config_record(args, plan, letters, scorer, processor, load_info, rendered0)
    if Path(compare_path).exists():
        with open(compare_path, encoding="utf-8") as fh:
            old = json.load(fh)
        check_resume_identity(cfg, old)
        sessions = old["sessions"] if keep_sessions else []
    else:
        sessions = []
    sessions.append(session_record(args, plan, resumed_from, load_info))
    full_cfg = dict(cfg)
    full_cfg.update({"sessions": sessions})
    full_cfg.update(extra)
    write_json(write_path, full_cfg)
    return full_cfg


def load_run_state(args: RunArgs, plan: RunPlan, rdir: Path, log: JsonlLog):
    """Keys predicted, skipped and excluded in earlier sessions, the D7 drops of earlier sessions, and the tasks still
    to run (printed). Returns (done, skipped, excluded, early_dropped, todo)."""
    tasks, task_keys = plan.tasks, plan.task_keys
    pred_path, skips_path, excl_path = rdir / "raw_predictions.csv", rdir / "skips.csv", rdir / "excluded.csv"
    done, skipped, resume_report = load_done(pred_path, skips_path, OUTPUT_COLUMNS, task_keys, args.mode,
                                             args.model_key, log)
    excluded = load_excluded(excl_path, task_keys, done, skipped, log)
    # D7 drops decided by the early A4a check of an earlier session of this run (kept across sessions)
    early_dropped = load_early_drops(rdir / EARLY_DROPS_FILE, args, {t.item.dataset for t in tasks})
    log.write({"event": "resume_state", **resume_report, "excluded": len(excluded), "tasks": len(tasks),
               "early_dropped_datasets": sorted(early_dropped)})
    todo = [t for t in tasks if t.key not in done and t.key not in skipped and t.key not in excluded]
    n_not_run_dropped = sum(1 for t in todo if t.item.dataset in early_dropped)
    todo = [t for t in todo if t.item.dataset not in early_dropped]
    print(f"[{args.model_key}/{rdir.name}] tasks {len(tasks)}, done {len(done)}, skipped {len(skipped)}, excluded "
          f"{len(excluded)}, to run now {len(todo)}"
          + (f"; not run: {n_not_run_dropped} keys of the dataset(s) {sorted(early_dropped)} dropped by the early "
             f"A4a check of an earlier session (D7)" if early_dropped else ""), flush=True)
    return done, skipped, excluded, early_dropped, todo


@dataclass
class LoopResult:
    n_new: int
    n_excluded_new: int
    stopped_for_time: bool
    early_result: dict | None
    stop_reason: str | None      # set only through a poll hook (a worker stopped by its parent)
    latencies: list


def run_predictions(args: RunArgs, copied_from=None) -> dict:
    """copied_from: see open_run_dir (None everywhere except a single-worker session after a split one)."""
    import torch  # noqa: F401  (imported first, as before the stages existed)

    plan = plan_run(args)
    rdir, resumed_from, _ = open_run_dir(args, copied_from)
    pred_path, skips_path, excl_path = rdir / "raw_predictions.csv", rdir / "skips.csv", rdir / "excluded.csv"
    log = JsonlLog(rdir / "run_log.jsonl")
    log.write({"event": "session_start", "time": time.time(), "mode": args.mode, "model_key": args.model_key,
               "resumed_from": resumed_from, "resume_setting": args.resume_from, "runner_version": __version__,
               "gates": plan.gate_rec})

    scorer, processor, load_info = load_scorer(args, plan, log)

    # letter ids: once per model, from the first task's real prompt; frozen in letter_ids.json
    letters, rendered0 = resolve_run_letters(args, plan, processor, scorer, log, rdir / "letter_ids.json",
                                             rdir / "letter_ids.json")
    write_run_config(args, plan, letters, scorer, processor, load_info, rendered0, resumed_from,
                     rdir / "run_config.json", rdir / "run_config.json", keep_sessions=True)

    done, skipped, _, early_dropped, todo = load_run_state(args, plan, rdir, log)

    writer = AppendCSV(pred_path, OUTPUT_COLUMNS)
    skip_writer = AppendCSV(skips_path, SKIP_COLUMNS)
    excl_writer = AppendCSV(excl_path, EXCLUDED_COLUMNS)
    res = run_items(args, plan, todo=todo, done=done, skipped=skipped, early_dropped=early_dropped, scorer=scorer,
                    processor=processor, letters=letters, rdir=rdir, log=log, writer=writer, skip_writer=skip_writer,
                    excl_writer=excl_writer)
    return finish_run(args, plan, rdir, log, n_new=res.n_new, early_result=res.early_result,
                      stopped_for_time=res.stopped_for_time, early_dropped=early_dropped)


def run_items(args: RunArgs, plan: RunPlan, *, todo, done, skipped, early_dropped: dict, scorer, processor,
              letters: dict, rdir: Path, log: JsonlLog, writer, skip_writer, excl_writer, poll=None) -> LoopResult:
    """The passes of one session: per item, encode every remaining condition (token ceiling), then one forward pass
    per condition, the early A4a check and the timing after the first passes. The writers are closed at the end.

    poll (multigpu workers only; None in a single-worker session): called before every item and every pass with
    early_dropped; it may add the D7 drops another worker decided (in place) and returns a reason to stop (the
    parent asked this worker to stop) or None."""
    import torch

    from .models import prepare_images

    t_session, budget_h = plan.t_session, plan.budget_h
    dataset_of_item, rules, seed, scope = plan.dataset_of_item, plan.rules, plan.seed, plan.scope
    entry, precision, bundle, max_pixels, ceiling = plan.entry, plan.precision, plan.bundle, plan.max_pixels, \
        plan.ceiling
    rt = plan.models_cfg["runtime"]
    timing_n = rt["timing_passes"]
    early_n = rt["early_spelling_check"]["passes"]
    latencies, walls, consecutive_skips, n_new, n_excluded_new = [], [], 0, 0, 0
    early_rows, early_result = [], None
    handled_now = set()   # keys predicted, skipped or excluded in this session
    stopped_for_time = False
    stop_reason = None
    item_order, todo_by_item = group_tasks_by_item(todo)
    _, all_by_item = group_tasks_by_item(plan.tasks)
    for iid in item_order:
        if (time.time() - t_session) / 3600.0 > budget_h:
            stopped_for_time = True
            break
        if poll is not None:
            stop_reason = poll(early_dropped)
            if stop_reason:
                break
        if dataset_of_item[iid] in early_dropped:   # dropped by this session's early A4a check (D7)
            continue
        item_todo = todo_by_item[iid]
        started_before = any(t.key in done or t.key in skipped for t in all_by_item[iid])
        # encode every remaining condition of the item first: the token ceiling is decided per item, before any pass
        enc = {}
        for t in item_todo:
            where = f"item {iid}, model {args.model_key}, condition {t.condition}"
            t0 = time.time()
            msgs, _ = single_turn_messages(t.item, t.condition)
            rendered = render(processor, msgs, scorer.chat_template)
            sent = images_for(t.item, t.condition)
            images, n_resized = prepare_images(sent, bundle, entry, processor, max_pixels)
            inputs, n_tok = scorer.encode(rendered, images, where)
            enc[t.condition] = (rendered, sent, len(images), n_resized, inputs, n_tok, time.time() - t0)
        over = {c: e[5] for c, e in enc.items() if e[5] > ceiling}
        if over:
            if started_before:
                raise RuntimeError(f"item {iid}: conditions {over} exceed the token ceiling {ceiling}, but other "
                                   f"conditions of the item were run in an earlier session: the inputs changed")
            for t in item_todo:
                excl_writer.write({"item_id": iid, "condition": t.condition, "reason": "over_token_ceiling",
                                   "n_input_tokens": enc[t.condition][5], "ceiling": ceiling,
                                   "run_mode": args.mode, "model_key": args.model_key})
            log.write({"event": "excluded_over_token_ceiling", "item": iid, "ceiling": ceiling,
                       "n_input_tokens": {c: e[5] for c, e in enc.items()}})
            print(f"[exclude] item {iid}: input tokens {({c: e[5] for c, e in enc.items()})} > ceiling {ceiling} in "
                  f"{sorted(over)}: excluded in all its conditions (excluded.csv)", flush=True)
            n_excluded_new += len(item_todo)
            handled_now.update(t.key for t in item_todo)
            continue
        for t in item_todo:
            t_task = time.time()
            elapsed_h = (t_task - t_session) / 3600.0
            if elapsed_h > budget_h:
                stopped_for_time = True
                break
            if poll is not None:
                stop_reason = poll(early_dropped)
                if stop_reason:
                    break
            if t.item.dataset in early_dropped:   # the early check just dropped this item's dataset (D7)
                break
            where = f"item {iid}, model {args.model_key}, condition {t.condition}"
            rendered, sent, n_img, n_resized, inputs, n_tok, enc_s = enc[t.condition]
            result, attempts = None, 0
            while result is None and attempts < 2:
                attempts += 1
                t0 = time.time()
                try:
                    logits = scorer.logits_last(inputs)
                    probs = probs_from_logits(logits)
                    result = (probs, time.time() - t0 + enc_s)
                except torch.cuda.OutOfMemoryError as e:  # named, logged to disk, counted (AGENT_BRIEF A9)
                    log.write({"event": "cuda_oom", "item": iid, "condition": t.condition, "attempt": attempts,
                               "n_input_tokens": n_tok, "error": str(e)[:500]})
                    torch.cuda.empty_cache()
            if result is None:
                skip_writer.write({"item_id": iid, "condition": t.condition, "reason": "cuda_out_of_memory_twice",
                                   "run_mode": args.mode, "model_key": args.model_key})
                log.write({"event": "skip", "item": iid, "condition": t.condition,
                           "reason": "cuda_out_of_memory_twice", "n_input_tokens": n_tok})
                handled_now.add(t.key)
                consecutive_skips += 1
                if consecutive_skips > rt["max_consecutive_skips"]:
                    raise RuntimeError(f"{consecutive_skips} skips in a row (limit {rt['max_consecutive_skips']}): "
                                       f"the GPU is not usable; last {where}")
                continue
            consecutive_skips = 0
            probs, lat = result
            try:
                ro = readout(probs, letters["letter_ids"], letters["alt_letter_ids"], scorer.decode_token, seed=seed,
                             item_id=iid, condition=t.condition, model_key=args.model_key,
                             min_letter_mass=rules["min_letter_mass"])
            except (ValueError, FloatingPointError) as e:
                log.write({"event": "readout_check_failed", "item": iid, "condition": t.condition,
                           "error": str(e)[:2000]})
                raise
            row = make_row(task=t, ro=ro, run_mode=args.mode, model_key=args.model_key, model_id=entry["model_id"],
                           revision=entry["revision"], precision=precision, spelling=letters["spelling"],
                           latency_s=lat, prompt_sha1=sha1_text(rendered), n_input_tokens=n_tok, n_images=n_img,
                           image_paths_sent=sent, n_images_resized=n_resized)
            writer.write(row)
            n_new += 1
            handled_now.add(t.key)
            latencies.append(lat)
            walls.append(time.time() - t_task)
            if n_new <= max(timing_n, early_n):
                early_rows.append(row)
            if n_new == early_n:
                early_result = _early_spelling(early_rows[:early_n], rules, dataset_of_item, args, log, rdir, scope,
                                               early_dropped)
            if n_new == timing_n:
                left = sum(1 for x in todo if x.key not in handled_now and x.item.dataset not in early_dropped)
                _timing(early_rows, latencies, walls, left, budget_h, t_session, rules, rdir, log)
            if n_new % rt["progress_every"] == 0:
                print(f"  {n_new}/{len(todo)} passes this session, mean {sum(latencies) / len(latencies):.3f} "
                      f"s/pass", flush=True)
        if stopped_for_time or stop_reason:
            break
    if stopped_for_time:
        log.write({"event": "time_budget_stop", "elapsed_hours": (time.time() - t_session) / 3600.0,
                   "budget_hours": budget_h})
    if stop_reason:
        log.write({"event": "stop_requested", "reason": stop_reason, "new_rows": n_new})
    writer.close()
    skip_writer.close()
    excl_writer.close()
    # fewer passes than the early check needs: decide on what ran (not when the parent stopped this worker because
    # another one failed: the session fails anyway, and the next session decides the check on its own first passes)
    if early_result is None and early_rows and not stop_reason:
        early_result = _early_spelling(early_rows, rules, dataset_of_item, args, log, rdir, scope, early_dropped)
    return LoopResult(n_new=n_new, n_excluded_new=n_excluded_new, stopped_for_time=stopped_for_time,
                      early_result=early_result, stop_reason=stop_reason, latencies=latencies)


def finish_run(args: RunArgs, plan: RunPlan, rdir: Path, log: JsonlLog, *, n_new: int, early_result,
               stopped_for_time: bool, early_dropped: dict) -> dict:
    """The end of a session: completeness and the run-level checks on the run's files (a split session: the merged
    files), summary.json, the [D7] lines, and the RuntimeError when a stopping check failed."""
    tasks, task_keys, dataset_of_item = plan.tasks, plan.task_keys, plan.dataset_of_item
    rules, scope, entry, precision = plan.rules, plan.scope, plan.entry, plan.precision
    pred_path, skips_path, excl_path = rdir / "raw_predictions.csv", rdir / "skips.csv", rdir / "excluded.csv"
    rows = read_rows(pred_path)
    skips = read_skips(skips_path)
    excluded2 = load_excluded(excl_path, task_keys, {(r["item_id"], r["condition"]) for r in rows},
                              {(s["item_id"], s["condition"]) for s in skips})
    done2 = {(r["item_id"], r["condition"]) for r in rows}
    skipped2 = {(s["item_id"], s["condition"]) for s in skips}
    # the datasets dropped by an early A4a check (D7) leave completeness and the run-level checks; their rows stay in
    # raw_predictions.csv and the analysis leaves that model x dataset out (summary.json dropped_model_datasets)
    kept_tasks = [t for t in tasks if t.item.dataset not in early_dropped]
    kept_keys = {t.key for t in kept_tasks}
    drop_keys = task_keys - kept_keys
    in_kept = (lambda key: dataset_of_item[key[0]] not in early_dropped)
    complete = kept_keys <= (done2 | skipped2 | excluded2) and not (done2 & skipped2)
    stats, tests, failures = evaluate([r for r in rows if r["dataset"] not in early_dropped],
                                      [s for s in skips if in_kept((s["item_id"], s["condition"]))],
                                      expected_by_group(kept_tasks), rules, args.mode, complete,
                                      dataset_of_item, {k for k in excluded2 if in_kept(k)})
    # user decision D7: a failure confined to one added dataset drops only that model x dataset
    hard_failures, dropped = split_failures_by_scope(failures, scope)
    dropped_rec = {ds: {"model_key": args.model_key, "failures": fs, "stage": "complete_run"}
                   for ds, fs in dropped.items()}
    early_stats = {}
    if early_dropped:
        drop_tasks = [t for t in tasks if t.item.dataset in early_dropped]
        early_stats = condition_stats([r for r in rows if r["dataset"] in early_dropped],
                                      [s for s in skips if not in_kept((s["item_id"], s["condition"]))],
                                      expected_by_group(drop_tasks), rules, dataset_of_item,
                                      {k for k in excluded2 if not in_kept(k)})
    for ds, rec in early_dropped.items():
        if ds in dropped_rec:
            raise RuntimeError(f"dataset {ds} was dropped early and also decided on the complete run")
        ks = {k for k in drop_keys if dataset_of_item[k[0]] == ds}
        dropped_rec[ds] = {"model_key": args.model_key, "failures": rec["failures"], "stage": "early_spelling_check",
                           "decided_on_passes": rec.get("passes_checked"),
                           "dropped_at_epoch": rec.get("dropped_at_epoch"),
                           "keys_total": len(ks), "keys_predicted_before_drop": len(ks & done2),
                           "keys_skipped": len(ks & skipped2), "keys_excluded": len(ks & excluded2),
                           "keys_not_run": len(ks - done2 - skipped2 - excluded2)}
    status = "complete" if complete else ("incomplete_time_budget" if stopped_for_time else "incomplete")
    summary = {
        "status": status, "run_mode": args.mode, "model_key": args.model_key, "model_id": entry["model_id"],
        "revision": entry["revision"], "precision": precision, "tasks": len(tasks), "predicted": len(done2),
        "skipped": len(skipped2), "excluded_over_token_ceiling": len(excluded2),
        "excluded_items": len({i for i, _ in excluded2}),
        "remaining": len(kept_keys - done2 - skipped2 - excluded2),
        "not_run_dropped_datasets": len(drop_keys - done2 - skipped2 - excluded2),
        "new_this_session": n_new,
        "item_files_sha256": plan.item_files_sha256, "grouping": "dataset:condition",
        "per_group": stats, "two_proportion_skip_tests": tests,
        "early_spelling_check": early_result,
        "early_dropped_datasets_stats": early_stats,
        "checks_decided": complete, "check_failures": failures,
        "check_failures_stopping": hard_failures,
        "dropped_model_datasets": dropped_rec,
        "added_failure_scope": plan.study.get("added_failure_scope"),
        "checks_note": ("all checks decided on the complete run" if complete else
                        "provisional statistics; the checks are decided when the last key is done"),
        "gates": plan.gate_rec, "input_limits_status": plan.limits_rec,
        **instruction_record(),
        "session_hours": (time.time() - plan.t_session) / 3600.0,
    }
    if args.n_gpus_record is not None:
        summary["multi_gpu"] = args.n_gpus_record
    write_json(rdir / "summary.json", summary)
    log.write({"event": "session_end", "status": status, "new_rows": n_new, "failures": failures})
    log.close()
    print(f"[{args.model_key}/{rdir.name}] status {status}: predicted {len(done2)}, skipped {len(skipped2)}, "
          f"excluded {len(excluded2)}, remaining {summary['remaining']}"
          + (f", not run (dataset dropped early, D7) {summary['not_run_dropped_datasets']}" if early_dropped else ""),
          flush=True)
    if early_dropped:
        print(f"[D7] dropped early by the A4a spelling check: {args.model_key} x {', '.join(sorted(early_dropped))} "
              f"(left out of the analysis; the other datasets of this run stay)", flush=True)
    if complete and dropped:
        print(f"[D7] checks failed on the added dataset(s) {sorted(dropped)} only: {args.model_key} x "
              f"{', '.join(sorted(dropped))} is left out of the analysis (user decision D7, model x dataset); the "
              f"other datasets of this run stay. Failures: {dropped}", flush=True)
    if complete and hard_failures:
        raise RuntimeError(f"run-level checks failed for {args.model_key} {args.mode} (summary.json written): "
                           f"{hard_failures}" + (f"; also on added datasets (D7, dropped): {dropped}" if dropped
                                                 else ""))
    return summary


def load_early_drops(path: Path, args: RunArgs, run_datasets) -> dict:
    """{dataset: record} of the datasets an earlier session of this run dropped by the early A4a check (D7). Every
    record is checked: this run's model and mode, an added dataset of this run, a non-empty list of failures."""
    if not path.is_file():
        return {}
    d = load_json(path)
    problems = []
    if d.get("model_key") != args.model_key or d.get("run_mode") != args.mode:
        problems.append(f"model {d.get('model_key')!r} / mode {d.get('run_mode')!r}, this run {args.model_key!r} / "
                        f"{args.mode!r}")
    drops = d.get("datasets")
    if not isinstance(drops, dict):
        problems.append(f"datasets is {drops!r}")
        drops = {}
    for ds, rec in drops.items():
        if ds == "slake" or ds not in DATASETS or ds not in run_datasets:
            problems.append(f"{ds!r} is not an added dataset of this run ({sorted(run_datasets)})")
        if not (isinstance(rec, dict) and isinstance(rec.get("failures"), list) and rec["failures"]):
            problems.append(f"{ds!r}: record {rec!r} has no failures")
    if problems:
        raise RuntimeError(f"{path} (D7 drops of an earlier session) does not belong to this run: {problems}")
    if drops:
        print(f"[D7] {path.name}: the dataset(s) {sorted(drops)} were dropped by the early A4a check of an earlier "
              f"session of this run; their remaining passes are not run", flush=True)
    return dict(drops)


def _early_spelling(early_rows, rules, dataset_of_item, args, log, rdir, scope, early_dropped: dict):
    """A4a decided early (models.json runtime.early_spelling_check): per dataset x condition group among the first
    passes of this session.

    User decision D7 (scope 'model x dataset'): a failure confined to the groups of one ADDED dataset drops that
    model x dataset: it is added to early_dropped, written to early_dropped_datasets.json and early_spelling_check.json
    and logged; the caller then runs no further pass of it and the run continues with the other datasets. A failure in
    a SLAKE group (or any failure without D7) stops the run. In local smoke tests with random weights the result is
    only recorded (nothing stops, nothing is dropped)."""
    groups = {}
    for r in early_rows:
        g = f"{r['dataset']}:{r['condition']}"
        groups[g] = groups.get(g, 0) + 1
    stats = condition_stats(early_rows, [], groups, rules, dataset_of_item)
    fails = spelling_failures(stats)
    stopping, dropped = split_failures_by_scope(fails, scope)
    res = {"passes": len(early_rows), "groups": {g: {"rows": s["rows"], "letter_mass_mean": s["letter_mass_mean"],
                                                     "alt_spelling_mass_mean": s["alt_spelling_mass_mean"]}
                                                 for g, s in stats.items()},
           "failures": fails, "failures_stopping": stopping, "dropped_datasets": dropped,
           "added_failure_scope": scope, "fatal": not args.local_smoke, "applied": not args.local_smoke}
    log.write({"event": "early_spelling_check", **res})
    print(f"[spelling] A4a check on the first {len(early_rows)} passes: "
          f"{'passed' if not fails else 'FAILED: ' + '; '.join(fails)}", flush=True)
    if not fails or args.local_smoke:
        return res
    write_json(rdir / "early_spelling_check.json", res)
    if dropped:
        for ds, fs in dropped.items():
            early_dropped[ds] = {"failures": fs, "stage": "early_spelling_check", "passes_checked": len(early_rows),
                                 "dropped_at_epoch": time.time()}
        write_json(rdir / EARLY_DROPS_FILE, {"model_key": args.model_key, "run_mode": args.mode,
                                             "rule": "user decision D7 (model x dataset) applied to the early A4a "
                                                     "spelling check", "datasets": early_dropped})
        log.write({"event": "early_drop_d7", "datasets": sorted(dropped), "failures": dropped})
        print(f"[D7] A4a spelling check failed on the added dataset(s) {sorted(dropped)} only: {args.model_key} x "
              f"{', '.join(sorted(dropped))} is dropped now (user decision D7, model x dataset), its remaining passes "
              f"are not run, and the run continues with the other datasets. Failures: {dropped}", flush=True)
    if stopping:
        raise RuntimeError(f"A4a spelling check failed on the first {len(early_rows)} passes (the other spelling of "
                           f"the letters carries more mass, so the frozen letter ids do not read the model's "
                           f"answer): {stopping}" + (f"; also on added datasets (D7, dropped): {dropped}" if dropped
                                                     else ""))
    return res


def _timing(early_rows, latencies, walls, remaining, budget_h, t_session, rules, rdir, log):
    n = len(latencies)
    mean_lat = sum(latencies) / n
    mean_wall = sum(walls) / n
    om = [float(r["outside_mass"]) for r in early_rows[:n]]
    lm = [float(r["letter_mass"]) for r in early_rows[:n]]
    alt = [float(r["alt_letter_mass"]) for r in early_rows[:n] if r["alt_letter_mass"] != ""]
    above = sum(1 for x in om if x > rules["max_outside_mass"])
    timing = {"passes_timed": n, "mean_forward_latency_s": mean_lat, "max_forward_latency_s": max(latencies),
              "mean_wall_s_per_task": mean_wall, "passes_left": remaining,
              "projected_hours_left": remaining * mean_wall / 3600.0,
              "session_hours_left": budget_h - (time.time() - t_session) / 3600.0,
              "sessions_needed_estimate": (remaining * mean_wall / 3600.0) / budget_h,
              "first_passes_instrument_preview": {
                  "note": "informational; the A4a spelling check is decided on these passes, every other check on "
                          "the complete run",
                  "outside_mass_mean": sum(om) / n, "share_above_outside_mass_ceiling": above / n,
                  "letter_mass_mean": sum(lm) / n,
                  "alt_spelling_mass_mean": (sum(alt) / len(alt)) if alt else None}}
    write_json(rdir / "timing.json", timing)
    log.write({"event": "timing", **timing})
    pv = timing["first_passes_instrument_preview"]
    print(f"[timing] first {n} passes: {mean_wall:.3f} s per task ({mean_lat:.3f} s encode + forward); "
          f"{remaining} passes left, about {timing['projected_hours_left']:.2f} h (session budget left "
          f"{timing['session_hours_left']:.2f} h)", flush=True)
    print(f"[preview] outside mass mean {pv['outside_mass_mean']:.4f}, share above "
          f"{rules['max_outside_mass']}: {pv['share_above_outside_mass_ceiling']:.3f}; letter mass mean "
          f"{pv['letter_mass_mean']:.4f}; other spelling mass mean {pv['alt_spelling_mass_mean']}", flush=True)
