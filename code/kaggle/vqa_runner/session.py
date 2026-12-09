"""Shared start of the check modes (stateless_check, repro): configs, environment, GPU, model.

open_session = prepare_session + load_into_session, the same statements in the same order as before runner 1.4.0.
A split repro session (multigpu.py) calls prepare_session in the parent (no model) and both functions in each worker
(its own folder, the parent's environment report, the weights from the cache the parent filled)."""
from __future__ import annotations

import time
from pathlib import Path

from . import __version__
from .configs import load_models_config, load_study_values, model_entry
from .env import environment_check, gpu_check
from .io_utils import JsonlLog


def prepare_session(args, mode: str, rdir=None, env_report=None, probe_bf16: bool = True) -> dict:
    """Configs, environment, GPU, run folder and log (session_start); no model. rdir: the folder to write in (default
    run_dir_for(args)); env_report: an environment report already made by the parent of a worker process;
    probe_bf16=False: the parent of a split repro session, which never loads a model (env.gpu_check)."""
    import torch  # noqa: F401  (imported first, as before)

    from .runner import precision_for, run_dir_for

    models_cfg = load_models_config(args.models_config)
    entry = model_entry(models_cfg, args.model_key, allow_test_models=args.local_smoke)
    study = load_study_values(args.study_config, models_cfg, smoke=args.local_smoke)
    precision = precision_for(mode, entry, models_cfg, args.local_smoke)
    if env_report is None:
        env_report = environment_check(models_cfg, strict=not args.local_smoke)
    gpu = gpu_check(models_cfg, require=not args.local_smoke) if probe_bf16 else \
        gpu_check(models_cfg, require=not args.local_smoke, probe_bf16=False)
    rdir = run_dir_for(args) if rdir is None else Path(rdir)
    rdir.mkdir(parents=True, exist_ok=True)
    log = JsonlLog(rdir / "run_log.jsonl")
    log.write({"event": "session_start", "time": time.time(), "mode": mode, "model_key": args.model_key,
               "runner_version": __version__})
    return {"models_cfg": models_cfg, "entry": entry, "study": study, "precision": precision,
            "env": env_report, "gpu": gpu, "rdir": rdir, "log": log}


def load_into_session(s: dict, args, local_files_only: bool = False) -> dict:
    """Seed, model and scorer into the session dict s; logs model_loaded. local_files_only: a worker of a split
    session, which loads from the cache the parent filled, without the token and without the network."""
    import torch

    from .models import Scorer, load

    torch.manual_seed(s["study"]["seed"])
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    if local_files_only:
        model, processor, device, dtype, load_info = load(s["entry"], s["models_cfg"], s["precision"], args.model_key,
                                                          token=None, local_files_only=True)
    else:
        model, processor, device, dtype, load_info = load(s["entry"], s["models_cfg"], s["precision"], args.model_key,
                                                          token=args.hf_token)
    scorer = Scorer(model, processor, s["entry"], device, dtype)
    s["log"].write({"event": "model_loaded", **{k: v for k, v in load_info.items() if k != "quantization_config"}})
    s.update({"scorer": scorer, "processor": processor, "load_info": load_info})
    return s


def open_session(args, mode: str):
    return load_into_session(prepare_session(args, mode), args)
