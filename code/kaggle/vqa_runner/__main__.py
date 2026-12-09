"""Command line: python -m vqa_runner --mode main --model-key qwen3_vl_8b --bundle <dir> --out-root <dir> ...

The notebook calls the same functions directly; this entry point serves local smoke tests and manual use.
--n-gpus (default "1", the single-worker path as before runner 1.4.0) goes through multigpu.run_session like the
notebook's N_GPUS; --cpu-workers N (local tests only) runs N worker processes on the CPU.
"""
from __future__ import annotations

import argparse
import os

from .constants import RUN_MODES
from .runner import RunArgs, run_predictions


def main(argv=None):
    ap = argparse.ArgumentParser(prog="vqa_runner")
    ap.add_argument("--mode", required=True, choices=RUN_MODES)
    ap.add_argument("--model-key", required=True)
    ap.add_argument("--bundle", required=True, help="bundle root (holds images/, items/, config/)")
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--items", nargs="+", required=True, help="item files, relative to the bundle root or absolute")
    ap.add_argument("--study-config", required=True)
    ap.add_argument("--models-config", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--datasets", nargs="*", default=[])
    ap.add_argument("--resume-from", default="", help="'' (fresh), 'auto', 'require' or a folder")
    ap.add_argument("--resume-search-root", default="/kaggle/input")
    ap.add_argument("--max-hours", type=float, default=-1.0)
    ap.add_argument("--local-smoke", action="store_true", help="CPU, tiny test models; pins reported, not enforced")
    ap.add_argument("--gate-override", default="", help="written reason to run main/fp16_control without the gate "
                                                        "evidence in the bundle (recorded in run_config.json)")
    ap.add_argument("--n-gpus", default=None, help="'auto', '1' or '2' (the notebook's N_GPUS); not given: the "
                                                   "single-worker functions are called directly, as before 1.4.0")
    ap.add_argument("--cpu-workers", type=int, default=0, help="local tests only: run this many worker processes on "
                                                               "the CPU (with --n-gpus)")
    a = ap.parse_args(argv)
    args = RunArgs(mode=a.mode, model_key=a.model_key, bundle=a.bundle, out_root=a.out_root, item_files=a.items,
                   study_config=a.study_config, models_config=a.models_config, tag=a.tag, datasets=a.datasets,
                   resume_from=a.resume_from, resume_search_root=a.resume_search_root, max_hours=a.max_hours,
                   local_smoke=a.local_smoke, hf_token=os.environ.get("HF_TOKEN"), gate_override=a.gate_override)
    if a.n_gpus is not None or a.cpu_workers:
        from .multigpu import run_session

        return run_session(args, a.n_gpus or "auto", cpu_workers=a.cpu_workers)
    if a.mode == "stateless_check":
        from .stateless import run_stateless
        return run_stateless(args)
    if a.mode == "repro":
        from .repro import run_repro
        return run_repro(args)
    return run_predictions(args)


if __name__ == "__main__":
    main()
