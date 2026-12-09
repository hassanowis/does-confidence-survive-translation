"""Code the analysis shares with the kaggle runner and the prep module: imported, never copied (2026-11-13).

- vqa_runner.gates (code/kaggle, runner 1.5.1): pilot_gate_acceptance decides the D17 acceptance of a failed pilot
  decline-rate gate for the analysis with the same code as the runner on Kaggle and make_bundle.py, and
  instruction_line_problem the D16 line of a summary; vqa_runner.configs.study_instruction_line reads the D16 line
  of the study config (with its confirmed D16 record) as every runner session does.
- prep.write_config (code/prep): the serialiser that wrote code/config/study_config.json (write_json, imported there
  from prep/common.py), used to rebuild the study config as it was before D17 (provenance of the pilot runs).

Both folders must stay byte-identical (the runner on Kaggle runs the bundle's copy of code/kaggle), so the imports
never write bytecode into them, and an import that resolves to a file outside the project's folder raises.
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent
KAGGLE_DIR = CODE_DIR / "kaggle"


def _import(module: str, path_entry: Path, must_live_in: Path):
    entry = str(path_entry)
    if entry not in sys.path:
        sys.path.append(entry)
    old = sys.dont_write_bytecode
    sys.dont_write_bytecode = True   # no __pycache__ in code/kaggle or code/prep
    try:
        mod = importlib.import_module(module)
    finally:
        sys.dont_write_bytecode = old
    where = Path(mod.__file__).resolve()
    if must_live_in.resolve() not in where.parents:
        raise ImportError(f"{module} was imported from {where}, not from {must_live_in}; the analysis must use the "
                          f"project's own copy (the code the runner and the prep module run)")
    return mod


def runner_gates():
    """vqa_runner.gates of code/kaggle (pilot_gate_acceptance, instruction_line_problem, pilot_gate_id)."""
    return _import("vqa_runner.gates", KAGGLE_DIR, KAGGLE_DIR / "vqa_runner")


def runner_configs():
    """vqa_runner.configs of code/kaggle (study_instruction_line: the D16 line of a study config)."""
    return _import("vqa_runner.configs", KAGGLE_DIR, KAGGLE_DIR / "vqa_runner")


def runner_version() -> str:
    return _import("vqa_runner", KAGGLE_DIR, KAGGLE_DIR / "vqa_runner").__version__


def prep_write_config():
    """prep.write_config of code/prep; its write_json is the serialiser of study_config.json."""
    return _import("prep.write_config", CODE_DIR, CODE_DIR / "prep")
