"""Write code/kaggle/run_models_kaggle.ipynb (nbformat 4) from the cell sources below. Edit here, then re-run:
  python code/kaggle/tools/build_notebook.py
"""
from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "run_models_kaggle.ipynb"

CELLS = []


def md(s):
    CELLS.append(("markdown", s.strip("\n")))


def code(s):
    CELLS.append(("code", s.strip("\n")))


md("""
# One model, one run mode

Read `KAGGLE_RUNBOOK.md` first. Settings: **Accelerator = GPU T4 x2** (Kaggle's T4 setting; with `N_GPUS = "auto"`
the run uses both T4s), **Internet = on**, **Environment = pinned**, the NEWEST version of the bundle dataset added
as input. Change only the parameter cell, then use **Save Version > Save & Run All (Commit)** so the run continues in
the background for up to 12 hours.

Runner 1.5.0 (2026-11-11, user decisions D15 and D16): every study prompt ends with the line "Answer with the
option's letter from the given choices directly." after the option D line (the reproduction prompt is unchanged); a
session stops at its start if the bundle's `config/study_config.json` has another line. In `stateless_check`, part 2
(shared context) is reported, not a stop rule (`part 2 (reported, D15; ...)`), and part 5 prints the outside mass of
each language; a line starting with `WARNING` means the main run of this model would stop at its end: send it to
Claude.

Two GPUs (`N_GPUS = "auto"`, since runner 1.4.0): `main`, `pilot`, `fp16_control` and `repro` run as two worker processes,
one per T4; their log lines start with `[w0]` and `[w1]`, and each prints its own `[spelling]`, `[timing]` and
`[preview]` lines. This notebook process downloads the weights once, never loads a model, and at the end merges the
two workers' files into the usual run files and decides every check on the merged files. If one worker fails, the
other is stopped and the error names the worker and shows its last lines. `stateless_check` runs in this process on
GPU 0 and adds the cross-GPU check on GPU 1, whose lines start with `[gpu1]`. `N_GPUS = "1"` runs everything in this
process on GPU 0, as before.

Every check stops the notebook with a `RuntimeError` (or `FloatingPointError`) that names the problem and its
numbers. Do not edit the code to get past a check: write down the message and report it. Only a pilot that
finishes with its decline rate outside 0.20-0.95, a failed reproduction gate or a development bundle are the
design's stops; every other error is an instrument failure to report. A line starting with `[D7]` is not an error:
a check failed on one added dataset only (at the end of the run, or in the A4a spelling check of the first 50
answers), and that model x dataset is left out while the run goes on (user decision D7).

After an error the last cell (the zip) does not run. The files written until then are still in the version's
**Output**, in the folder `outputs/<model key>/<run name>/` (for example `outputs/qwen3_vl_8b/main/`); download them
from there (runbook step 13).
""")

code('''
# ---- PARAMETERS: the only cell you change -----------------------------------------------------------------
MODEL_KEY = "qwen3_vl_8b"      # qwen3_vl_8b | internvl3_8b | llava_next_7b | medgemma_4b | llava_med_7b
RUN_MODE = "stateless_check"   # stateless_check | repro | pilot | main | fp16_control
BUNDLE = "auto"                # "auto" finds the uploaded bundle under /kaggle/input, or give its folder
ITEM_FILES = ["items/eval_items.csv"]  # added runs: ["items/eval_items.csv", "items/eval_items_added.csv"]
DATASETS = []                  # [] = every dataset in the item files; added runs:
                               # ["worldmedqa_v", "jmmmu", "dermavqa", "woundcarevqa"]
RUN_TAG = ""                   # "" = standard folder; added runs: "added" (writes <model>/main_added)
RESUME_FROM = "auto"           # "auto" = continue an earlier session found under /kaggle/input (else start fresh);
                               # "require" = the same, but stop if none is found; "" = start fresh
GATES_OVERRIDE = ""            # leave "" : main/fp16_control need the gate evidence in the bundle (runbook part C);
                               # only a written reason here lets them run without it, and the reason is recorded
N_GPUS = "auto"                # "auto" = both T4s (two worker processes) when two GPUs are visible, else one GPU;
                               # "1" = GPU 0 only, in this process; "2" = both T4s, stop if fewer are visible
''')

code('''
# ---- session start, paths, environment variables (before torch is imported) -------------------------------
import os, sys, time, json, glob, shutil, subprocess
SESSION_START = time.time()
os.environ["HF_HOME"] = "/kaggle/tmp/hf_home"          # large model files go to the temporary disk
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"      # deterministic cuBLAS
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.makedirs(os.environ["HF_HOME"], exist_ok=True)
if "torch" in sys.modules:
    raise RuntimeError("torch was imported before this cell: restart the session (Run > Restart) and run from the top")
''')

code('''
# ---- find the bundle, verify every file against its manifest, read models.json ----------------------------
import os, json, glob, hashlib
if BUNDLE == "auto":
    found = sorted(glob.glob("/kaggle/input/**/BUNDLE_MANIFEST.json", recursive=True))
    if len(found) != 1:
        raise RuntimeError(f"expected exactly one bundle (BUNDLE_MANIFEST.json) under /kaggle/input, found {found}; "
                           f"add the bundle dataset as input or set BUNDLE")
    BUNDLE = os.path.dirname(found[0])
with open(f"{BUNDLE}/BUNDLE_MANIFEST.json", encoding="utf-8") as fh:
    MANIFEST = json.load(fh)
bad = []
# every file the build wrote must be here with its size and SHA-256 (a missing or changed file stops here); files the
# manifest does not list are counted and listed below (nothing reads them)
for rel, meta in MANIFEST["files"].items():
    p = os.path.join(BUNDLE, rel)
    if not os.path.isfile(p) or os.path.getsize(p) != meta["bytes"]:
        bad.append(rel)
        continue
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    if h.hexdigest() != meta["sha256"]:
        bad.append(rel)
if bad:
    raise RuntimeError(f"{len(bad)} of {len(MANIFEST['files'])} bundle files are missing or changed, e.g. {bad[:5]}")
extra = sorted(os.path.relpath(os.path.join(d, f), BUNDLE).replace(os.sep, "/")
               for d, _, fs in os.walk(BUNDLE) for f in fs)
extra = [rel for rel in extra if rel != "BUNDLE_MANIFEST.json" and rel not in MANIFEST["files"]]
print(f"bundle verified: {len(MANIFEST['files'])} files match BUNDLE_MANIFEST.json; {len(extra)} files not in the "
      f"manifest" + (f": {extra[:20]}" if extra else ""))
with open(f"{BUNDLE}/config/models.json", encoding="utf-8") as fh:
    MODELS = json.load(fh)
if MODEL_KEY not in MODELS["models"]:
    raise RuntimeError(f"MODEL_KEY {MODEL_KEY!r} is not one of {sorted(MODELS['models'])}")
RUN_NAME = RUN_MODE + (f"_{RUN_TAG}" if RUN_TAG else "")
OUT_DIR = f"/kaggle/working/outputs/{MODEL_KEY}/{RUN_NAME}"
print("bundle", BUNDLE, "content id", MANIFEST["content_id"], "files", MANIFEST["n_files"])
UG = MANIFEST["upstream_gates"]
print("prep pairing gates failed:", UG["prep_pairing_gates_failed"],
      "| accepted by confirmed user decision(s):", UG.get("prep_gates_accepted_by", "not recorded (old bundle)"),
      "| development build:", UG["development_build"], "| gate evidence files:", sorted(UG["evidence"]))
if UG.get("gate_text_file"):
    with open(f"{BUNDLE}/{UG['gate_text_file']}", encoding="utf-8") as fh:
        print(fh.read())
print("model", MODEL_KEY, MODELS["models"][MODEL_KEY]["model_id"], "@", MODELS["models"][MODEL_KEY]["revision"])
print("run", RUN_NAME, "->", OUT_DIR)
''')

code('''
# ---- pinned install (versions from models.json; a failed install stops here) --------------------------------
pins = MODELS["libraries"]["pins"]
def pip(args):
    cmd = [sys.executable, "-m", "pip", "install", "--no-cache-dir", "--quiet"] + args
    print(" ".join(cmd))
    r = subprocess.run(cmd, capture_output=True, text=True)
    print(r.stdout[-3000:], r.stderr[-3000:])
    if r.returncode != 0:
        raise RuntimeError(f"pip install failed with exit code {r.returncode}")
pip([f"torch=={pins['torch']}", f"torchvision=={pins['torchvision']}",
     "--extra-index-url", MODELS["libraries"]["torch_index_url"]])
pip([f"{k}=={v}" for k, v in pins.items() if k not in ("torch", "torchvision")])
# The image's torchaudio/torchcodec are built for the image's own torch; transformers imports torchaudio whenever it
# is installed, and that import raises with the pinned torch. Remove both (models.json libraries.must_be_absent).
before = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, check=True).stdout
os.makedirs(OUT_DIR, exist_ok=True)
with open(f"{OUT_DIR}/requirements_before_uninstall.lock", "w") as fh:
    fh.write(before)
r = subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y"] + MODELS["libraries"]["must_be_absent"],
                   capture_output=True, text=True)
print(r.stdout[-2000:], r.stderr[-2000:])
if r.returncode != 0:
    raise RuntimeError(f"pip uninstall {MODELS['libraries']['must_be_absent']} failed with exit code {r.returncode}")
with open(f"{OUT_DIR}/requirements.lock", "w") as fh:
    fh.write(subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, check=True).stdout)
''')

code('''
# ---- import check in a fresh Python, before any weight is downloaded ----------------------------------------
CHECK = f"""
import importlib.util, json
gone = {MODELS['libraries']['must_be_absent']!r}
still = [m for m in gone if importlib.util.find_spec(m) is not None]
if still:
    raise SystemExit("still importable although models.json must_be_absent lists them: " + repr(still))
import torch, torchvision, transformers, bitsandbytes
from transformers import AutoProcessor, BitsAndBytesConfig
getattr(transformers, {MODELS['models'][MODEL_KEY]['hf_class']!r})
print(json.dumps({{"torch": torch.__version__, "cuda": torch.version.cuda, "cuda_available": torch.cuda.is_available(),
                  "torchvision": torchvision.__version__, "transformers": transformers.__version__,
                  "bitsandbytes": bitsandbytes.__version__}}))
"""
r = subprocess.run([sys.executable, "-c", CHECK], capture_output=True, text=True)
print(r.stdout[-3000:])
if r.returncode != 0:
    raise RuntimeError(f"import check failed (exit code {r.returncode}); the stack cannot load a model:\\n{r.stderr[-4000:]}")
print("import check passed")
''')

code('''
# ---- Hugging Face token (only for the gated model, from Kaggle Secrets; never printed) ---------------------
entry = MODELS["models"][MODEL_KEY]
HF_TOKEN = None
if entry["gated"]:
    from kaggle_secrets import UserSecretsClient
    HF_TOKEN = UserSecretsClient().get_secret("HF_TOKEN")
    if not HF_TOKEN:
        raise RuntimeError("the Kaggle Secret HF_TOKEN is empty: add it (Add-ons > Secrets) and tick it for this notebook")
    os.environ["HF_TOKEN"] = HF_TOKEN
    print("HF token loaded from Kaggle Secrets")
# with two GPUs only this process downloads the weights; the worker processes get no token and read the local copy
''')

code('''
# ---- environment and GPU checks (the runner repeats them and records them in run_config.json) -------------
sys.path.insert(0, f"{BUNDLE}/code")
import vqa_runner
from vqa_runner.env import environment_check
env = environment_check(MODELS, strict=True)
print("library versions match models.json:", env["installed"])
print("pip check: broken requirements of our packages:", env["pip_check_broken_pinned_packages"])
print("pip check: other lines of the Kaggle image (not ours):", env["pip_check_other_packages_lines_count"])
# The GPU check runs in a fresh Python: its bfloat16 test on a T4 starts CUDA on GPU 0, and with two GPUs this
# process must leave GPU 0 to worker 0 (it never loads a model then). The runner repeats the check where the model
# loads (in this process with N_GPUS = "1", in each worker with two GPUs).
CODE_DIR, MODELS_PATH = f"{BUNDLE}/code", f"{BUNDLE}/config/models.json"
GPU_CHECK = f"""
import json, sys
sys.path.insert(0, {CODE_DIR!r})
from vqa_runner.env import gpu_check
with open({MODELS_PATH!r}, encoding="utf-8") as fh:
    models = json.load(fh)
print(json.dumps(gpu_check(models, require=True)))
"""
r = subprocess.run([sys.executable, "-c", GPU_CHECK], capture_output=True, text=True,
                   env={k: v for k, v in os.environ.items() if k not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")})
if r.returncode != 0:
    raise RuntimeError(f"GPU check failed (exit code {r.returncode}):\\n{r.stderr[-4000:]}")
gpu = json.loads(r.stdout.strip().splitlines()[-1])
print("GPU:", gpu)
''')

code('''
# ---- disk space for the weights (downloaded in 16 bit, quantised while loading) ---------------------------
from huggingface_hub import HfApi
info = HfApi().model_info(entry["model_id"], revision=entry["revision"], files_metadata=True, token=HF_TOKEN)
weights = sum((s.size or 0) for s in info.siblings if s.rfilename.endswith(".safetensors"))
free = shutil.disk_usage(os.environ["HF_HOME"]).free
print(f"weights {weights/1e9:.1f} GB, free on {os.environ['HF_HOME']}: {free/1e9:.1f} GB")
if free < 1.15 * weights + 2e9:
    raise RuntimeError(f"not enough disk for the weights: free {free/1e9:.1f} GB, need {(1.15*weights+2e9)/1e9:.1f} GB")
''')

code('''
# ---- the run ------------------------------------------------------------------------------------------------
# run_session (multigpu.py) resolves N_GPUS. One GPU: run_stateless / run_repro / run_predictions in this process,
# as before. Two GPUs: main, pilot, fp16_control and repro run as two worker processes (lines [w0], [w1]); items are
# split round-robin (task_workers.csv), each worker writes into OUT_DIR/workers/w<i>/, and this process merges them
# into the usual files and decides every check on the merged files. stateless_check adds the cross-GPU check.
from vqa_runner.runner import RunArgs
from vqa_runner.multigpu import run_session
args = RunArgs(mode=RUN_MODE, model_key=MODEL_KEY, bundle=BUNDLE, out_root="/kaggle/working/outputs",
               item_files=ITEM_FILES, study_config=f"{BUNDLE}/config/study_config.json",
               models_config=f"{BUNDLE}/config/models.json", tag=RUN_TAG, datasets=DATASETS,
               resume_from=RESUME_FROM, resume_search_root="/kaggle/input", session_start=SESSION_START,
               hf_token=HF_TOKEN, gate_override=GATES_OVERRIDE)
RESULT = run_session(args, N_GPUS)   # prediction runs print the timing of the first 50 passes and a projection
print(json.dumps({k: v for k, v in RESULT.items() if k not in ("environment", "gpu", "per_condition")},
                 indent=1, default=str)[:4000])
''')

code('''
# ---- zip the outputs of this run (download it from the Output tab, or attach this notebook's output later) --
# This cell runs only when the run cell ended without an error. After an error, the files written so far are in the
# Output under outputs/<model key>/<run name>/ (OUT_DIR, with the worker files in workers/); download them from there
# (runbook step 13). The zip holds everything under OUT_DIR, the worker files included.
z = shutil.make_archive(f"/kaggle/working/{MODEL_KEY}__{RUN_NAME}", "zip", OUT_DIR)
for d, _, fs in sorted(os.walk(OUT_DIR)):
    for f in sorted(fs):
        p = os.path.join(d, f)
        print(f"{os.path.getsize(p):>12,d}  {os.path.relpath(p, OUT_DIR)}")
print("zip:", z, os.path.getsize(z), "bytes")
''')


def main():
    nb = {"nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}},
          "cells": []}
    for i, (kind, src) in enumerate(CELLS):
        lines = src.splitlines(keepends=True)
        cell = {"cell_type": kind, "id": f"cell{i:02d}", "metadata": {}, "source": lines}
        if kind == "code":
            cell.update({"execution_count": None, "outputs": []})
        nb["cells"].append(cell)
    OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("written", OUT, len(CELLS), "cells")


if __name__ == "__main__":
    main()
