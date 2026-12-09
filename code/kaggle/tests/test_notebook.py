import ast
import json
import sys
from pathlib import Path

import pytest

KAGGLE = Path(__file__).resolve().parents[1]
PROJECT = KAGGLE.parents[1]
NB = KAGGLE / "run_models_kaggle.ipynb"


def cells():
    nb = json.loads(NB.read_text(encoding="utf-8"))
    return [("".join(c["source"]), c["cell_type"]) for c in nb["cells"]]


def test_notebook_parses_and_has_parameters():
    code = [s for s, t in cells() if t == "code"]
    for s in code:
        ast.parse(s)
    params = code[0]
    for name in ("MODEL_KEY", "RUN_MODE", "BUNDLE", "ITEM_FILES", "DATASETS", "RUN_TAG", "RESUME_FROM",
                 "GATES_OVERRIDE", "N_GPUS"):
        if f"{name} =" not in params:
            raise AssertionError(f"parameter {name} missing")
    if 'N_GPUS = "auto"' not in params:
        raise AssertionError("N_GPUS defaults to 'auto' (both T4s when two GPUs are visible)")
    joined = "\n".join(code)
    for needle in ("UserSecretsClient", "/kaggle/tmp/hf_home", "environment_check", "gpu_check", "make_archive",
                   "--extra-index-url", "from vqa_runner.multigpu import run_session",
                   "RESULT = run_session(args, N_GPUS)", "gate_override=GATES_OVERRIDE"):
        if needle not in joined:
            raise AssertionError(f"{needle} missing from the notebook")
    run_cell = [s for s in code if "run_session(args, N_GPUS)" in s][0]
    if "hf_token=HF_TOKEN" not in run_cell or "print(HF_TOKEN" in joined or "HF_TOKEN}" in joined:
        raise AssertionError("the token goes to RunArgs only and is never printed")


def bundle_cell():
    for s, t in cells():
        if t == "code" and "BUNDLE_MANIFEST.json" in s and "verify every file" in s:
            return s
    raise AssertionError("bundle cell not found")


def make_bundle_in(tmp_path):
    from PIL import Image

    sys.path.insert(0, str(KAGGLE))
    import make_bundle

    src = tmp_path / "src"
    img = src / "images" / "slake" / "a" / "source.jpg"
    img.parent.mkdir(parents=True)
    Image.new("RGB", (16, 16)).save(img)
    texts = {"en": {"question": "Q?", "options": ["a", "b", "c", "Cannot be determined from the image"]},
             "zh": {"question": "问", "options": ["甲", "乙", "丙", "无法从图像中确定"]}}
    rows = [{"item_id": "slake_a_0", "dataset": "slake", "kind": "answerable", "twin_id": "",
             "image_paths": json.dumps(["images/slake/a/source.jpg"]), "texts": json.dumps(texts, ensure_ascii=False),
             "conditions": json.dumps(["EN_EN", "EN_ZH", "ZH_EN", "ZH_ZH"]), "gold_letter": "A",
             "item_type": "open_single", "is_list": "False", "in_main_set": "True"}]
    import csv
    with open(src / "eval_items.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    study = src / "study.json"
    from vqa_runner.constants import INSTRUCTION_LINE
    # an unmarked (real) study config needs D16 confirmed at build time (make_bundle.py, as every real session)
    study.write_text(json.dumps({"prompt_template": {"instruction_line": INSTRUCTION_LINE},
                                 "user_decisions": [{"id": "D16", "status": "confirmed by user decision",
                                                     "values": {"instruction_line": INSTRUCTION_LINE}}]}),
                     encoding="utf-8")
    prep = src / "prep_summary.json"
    prep.write_text(json.dumps({"gates_failed_in_pairing": []}), encoding="utf-8")
    out = tmp_path / "bundle"
    make_bundle.build(out, [(src / "eval_items.csv", src)], study, PROJECT / "code" / "config" / "models.json",
                      PROJECT / "data" / "slake", make_zip=False, prep_summary=prep)
    return out


def test_install_cell_removes_torchaudio_and_checks_imports():
    code = [s for s, t in cells() if t == "code"]
    install = [s for s in code if "pinned install" in s]
    check = [s for s in code if "import check in a fresh Python" in s]
    if len(install) != 1 or len(check) != 1:
        raise AssertionError("install cell and import-check cell must exist once each")
    s = install[0]
    i_torch, i_uninst = s.find("torch_index_url"), s.find('"uninstall", "-y"')
    if not (0 <= i_torch < i_uninst) or 'MODELS["libraries"]["must_be_absent"]' not in s:
        raise AssertionError("torchaudio/torchcodec must be uninstalled after the pinned torch install")
    c = check[0]
    for needle in ("from transformers import AutoProcessor, BitsAndBytesConfig", "import torch, torchvision",
                   "bitsandbytes", "find_spec", "subprocess.run([sys.executable, \"-c\", CHECK]"):
        if needle not in c:
            raise AssertionError(f"import check lacks {needle!r}")
    order = [i for i, s2 in enumerate(code) if "pinned install" in s2 or "import check in a fresh" in s2
             or "disk space for the weights" in s2]
    if order != sorted(order) or len(order) != 3:
        raise AssertionError("install, then import check, then the weights download")


def test_import_check_catches_a_broken_torchaudio(tmp_path):
    """The import-check program, run against a stand-in torchaudio that raises like the Kaggle image's one
    (CUDA version mismatch), must fail; without the stand-in it reports the forbidden package by name."""
    import subprocess

    code = [s for s, t in cells() if t == "code"]
    cell = [s for s in code if "import check in a fresh Python" in s][0]
    pkg = tmp_path / "site" / "torchaudio"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("raise RuntimeError('Detected that PyTorch and TorchAudio were compiled with "
                                     "different CUDA versions (stand-in)')\n", encoding="utf-8")
    models = json.loads((PROJECT / "code" / "config" / "models.json").read_text(encoding="utf-8"))
    ns = {"MODELS": models, "MODEL_KEY": "qwen3_vl_8b", "sys": sys, "subprocess": subprocess}
    src = cell.split("r = subprocess.run")[0]
    exec(compile(src, "check_cell", "exec"), ns)
    import os

    env = dict(os.environ, PYTHONPATH=str(tmp_path / "site"))
    r = subprocess.run([sys.executable, "-c", ns["CHECK"]], capture_output=True, text=True, env=env)
    if r.returncode == 0 or "torchaudio" not in (r.stdout + r.stderr):
        raise AssertionError((r.returncode, r.stdout[-500:], r.stderr[-500:]))


def test_gpu_check_cell_runs_in_a_fresh_python(tmp_path):
    """The notebook process must not start CUDA on GPU 0 (worker 0 uses it with two GPUs): gpu_check, whose bf16
    probe allocates on a T4, runs in a child Python that imports the bundle's runner and gets no token. Here (no GPU)
    the child must fail with the runner's 'no CUDA GPU visible' message."""
    import os
    import subprocess

    code = [s for s, t in cells() if t == "code"]
    cell = [s for s in code if "environment and GPU checks" in s][0]
    if "gpu_check(MODELS" in cell or "from vqa_runner.env import environment_check, gpu_check" in cell:
        raise AssertionError("gpu_check must not run in the notebook process")
    if '"HF_TOKEN"' not in cell.split("r = subprocess.run(")[1]:
        raise AssertionError("the child gets the environment without the token")
    out = make_bundle_in(tmp_path)
    ns = {"BUNDLE": str(out)}
    src = "CODE_DIR" + cell.split("CODE_DIR", 1)[1].split("r = subprocess.run(")[0]
    exec(compile(src, "gpu_cell", "exec"), ns)
    env = {k: v for k, v in os.environ.items() if k not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")}
    env["CUDA_VISIBLE_DEVICES"] = ""
    r = subprocess.run([sys.executable, "-c", ns["GPU_CHECK"]], capture_output=True, text=True, env=env)
    if r.returncode == 0 or "no CUDA GPU visible" not in r.stderr or repr(f"{out}/code") not in ns["GPU_CHECK"] or \
            "bundle/code" not in r.stderr.replace("\\", "/"):
        raise AssertionError((r.returncode, r.stdout[-500:], r.stderr[-1500:]))


def test_bundle_cell_verifies_manifest(tmp_path):
    out = make_bundle_in(tmp_path)
    ns = {"BUNDLE": str(out), "MODEL_KEY": "qwen3_vl_8b", "RUN_MODE": "main", "RUN_TAG": ""}
    exec(compile(bundle_cell(), "bundle_cell", "exec"), ns)
    if ns["RUN_NAME"] != "main" or not ns["OUT_DIR"].endswith("qwen3_vl_8b/main"):
        raise AssertionError((ns["RUN_NAME"], ns["OUT_DIR"]))
    (out / "images" / "slake" / "a" / "source.jpg").write_bytes(b"changed")
    ns = {"BUNDLE": str(out), "MODEL_KEY": "qwen3_vl_8b", "RUN_MODE": "main", "RUN_TAG": ""}
    with pytest.raises(RuntimeError, match="missing or changed"):
        exec(compile(bundle_cell(), "bundle_cell", "exec"), ns)


def test_bundle_cell_rejects_unknown_model(tmp_path):
    out = make_bundle_in(tmp_path)
    ns = {"BUNDLE": str(out), "MODEL_KEY": "gpt", "RUN_MODE": "main", "RUN_TAG": ""}
    with pytest.raises(RuntimeError, match="MODEL_KEY"):
        exec(compile(bundle_cell(), "bundle_cell", "exec"), ns)
