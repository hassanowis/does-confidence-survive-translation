"""Environment and GPU checks (AGENT_BRIEF T3 step 1b; design_v1.tex, Reproducibility).

Library versions are compared exactly with the pins in models.json. `pip check` is run; every line is recorded, and
a line that names a pinned package raises (the Kaggle image carries unrelated conflicts of its own, which are
counted and written to the run, not hidden).
"""
from __future__ import annotations

import importlib.metadata as md
import platform
import re
import subprocess
import sys


def installed_versions(names):
    out = {}
    for n in names:
        try:
            out[n] = md.version(n)
        except md.PackageNotFoundError:
            out[n] = None
    return out


def _canon(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def pip_check():
    proc = subprocess.run([sys.executable, "-m", "pip", "check"], capture_output=True, text=True)
    lines = [ln for ln in (proc.stdout + proc.stderr).splitlines() if ln.strip()]
    return proc.returncode, lines


def present_but_forbidden(models_cfg: dict, versions=None) -> dict:
    """Packages that models.json lists under libraries.must_be_absent and that are installed (name -> version).
    torchaudio/torchcodec of the Kaggle image are built for another torch; transformers imports torchaudio when it
    is installed, and that import raises (models.json libraries.must_be_absent_why)."""
    names = list(models_cfg["libraries"]["must_be_absent"])
    have = installed_versions(names) if versions is None else {n: versions.get(n) for n in names}
    return {n: v for n, v in have.items() if v is not None}


def environment_check(models_cfg: dict, strict: bool = True) -> dict:
    pins = models_cfg["libraries"]["pins"]
    have = installed_versions(list(pins))
    diffs = {n: {"pinned": v, "installed": have[n]} for n, v in pins.items() if have[n] != v}
    forbidden = present_but_forbidden(models_cfg)
    code, lines = pip_check()
    pinned = {_canon(n) for n in pins}
    # A pip check line starts with the package whose requirement is broken ("<pkg> <ver> has requirement ...",
    # "<pkg> <ver> requires <dep>, which is not installed."). When that package is one of ours, our stack is
    # broken and the run stops. When it is another package of the Kaggle image that wanted a different version of
    # one of our pins, our stack is intact; those lines are counted and kept in the report.
    ours, others = [], []
    for ln in lines:
        if ln.lower().startswith("no broken requirements"):
            continue
        first = _canon(ln.split()[0]) if ln.split() else ""
        (ours if first in pinned else others).append(ln)
    names_pinned = [ln for ln in others if any(re.search(rf"(^|[^a-z0-9-]){re.escape(p)}([^a-z0-9-]|$)",
                                                         _canon(ln)) for p in pinned)]
    report = {
        "python": sys.version, "platform": platform.platform(), "pins": pins, "installed": have,
        "version_differences": diffs, "pip_check_exit_code": code,
        "pip_check_broken_pinned_packages": ours,
        "pip_check_other_packages_lines_count": len(others), "pip_check_other_packages_lines": others,
        "pip_check_other_packages_that_wanted_other_versions_of_our_pins": names_pinned,
        "recorded_not_pinned": installed_versions(models_cfg["libraries"]["recorded_not_pinned"]),
        "must_be_absent": models_cfg["libraries"]["must_be_absent"], "present_but_must_be_absent": forbidden,
        "strict": strict,
    }
    if strict and (diffs or ours or forbidden):
        raise RuntimeError(f"environment differs from models.json: version differences {diffs}; pip check: "
                           f"broken requirements of pinned packages {ours}; installed although models.json "
                           f"libraries.must_be_absent forbids them: {forbidden} (the notebook's install cell "
                           f"uninstalls them; run it from the top)")
    return report


def gpu_check(models_cfg: dict, require: bool = True, probe_bf16: bool = True) -> dict:
    """The GPU record of a session. probe_bf16=False (only the parent of a split session, multigpu.py, which never
    loads a model): bf16 support is not probed, because on a T4 (compute capability 7.5) torch.cuda.is_bf16_supported()
    allocates a bfloat16 tensor on GPU 0, which starts a CUDA context there that the parent would keep for the whole
    session, beside worker 0's model; every worker makes the full check on its own GPU."""
    import torch

    rt = models_cfg["runtime"]
    info = {"cuda_available": torch.cuda.is_available(), "torch": torch.__version__,
            "torch_cuda": torch.version.cuda}
    if not info["cuda_available"]:
        if require:
            raise RuntimeError("no CUDA GPU visible: set the Kaggle accelerator to GPU T4 x2 (Settings > "
                               "Accelerator; with N_GPUS = 'auto' the runner uses both T4s, with N_GPUS = '1' "
                               "GPU 0 only)")
        return info
    n = torch.cuda.device_count()
    info["device_count"] = n
    info["devices"] = [torch.cuda.get_device_name(i) for i in range(n)]
    info["capability"] = list(torch.cuda.get_device_capability(0))
    props = torch.cuda.get_device_properties(0)
    info["total_memory_gb"] = round(props.total_memory / 1e9, 2)
    if probe_bf16:
        info["bf16_supported"] = bool(torch.cuda.is_bf16_supported())
    else:
        info["bf16_supported"] = None
        info["bf16_probe"] = ("not run in this process (the parent of a split session never loads a model; the probe "
                              "would start CUDA on GPU 0); each worker records its own")
    if require and rt["required_gpu_substring"] not in info["devices"][0]:
        raise RuntimeError(f"GPU 0 is {info['devices'][0]!r}; this study runs on {rt['required_gpu_substring']!r} "
                           f"(set the accelerator to GPU T4 x2; each worker process checks its own GPU 0)")
    return info
