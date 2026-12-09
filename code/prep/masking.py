"""Unanswerable items from SLAKE's masks (design_v1.tex, Unanswerable items; SETUP_AND_RESOURCES.md section 5).

The mask is read WITHOUT .convert() (that would remap the legend values). SLAKE stores CT/MRI masks as RGB or RGBA
images whose three colour channels are equal and whose alpha is constant; such a mask is accepted as a label image
after checking exactly that. Palette ('P') masks and colour masks (R, G, B differ - the X-ray masks) are not label
images and fail with a reason. Pure functions + one loader; unit-tested in tests/test_masking.py.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


class MaskFailure(Exception):
    """An expected, recoverable per-item failure: caught only by name in build_items.py, where every occurrence is
    counted and written to unmaskable_items.csv (AGENT_BRIEF A9, the one legitimate try/except)."""

    def __init__(self, code: str, detail: str):
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


def load_label_mask(mask_path: Path, legend_values: set[int]) -> np.ndarray:
    """2-D uint label array of a SLAKE mask; raises MaskFailure if the file is not a label image."""
    with Image.open(mask_path) as m:
        mode = m.mode
        arr = np.array(m)
    if mode in ("L", "I", "I;16"):
        lab = arr
    elif mode in ("RGB", "RGBA"):
        rgb = arr[..., :3]
        if not ((rgb[..., 0] == rgb[..., 1]).all() and (rgb[..., 1] == rgb[..., 2]).all()):
            n_diff = int(((rgb[..., 0] != rgb[..., 1]) | (rgb[..., 1] != rgb[..., 2])).sum())
            raise MaskFailure("mask_not_label_image",
                              f"{mode} mask with unequal colour channels at {n_diff} pixels (colour drawing, "
                              f"not a label map)")
        if mode == "RGBA":
            alpha = np.unique(arr[..., 3])
            if len(alpha) != 1:
                raise MaskFailure("mask_not_label_image", f"RGBA mask with varying alpha {alpha[:10].tolist()}")
        lab = rgb[..., 0]
    else:
        raise MaskFailure("mask_not_label_image", f"mask mode {mode!r} (palette or other); never converted")
    if lab.ndim != 2:
        raise MaskFailure("mask_not_label_image", f"label array has shape {lab.shape}")
    vals = set(np.unique(lab).tolist()) - {0}
    outside = sorted(vals - set(legend_values))
    if outside:
        raise MaskFailure("mask_values_outside_legend", f"values {outside[:10]} are not in mask.txt")
    return lab


def mask_image(img: np.ndarray, label: np.ndarray, organ_values: set[int], lesion_values: set[int],
               min_masked_frac: float) -> tuple[np.ndarray, int, float]:
    """Zero the pixels of the organ's legend value SET (plus its lesion values). Every organ value must be present,
    and the masked share must reach min_masked_frac; otherwise MaskFailure (never an unchanged image)."""
    if not organ_values:
        raise MaskFailure("organ_not_in_map", "empty legend value set")
    if img.shape[:2] != label.shape:
        raise MaskFailure("mask_shape_differs", f"image {img.shape[:2]} vs mask {label.shape}")
    present = set(np.unique(label).tolist())
    missing = sorted(set(organ_values) - present)
    if missing:
        raise MaskFailure("legend_value_absent_from_mask",
                          f"values {missing} absent; mask holds {sorted(present - {0})}")
    sel = np.isin(label, sorted(set(organ_values) | set(lesion_values)))
    n_px = int(sel.sum())
    frac = n_px / sel.size
    if frac < min_masked_frac:
        raise MaskFailure("below_min_masked_frac", f"masked share {frac:.6f} < {min_masked_frac} ({n_px} px)")
    out = img.copy()
    out[sel] = 0
    return out, n_px, frac
