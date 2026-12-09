"""Masking (masking.py): value SETS, label-image checks by mode, and every failure reason fires."""
import numpy as np
import pytest
from PIL import Image

from prep.masking import MaskFailure, load_label_mask, mask_image

LEGEND = {70, 135, 155, 175, 215, 225, 230, 245}


def save(tmp_path, arr, mode=None, name="mask.png"):
    p = tmp_path / name
    Image.fromarray(arr, mode=mode).save(p) if mode else Image.fromarray(arr).save(p)
    return p


def label():
    lab = np.zeros((20, 20), dtype=np.uint8)
    lab[2:6, 2:8] = 215      # left lung 24 px
    lab[2:6, 12:18] = 225    # right lung 24 px
    lab[10:12, 2:4] = 245    # lung cancer 4 px
    lab[14:18, 10:14] = 70   # liver 16 px
    return lab


def test_lung_set_zeroes_both_sides_and_lesion():
    img = np.full((20, 20, 3), 200, dtype=np.uint8)
    out, n, frac = mask_image(img, label(), {215, 225}, {245}, 0.005)
    if n != 52 or abs(frac - 52 / 400) > 1e-12:
        raise AssertionError((n, frac))
    if out[3, 3].any() or out[3, 13].any() or out[10, 2].any():
        raise AssertionError("a lung side or the lesion stayed visible")
    if not (out[15, 11] == 200).all():
        raise AssertionError("the liver was touched")


def test_scalar_like_set_missing_side_fails():
    lab = label()
    lab[lab == 225] = 0
    with pytest.raises(MaskFailure) as e:
        mask_image(np.zeros((20, 20, 3), np.uint8), lab, {215, 225}, set(), 0.005)
    if e.value.code != "legend_value_absent_from_mask" or "[225]" not in e.value.detail:
        raise AssertionError(str(e.value))


def test_below_floor_fails():
    with pytest.raises(MaskFailure) as e:
        mask_image(np.zeros((20, 20, 3), np.uint8), label(), {70}, set(), 0.5)
    if e.value.code != "below_min_masked_frac":
        raise AssertionError(str(e.value))


def test_empty_set_and_shape_mismatch_fail():
    with pytest.raises(MaskFailure) as e:
        mask_image(np.zeros((20, 20, 3), np.uint8), label(), set(), set(), 0.005)
    if e.value.code != "organ_not_in_map":
        raise AssertionError(str(e.value))
    with pytest.raises(MaskFailure) as e:
        mask_image(np.zeros((10, 20, 3), np.uint8), label(), {70}, set(), 0.005)
    if e.value.code != "mask_shape_differs":
        raise AssertionError(str(e.value))


def test_load_grey_rgb_and_rgba_label_masks(tmp_path):
    lab = label()
    for arr in (np.stack([lab] * 3, axis=-1), np.dstack([lab, lab, lab, np.full_like(lab, 255)])):
        got = load_label_mask(save(tmp_path, arr), LEGEND)
        if not np.array_equal(got, lab):
            raise AssertionError("grey RGB(A) mask not read as its label values")
    got = load_label_mask(save(tmp_path, lab, name="l.png"), LEGEND)
    if not np.array_equal(got, lab):
        raise AssertionError("L mask changed")


def test_colour_mask_fails(tmp_path):
    lab = label()
    arr = np.stack([lab, lab, lab], axis=-1)
    arr[0, 0] = (10, 20, 30)
    with pytest.raises(MaskFailure) as e:
        load_label_mask(save(tmp_path, arr), LEGEND)
    if e.value.code != "mask_not_label_image":
        raise AssertionError(str(e.value))


def test_palette_mask_fails(tmp_path):
    p = tmp_path / "p.png"
    Image.fromarray(label()).convert("P").save(p)
    with pytest.raises(MaskFailure) as e:
        load_label_mask(p, LEGEND)
    if e.value.code != "mask_not_label_image":
        raise AssertionError(str(e.value))


def test_values_outside_legend_fail(tmp_path):
    lab = label()
    lab[0, 0] = 99
    with pytest.raises(MaskFailure) as e:
        load_label_mask(save(tmp_path, lab, name="x.png"), LEGEND)
    if e.value.code != "mask_values_outside_legend":
        raise AssertionError(str(e.value))
