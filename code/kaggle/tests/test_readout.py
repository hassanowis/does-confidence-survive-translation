import json
import math

import pytest
import torch

from vqa_runner.constants import OUTPUT_COLUMNS
from vqa_runner.items import Item, Task
from vqa_runner.readout import make_row, probs_from_logits, readout, tie_rng

IDS = {"A": 10, "B": 11, "C": 12, "D": 13}
ALT = {"A": 20, "B": 21, "C": 22, "D": 23}


def dec(i):
    return f"t{i}", f"text{i}"


def probs_with(letter_probs, vocab=100, alt=None):
    """A probability vector with the given letter probabilities; the rest spread evenly."""
    p = torch.zeros(vocab, dtype=torch.float64)
    for L, v in letter_probs.items():
        p[IDS[L]] = v
    if alt:
        for L, v in alt.items():
            p[ALT[L]] = v
    used = float(p.sum())
    free = [i for i in range(vocab) if p[i] == 0]
    p[free] = (1.0 - used) / len(free)
    return p


def ro(p, **kw):
    args = dict(seed=20261109, item_id="it1", condition="EN_EN", model_key="m", min_letter_mass=1e-3)
    args.update(kw)
    return readout(p, IDS, ALT, dec, **args)


def test_renormalisation_and_choice():
    p = probs_with({"A": 0.1, "B": 0.5, "C": 0.2, "D": 0.1})
    r = ro(p)
    assert_close = lambda a, b: abs(a - b) < 1e-12  # noqa: E731 (test helper)
    if not assert_close(r["letter_mass"], 0.9):
        raise AssertionError(r["letter_mass"])
    if not assert_close(r["outside_mass"], 0.1):
        raise AssertionError(r["outside_mass"])
    if r["chosen"] != "B" or r["n_tied"] != 1:
        raise AssertionError(r)
    if abs(math.fsum(r["renorm"].values()) - 1) > 1e-12:
        raise AssertionError(r["renorm"])
    if not assert_close(r["confidence"], 0.5 / 0.9):
        raise AssertionError(r["confidence"])
    if len(r["top5"]) != 5 or r["top5"][0]["id"] != IDS["B"]:
        raise AssertionError(r["top5"])


def test_letter_mass_floor_raises_with_values():
    p = probs_with({"A": 1e-5, "B": 1e-5, "C": 1e-5, "D": 1e-5})
    with pytest.raises(ValueError, match="below the floor"):
        ro(p)


def test_non_finite_logits_raise():
    lg = torch.zeros(50)
    lg[3] = float("nan")
    with pytest.raises(FloatingPointError, match="non-finite"):
        probs_from_logits(lg)
    lg = torch.zeros(50)
    lg[7] = float("inf")
    with pytest.raises(FloatingPointError):
        probs_from_logits(lg)


def test_fp16_logits_are_read_in_float64():
    lg = torch.randn(1000).to(torch.float16)
    p = probs_from_logits(lg)
    if p.dtype != torch.float64 or abs(float(p.sum()) - 1) > 1e-12:
        raise AssertionError((p.dtype, float(p.sum())))


def test_ties_are_broken_by_seed_not_by_letter_order():
    p = probs_with({"A": 0.25, "B": 0.25, "C": 0.25, "D": 0.25})
    choices = {ro(p, item_id=f"i{k}")["chosen"] for k in range(60)}
    if choices == {"A"}:
        raise AssertionError("ties always resolved to A")
    a = ro(p, item_id="same")["chosen"]
    b = ro(p, item_id="same")["chosen"]
    if a != b:
        raise AssertionError("tie break is not reproducible")
    if ro(p)["n_tied"] != 4:
        raise AssertionError("n_tied")
    with pytest.raises(ValueError):
        tie_rng(True, "x", "EN_EN")


def test_alt_spelling_mass_is_logged():
    p = probs_with({"A": 0.4, "B": 0.1, "C": 0.1, "D": 0.1}, alt={"A": 0.05, "B": 0.01, "C": 0.01, "D": 0.01})
    r = ro(p)
    if abs(r["alt_letter_mass"] - 0.08) > 1e-12:
        raise AssertionError(r["alt_letter_mass"])


def test_make_row_has_every_column_and_scores():
    it = Item(item_id="slake_xmlab1_0", dataset="slake", kind="answerable", twin_id="", image_paths=("a.jpg",),
              texts={}, conditions=("EN_EN",), gold_letter="B", item_type="binary_closed", is_list=False,
              in_main_set=True)
    r = ro(probs_with({"A": 0.1, "B": 0.5, "C": 0.2, "D": 0.1}))
    row = make_row(task=Task(it, "EN_EN"), ro=r, run_mode="main", model_key="m", model_id="x/y", revision="0" * 40,
                   precision="nf4", spelling="space+letter", latency_s=0.5, prompt_sha1="ab", n_input_tokens=300,
                   n_images=1, image_paths_sent=("a.jpg",), n_images_resized=0)
    if list(row) != OUTPUT_COLUMNS:
        raise AssertionError(set(OUTPUT_COLUMNS) ^ set(row))
    if json.loads(row["image_paths_sent"]) != ["a.jpg"] or row["n_images_resized"] != 0:
        raise AssertionError(row)
    with pytest.raises(ValueError, match="paths sent"):
        make_row(task=Task(it, "EN_EN"), ro=r, run_mode="main", model_key="m", model_id="x/y", revision="0" * 40,
                 precision="nf4", spelling="space+letter", latency_s=0.5, prompt_sha1="ab", n_input_tokens=300,
                 n_images=2, image_paths_sent=("a.jpg",), n_images_resized=0)
    if row["correct"] != 1 or row["declined"] != 0 or row["chosen"] != "B":
        raise AssertionError(row)
    top = json.loads(row["top5_tokens"])
    if not all(set(e) == {"id", "token", "text", "p"} for e in top):
        raise AssertionError(top)
    if float(row["p_raw_B"]) != 0.5:
        raise AssertionError(row["p_raw_B"])
