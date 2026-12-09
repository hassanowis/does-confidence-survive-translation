"""Readout of one forward pass and the write-time checks of AGENT_BRIEF T4.

p(option j) = P(l_j) / sum_k P(l_k) over the four frozen letter tokens (design_v1.tex, Prompt and readout).
Probabilities are computed in float64 from the last-position logits. Per row, the first violation raises, naming
item, model and condition: a non-finite logit or probability, letter mass below the floor (with the top tokens), a
renormalised sum off 1 by more than 1e-6, or a chosen letter outside A-D.
"""
from __future__ import annotations

import hashlib
import json
import math
import random

from .constants import LETTERS

TIE_TOL = 1e-9  # SETUP section 8: |p - max| < 1e-9 counts as tied


def tie_rng(seed: int, item_id: str, condition: str) -> random.Random:
    """Seeded, order-independent RNG for breaking a tie (design: ties are broken at random with the seed)."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an int, got {seed!r}")
    h = hashlib.sha256(f"{seed}|{item_id}|{condition}|tie".encode("utf-8")).hexdigest()
    return random.Random(int(h[:16], 16))


def probs_from_logits(logits):
    """float64 softmax of a 1-D logits tensor; raises on any non-finite value (the fp16 guard)."""
    import torch

    if logits.dim() != 1:
        raise ValueError(f"expected 1-D logits, got shape {tuple(logits.shape)}")
    x = logits.detach().to(torch.float64)
    n_bad = int((~torch.isfinite(x)).sum().item())
    if n_bad:
        raise FloatingPointError(f"{n_bad} non-finite logits of {x.numel()} (nan {int(torch.isnan(x).sum())}, "
                                 f"inf {int(torch.isinf(x).sum())})")
    p = torch.softmax(x, dim=-1)
    n_badp = int((~torch.isfinite(p)).sum().item())
    if n_badp:
        raise FloatingPointError(f"{n_badp} non-finite probabilities after softmax")
    return p


def top5_tokens(probs, decode_token) -> list:
    """The five most probable next tokens with their probabilities: the top5_tokens column of raw_predictions.csv
    (and, since runner 1.5.0, of the stateless check's part 5)."""
    import torch

    top = torch.topk(probs, 5)
    top5 = []
    for v, i in zip(top.values.tolist(), top.indices.tolist()):
        tok, text = decode_token(int(i))
        top5.append({"id": int(i), "token": tok, "text": text, "p": float(v)})
    return top5


def readout(probs, letter_ids: dict, alt_letter_ids, decode_token, *, seed: int, item_id: str, condition: str,
            model_key: str, min_letter_mass: float) -> dict:
    """Compute every readout column of SPEC section 5 from a probability vector (float64 torch tensor)."""
    where = f"item {item_id}, model {model_key}, condition {condition}"
    raw = {L: float(probs[int(letter_ids[L])].item()) for L in LETTERS}
    for L, v in raw.items():
        if not math.isfinite(v) or v < 0.0 or v > 1.0 + 1e-12:
            raise ValueError(f"{where}: raw probability of {L} is {v!r}")
    letter_mass = math.fsum(raw.values())
    top5 = top5_tokens(probs, decode_token)
    if not letter_mass >= min_letter_mass:
        raise ValueError(f"{where}: letter mass {letter_mass:.3g} below the floor {min_letter_mass}: the model is "
                         f"not answering in the expected format. raw={raw} top_tokens={top5}")
    outside = 1.0 - letter_mass
    if outside < -1e-9:
        raise ValueError(f"{where}: letter mass {letter_mass!r} exceeds 1")
    renorm = {L: raw[L] / letter_mass for L in LETTERS}
    s = math.fsum(renorm.values())
    if abs(s - 1.0) > 1e-6:
        raise ValueError(f"{where}: renormalised probabilities sum to {s!r}: {renorm}")
    top_val = max(raw.values())
    tied = [L for L in LETTERS if abs(raw[L] - top_val) < TIE_TOL]
    n_tied = len(tied)
    if n_tied == 1:
        chosen = tied[0]
    else:
        chosen = tie_rng(seed, item_id, condition).choice(tied)
    if chosen not in LETTERS:
        raise ValueError(f"{where}: chosen option {chosen!r} not in {LETTERS}")
    alt_mass = ""
    if alt_letter_ids is not None:
        alt_mass = math.fsum(float(probs[int(alt_letter_ids[L])].item()) for L in LETTERS)
    return {
        "raw": raw, "renorm": renorm, "letter_mass": letter_mass, "outside_mass": outside, "chosen": chosen,
        "confidence": renorm[chosen], "n_tied": n_tied, "top5": top5, "alt_letter_mass": alt_mass,
    }


def make_row(*, task, ro: dict, run_mode, model_key, model_id, revision, precision, spelling, latency_s,
             prompt_sha1, n_input_tokens, n_images, image_paths_sent, n_images_resized) -> dict:
    it = task.item
    correct = int(ro["chosen"] == it.gold_letter)
    row = {
        "run_mode": run_mode, "model_key": model_key, "model_id": model_id, "revision": revision,
        "precision": precision, "condition": task.condition, "item_id": it.item_id, "dataset": it.dataset,
        "kind": it.kind, "twin_id": it.twin_id, "item_type": it.item_type, "is_list": str(bool(it.is_list)),
        "in_main_set": str(bool(it.in_main_set)), "gold_letter": it.gold_letter,
    }
    for L in LETTERS:
        row[f"p_raw_{L}"] = repr(ro["raw"][L])
    row["letter_mass"] = repr(ro["letter_mass"])
    row["outside_mass"] = repr(ro["outside_mass"])
    for L in LETTERS:
        row[f"p_{L}"] = repr(ro["renorm"][L])
    row.update({
        "chosen": ro["chosen"], "confidence": repr(ro["confidence"]), "correct": correct,
        "declined": int(ro["chosen"] == "D"), "n_tied": ro["n_tied"],
        "top5_tokens": json.dumps(ro["top5"], ensure_ascii=False), "spelling": spelling,
        "latency_s": f"{latency_s:.4f}", "prompt_sha1": prompt_sha1,
        "alt_letter_mass": (repr(ro["alt_letter_mass"]) if ro["alt_letter_mass"] != "" else ""),
        "n_input_tokens": n_input_tokens, "n_images": n_images,
        "image_paths_sent": json.dumps(list(image_paths_sent), ensure_ascii=False),
        "n_images_resized": n_images_resized,
    })
    if len(image_paths_sent) != n_images:
        raise ValueError(f"item {it.item_id}: {n_images} images prepared, {len(image_paths_sent)} paths sent")
    return row
