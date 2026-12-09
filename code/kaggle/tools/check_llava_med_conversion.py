"""Check that the community conversion chaoyinshe/llava-med-v1.5-mistral-7b-hf carries the weights of
microsoft/llava-med-v1.5-mistral-7b unchanged, without downloading either model (HTTP range reads of the
safetensors headers and of byte ranges of chosen tensors; a few MB in all).

For each pair of tensor names (original -> converted) the dtype and shape must agree (embed_tokens and lm_head:
the converted matrix has 64 more rows, 32000 -> 32064, the added <image> and <pad> rows padded to 64) and the
SHA-256 of the compared byte range must be identical. Writes a JSON report; raises on any difference.

Usage: python code/kaggle/tools/check_llava_med_conversion.py --out results/phase5/kaggle_smoke/llava_med_conversion_check.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import urllib.request
from pathlib import Path

ORIG = ("microsoft/llava-med-v1.5-mistral-7b", "91bb16c122001ddc9cf1fd36ce1dae09448943a2")
CONV = ("chaoyinshe/llava-med-v1.5-mistral-7b-hf", "627be53734c667cbb1669608dac747a4485a22d7")
MB = 1 << 20

PAIRS = [
    ("model.norm.weight", "language_model.model.norm.weight", None),
    ("model.layers.0.input_layernorm.weight", "language_model.model.layers.0.input_layernorm.weight", None),
    ("model.layers.31.post_attention_layernorm.weight",
     "language_model.model.layers.31.post_attention_layernorm.weight", None),
    ("model.layers.15.self_attn.q_proj.weight", "language_model.model.layers.15.self_attn.q_proj.weight", 2 * MB),
    ("model.layers.31.mlp.down_proj.weight", "language_model.model.layers.31.mlp.down_proj.weight", 2 * MB),
    ("model.mm_projector.0.weight", "multi_modal_projector.linear_1.weight", 2 * MB),
    ("model.mm_projector.0.bias", "multi_modal_projector.linear_1.bias", None),
    ("model.mm_projector.2.bias", "multi_modal_projector.linear_2.bias", None),
    ("model.vision_tower.vision_tower.vision_model.embeddings.class_embedding",
     "vision_tower.vision_model.embeddings.class_embedding", None),
    ("model.vision_tower.vision_tower.vision_model.post_layernorm.weight",
     "vision_tower.vision_model.post_layernorm.weight", None),
    ("model.vision_tower.vision_tower.vision_model.encoder.layers.23.mlp.fc2.bias",
     "vision_tower.vision_model.encoder.layers.23.mlp.fc2.bias", None),
    ("model.embed_tokens.weight", "language_model.model.embed_tokens.weight", 2 * MB),
    ("lm_head.weight", "language_model.lm_head.weight", 2 * MB),
]
EXTRA_ROWS_OK = {"model.embed_tokens.weight", "lm_head.weight"}


def get_range(url, start, end):
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}", "User-Agent": "study-check"})
    with urllib.request.urlopen(req, timeout=120) as r:
        data = r.read()
    if len(data) != end - start + 1:
        raise RuntimeError(f"range {start}-{end} of {url}: got {len(data)} bytes")
    return data


def header(url):
    n = struct.unpack("<Q", get_range(url, 0, 7))[0]
    return json.loads(get_range(url, 8, 8 + n - 1).decode("utf-8")), 8 + n


def index(repo, rev):
    url = f"https://huggingface.co/{repo}/resolve/{rev}/model.safetensors.index.json"
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "study-check"}), timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))["weight_map"]


def tensor_bytes(repo, rev, wmap, name, limit, cache):
    f = wmap[name]
    url = f"https://huggingface.co/{repo}/resolve/{rev}/{f}"
    if url not in cache:
        cache[url] = header(url)
    hdr, base = cache[url]
    meta = hdr[name]
    s, e = meta["data_offsets"]
    n = e - s if limit is None else min(limit, e - s)
    data = get_range(url, base + s, base + s + n - 1)
    # the last rows of the original embed/lm_head matrices (rows 31936-31999) as well, when a limit is used
    tail = None
    if limit is not None and name in ("model.embed_tokens.weight", "lm_head.weight",
                                      "language_model.model.embed_tokens.weight", "language_model.lm_head.weight"):
        row = meta["shape"][1] * 2
        t0 = base + s + 31936 * row
        tail = get_range(url, t0, t0 + 64 * row - 1)
    return meta, data, tail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    wo, wc = index(*ORIG), index(*CONV)
    cache, results, problems = {}, [], []
    for on, cn, limit in PAIRS:
        mo, do, to = tensor_bytes(*ORIG, wo, on, limit, cache)
        mc, dc, tc = tensor_bytes(*CONV, wc, cn, limit, cache)
        rec = {"original": on, "converted": cn, "dtype": [mo["dtype"], mc["dtype"]],
               "shape": [mo["shape"], mc["shape"]], "bytes_compared": len(do),
               "sha256_original": hashlib.sha256(do).hexdigest(), "sha256_converted": hashlib.sha256(dc).hexdigest()}
        rec["equal"] = do == dc
        if to is not None:
            rec["last_64_original_rows_equal"] = to == tc
            if to != tc:
                problems.append(f"{on}: rows 31936-31999 differ")
        if mo["dtype"] != mc["dtype"]:
            problems.append(f"{on}: dtype {mo['dtype']} vs {mc['dtype']}")
        if mo["shape"] != mc["shape"]:
            if not (on in EXTRA_ROWS_OK and mc["shape"][0] == mo["shape"][0] + 64 and mc["shape"][1:] == mo["shape"][1:]):
                problems.append(f"{on}: shape {mo['shape']} vs {mc['shape']}")
        if not rec["equal"]:
            problems.append(f"{on}: bytes differ")
        results.append(rec)
    report = {"original": f"{ORIG[0]}@{ORIG[1]}", "converted": f"{CONV[0]}@{CONV[1]}",
              "tensor_count_original": len(wo), "tensor_count_converted": len(wc),
              "pairs_checked": len(results), "all_equal": not problems, "problems": problems, "pairs": results}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"checked {len(results)} tensor pairs; problems: {problems}")
    if problems:
        raise RuntimeError(f"the conversion does not carry the original weights unchanged: {problems}")


if __name__ == "__main__":
    main()
