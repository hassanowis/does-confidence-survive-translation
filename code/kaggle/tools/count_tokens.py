"""Count the input tokens of every item x condition per study model, with the REAL processors (files only, no
weights) and the runner's own prompt and image code, under models.json input_limits (pixel cap, token ceiling).

Planning only: the runner decides the ceiling at run time from its own encoding. This tool tells the user, before
any run, which items each model would exclude and how many tokens the runs hold (compute_estimate.json reads it).

Exact and fast by decomposition (checked on a sample, see below): for these five processors every image expands
to a token count that depends only on that image, so
    tokens(task) = tokens(prompt of the task with k copies of a small reference image R) + sum_i c(I_i),
    c(I) = tokens(one-image probe prompt with I) - tokens(the same prompt with R).
For a sample of tasks (every task with the most images and a seeded random sample) the direct count with the real
images is computed too; any difference stops the tool.

Usage (one model per call, so the five can run in parallel; needs torchvision for Qwen3-VL and InternVL):
  python -X utf8 code/kaggle/tools/count_tokens.py --model qwen3_vl_8b \
      --items data/slake/derived/eval_items.csv=data/slake/derived/bundle \
      --items data/added/eval_items_added.csv=data/added/bundle_images --out-dir results/phase5/kaggle_smoke/tokens
  python -X utf8 code/kaggle/tools/count_tokens.py --summarise --out-dir results/phase5/kaggle_smoke/tokens \
      --summary results/phase5/kaggle_smoke/added_token_counts_summary.json
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
PROJECT = HERE.parents[2]

from vqa_runner.items import Item, images_for, read_items  # noqa: E402
from vqa_runner.models import capped_size, prepare_images  # noqa: E402
from vqa_runner.prompt import (add_special_tokens_for, render, single_turn_messages,  # noqa: E402
                                  user_message, assistant_message)

NO_WEIGHTS = ["*.json", "*.jinja", "*.txt", "*.model", "tokenizer*", "vocab*", "merges*"]
# MedGemma is gated: its processor files are read from the ungated mirror (same tokenizer.model and chat template
# blobs, model_probe.json); the Kaggle run uses the real files.
PROCESSOR_SOURCE = {"medgemma_4b": ("unsloth/medgemma-4b-it", "9118034dee0620324cce8f2f6116aabd9b594134")}
TASK_COLUMNS = ["model_key", "dataset", "item_id", "condition", "n_images", "n_images_resized", "n_input_tokens",
                "vision_patches", "vision_seq_sq", "ceiling", "over_ceiling"]
IMAGE_COLUMNS = ["model_key", "image", "width", "height", "sent_width", "sent_height", "resized", "tokens_vs_ref",
                 "vision_patches", "vision_seq_sq"]
PROBE = Item(item_id="probe", dataset="probe", kind="answerable", twin_id="", image_paths=("x",),
             texts={"en": {"question": "Q?", "options": ["a", "b", "c", "d"]}}, conditions=("EN_EN",),
             gold_letter="A", item_type="open_single")


def vision_units(family: str, enc) -> tuple:
    """(vision patches, sum over encoder sequences of length^2) of ONE image's processor output."""
    if family == "qwen3_vl":
        t, h, w = (int(x) for x in enc["image_grid_thw"][0].tolist())
        p = t * h * w
        return p, p * p  # full attention over the image's patches assumed (upper bound if windowed)
    if family == "internvl":
        tiles = int(enc["pixel_values"].shape[0])
        return tiles * 1025, tiles * 1025 * 1025  # 448/14 = 32 -> 1024 patches + CLS per tile, attention per tile
    if family == "llava_next":
        pv = enc["pixel_values"]
        crops = int(pv.shape[1]) if pv.dim() == 5 else int(pv.shape[0])
        return crops * 577, crops * 577 * 577  # CLIP-L/14 at 336: 576 patches + CLS per crop
    if family == "gemma3":
        return 4096, 4096 * 4096  # SigLIP at 896/14 = 64 x 64 patches, no CLS
    if family == "llava":
        return 577, 577 * 577
    raise ValueError(f"unknown family {family!r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--items", action="append", default=[], help="ITEM_CSV=IMAGE_ROOT (repeatable)")
    ap.add_argument("--models-config", default=str(PROJECT / "code" / "config" / "models.json"))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--verify-n", type=int, default=40)
    ap.add_argument("--summarise", action="store_true")
    ap.add_argument("--summary")
    a = ap.parse_args()
    cfg = json.loads(Path(a.models_config).read_text(encoding="utf-8"))
    out_dir = Path(a.out_dir)
    if a.summarise:
        return summarise(cfg, out_dir, Path(a.summary))
    if a.model not in cfg["models"]:
        raise ValueError(f"--model must be one of {sorted(cfg['models'])}")
    count_model(cfg, a.model, a.items, out_dir, a.verify_n)


def count_model(cfg, key, item_specs, out_dir: Path, verify_n: int):
    from huggingface_hub import snapshot_download
    from PIL import Image
    from transformers import AutoProcessor

    m = cfg["models"][key]
    il = cfg["input_limits"]
    cap, ceiling = il["max_image_pixels"], il["max_input_tokens"][key]
    src_id, src_rev = PROCESSOR_SOURCE.get(key, (m["model_id"], m["revision"]))
    path = snapshot_download(src_id, revision=src_rev, allow_patterns=NO_WEIGHTS,
                             ignore_patterns=["*.safetensors", "model.safetensors.index.json"])
    proc = AutoProcessor.from_pretrained(path)
    tok = proc.tokenizer
    tmpl = m["chat_template_override"]

    def n_tokens(rendered, images):
        kw = dict(text=[rendered], return_tensors="pt", add_special_tokens=add_special_tokens_for(tok, rendered))
        if images:
            kw["images"] = [images] if m["images_nested"] else images
        enc = proc(**kw)
        return int(enc["input_ids"].shape[1]), enc

    ref = Image.new("RGB", (64, 64), (128, 128, 128))
    probe_rendered = render(proc, [user_message("Q?", 1), assistant_message("Answer:")], tmpl)
    n_ref, _ = n_tokens(probe_rendered, [ref])
    out_dir.mkdir(parents=True, exist_ok=True)
    img_cache = {}
    rows, t0 = [], time.time()
    tasks = []
    for spec in item_specs:
        f, root = spec.split("=", 1)
        items = read_items(Path(f), Path(root))
        for it in items:
            for c in it.conditions:
                tasks.append((it, c, Path(root)))
    print(f"[{key}] {len(tasks)} tasks; processor from {src_id}@{src_rev}", flush=True)

    def image_info(root, rel):
        k = (str(root), rel)
        if k not in img_cache:
            imgs, n_res = prepare_images([rel], root, m, proc, cap)
            n1, enc = n_tokens(probe_rendered, imgs)
            with Image.open(root / rel) as im:
                w, h = im.size
            pv, sq = vision_units(m["family"], enc)
            img_cache[k] = {"image": rel, "width": w, "height": h, "sent_width": imgs[0].size[0],
                            "sent_height": imgs[0].size[1], "resized": n_res, "tokens_vs_ref": n1 - n_ref,
                            "vision_patches": pv, "vision_seq_sq": sq, "_img": None}
        return img_cache[k]

    for n, (it, c, root) in enumerate(tasks):
        sent = images_for(it, c)
        infos = [image_info(root, p) for p in sent]
        msgs, _ = single_turn_messages(it, c)
        rendered = render(proc, msgs, tmpl)
        base, _ = n_tokens(rendered, [ref] * len(sent))
        total = base + sum(i["tokens_vs_ref"] for i in infos)
        rows.append({"model_key": key, "dataset": it.dataset, "item_id": it.item_id, "condition": c,
                     "n_images": len(sent), "n_images_resized": sum(i["resized"] for i in infos),
                     "n_input_tokens": total, "vision_patches": sum(i["vision_patches"] for i in infos),
                     "vision_seq_sq": sum(i["vision_seq_sq"] for i in infos), "ceiling": ceiling,
                     "over_ceiling": int(total > ceiling)})
        if (n + 1) % 1000 == 0:
            print(f"[{key}] {n + 1}/{len(tasks)} tasks, {time.time() - t0:.0f} s", flush=True)
    # verification of the decomposition on a sample: direct counts with the real images
    order = sorted(range(len(tasks)), key=lambda i: (-rows[i]["n_images"],
                                                     hashlib.sha256(f"{i}|verify".encode()).hexdigest()))
    sample = order[:verify_n // 2] + sorted(order[verify_n // 2:],
                                            key=lambda i: hashlib.sha256(f"{i}|r".encode()).hexdigest())[:verify_n // 2]
    checks = []
    for i in sample:
        it, c, root = tasks[i]
        sent = images_for(it, c)
        imgs, _ = prepare_images(sent, root, m, proc, cap)
        msgs, _ = single_turn_messages(it, c)
        direct, _ = n_tokens(render(proc, msgs, tmpl), imgs)
        checks.append({"item_id": it.item_id, "condition": c, "n_images": len(sent), "direct": direct,
                       "decomposed": rows[i]["n_input_tokens"]})
    bad = [x for x in checks if x["direct"] != x["decomposed"]]
    if bad:
        raise RuntimeError(f"[{key}] decomposition differs from the direct count on {len(bad)} of {len(checks)} "
                           f"sampled tasks: {bad[:5]}")
    with open(out_dir / f"tasks_{key}.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=TASK_COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    with open(out_dir / f"images_{key}.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=IMAGE_COLUMNS, lineterminator="\n", extrasaction="ignore")
        w.writeheader()
        for k in sorted(img_cache):
            w.writerow({"model_key": key, **img_cache[k]})
    meta = {"model_key": key, "processor_source": f"{src_id}@{src_rev}", "tasks": len(rows),
            "unique_images": len(img_cache), "max_image_pixels": cap, "ceiling": ceiling,
            "reference_image_tokens_in_probe_prompt": n_ref, "decomposition_check": {"sampled": len(checks),
                                                                                    "differences": 0,
                                                                                    "max_images_sampled":
                                                                                        max(x["n_images"]
                                                                                            for x in checks)},
            "seconds": round(time.time() - t0, 1)}
    (out_dir / f"meta_{key}.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(meta), flush=True)


def summarise(cfg, out_dir: Path, summary_path: Path):
    import collections

    out = {"note": ("Planning counts from tools/count_tokens.py (real processors, files only; MedGemma from the "
                    "ungated mirror). The runner decides the ceiling at run time from its own encoding."),
           "input_limits": {k: cfg["input_limits"][k] for k in ("status", "max_image_pixels", "max_input_tokens")},
           "models": {}}
    for key in cfg["models"]:
        p = out_dir / f"tasks_{key}.csv"
        if not p.is_file():
            raise FileNotFoundError(f"{p} missing: run --model {key} first")
        with open(p, encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        meta = json.loads((out_dir / f"meta_{key}.json").read_text(encoding="utf-8"))
        by_ds = collections.defaultdict(list)
        for r in rows:
            by_ds[r["dataset"]].append(r)
        rec = {"meta": meta, "datasets": {}}
        for ds, rs in sorted(by_ds.items()):
            toks = sorted(int(r["n_input_tokens"]) for r in rs)
            over_items = sorted({r["item_id"] for r in rs if int(r["over_ceiling"])})
            items = {r["item_id"] for r in rs}
            excl_tasks = sum(1 for r in rs if r["item_id"] in set(over_items))
            rec["datasets"][ds] = {
                "tasks": len(rs), "items": len(items), "tokens_total": sum(toks), "tokens_max": toks[-1],
                "tokens_median": toks[len(toks) // 2], "tokens_p99": toks[min(len(toks) - 1, int(0.99 * len(toks)))],
                "tasks_with_resized_images": sum(1 for r in rs if int(r["n_images_resized"])),
                "items_over_ceiling": len(over_items), "tasks_excluded_with_them": excl_tasks,
                "items_over_ceiling_examples": over_items[:10],
                "items_over_32768": len({r["item_id"] for r in rs if int(r["n_input_tokens"]) > 32768}),
                "items_over_8192": len({r["item_id"] for r in rs if int(r["n_input_tokens"]) > 8192})}
        out["models"][key] = rec
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    for k, v in out["models"].items():
        print(k, {ds: (d["tasks"], d["tokens_max"], d["items_over_ceiling"]) for ds, d in v["datasets"].items()})


if __name__ == "__main__":
    main()
