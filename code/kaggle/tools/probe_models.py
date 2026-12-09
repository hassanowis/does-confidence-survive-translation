"""Probe the five study models WITHOUT their weights: pinned commit and file sizes from the HF API, letter ids
resolved with the REAL tokenizers (runner code, real chat templates, English and Chinese prompts), and the number
of input tokens per SLAKE image size (for the compute estimate).

Downloads only tokenizer / processor / config files (a few MB each). MedGemma is gated: its tokenizer is read from
the ungated mirror unsloth/medgemma-4b-it, whose tokenizer.model and chat_template.jinja have the same blob hashes
as google/medgemma-4b-it (checked here through the API); its letter ids stay "provisional" until the Kaggle run
re-resolves them with the real files.

Usage (needs torchvision for the Qwen3-VL and InternVL processors):
  python -X utf8 code/kaggle/tools/probe_models.py --models-config code/config/models.json \
      --slake-imgs data/slake/imgs/imgs --out results/phase5/kaggle_smoke/model_probe.json
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from vqa_runner.items import Item  # noqa: E402
from vqa_runner.letters import resolve_letter_ids  # noqa: E402
from vqa_runner.prompt import render, single_turn_messages  # noqa: E402

NO_WEIGHTS = ["*.json", "*.jinja", "*.txt", "*.model", "tokenizer*", "vocab*", "merges*"]
TOKENIZER_SOURCE = {"medgemma_4b": ("unsloth/medgemma-4b-it", "9118034dee0620324cce8f2f6116aabd9b594134")}

EXAMPLE = Item(
    item_id="probe_1", dataset="slake", kind="answerable", twin_id="", image_paths=("x.jpg",),
    texts={"en": {"question": "Which organ is abnormal, heart or lung?",
                  "options": ["Lung", "Heart", "None of the above", "Cannot be determined from the image"]},
           "zh": {"question": "哪个器官不正常，心脏还是肺？",
                  "options": ["肺", "心脏", "以上都不是", "无法从图像中确定"]}},
    conditions=("EN_EN", "EN_ZH", "ZH_EN", "ZH_ZH"), gold_letter="A", item_type="nonbinary_closed")


def api(url):
    req = urllib.request.Request(url, headers={"User-Agent": "study-probe"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-config", required=True)
    ap.add_argument("--slake-imgs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from huggingface_hub import snapshot_download
    from PIL import Image
    from transformers import AutoProcessor

    cfg = json.loads(Path(a.models_config).read_text(encoding="utf-8"))
    sizes = {}
    for p in sorted(Path(a.slake_imgs).glob("xmlab*/source.jpg")):
        with Image.open(p) as im:
            sizes.setdefault(im.size, p)
    out = {"image_size_examples": {f"{w}x{h}": str(p.parent.name) for (w, h), p in sizes.items()}, "models": {}}
    for key, m in cfg["models"].items():
        rec = {"model_id": m["model_id"], "pinned_revision": m["revision"]}
        info = api(f"https://huggingface.co/api/models/{m['model_id']}?blobs=true")
        rec["api_sha_now"] = info["sha"]
        rec["api_sha_equals_pin"] = info["sha"] == m["revision"]
        rec["gated"] = info.get("gated")
        rec["safetensors_bytes"] = sum((s.get("size") or 0) for s in info["siblings"]
                                       if s["rfilename"].endswith(".safetensors"))
        src_id, src_rev = TOKENIZER_SOURCE.get(key, (m["model_id"], m["revision"]))
        rec["tokenizer_source"] = f"{src_id}@{src_rev}"
        path = snapshot_download(src_id, revision=src_rev, allow_patterns=NO_WEIGHTS,
                                 ignore_patterns=["*.safetensors", "model.safetensors.index.json"])
        proc = AutoProcessor.from_pretrained(path)
        tmpl = m["chat_template_override"]
        res = {}
        for cond in EXAMPLE.conditions:
            msgs, _ = single_turn_messages(EXAMPLE, cond)
            rendered = render(proc, msgs, tmpl)
            lr = resolve_letter_ids(proc.tokenizer, rendered)
            res[cond] = {"letter_ids": lr["letter_ids"], "spelling": lr["spelling"], "tokens": lr["tokens"],
                         "alt_letter_ids": lr["alt_letter_ids"], "alt_source": lr["alt_source"],
                         "standalone_setup_form": lr["standalone_setup_form"],
                         "standalone_setup_ids": lr["standalone_setup_ids"]}
            if cond == "EN_EN":
                res[cond]["rendered_example"] = rendered
        firsts = {json.dumps(v["letter_ids"], sort_keys=True) for v in res.values()}
        if len(firsts) != 1:
            raise RuntimeError(f"{key}: letter ids differ between conditions: {res}")
        rec["letter_resolution"] = res
        tok_counts = {}
        for (w, h), p in sorted(sizes.items()):
            with Image.open(p) as im:
                img = im.convert("RGB")
            per = {}
            for cond in ("EN_EN", "ZH_ZH"):
                msgs, _ = single_turn_messages(EXAMPLE, cond)
                rendered = render(proc, msgs, tmpl)
                add_special = not (proc.tokenizer.bos_token and rendered.startswith(proc.tokenizer.bos_token))
                kw = dict(text=[rendered], return_tensors="pt", add_special_tokens=add_special)
                kw["images"] = [[img]] if m["images_nested"] else [img]
                enc = proc(**kw)
                per[cond] = int(enc["input_ids"].shape[1])
            tok_counts[f"{w}x{h}"] = per
        rec["input_tokens_by_image_size"] = tok_counts
        out["models"][key] = rec
        print(key, rec["letter_resolution"]["EN_EN"]["letter_ids"], rec["letter_resolution"]["EN_EN"]["spelling"],
              tok_counts, flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("written", a.out)


if __name__ == "__main__":
    main()
