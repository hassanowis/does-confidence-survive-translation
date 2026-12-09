"""Model loading at the pinned commit and the one-forward-pass scorer.

Weights and processor files are downloaded with huggingface_hub.snapshot_download at the commit hash in
models.json, and loaded from that snapshot folder, so the files used are exactly the pinned ones (the folder name
is the commit hash, checked). Precisions: nf4 (4-bit NF4 with double quantisation, bitsandbytes; float16 compute,
float32 for MedGemma-4B per models.json quantisation.nf4.per_model), bf16 (16-bit weights, the MedGemma-4B
control), fp16 (not used by any study model since review round 1) and fp32_cpu (local smoke tests with tiny models
only). The last-position logits are always computed in float32 (quantisation.logits).
"""
from __future__ import annotations

import time
from pathlib import Path

ALLOW_PATTERNS = ["*.json", "*.safetensors", "*.jinja", "*.txt", "*.model", "tokenizer*", "vocab*", "merges*",
                  "*.tiktoken"]


def snapshot(entry: dict, token=None, local_files_only=False) -> str:
    from huggingface_hub import snapshot_download

    path = snapshot_download(entry["model_id"], revision=entry["revision"], allow_patterns=ALLOW_PATTERNS,
                             token=token, local_files_only=local_files_only)
    if Path(path).name != entry["revision"]:
        raise RuntimeError(f"snapshot folder {path} is not named after the pinned revision {entry['revision']}")
    if not any(Path(path).glob("*.safetensors")):
        raise RuntimeError(f"no safetensors weights in {path}")
    return path


DTYPE_NAMES = ("float16", "float32", "bfloat16")


def nf4_dtypes(models_cfg: dict, model_key: str) -> dict:
    """The NF4 compute dtype and the dtype of the unquantised modules for one model: the global setting of
    models.json quantisation.nf4, or its per_model entry (MedGemma-4B: float32, Gemma 3 overflows float16)."""
    q = models_cfg["quantisation"]["nf4"]
    per = q.get("per_model", {}).get(model_key, {})
    out = {"bnb_4bit_compute_dtype": per.get("bnb_4bit_compute_dtype", q["bnb_4bit_compute_dtype"]),
           "non_quantised_dtype": per.get("non_quantised_dtype", q["non_quantised_dtype"]),
           "source": "quantisation.nf4.per_model" if per else "quantisation.nf4"}
    for k in ("bnb_4bit_compute_dtype", "non_quantised_dtype"):
        if out[k] not in DTYPE_NAMES:
            raise ValueError(f"models.json {out['source']} {k} = {out[k]!r} not in {DTYPE_NAMES}")
    return out


def _torch_dtype(name: str):
    import torch

    return {"float16": torch.float16, "float32": torch.float32, "bfloat16": torch.bfloat16}[name]


def bnb_config(models_cfg: dict, model_key: str):
    from transformers import BitsAndBytesConfig

    q = models_cfg["quantisation"]["nf4"]
    d = nf4_dtypes(models_cfg, model_key)
    return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type=q["bnb_4bit_quant_type"],
                              bnb_4bit_use_double_quant=q["bnb_4bit_use_double_quant"],
                              bnb_4bit_compute_dtype=_torch_dtype(d["bnb_4bit_compute_dtype"]))


def load(entry: dict, models_cfg: dict, precision: str, model_key: str, token=None, local_files_only=False):
    import torch
    import transformers
    from transformers import AutoProcessor

    if precision not in entry["allowed_precisions"]:
        raise ValueError(f"precision {precision!r} not allowed for {entry['model_id']}: {entry['allowed_precisions']}")
    path = snapshot(entry, token=token, local_files_only=local_files_only)
    processor = AutoProcessor.from_pretrained(path)
    cls = getattr(transformers, entry["hf_class"])
    if precision == "nf4":
        nonq = _torch_dtype(nf4_dtypes(models_cfg, model_key)["non_quantised_dtype"])
        kwargs = dict(quantization_config=bnb_config(models_cfg, model_key), dtype=nonq, device_map={"": 0})
        device, dtype = torch.device("cuda:0"), nonq
    elif precision == "fp16":
        kwargs = dict(dtype=torch.float16, device_map={"": 0})
        device, dtype = torch.device("cuda:0"), torch.float16
    elif precision == "bf16":  # the 16-bit control of MedGemma-4B (models.json quantisation.bf16)
        kwargs = dict(dtype=torch.bfloat16, device_map={"": 0})
        device, dtype = torch.device("cuda:0"), torch.bfloat16
    elif precision == "fp32_cpu":
        kwargs = dict(dtype=torch.float32)
        device, dtype = torch.device("cpu"), torch.float32
    else:
        raise ValueError(f"unknown precision {precision!r}")
    t0 = time.time()
    model = cls.from_pretrained(path, **kwargs)
    model.eval()
    load_s = time.time() - t0
    mt = model.config.model_type
    if mt != entry["model_type"]:
        raise RuntimeError(f"{entry['model_id']}: loaded model_type {mt!r}, models.json says {entry['model_type']!r}")
    info = {"snapshot_path": path, "load_seconds": round(load_s, 1), "model_type": mt,
            "class": type(model).__name__, "attn_implementation": getattr(model.config, "_attn_implementation", None),
            "dtype": str(dtype), "device": str(device),
            "nf4_dtypes": nf4_dtypes(models_cfg, model_key) if precision == "nf4" else None}
    qc = getattr(model.config, "quantization_config", None)
    if precision == "nf4":
        if qc is None:
            raise RuntimeError("nf4 requested but the loaded model has no quantization_config")
        info["quantization_config"] = qc.to_dict() if hasattr(qc, "to_dict") else dict(qc)
        l4 = [m for m in model.modules() if type(m).__name__ == "Linear4bit"]
        if not l4:
            raise RuntimeError("nf4 requested but no Linear4bit module was created")
        info["n_linear4bit_modules"] = len(l4)
        cds = sorted({str(getattr(m, "compute_dtype", None)) for m in l4})
        want = str(_torch_dtype(nf4_dtypes(models_cfg, model_key)["bnb_4bit_compute_dtype"]))
        info["linear4bit_compute_dtypes"] = cds
        if cds != [want]:
            raise RuntimeError(f"Linear4bit compute dtypes {cds}, models.json asks for {want}")
    else:
        info["quantization_config"] = None
    if device.type == "cuda":
        info["gpu_memory_allocated_gb"] = round(torch.cuda.memory_allocated(0) / 1e9, 2)
    return model, processor, device, dtype, info


def capped_size(w: int, h: int, max_pixels: int):
    """models.json input_limits.resize: unchanged when w x h <= max_pixels, else floor(w s) x floor(h s) with
    s = sqrt(max_pixels / (w h)) (aspect ratio kept, never more than max_pixels pixels)."""
    import math

    if w <= 0 or h <= 0:
        raise ValueError(f"image size {w}x{h}")
    if w * h <= max_pixels:
        return w, h
    s = math.sqrt(max_pixels / (w * h))
    nw, nh = max(1, int(math.floor(w * s))), max(1, int(math.floor(h * s)))
    while nw * nh > max_pixels:  # floating-point guard; never needed for exact squares
        if nw >= nh:
            nw -= 1
        else:
            nh -= 1
    return nw, nh


def prepare_images(paths, bundle_root, entry: dict, processor, max_pixels: int):
    """Open the images, scale down any image above max_pixels (models.json input_limits), then the model's own
    pre-processing step. Returns (images, number of images scaled down)."""
    from PIL import Image

    if not (isinstance(max_pixels, int) and max_pixels > 0):
        raise ValueError(f"max_pixels must be a positive int, got {max_pixels!r}")
    imgs, n_resized = [], 0
    for p in paths:
        with Image.open(Path(bundle_root) / p) as im:
            im.load()
            img = im.convert("RGB")
        w, h = img.size
        nw, nh = capped_size(w, h, max_pixels)
        if (nw, nh) != (w, h):
            img = img.resize((nw, nh), Image.BICUBIC)
            n_resized += 1
        if entry["image_preprocessing"] == "pad_to_square_mean":
            # LLaVA's expand2square (image_aspect_ratio "pad" in the original LLaVA-Med config)
            w, h = img.size
            if w != h:
                mean = processor.image_processor.image_mean
                bg = tuple(int(x * 255) for x in mean)
                side = max(w, h)
                canvas = Image.new("RGB", (side, side), bg)
                canvas.paste(img, ((side - w) // 2, (side - h) // 2))
                img = canvas
        elif entry["image_preprocessing"] != "processor_default":
            raise ValueError(f"unknown image_preprocessing {entry['image_preprocessing']!r}")
        imgs.append(img)
    return imgs, n_resized


class Scorer:
    """One model, one processor; every call is a fresh, independent forward pass (no state is kept)."""

    def __init__(self, model, processor, entry, device, dtype):
        import inspect

        self.model, self.processor, self.entry = model, processor, entry
        self.device, self.dtype = device, dtype
        self.tok = processor.tokenizer
        self.chat_template = entry["chat_template_override"]  # None: the processor's own template
        params = inspect.signature(model.forward).parameters
        self.pass_use_cache = "use_cache" in params
        cfg = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
        cap = getattr(cfg, "final_logit_softcapping", None)
        self.softcap = float(cap) if cap else None
        self.last_head_check = None

    def encode(self, rendered: str, images: list, where: str):
        from .prompt import add_special_tokens_for, check_bos, check_tail

        add_special = add_special_tokens_for(self.tok, rendered)
        kwargs = dict(text=[rendered], return_tensors="pt", add_special_tokens=add_special)
        if images:
            kwargs["images"] = [images] if self.entry["images_nested"] else images
        inputs = self.processor(**kwargs)
        ids = inputs["input_ids"][0].tolist()
        check_bos(self.tok, ids, where)
        check_tail(self.tok, ids, where)
        return inputs, len(ids)

    HEAD_CHUNK = 16384          # vocabulary rows upcast to float32 at a time (bounded extra memory)
    HEAD_REL_TOL = 0.02         # models.json quantisation.logits: |float32 - model| <= 0.02 x (1 + |model logit|)

    def logits_last(self, inputs):
        """Last-position logits in float32 (models.json quantisation.logits).

        The input of the output head (the final normed hidden state, already cut to the last position by
        logits_to_keep=1) is captured with a forward pre-hook and multiplied by the head's weight upcast to float32,
        chunk by chunk; bias and final soft-capping are applied as the model does. The model's own logits (float16
        on the T4) must agree within the tolerance on every vocabulary entry; a larger difference means a step of
        the model's head that this code does not reproduce, and the run stops."""
        import torch

        batch = {}
        for k, v in inputs.items():
            if isinstance(v, torch.Tensor):
                v = v.to(self.device)
                if torch.is_floating_point(v):
                    v = v.to(self.dtype)
            batch[k] = v
        extra = {"logits_to_keep": 1}
        if self.pass_use_cache:
            extra["use_cache"] = False
        head = self.model.get_output_embeddings()
        if not isinstance(head, torch.nn.Linear) or type(head).__name__ != "Linear":
            raise RuntimeError(f"output head is {type(head).__name__}, not a plain torch Linear: its weight cannot be "
                               f"upcast for the float32 logits")
        captured = []
        handle = head.register_forward_pre_hook(lambda mod, args: captured.append(args[0].detach()))
        try:
            with torch.inference_mode():
                out = self.model(**batch, **extra)
        finally:
            handle.remove()
        lg = out.logits
        if lg.dim() != 3 or lg.shape[0] != 1:
            raise RuntimeError(f"unexpected logits shape {tuple(lg.shape)}")
        if len(captured) != 1:
            raise RuntimeError(f"the output head ran {len(captured)} times in one forward pass, expected once")
        h = captured[0]
        if h.dim() != 3 or h.shape[0] != 1:
            raise RuntimeError(f"unexpected hidden-state shape at the output head {tuple(h.shape)}")
        model_last = lg[0, -1].detach().to(torch.float32)
        n_bad = int((~torch.isfinite(model_last)).sum().item())
        if n_bad:
            raise FloatingPointError(f"{n_bad} non-finite logits of {model_last.numel()} from the model "
                                     f"(dtype {lg.dtype})")
        with torch.inference_mode():
            hv = h[0, -1].to(torch.float32)
            w = head.weight
            vocab = w.shape[0]
            if model_last.numel() != vocab:
                raise RuntimeError(f"model logits have {model_last.numel()} entries, the head weight {vocab} rows")
            logits32 = torch.empty(vocab, dtype=torch.float32, device=w.device)
            for s in range(0, vocab, self.HEAD_CHUNK):
                logits32[s:s + self.HEAD_CHUNK] = w[s:s + self.HEAD_CHUNK].to(torch.float32) @ hv.to(w.device)
            if head.bias is not None:
                logits32 += head.bias.to(torch.float32)
            if self.softcap:
                logits32 = torch.tanh(logits32 / self.softcap) * self.softcap
            model_last = model_last.to(logits32.device)
            diff = (logits32 - model_last).abs()
            bad = diff > self.HEAD_REL_TOL * (1.0 + model_last.abs())
            if bool(bad.any()):
                i = int(torch.argmax(diff).item())
                raise RuntimeError(f"float32 head logits disagree with the model's logits at {int(bad.sum())} of "
                                   f"{vocab} entries (largest at id {i}: {float(logits32[i])} vs "
                                   f"{float(model_last[i])}); a step of the output head is not reproduced")
        self.last_head_check = {"max_abs_diff": float(diff.max().item()), "model_logits_dtype": str(lg.dtype)}
        return logits32

    def decode_token(self, i: int):
        return self.tok.convert_ids_to_tokens(i), self.tok.decode([i], skip_special_tokens=False)

    def generate(self, rendered: str, images: list, where: str, max_new_tokens: int, do_sample: bool, seed=None):
        import torch

        inputs, n = self.encode_for_generation(rendered, images, where)
        batch = {k: (v.to(self.device).to(self.dtype) if torch.is_floating_point(v) else v.to(self.device))
                 for k, v in inputs.items() if isinstance(v, torch.Tensor)}
        gen_kwargs = dict(max_new_tokens=max_new_tokens, do_sample=do_sample)
        if not do_sample:
            gen_kwargs.update(temperature=None, top_p=None, top_k=None)
        if seed is not None:
            torch.manual_seed(seed)
        with torch.inference_mode():
            out = self.model.generate(**batch, **gen_kwargs)
        new = out[0, batch["input_ids"].shape[1]:].tolist()
        return self.tok.decode(new, skip_special_tokens=True), n

    def encode_for_generation(self, rendered: str, images: list, where: str):
        from .prompt import add_special_tokens_for, check_bos

        add_special = add_special_tokens_for(self.tok, rendered)
        kwargs = dict(text=[rendered], return_tensors="pt", add_special_tokens=add_special)
        if images:
            kwargs["images"] = [images] if self.entry["images_nested"] else images
        inputs = self.processor(**kwargs)
        ids = inputs["input_ids"][0].tolist()
        check_bos(self.tok, ids, where)
        return inputs, len(ids)
