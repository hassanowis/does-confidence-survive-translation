"""Test support for test_multi_gpu.py (not a test module): a deterministic stand-in model and test hooks.

The stand-in has no weights and needs no torchvision: its logits depend only on the prompt text, so a split run and a
single-worker run must give identical rows. It replaces what test_round3.py's fake_model fixture replaces (model
loading, the scorer, image preparation, letter resolution, template rendering, the environment and GPU checks) and
also the snapshot download. Prompt markers: BADSPELL (the other spelling of the letters carries more mass: A4a fails),
DECLINE (D on top), LONGPROMPT (99,999 input tokens: above every token ceiling), LOWMASS (letter logits 5 lower: about
two thirds of the mass outside the letters; stateless part 5).

install(setter, model_key, bundle) is called with monkeypatch.setattr in the pytest process and with setattr in a
worker process (mgpu_worker_entry.py). install_test_hooks(setter, spec) adds, from environment variables set by the
test: STUDY_TEST_DELAY_S ("<worker>:<seconds>" or "<seconds>"): sleep before every forward pass; STUDY_TEST_DIE
("<worker>:<n>[:cut]"): that worker dies (os._exit(3)) at its pass n + 1, after n rows, optionally leaving a cut-off
line in its raw_predictions.csv as a killed process can; STUDY_TEST_DIE_AT_LOAD ("<worker>:1"): that worker dies
(os._exit(77)) when it starts loading its model. Every worker writes env_seen.json (booleans only: whether a
Hugging Face token variable is in its environment, and its CUDA_VISIBLE_DEVICES / HF_HUB_OFFLINE)."""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

KAGGLE = Path(__file__).resolve().parents[1]
PROJECT = KAGGLE.parents[1]
MODELS_JSON = PROJECT / "code" / "config" / "models.json"
ALT = {"A": 32, "B": 33, "C": 34, "D": 35}
CALLS = {"snapshot_token_given": [], "loads": 0}
STATE = {}


def letter_ids(model_key: str) -> dict:
    m = json.loads(MODELS_JSON.read_text(encoding="utf-8"))
    return {k: int(v) for k, v in m["models"][model_key]["letter_ids"]["letter_ids"].items()}


def _h(text: str) -> int:
    return int(hashlib.sha1(text.encode("utf-8")).hexdigest()[:8], 16)


def fake_logits(text: str, let: dict):
    import torch

    vocab = max(max(let.values()), max(ALT.values())) + 50
    x = torch.zeros(vocab, dtype=torch.float32)
    abc = ["A", "B", "C"]
    r = _h(text) % 3
    rot = abc[r:] + abc[:r]
    top = {rot[0]: 10.0, rot[1]: 9.0, rot[2]: 8.0, "D": 7.0}
    top[rot[0]] += (_h(text + "|f") % 1000) / 2000.0     # a text-dependent, tie-free probability
    if "DECLINE" in text:
        top["D"] = 11.0
    if "LOWMASS" in text:                                  # most of the mass outside the letters (stateless part 5)
        top = {L: v - 5.0 for L, v in top.items()}
    if any(f"Answer: {L}" in text for L in "ABCD"):        # a shared context (stateless part 2) moves the output
        top["D"] += 2.5
    if "BADSPELL" in text:
        for L in "ABCD":
            x[ALT[L]] = top[L]
            x[let[L]] = top[L] - 4.0
    else:
        for L in "ABCD":
            x[let[L]] = top[L]
    return x


class FakeProcessor:
    tokenizer = None
    chat_template = "fake chat template"

    def apply_chat_template(self, msgs, **kw):
        return json.dumps(msgs, ensure_ascii=False)


def _repro_gold():
    """{image folder: [(question, gold)]} of the repro subset, and the set of (folder, question) answered right: the
    first round(0.786 n) keys in hash order, so the stand-in's accuracy is 0.786 up to rounding."""
    if "repro_gold" not in STATE:
        rows = json.loads((Path(STATE["bundle"]) / "repro" / "slake_test.json").read_text(encoding="utf-8"))
        g = {}
        for r in rows:
            if r["q_lang"] == "en" and r["answer"].strip().lower() in ("yes", "no"):
                g.setdefault(r["img_name"].split("/")[0], []).append((r["question"], r["answer"].strip().lower()))
        keys = sorted({f"{d}|{q}" for d, qa in g.items() for q, _ in qa}, key=lambda k: (_h(k), k))
        STATE["repro_gold"] = g
        STATE["repro_right"] = set(keys[:round(0.786 * len(keys))])
    return STATE["repro_gold"]


class FakeScorer:
    def __init__(self, model, processor, entry, device, dtype):
        self.chat_template = None
        self.processor = processor
        self.let = STATE["let"]

    def encode(self, rendered, images, where):
        return {"text": rendered}, (99999 if "LONGPROMPT" in rendered else 100 + _h(rendered) % 50)

    def logits_last(self, inputs):
        return fake_logits(inputs["text"], self.let)

    def decode_token(self, i):
        return f"t{i}", f"t{i}"

    def generate(self, rendered, images, where, max_new_tokens, do_sample, seed=None):
        """Repro stand-in: the gold answer for about 78.6 % of the questions (chosen by a hash), else the other."""
        img_dir = str(images[0]).split("/")[2]
        cands = [(q, a) for q, a in _repro_gold().get(img_dir, []) if json.dumps(q, ensure_ascii=False)[1:-1]
                 in rendered]
        if not cands:
            raise RuntimeError(f"fake generate: no repro question of {img_dir} in the prompt")
        q, gold = max(cands, key=lambda c: len(c[0]))
        right = f"{img_dir}|{q}" in STATE["repro_right"]
        ans = gold if right else ("no" if gold == "yes" else "yes")
        return ans.capitalize(), 100 + _h(rendered) % 50


def fake_load(entry, cfg, precision, key, token=None, local_files_only=False):
    CALLS["loads"] += 1
    return None, FakeProcessor(), "cpu", None, {"fake_model": True, "load_seconds": 0.0}


def fake_snapshot(entry, token=None, local_files_only=False):
    CALLS["snapshot_token_given"].append(token is not None)
    return "fake-snapshot-folder"


def install(setter, model_key: str, bundle) -> None:
    import vqa_runner.models as M
    import vqa_runner.runner as R
    import vqa_runner.session as SE
    import vqa_runner.stateless as S

    let = letter_ids(model_key)
    STATE.update(let=let, bundle=str(bundle))
    STATE.pop("repro_gold", None)

    def resolve(tok, rendered):
        return {"letter_ids": dict(let), "spelling": "space+letter", "alt_letter_ids": dict(ALT)}

    def render(processor, msgs, tmpl=None):
        return json.dumps(msgs, ensure_ascii=False)

    for mod in (R, SE):
        setter(mod, "environment_check", lambda cfg, strict=True: {"fake_environment": True})
        setter(mod, "gpu_check", lambda cfg, require=True, probe_bf16=True: {"fake_gpu": True, "cuda_available": False,
                                                                             "bf16_probe_run": probe_bf16})
    for mod in (R, S):
        setter(mod, "render", render)
        setter(mod, "resolve_letter_ids", resolve)
    setter(M, "load", fake_load)
    setter(M, "snapshot", fake_snapshot)
    setter(M, "Scorer", FakeScorer)
    setter(M, "prepare_images", lambda sent, bundle_, entry, proc, mp: (list(sent), 0))


def _for_worker(value: str, worker: int):
    """'<worker>:<rest>[,<worker>:<rest>...]' -> the rest of the part naming this worker; a value without ':' applies
    to every worker."""
    if not value:
        return None
    if ":" not in value:
        return value
    for part in value.split(","):
        w, rest = part.split(":", 1)
        if int(w) == worker:
            return rest
    return None


def install_test_hooks(setter, spec: dict) -> None:
    import vqa_runner.models as M

    worker = int(spec["worker"])
    shard = Path(spec["shard_dir"])
    seen = {"hf_token_variable_present": any(k in os.environ for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN",
                                                                       "HUGGINGFACE_HUB_TOKEN")),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "hf_hub_offline": os.environ.get("HF_HUB_OFFLINE")}
    (shard / "env_seen.json").write_text(json.dumps(seen), encoding="utf-8")
    die_load = _for_worker(os.environ.get("STUDY_TEST_DIE_AT_LOAD", ""), worker)
    if die_load is not None:   # "<worker>:1": that worker dies (os._exit(77)) when it starts loading its model
        def dying_load(*a, **kw):
            os._exit(77)
        setter(M, "load", dying_load)
    delay = _for_worker(os.environ.get("STUDY_TEST_DELAY_S", ""), worker)
    die = _for_worker(os.environ.get("STUDY_TEST_DIE", ""), worker)
    if delay is None and die is None:
        return
    n_die, cut = None, False
    if die is not None:
        parts = die.split(":")
        n_die, cut = int(parts[0]), (len(parts) > 1 and parts[1] == "cut")
    base = M.Scorer
    counter = {"n": 0}

    class Hooked(base):
        def logits_last(self, inputs):
            counter["n"] += 1
            if n_die is not None and counter["n"] > n_die:
                if cut:
                    with open(shard / "raw_predictions.csv", "a", encoding="utf-8", newline="") as fh:
                        fh.write("main,cut-off line of a killed worker")
                        fh.flush()
                os._exit(3)
            if delay is not None:
                time.sleep(float(delay))
            return super().logits_last(inputs)

    setter(M, "Scorer", Hooked)
