"""Estimate T4 hours per model and run from the counted input tokens and vision patches (tools/count_tokens.py) and
the architectures in each pinned config.json.

NOT a measurement: no GPU is available locally. The notebook times the first 50 real passes and projects the run;
use that number. Assumptions (all written into the output):
- FLOPs per pass = language model 2 x (linear parameters) x (input tokens) + attention 4 x layers x tokens^2 x
  (heads x head_dim) + output head 2 x hidden x vocabulary (one position, logits_to_keep = 1)
  + vision encoder 2 x (linear parameters per layer x layers) x (patches) + attention 4 x layers x width x
  (sum over encoder sequences of length^2): Qwen3-VL one sequence per image (full attention assumed, an upper
  bound), InternVL3 one per 448 px tile (1,025 incl. CLS), LLaVA-NeXT and LLaVA-Med one per 336 px crop (577),
  MedGemma one per image (4,096 patches at 896 px). Patches and tokens come from the real processors.
- effective T4 throughput by arithmetic type: float16 (tensor cores; NF4 dequantised to float16) 12-25 TFLOP/s;
  float32 and bfloat16 (no tensor cores on the T4; peak float32 8.1 TFLOP/s) 3-7 TFLOP/s; plus 0.10 to 0.25 s
  per pass for image preprocessing, the per-layer dequantisation and Python.
- MedGemma-4B NF4 computes in float32 and its 16-bit control in bfloat16 (models.json quantisation).
- planning size: n = 3,080 answerable and n_U = 500 unanswerable SLAKE items: main 4 (n + n_U) = 14,320 passes
  per model (4 conditions x 3,580 items), pilot 2 n_U = 1,000 per pilot model, control 2 n = 6,160; per-pass cost
  = the mean over the current SLAKE item file's tasks.

- --n-gpus 2 (runner 1.4.0, N_GPUS = "auto" on GPU T4 x2): the items of each run are split as the runner splits
  them (the items with passes left, in item-file order, item k -> worker k mod 2, all conditions of an item on one
  worker); the two workers run at the same time, so a run takes the time of the SLOWER worker (the per-pass cost
  model above, summed per worker), plus a second model load per session, because worker 1 loads only after worker 0
  has loaded (assumed 3-9 minutes; not measured). Session hours, not GPU-device hours: it assumes that a GPU T4 x2
  session counts against the weekly quota by its session time whether one or both GPUs work (check the quota page).
  NOT modelled: the two workers share the 4 vCPUs of GPU T4 x2, and the per-pass overhead above (image
  preprocessing, tokenisation, Python and kernel launches) is CPU work that now runs in two processes at once, so the
  split may save somewhat less than half; each worker's [timing] line on Kaggle is the measure.

Usage: python code/kaggle/tools/estimate_compute.py --tokens-dir results/phase5/kaggle_smoke/tokens \
          --slake-items data/slake/derived/eval_items.csv=data/slake/derived/bundle \
          --out results/phase5/kaggle_smoke/compute_estimate.json [--n-gpus 2]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
PROJECT = HERE.parents[2]

from vqa_runner.items import read_items  # noqa: E402
from vqa_runner.models import nf4_dtypes  # noqa: E402

THROUGHPUT = {"float16": (25e12, 12e12), "float32": (7e12, 3e12), "bfloat16": (7e12, 3e12)}  # optimistic, pessimistic
OVERHEAD_S = (0.10, 0.25)
SESSION_H = 11.0
PLAN = {"n": 3080, "n_U": 500}
MAIN_PER_MODEL = 4 * (PLAN["n"] + PLAN["n_U"])  # 4 conditions per item; the design's 20 n + 20 n_U is for five models
CONFIG_SOURCE = {"medgemma_4b": ("unsloth/medgemma-4b-it", "9118034dee0620324cce8f2f6116aabd9b594134")}
MISTRAL_DEFAULTS = {"num_hidden_layers": 32, "hidden_size": 4096, "intermediate_size": 14336,
                    "num_attention_heads": 32, "num_key_value_heads": 8, "vocab_size": 32000}


def arch(cfg_json: dict, family: str) -> dict:
    t = dict(cfg_json.get("text_config") or {})
    if family in ("llava_next", "llava"):
        for k, v in MISTRAL_DEFAULTS.items():
            t.setdefault(k, v)
            if t[k] is None:
                t[k] = v
    v = cfg_json["vision_config"]
    L, d, mlp = t["num_hidden_layers"], t["hidden_size"], t["intermediate_size"]
    H, KV = t["num_attention_heads"], t["num_key_value_heads"]
    hd = t.get("head_dim") or d // H
    lm_linear = L * (d * H * hd + 2 * d * KV * hd + H * hd * d + 3 * d * mlp)
    Lv = v.get("depth") or v.get("num_hidden_layers")
    dv, mlpv = v["hidden_size"], v["intermediate_size"]
    return {"lm_layers": L, "lm_hidden": d, "lm_heads_x_head_dim": H * hd, "lm_linear_params": lm_linear,
            "vocab": t["vocab_size"], "vision_layers": Lv, "vision_width": dv,
            "vision_linear_params_per_layer": 4 * dv * dv + 2 * dv * mlpv}


def flops(a: dict, n_tok: int, patches: int, seq_sq: int) -> float:
    lm = 2 * a["lm_linear_params"] * n_tok + 4 * a["lm_layers"] * n_tok * n_tok * a["lm_heads_x_head_dim"]
    head = 2 * a["lm_hidden"] * a["vocab"]
    vis = 2 * a["vision_linear_params_per_layer"] * a["vision_layers"] * patches + \
        4 * a["vision_layers"] * a["vision_width"] * seq_sq
    return lm + head + vis


def seconds(fl: float, dtype: str):
    fast, slow = THROUGHPUT[dtype]
    return fl / fast + OVERHEAD_S[0], fl / slow + OVERHEAD_S[1]


def hours(sec_list):
    return [round(sum(s[0] for s in sec_list) / 3600, 2), round(sum(s[1] for s in sec_list) / 3600, 2)]


SECOND_LOAD_H = (0.05, 0.15)   # a split session's second model load (worker 1 waits for worker 0): assumed 3-9 min


def split_hours(rows_secs, n: int):
    """[optimistic, pessimistic] hours of a run whose items are split over n workers as the runner splits them
    (multigpu.assign_round_robin: item k of the item file -> worker k mod n): the slower worker's sum. rows_secs: the
    run's (item_id, (optimistic s, pessimistic s)) in item-file order. Also the imbalance (slower / mean worker)."""
    order, by = [], {}
    for iid, s in rows_secs:
        if iid not in by:
            order.append(iid)
            by[iid] = [0.0, 0.0]
        by[iid][0] += s[0]
        by[iid][1] += s[1]
    per = [[0.0, 0.0] for _ in range(n)]
    for k, iid in enumerate(order):
        for i in (0, 1):
            per[k % n][i] += by[iid][i]
    slow = [max(p[i] for p in per) for i in (0, 1)]
    mean = [sum(p[i] for p in per) / n for i in (0, 1)]
    return {"hours": [round(slow[0] / 3600, 2), round(slow[1] / 3600, 2)],
            "per_worker_hours": [[round(p[0] / 3600, 2), round(p[1] / 3600, 2)] for p in per],
            "imbalance_slower_over_mean": [round(slow[i] / mean[i], 4) if mean[i] else None for i in (0, 1)]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens-dir", required=True)
    ap.add_argument("--slake-items", required=True, help="ITEM_CSV=IMAGE_ROOT of the SLAKE item file counted")
    ap.add_argument("--models-config", default=str(PROJECT / "code" / "config" / "models.json"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-gpus", type=int, default=1, choices=(1, 2),
                    help="2: also the hours with the runner's two-GPU split (N_GPUS = auto on GPU T4 x2)")
    a = ap.parse_args()
    from huggingface_hub import snapshot_download

    cfg = json.loads(Path(a.models_config).read_text(encoding="utf-8"))
    f, root = a.slake_items.split("=", 1)
    kind = {it.item_id: it.kind for it in read_items(Path(f), Path(root))}
    n_ans = sum(1 for k in kind.values() if k == "answerable")
    n_un = len(kind) - n_ans
    out = {"assumptions": {"throughput_flops_per_s_optimistic_pessimistic": THROUGHPUT,
                           "overhead_s_per_pass": OVERHEAD_S, "session_budget_hours": SESSION_H,
                           "planning": dict(PLAN, main_passes=MAIN_PER_MODEL,
                                            pilot_passes=2 * PLAN["n_U"], control_passes=2 * PLAN["n"]),
                           "current_slake_item_file": {"file": f, "answerable": n_ans, "unanswerable": n_un},
                           "note": __doc__.split("Usage")[0]},
           "models": {}}
    tot = {"main_current": [0.0, 0.0], "main_planning": [0.0, 0.0], "added": [0.0, 0.0]}
    for key, m in cfg["models"].items():
        src = CONFIG_SOURCE.get(key, (m["model_id"], m["revision"]))
        p = snapshot_download(src[0], revision=src[1], allow_patterns=["config.json"])
        ar = arch(json.loads((Path(p) / "config.json").read_text(encoding="utf-8")), m["family"])
        dt = nf4_dtypes(cfg, key)["bnb_4bit_compute_dtype"]
        with open(Path(a.tokens_dir) / f"tasks_{key}.csv", encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        slake = [r for r in rows if r["dataset"] == "slake"]
        added = [r for r in rows if r["dataset"] != "slake"]
        over = {r["item_id"] for r in added if int(r["over_ceiling"])}
        added_run = [r for r in added if r["item_id"] not in over]

        def sec(r, dtype=dt):
            return seconds(flops(ar, int(r["n_input_tokens"]), int(r["vision_patches"]), int(r["vision_seq_sq"])),
                           dtype)

        s_slake = [sec(r) for r in slake]
        mean_s = [sum(s[i] for s in s_slake) / len(s_slake) for i in (0, 1)]
        mean_fl = sum(flops(ar, int(r["n_input_tokens"]), int(r["vision_patches"]), int(r["vision_seq_sq"]))
                      for r in slake) / len(slake)
        pilot = [sec(r) for r in slake if kind[r["item_id"]] == "unanswerable" and r["condition"] in ("EN_EN", "ZH_ZH")]
        rec = {"architecture": ar, "nf4_compute_dtype": dt,
               "slake_mean_input_tokens": round(sum(int(r["n_input_tokens"]) for r in slake) / len(slake), 1),
               "slake_max_input_tokens": max(int(r["n_input_tokens"]) for r in slake),
               "slake_mean_tflop_per_pass": round(mean_fl / 1e12, 3),
               "seconds_per_pass_slake": [round(x, 3) for x in mean_s],
               "main_current_items": {"passes": len(s_slake), "hours": hours(s_slake)},
               "main_planning": {"passes": MAIN_PER_MODEL,
                                 "hours": [round(MAIN_PER_MODEL * x / 3600, 2) for x in mean_s]},
               "pilot_current_items": {"passes": len(pilot), "hours": hours(pilot)},
               "pilot_planning": {"passes": 2 * PLAN["n_U"],
                                  "hours": [round(2 * PLAN["n_U"] * x / 3600, 2) for x in mean_s]},
               "added": {"passes": len(added_run), "excluded_items_over_ceiling": len(over),
                         "excluded_passes": len(added) - len(added_run), "hours": hours([sec(r) for r in added_run])}}
        rec["main_planning"]["sessions_needed"] = [int(-(-h // SESSION_H)) for h in rec["main_planning"]["hours"]]
        if key == cfg["runtime"]["fp16_control_model_key"]:
            ctl_dt = {"bf16": "bfloat16", "fp16": "float16"}[cfg["runtime"]["fp16_control_precision"]]
            ctl = [sec(r, ctl_dt) for r in slake if kind[r["item_id"]] == "answerable"
                   and r["condition"] in ("EN_EN", "ZH_ZH")]
            ctl_mean = [sum(s[i] for s in ctl) / len(ctl) for i in (0, 1)]
            out["control_16bit"] = {"model_key": key, "dtype": ctl_dt, "current_items": {"passes": len(ctl),
                                                                                         "hours": hours(ctl)},
                                    "planning": {"passes": 2 * PLAN["n"],
                                                 "hours": [round(2 * PLAN["n"] * x / 3600, 2) for x in ctl_mean]}}
            if a.n_gpus > 1:
                sp = split_hours([(r["item_id"], sec(r, ctl_dt)) for r in slake if kind[r["item_id"]] == "answerable"
                                  and r["condition"] in ("EN_EN", "ZH_ZH")], a.n_gpus)
                out["control_16bit"]["split"] = dict(sp, n_gpus=a.n_gpus, session_hours_with_second_load=[
                    round(sp["hours"][i] + SECOND_LOAD_H[i], 2) for i in (0, 1)])
        if a.n_gpus > 1:
            runs = {"main_current_items": [(r["item_id"], sec(r)) for r in slake],
                    "added": [(r["item_id"], sec(r)) for r in added_run],
                    "pilot_current_items": [(r["item_id"], sec(r)) for r in slake
                                            if kind[r["item_id"]] == "unanswerable"
                                            and r["condition"] in ("EN_EN", "ZH_ZH")]}
            rec["split"] = {"n_gpus": a.n_gpus, "rule": "item k of the item file -> worker k mod n; a run takes the "
                                                        "slower worker's time"}
            for run, rs in runs.items():
                sp = split_hours(rs, a.n_gpus)
                sp["session_hours_with_second_load"] = [round(sp["hours"][i] + SECOND_LOAD_H[i], 2) for i in (0, 1)]
                rec["split"][run] = sp
        for i in (0, 1):
            tot["main_current"][i] += rec["main_current_items"]["hours"][i]
            tot["main_planning"][i] += rec["main_planning"]["hours"][i]
            tot["added"][i] += rec["added"]["hours"][i]
            if a.n_gpus > 1:
                for run, tk in (("main_current_items", "split_main_current"), ("added", "split_added")):
                    tot.setdefault(tk, [0.0, 0.0])[i] += rec["split"][run]["hours"][i]
        out["models"][key] = rec
        print(key, json.dumps({k: rec[k] for k in ("seconds_per_pass_slake", "main_current_items", "main_planning",
                                                    "added")}), flush=True)
        if a.n_gpus > 1:
            print(key, "split", json.dumps({r: rec["split"][r]["hours"] for r in ("main_current_items", "added")}),
                  flush=True)
    if a.n_gpus > 1:
        out["assumptions"]["split"] = {"n_gpus": a.n_gpus, "second_model_load_hours_per_session": SECOND_LOAD_H,
                                       "quota": "session hours (assumed: a GPU T4 x2 session counts its session time, "
                                                "whether one or both GPUs work)",
                                       "not_modelled": "CPU sharing: the two workers share 4 vCPUs, and the per-pass "
                                                       "overhead is CPU work running in both at once; the split may "
                                                       "save less than half; each worker's [timing] line measures it"}
    out["totals_hours"] = {k: [round(v[0], 1), round(v[1], 1)] for k, v in tot.items()}
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print("totals", out["totals_hours"], "control", out.get("control_16bit"))


if __name__ == "__main__":
    main()
