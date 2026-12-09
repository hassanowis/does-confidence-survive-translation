"""Reproduction gate (design_v1.tex, Reproducibility; AGENT_BRIEF T3 step 4).

One general model answers SLAKE's English test questions in the format and prompt of the published study, and its
accuracy is compared with the published figure recorded in models.json before the run. If |delta| exceeds the
tolerance (3.0 points, pre-registered), the gate fails and the main run does not start.

The published figure, the study, the table, the subset definition, the prompt and the decoding are all read from
models.json["repro"]; nothing here chooses them. The gate refuses to run while repro.status is not "confirmed"
(the figure has to be confirmed by the user before any result exists); local smoke tests run the code path on a
tiny model and never decide the gate.
"""
from __future__ import annotations

import collections
import hashlib
import json
import random
import re
from pathlib import Path

from .configs import load_models_config, model_entry
from .io_utils import AppendCSV, write_json
from .prompt import sha1_text, user_message

COLUMNS = ["qid", "img_name", "question", "gold", "greedy_output", "greedy_parsed", "greedy_correct",
           "sample_parsed_counts", "plurality", "plurality_tied", "plurality_correct", "n_input_tokens"]


def parse_yes_no(text: str) -> str:
    """Map a generated answer to yes / no / other: the text after the last 'Answer:' if present, lower-cased,
    leading brackets, quotes and spaces removed; 'yes' or 'no' as the first word."""
    t = text
    idx = t.lower().rfind("answer:")
    if idx >= 0:
        t = t[idx + len("answer:"):]
    t = t.strip().lower().lstrip("[(\"'*` ").strip()
    m = re.match(r"^(yes|no)\b", t)
    return m.group(1) if m else "other"


def select_questions(rows, subset: dict):
    if subset["q_lang"] != "en" or subset["answers_lower"] != ["yes", "no"]:
        raise ValueError(f"repro subset definition not supported by this code: {subset}")
    return [r for r in rows if r["q_lang"] == "en" and r["answer"].strip().lower() in ("yes", "no")]


def plurality(counts: dict, seed: int, qid) -> tuple:
    top = max(counts.values())
    tied = sorted(k for k, v in counts.items() if v == top)
    if len(tied) == 1:
        return tied[0], False
    h = hashlib.sha256(f"{seed}|{qid}|plurality".encode()).hexdigest()
    return random.Random(int(h[:16], 16)).choice(tied), True


def check_repro_allowed(args, models_cfg: dict) -> dict:
    """The model and the confirmed figure (before any model is loaded); returns models.json repro."""
    from .runner import check_model_for_mode

    rep = models_cfg["repro"]
    check_model_for_mode(args, models_cfg, model_entry(models_cfg, args.model_key, args.local_smoke), "repro",
                         rep["model_key"])
    if rep["status"] != "confirmed" and not args.local_smoke:
        raise RuntimeError(f"repro gate: models.json repro.status is {rep['status']!r}. The published figure "
                           f"({rep['published_accuracy']} for {rep['model_key']}, {rep['source']}) must be confirmed "
                           f"by the user before the run (KAGGLE_RUNBOOK.md, step on the reproduction gate).")
    return rep


def load_questions(bundle: Path, rep: dict) -> list:
    with open(Path(bundle) / rep["slake_test_json"], encoding="utf-8") as fh:
        rows = json.load(fh)
    qs = select_questions(rows, rep["subset"])
    if len(qs) != rep["subset"]["expected_n"]:
        raise RuntimeError(f"repro subset has {len(qs)} questions, the published table reports "
                           f"{rep['subset']['expected_n']} ({rep['subset']['expected_n_source']})")
    return qs


def repro_question(k: int, r: dict, s: dict, rep: dict, bundle: Path) -> dict:
    """One question (index k of the full subset: the sampling seeds use it): greedy generation, optional sampling;
    returns the row of repro_predictions.csv."""
    from .models import prepare_images

    scorer, processor, models_cfg = s["scorer"], s["processor"], s["models_cfg"]
    seed = s["study"]["seed"]
    template = rep["prompt_template"]
    sampling = rep["sampling"]
    img_rel = rep["image_path_pattern"].format(img_dir=r["img_name"].split("/")[0])
    entry = s["entry"]
    images, n_resized = prepare_images([img_rel], bundle, entry, processor,
                                       models_cfg["input_limits"]["max_image_pixels"])
    if n_resized:  # SLAKE images are at most 1024 x 1024 = the cap; a scaled one means another image set
        raise RuntimeError(f"repro image {img_rel} is larger than input_limits.max_image_pixels")
    text = template.replace("{question}", r["question"])
    msgs = [user_message(text, 1)]
    kw = dict(tokenize=False, add_generation_prompt=True)
    if scorer.chat_template is not None:
        kw["chat_template"] = scorer.chat_template
    rendered = processor.apply_chat_template(msgs, **kw)
    gold = r["answer"].strip().lower()
    g_out, n_tok = scorer.generate(rendered, images, f"repro qid {r['qid']}", rep["max_new_tokens"],
                                   do_sample=False)
    g_parsed = parse_yes_no(g_out)
    counts, plur, tied, p_ok = {}, "", "", ""
    if sampling["enabled"]:
        c = collections.Counter()
        for j in range(sampling["n"]):
            o, _ = scorer.generate(rendered, images, f"repro qid {r['qid']} sample {j}", rep["max_new_tokens"],
                                   do_sample=True, seed=seed + 1000 * k + j)
            c[parse_yes_no(o)] += 1
        counts = dict(c)
        plur, tied = plurality(counts, seed, r["qid"])
        p_ok = int(plur == gold)
    return {"qid": r["qid"], "img_name": r["img_name"], "question": r["question"], "gold": gold,
            "greedy_output": g_out, "greedy_parsed": g_parsed, "greedy_correct": int(g_parsed == gold),
            "sample_parsed_counts": json.dumps(counts), "plurality": plur, "plurality_tied": tied,
            "plurality_correct": p_ok, "n_input_tokens": n_tok}


def row_counts(row: dict) -> tuple:
    """(greedy correct, greedy unparsed 'other', plurality correct, plurality tied) of one row, as ints. Works on the
    row as written (ints and bools) and as read back from repro_predictions.csv (strings)."""
    def _int(v):
        if isinstance(v, bool):
            return int(v)
        if isinstance(v, int):
            return v
        if v in ("", None):
            return 0
        if v in ("True", "False"):
            return int(v == "True")
        return int(v)

    return (_int(row["greedy_correct"]), int(row["greedy_parsed"] == "other"), _int(row["plurality_correct"]),
            _int(row["plurality_tied"]))


def build_report(args, s: dict, rep: dict, n: int, n_g: int, other_g: int, n_p: int, ties_p: int) -> dict:
    sampling = rep["sampling"]
    template = rep["prompt_template"]
    acc_g = n_g / n
    acc_p = n_p / n if sampling["enabled"] else None
    primary = acc_p if rep["primary_decoding"] == "plurality" else acc_g
    if primary is None:
        raise ValueError(f"primary_decoding {rep['primary_decoding']!r} needs sampling.enabled")
    delta = 100.0 * (primary - rep["published_accuracy"])
    passed = abs(delta) <= rep["tolerance_pts"]
    report = {
        "model_key": args.model_key, "precision": s["precision"], "n": n,
        "accuracy_greedy": acc_g, "greedy_unparsed_other": other_g,
        "accuracy_plurality": acc_p, "plurality_ties": ties_p if sampling["enabled"] else None,
        "primary_decoding": rep["primary_decoding"], "accuracy_primary": primary,
        "published_accuracy": rep["published_accuracy"], "delta_pts": delta, "tolerance_pts": rep["tolerance_pts"],
        "passed": passed, "status_of_published_figure": rep["status"], "source": rep["source"],
        "prompt_template_sha1": sha1_text(template), "smoke_only_gate_not_decided": bool(args.local_smoke),
        "environment": s["env"], "gpu": s["gpu"],
    }
    if getattr(args, "n_gpus_record", None) is not None:
        report["multi_gpu"] = args.n_gpus_record
    return report


def finish_repro(args, s: dict, rep: dict, report: dict) -> dict:
    """Write repro_report.json, log, print, and raise when the gate failed (not in a local smoke test)."""
    log = s["log"]
    primary, delta, passed = report["accuracy_primary"], report["delta_pts"], report["passed"]
    write_json(s["rdir"] / "repro_report.json", report)
    log.write({"event": "repro_done", "accuracy_primary": primary, "delta_pts": delta, "passed": passed})
    log.close()
    print(f"[repro {args.model_key}] accuracy {primary:.4f} vs published {rep['published_accuracy']:.4f}: "
          f"delta {delta:+.2f} points, tolerance {rep['tolerance_pts']}", flush=True)
    if not passed and not args.local_smoke:
        raise RuntimeError(f"reproduction gate FAILED: accuracy {primary:.4f}, published "
                           f"{rep['published_accuracy']:.4f}, |delta| {abs(delta):.2f} > {rep['tolerance_pts']} "
                           f"points. Do not start the main run (AGENT_BRIEF T3 step 4).")
    return report


def run_repro(args) -> dict:
    from .session import open_session

    models_cfg = load_models_config(args.models_config)
    rep = check_repro_allowed(args, models_cfg)
    s = open_session(args, "repro")
    bundle = Path(args.bundle)
    qs = load_questions(bundle, rep)
    out = AppendCSV(s["rdir"] / "repro_predictions.csv", COLUMNS)
    n_g, n_p, other_g, ties_p = 0, 0, 0, 0
    for k, r in enumerate(qs):
        row = repro_question(k, r, s, rep, bundle)
        g_ok, g_other, p_ok, p_tied = row_counts(row)
        other_g += g_other
        n_g += g_ok
        ties_p += p_tied
        n_p += p_ok
        out.write(row)
        if (k + 1) % 50 == 0:
            print(f"  repro {k + 1}/{len(qs)}: greedy accuracy so far {n_g / (k + 1):.3f}", flush=True)
    out.close()
    report = build_report(args, s, rep, len(qs), n_g, other_g, n_p, ties_p)
    return finish_repro(args, s, rep, report)
