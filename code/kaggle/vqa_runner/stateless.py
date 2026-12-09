"""Statelessness check (AGENT_BRIEF A3 rule 1, T3 step 3; design_v1.tex, Reproducibility).

Part 1: the same question asked twice in two separate calls must give the same letter probabilities (max absolute
difference <= identical_tol), in EN_EN and in ZH_ZH.
Part 2: the Chinese question asked after its English twin in ONE context (user: image + English question; assistant:
"Answer: <the English answer>"; user: Chinese question; assistant prefill "Answer:") must change the output: the
share of items whose letter probabilities move by more than changed_min_abs_diff must reach min_share_changed.
This is the carry-over that makes separate calls necessary. Thresholds are fixed in models.json before the run.
Part 3 (A4a, decided early): on the first separate call of every item, per condition, the mean mass on the other
spelling of the letters must not exceed the mean mass on the frozen spelling (models.json
runtime.early_spelling_check), so a wrong spelling is found before any main run.
Part 4 (two GPUs only): the cross-GPU check (multigpu.CrossGpuCheck, compare_cross_gpu).

Runner 1.5.0 (2026-11-11, user decisions D15 and D16, after the first Qwen3-VL-8B stateless check and before any pilot
or main run):
- D15: part 2 is a REPORTED result, not a stop rule, when models.json stateless_check.part2_decides is false (a missing
  key keeps the old rule: part 2 below min_share_changed fails the check). Its thresholds stay and are reported with
  the result (decides, below_planned_share), with n_moved_toward_en and, per item, separate_zh_top_p. Parts 1, 3 and
  4 decide. part2_decides false needs D15 confirmed in study_config.json (except in local smoke tests).
- Part 5 (reported, never a stop rule): the outside-mass preview of the first separate call of every item, per
  condition, against the main run's outside-mass rule (study max_outside_mass, max_share_above_outside_mass), with the
  top-5 next tokens of each call; a WARNING line when the main run of this model would stop.
- D16: the prompt carries the instruction line (prompt.user_text, in both user turns of the shared context too); the
  report records it (prompt_instruction_line), and make_bundle.py and the evidence gate compare it with the bundle.
stateless_rows.csv keeps its columns (the cross-GPU rows use them).
"""
from __future__ import annotations

import hashlib
import math
import statistics

from .constants import CUE, LETTERS, MATCHED_PAIR
from .io_utils import AppendCSV, write_json
from .items import images_for, read_item_files
from .letters import resolve_letter_ids
from .prompt import (assistant_message, instruction_record, render, sha1_text, single_turn_messages, user_message,
                     user_text)
from .readout import probs_from_logits, top5_tokens

COLUMNS = ["item_id", "condition", "pass_label", "p_raw_A", "p_raw_B", "p_raw_C", "p_raw_D", "letter_mass",
           "p_A", "p_B", "p_C", "p_D", "chosen", "prompt_sha1", "alt_letter_mass"]


def select_items(items, n: int, seed: int):
    cands = [it for it in items if it.dataset == "slake" and it.kind == "answerable" and it.in_main_set]
    if len(cands) == 0:
        raise RuntimeError("stateless check: no answerable SLAKE items in the main set")
    order = sorted(cands, key=lambda it: hashlib.sha256(f"{seed}|{it.item_id}|stateless".encode()).hexdigest())
    chosen, images = [], set()
    for it in order:
        if it.image_paths[0] in images:
            continue
        images.add(it.image_paths[0])
        chosen.append(it)
        if len(chosen) == n:
            break
    if len(chosen) < n:
        raise RuntimeError(f"stateless check: only {len(chosen)} distinct images among {len(cands)} items, need {n}")
    return chosen


def _letters(probs, ids):
    raw = {L: float(probs[int(ids[L])].item()) for L in LETTERS}
    mass = math.fsum(raw.values())
    ren = {L: raw[L] / mass for L in LETTERS}
    chosen = max(LETTERS, key=lambda L: raw[L])
    return raw, mass, ren, chosen


def _sha256(path) -> str:
    from .configs import sha256_file

    return sha256_file(path)


def stateless_items(args, s: dict):
    """The items of the check (seeded choice, one per image) and their letter ids, as run_stateless chooses them."""
    from pathlib import Path

    cfg, scorer, processor = s["models_cfg"]["stateless_check"], s["scorer"], s["processor"]
    bundle = Path(args.bundle)
    item_paths = [Path(p) if Path(p).is_absolute() else bundle / p for p in args.item_files]
    items = select_items(read_item_files(item_paths, bundle), cfg["n_items"], s["study"]["seed"])
    msgs0, _ = single_turn_messages(items[0], "EN_EN")
    letters = resolve_letter_ids(processor.tokenizer, render(processor, msgs0, scorer.chat_template))
    return bundle, item_paths, items, letters


def score_messages(s: dict, messages, images, where):
    """One separate forward pass: (float64 probabilities, rendered prompt)."""
    processor, scorer = s["processor"], s["scorer"]
    rendered = render(processor, messages, scorer.chat_template)
    inputs, _ = scorer.encode(rendered, images, where)
    probs = probs_from_logits(scorer.logits_last(inputs))
    return probs, rendered


def letter_row(item_id: str, cond: str, label: str, probs, rendered: str, ids: dict, alt_ids):
    """(row of stateless_rows.csv, raw, letter mass, renormalised, chosen, other-spelling mass or None)."""
    raw, mass, ren, chosen = _letters(probs, ids)
    alt = math.fsum(float(probs[int(alt_ids[L])].item()) for L in LETTERS) if alt_ids else None
    row = {"item_id": item_id, "condition": cond, "pass_label": label, "letter_mass": repr(mass),
           "chosen": chosen, "prompt_sha1": sha1_text(rendered), "alt_letter_mass": "" if alt is None else repr(alt)}
    for L in LETTERS:
        row[f"p_raw_{L}"] = repr(raw[L])
        row[f"p_{L}"] = repr(ren[L])
    return row, raw, mass, ren, chosen, alt


def cross_gpu_tasks(items, n_tasks: int) -> list:
    """The first n_tasks separate calls of the check, in the order it runs them: (item, EN_EN), (item, ZH_ZH), ..."""
    tasks = [(it.item_id, c) for it in items for c in ("EN_EN", "ZH_ZH")]
    if len(tasks) < n_tasks:
        raise RuntimeError(f"cross-GPU check needs {n_tasks} tasks, the stateless check has {len(tasks)}")
    return tasks[:n_tasks]


def compare_cross_gpu(gpu0: dict, gpu1: dict, tasks: list, max_abs_diff: float) -> dict:
    """The cross-GPU equality check (two-GPU split, R8): for every task (item_id, condition), the renormalised letter
    probabilities p_A..p_D of the pass on GPU 0 and on GPU 1 differ by at most max_abs_diff and the chosen letter is
    the same. gpu0 / gpu1: {(item_id, condition): ({letter: p}, chosen)}. A task missing on either side fails it."""
    rows, worst = [], 0.0
    missing = [list(t) for t in tasks if t not in gpu0 or t not in gpu1]
    for t in tasks:
        if t not in gpu0 or t not in gpu1:
            continue
        (p0, c0), (p1, c1) = gpu0[t], gpu1[t]
        d = max(abs(float(p0[L]) - float(p1[L])) for L in LETTERS)
        worst = max(worst, d)
        rows.append({"item_id": t[0], "condition": t[1], "max_abs_diff": d, "chosen_gpu0": c0, "chosen_gpu1": c1,
                     "same_choice": c0 == c1})
    n_bad_diff = sum(1 for r in rows if r["max_abs_diff"] > max_abs_diff)
    n_bad_choice = sum(1 for r in rows if not r["same_choice"])
    failures = []
    if missing:
        failures.append(f"cross-GPU check: {len(missing)} of {len(tasks)} tasks have no pass on both GPUs: "
                        f"{missing[:5]}")
    if n_bad_diff:
        failures.append(f"cross-GPU check: {n_bad_diff} of {len(rows)} tasks differ between GPU 0 and GPU 1 by more "
                        f"than {max_abs_diff} in p_A..p_D (largest {worst:.3g})")
    if n_bad_choice:
        failures.append(f"cross-GPU check: {n_bad_choice} of {len(rows)} tasks choose another letter on GPU 1 than "
                        f"on GPU 0")
    return {"run": True, "tasks": len(tasks), "compared": len(rows), "max_abs_diff": worst if rows else None,
            "max_abs_diff_allowed": max_abs_diff, "n_over_tolerance": n_bad_diff, "n_choice_differs": n_bad_choice,
            "passed": not failures, "failures": failures, "rows": rows}


def part2_decides(cfg: dict, study: dict) -> bool:
    """models.json stateless_check.part2_decides (user decision D15, 2026-11-11). A missing key keeps the rule of
    runner 1.4.0 (True: part 2 below min_share_changed fails the check). False: part 2 is reported only; outside a
    local smoke test this needs D15 with status exactly 'confirmed by user decision' in study_config.json."""
    v = cfg.get("part2_decides", True)
    if not isinstance(v, bool):
        raise ValueError(f"models.json stateless_check.part2_decides must be true or false, got {v!r}")
    if v is False and not study.get("_smoke") and not study.get("_d15_confirmed"):
        raise ValueError("models.json stateless_check.part2_decides is false (part 2 reported, not a stop rule), but "
                         "study_config.json records no decision D15 with status exactly 'confirmed by user decision'")
    return v


def part2_record(rows: list, thr: float, need: float, decides: bool, decision) -> tuple:
    """(the report's part2_shared_context, the failure text or None). rows: one per item with max_abs_diff_renorm,
    choice_changed, shared_choice_equals_en, separate_zh_equals_en, moved_toward_en. The thresholds are reported with
    the result whether or not part 2 decides (D15)."""
    n = len(rows)
    if n == 0:
        raise RuntimeError("stateless check part 2: no item")
    n_changed = sum(1 for x in rows if x["max_abs_diff_renorm"] > thr)
    share = n_changed / n
    below = share < need
    rec = {"items": n, "changed_by_more_than": thr, "n_changed": n_changed, "share_changed": share,
           "min_share_changed": need, "decides": decides, "below_planned_share": below,
           "decision": decision if not decides else None,
           "n_choice_changed": sum(x["choice_changed"] for x in rows),
           "n_shared_choice_equals_en": sum(x["shared_choice_equals_en"] for x in rows),
           "n_separate_zh_equals_en": sum(x["separate_zh_equals_en"] for x in rows),
           "n_moved_toward_en": sum(x["moved_toward_en"] for x in rows),
           "rows": rows}
    failure = None
    if decides and below:
        failure = (f"part 2: only {n_changed}/{n} items changed by > {thr} in a shared context (need share >= "
                   f"{need})")
    return rec, failure


def part5_outside_mass(first_calls: list, max_outside: float, limit: float) -> dict:
    """Part 5 (runner 1.5.0, reported, never a stop rule): the outside-mass preview of the first separate call of every
    item, per condition, under the main run's rule (checks.py: a group fails when the share of rows with outside_mass >
    max_outside exceeds limit). first_calls: {item_id, condition, letter_mass, outside_mass, top5_tokens} each."""
    per = {}
    for cond in MATCHED_PAIR:
        lm = [x["letter_mass"] for x in first_calls if x["condition"] == cond]
        n_above = sum(1 for x in first_calls if x["condition"] == cond and x["outside_mass"] > max_outside)
        share = n_above / len(lm) if lm else None
        per[cond] = {"n": len(lm), "letter_mass_mean": statistics.fmean(lm) if lm else None,
                     "letter_mass_median": statistics.median(lm) if lm else None,
                     "letter_mass_min": min(lm) if lm else None,
                     "n_outside_mass_above": n_above, "share_outside_mass_above": share,
                     "main_rule_would_stop": share is not None and share > limit}
    return {"decides": False,
            "rule": ("reported, never a stop rule: per condition, the share of first separate calls with outside mass "
                     "(1 - letter mass) above max_outside_mass; the main run of the model stops at its end when this "
                     "share exceeds max_share_above_outside_mass in a dataset x condition group (checks.py)"),
            "max_outside_mass": max_outside, "max_share_above_outside_mass": limit, "per_condition": per,
            "first_calls": first_calls}


def run_stateless(args, cross_gpu=None) -> dict:
    """cross_gpu (multigpu.run_session, when two GPUs are used): a callable (tasks, gpu0 values, letters) -> the
    cross-GPU record (compare_cross_gpu plus how it ran); its failure fails the check. None: not run."""
    from .models import prepare_images
    from .session import open_session

    s = open_session(args, "stateless_check")
    cfg, scorer, processor, log = s["models_cfg"]["stateless_check"], s["scorer"], s["processor"], s["log"]
    decides2 = part2_decides(cfg, s["study"])
    bundle, item_paths, items, letters = stateless_items(args, s)
    ids = letters["letter_ids"]
    alt_ids = letters["alt_letter_ids"]
    max_pixels = s["models_cfg"]["input_limits"]["max_image_pixels"]
    out = AppendCSV(s["rdir"] / "stateless_rows.csv", COLUMNS)

    def score(messages, images, where):
        return score_messages(s, messages, images, where)

    spelling = {"EN_EN": {"letter": [], "alt": []}, "ZH_ZH": {"letter": [], "alt": []}}
    first_calls = {}   # (item_id, condition) -> (renormalised, chosen) of the first separate call
    preview = []       # part 5: letter mass, outside mass and top-5 tokens of every first separate call

    def write(item, cond, label, probs, rendered):
        row, raw, mass, ren, chosen, alt = letter_row(item.item_id, cond, label, probs, rendered, ids, alt_ids)
        out.write(row)
        if label == "separate_call_1":
            first_calls[(item.item_id, cond)] = (ren, chosen)
            preview.append({"item_id": item.item_id, "condition": cond, "letter_mass": mass,
                            "outside_mass": 1.0 - mass, "top5_tokens": top5_tokens(probs, scorer.decode_token)})
        if label == "separate_call_1" and alt is not None:
            spelling[cond]["letter"].append(mass)
            spelling[cond]["alt"].append(alt)
        return raw, ren, chosen

    part1, part2 = [], []
    for it in items:
        images, _ = prepare_images(images_for(it, "EN_EN"), bundle, s["entry"], processor, max_pixels)
        if list(images_for(it, "ZH_ZH")) != list(images_for(it, "EN_EN")):
            raise ValueError(f"stateless check: item {it.item_id} shows different images in EN_EN and ZH_ZH")
        res = {}
        for cond in ("EN_EN", "ZH_ZH"):
            m, _ = single_turn_messages(it, cond)
            p1, r1 = score(m, images, f"{it.item_id} {cond} call 1")
            p2, r2 = score(m, images, f"{it.item_id} {cond} call 2")
            raw1, ren1, ch1 = write(it, cond, "separate_call_1", p1, r1)
            raw2, ren2, ch2 = write(it, cond, "separate_call_2", p2, r2)
            d = max(abs(raw1[L] - raw2[L]) for L in LETTERS)
            part1.append({"item_id": it.item_id, "condition": cond, "max_abs_diff_raw": d,
                          "same_choice": ch1 == ch2})
            res[cond] = (ren1, ch1)
        en_ren, en_choice = res["EN_EN"]
        zh_ren, zh_choice = res["ZH_ZH"]
        shared = [user_message(user_text(it, "EN_EN"), len(images)), assistant_message(f"{CUE} {en_choice}"),
                  user_message(user_text(it, "ZH_ZH"), 0), assistant_message(CUE)]
        p, r = score(shared, images, f"{it.item_id} shared context")
        _, ren_s, ch_s = write(it, "ZH_ZH", "shared_context_after_EN", p, r)
        d = max(abs(ren_s[L] - zh_ren[L]) for L in LETTERS)
        part2.append({"item_id": it.item_id, "max_abs_diff_renorm": d, "choice_changed": ch_s != zh_choice,
                      "shared_choice_equals_en": ch_s == en_choice, "separate_zh_equals_en": zh_choice == en_choice,
                      "en_choice": en_choice, "p_en_choice_separate_zh": zh_ren[en_choice],
                      "p_en_choice_shared": ren_s[en_choice],
                      "moved_toward_en": ren_s[en_choice] > zh_ren[en_choice],
                      "separate_zh_top_p": max(zh_ren.values())})
    out.close()
    tol, thr, need = cfg["identical_tol"], cfg["changed_min_abs_diff"], cfg["min_share_changed"]
    max1 = max(x["max_abs_diff_raw"] for x in part1)
    n_ident = sum(1 for x in part1 if x["max_abs_diff_raw"] <= tol and x["same_choice"])
    rec2, rec2_failure = part2_record(part2, thr, need, decides2, cfg.get("part2_decision"))
    p5 = part5_outside_mass(preview, s["study"]["max_outside_mass"], s["study"]["max_share_above_outside_mass"])
    report = {
        "model_key": args.model_key, "precision": s["precision"], "n_items": len(items),
        **instruction_record(),
        "part1_separate_calls": {"pairs": len(part1), "identical_within_tol": n_ident, "tol": tol,
                                 "max_abs_diff": max1, "rows": part1},
        "part2_shared_context": rec2,
        "letter_ids": ids, "spelling": letters["spelling"], "environment": s["env"], "gpu": s["gpu"],
        "precision_load_info": s["load_info"], "item_files_sha256": {p.name: _sha256(p) for p in item_paths},
    }
    sp = {}
    for cond, d in spelling.items():
        sp[cond] = {"n": len(d["letter"]),
                    "letter_mass_mean": statistics.fmean(d["letter"]) if d["letter"] else None,
                    "alt_spelling_mass_mean": statistics.fmean(d["alt"]) if d["alt"] else None}
    report["part3_spelling_check"] = {"alt_letter_ids": alt_ids, "per_condition": sp,
                                      "rule": s["models_cfg"]["stateless_check"]["spelling_check"]}
    report["part5_outside_mass"] = p5
    failures = []
    if n_ident != len(part1):
        failures.append(f"part 1: {len(part1) - n_ident} of {len(part1)} repeated separate calls differ (max abs "
                        f"diff {max1:.3g} > {tol}) - the harness is not deterministic/stateless")
    if rec2_failure:
        failures.append(rec2_failure)
    for cond, v in sp.items():
        if v["alt_spelling_mass_mean"] is not None and v["alt_spelling_mass_mean"] > v["letter_mass_mean"]:
            failures.append(f"part 3 (A4a): in {cond} the other spelling of the letters carries more mass on average "
                            f"({v['alt_spelling_mass_mean']:.4g}) than the frozen one ({v['letter_mass_mean']:.4g}) "
                            f"over {v['n']} first calls")
    if getattr(args, "n_gpus_record", None) is not None:
        report["multi_gpu"] = args.n_gpus_record
    if cross_gpu is not None:
        xcfg = s["models_cfg"]["stateless_check"]["cross_gpu"]
        tasks = cross_gpu_tasks(items, xcfg["n_tasks"])
        xg = cross_gpu(tasks, {t: first_calls[t] for t in tasks}, letters, s)
        report["cross_gpu_check"] = xg
        failures.extend(f"part 4 ({f})" for f in xg["failures"])
        log.write({"event": "cross_gpu_check", **{k: v for k, v in xg.items() if k != "rows"}})
        print(f"[stateless_check {args.model_key}] cross-GPU check on {xg['tasks']} tasks ({xg['compared']} compared): "
              f"max |p diff| {xg['max_abs_diff']} (allowed {xg['max_abs_diff_allowed']}), choice differs in "
              f"{xg['n_choice_differs']}: {'passed' if xg['passed'] else 'FAILED'}", flush=True)
    report["passed"] = not failures
    report["failures"] = failures
    write_json(s["rdir"] / "stateless_report.json", report)
    log.write({"event": "part2_shared_context", **{k: v for k, v in rec2.items() if k != "rows"}})
    log.write({"event": "part5_outside_mass", **{k: v for k, v in p5.items() if k != "first_calls"}})
    log.write({"event": "stateless_check_done", "passed": not failures, "failures": failures})
    log.close()
    mk = args.model_key
    print(f"[stateless_check {mk}] part 1 identical {n_ident}/{len(part1)} (max diff {max1:.3g}); "
          f"part 3 spelling {sp}", flush=True)
    print(f"[stateless_check {mk}] part 2 " + ("(reported, D15; not a stop rule)" if not decides2 else "(decides)")
          + f": {rec2['n_changed']}/{rec2['items']} items changed by > {thr} in a shared context (planned share >= "
          f"{need}: {'below' if rec2['below_planned_share'] else 'reached'}); "
          f"{rec2['n_moved_toward_en']}/{rec2['items']} moved toward the English answer; choice changed in "
          f"{rec2['n_choice_changed']}", flush=True)
    lim, ceil = p5["max_share_above_outside_mass"], p5["max_outside_mass"]
    for cond, v in p5["per_condition"].items():
        if not v["n"]:
            continue
        print(f"[stateless_check {mk}] part 5 (reported, not a stop rule) {cond}: letter mass mean "
              f"{v['letter_mass_mean']:.3f}, median {v['letter_mass_median']:.3f}, lowest {v['letter_mass_min']:.3f}; "
              f"outside mass above {ceil} in {v['n_outside_mass_above']}/{v['n']} items "
              f"({v['share_outside_mass_above']:.0%}); main-run limit {lim:.0%} of the items: "
              + ("the main run would stop" if v["main_rule_would_stop"] else "within the limit"), flush=True)
        if v["main_rule_would_stop"]:
            print(f"WARNING: {mk} {cond}: {v['n_outside_mass_above']} of {v['n']} items "
                  f"({v['share_outside_mass_above']:.0%}) put more than {ceil} of the probability outside the letters "
                  f"A-D, above the main-run limit of {lim:.0%}: the main run of this model would stop at its end. "
                  f"Send this output to Claude before any pilot or main run of this model.", flush=True)
    if failures:
        raise RuntimeError(f"stateless check failed (stateless_report.json written): {failures}")
    return report
