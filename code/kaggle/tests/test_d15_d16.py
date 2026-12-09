"""Runner 1.5.0 (2026-11-11, user decisions D15 and D16, after the first Qwen3-VL-8B stateless check and before any
pilot or main run).

D16: the instruction line in every study prompt (both user turns of the shared context included), recorded in
run_config.json identity and every summary / stateless report; a resume across the prompt change is refused.
D15: part 2 of the stateless check is reported, not a stop rule (models.json stateless_check.part2_decides false):
a part 2 below the planned share passes when parts 1, 3 and 4 pass; a part 1 failure still fails; without the key the
old rule decides; part2_decides false needs D15 confirmed in the study config.
Part 5: the outside-mass preview of the first separate calls (numbers, top-5 tokens, the WARNING line).

The model is the deterministic stand-in of mgpu_fakes.py (logits from the prompt text); bundles, configs, gates,
items, readout and the stateless check are the real code. Checks raise AssertionError with the actual values."""
import collections
import csv
import json
import statistics

import pytest

import mgpu_fakes
from vqa_runner.constants import INSTRUCTION_LINE
from vqa_runner.stateless import compare_cross_gpu, part2_record, part5_outside_mass, run_stateless
from test_multi_gpu import (args_for, fake, mk_bundle, rdir_of, read_csv, rows_main_slake, run,  # noqa: F401
                            slake, stateless_rows)

LINE = "Answer with the option's letter from the given choices directly."


def check(cond, what):
    if not cond:
        raise AssertionError(what)


def same_on_gpu1(tasks, gpu0, letters, s):
    """A cross-GPU mock: GPU 1 gives exactly GPU 0's values (part 4 passes)."""
    return compare_cross_gpu(gpu0, dict(gpu0), tasks, s["models_cfg"]["stateless_check"]["cross_gpu"]["max_abs_diff"])


def no_carry_over(monkeypatch, seen=None):
    """The stand-in scores the shared context exactly as the separate Chinese call (part 2: nothing changes), and
    records every scored prompt text in seen."""
    orig = mgpu_fakes.fake_logits

    def f(text, let):
        if seen is not None:
            seen.append(text)
        msgs = json.loads(text)
        if len(msgs) == 4:   # user EN, assistant "Answer: X", user ZH, assistant "Answer:"
            text = json.dumps([{"role": "user", "content": msgs[0]["content"][:-1] + msgs[2]["content"]}, msgs[3]],
                              ensure_ascii=False)
        return orig(text, let)
    monkeypatch.setattr(mgpu_fakes, "fake_logits", f)


def no_part2(m):
    m["stateless_check"].pop("part2_decides")


# ---------------------------------------------------------------- D16: the prompt of every stateless call
def test_every_stateless_prompt_carries_the_line_also_both_shared_context_turns(tmp_path, fake, monkeypatch):
    b = mk_bundle(tmp_path / "b", stateless_rows(), n_stateless=3, n_cross=4)
    fake("qwen3_vl_8b", b)
    seen = []
    no_carry_over(monkeypatch, seen)
    rep = run_stateless(args_for(b, tmp_path / "out", "stateless_check"), cross_gpu=same_on_gpu1)
    users = [(len(m), u["content"][-1]["text"]) for m in map(json.loads, seen) for u in m if u["role"] == "user"]
    check(INSTRUCTION_LINE == LINE and len(seen) == 3 * 5 and len(users) == 3 * 6, (len(seen), len(users)))
    check(all(t.split("\n")[-1] == LINE and t.split("\n")[-2].startswith("D) ") and t.count(LINE) == 1
              for _, t in users), [t for _, t in users if not t.endswith(LINE)])
    check(sum(1 for n, _ in users if n == 4) == 6, users)    # both user turns of the 3 shared contexts
    check(rep["prompt_instruction_line"] == LINE and rep["prompt_instruction_line_decision"] == "D16", rep)


def test_cross_gpu_child_scores_the_same_prompts(tmp_path, fake):
    """Two processes (the second on the CPU here): GPU 1 renders the same prompts, instruction line included."""
    from vqa_runner import multigpu as MG
    from test_multi_gpu import WORKER_CMD

    b = mk_bundle(tmp_path / "b", stateless_rows(), n_stateless=3, n_cross=4)
    fake("qwen3_vl_8b", b)
    a = args_for(b, tmp_path / "out", "stateless_check")
    rep = MG.run_session(a, "2", cpu_workers=2, worker_cmd=WORKER_CMD)
    first = {(r["item_id"], r["condition"]): r["prompt_sha1"] for r in read_csv(rdir_of(a) / "stateless_rows.csv")
             if r["pass_label"] == "separate_call_1"}
    child = read_csv(rdir_of(a) / "workers" / "cross_gpu" / "cross_gpu_rows.csv")
    check(len(child) == 4 and all(first[(r["item_id"], r["condition"])] == r["prompt_sha1"] for r in child)
          and rep["cross_gpu_check"]["passed"] and rep["passed"], (child, rep["failures"]))


# ---------------------------------------------------------------- D15: part 2 reported, not a stop rule
def test_d15_part2_below_the_planned_share_passes_when_parts_1_3_4_pass(tmp_path, fake, monkeypatch, capsys):
    b = mk_bundle(tmp_path / "b", stateless_rows(), n_stateless=3, n_cross=4)
    fake("qwen3_vl_8b", b)
    no_carry_over(monkeypatch)
    a = args_for(b, tmp_path / "out", "stateless_check")
    rep = run_stateless(a, cross_gpu=same_on_gpu1)
    p2 = rep["part2_shared_context"]
    check(rep["passed"] is True and rep["failures"] == [] and rep["cross_gpu_check"]["passed"], rep["failures"])
    check((p2["n_changed"], p2["share_changed"], p2["min_share_changed"], p2["changed_by_more_than"], p2["decides"],
           p2["below_planned_share"], p2["n_moved_toward_en"]) == (0, 0.0, 0.5, 1e-3, False, True, 0), p2)
    check(p2["decision"].startswith("user decision D15, 2026-11-11"), p2["decision"])
    check(all(r["max_abs_diff_renorm"] == 0.0 and r["moved_toward_en"] is False and 0.25 < r["separate_zh_top_p"] < 1
              for r in p2["rows"]), p2["rows"])
    out = capsys.readouterr().out
    check("part 2 (reported, D15; not a stop rule): 0/3 items changed by > 0.001" in out
          and "planned share >= 0.5: below" in out, out[-1500:])
    log = [json.loads(x) for x in (rdir_of(a) / "run_log.jsonl").read_text(encoding="utf-8").splitlines()]
    check([e["decides"] for e in log if e["event"] == "part2_shared_context"] == [False], log)
    # stateless_rows.csv keeps its columns
    with open(rdir_of(a) / "stateless_rows.csv", encoding="utf-8", newline="") as fh:
        head = next(csv.reader(fh))
    check(head == ["item_id", "condition", "pass_label", "p_raw_A", "p_raw_B", "p_raw_C", "p_raw_D", "letter_mass",
                   "p_A", "p_B", "p_C", "p_D", "chosen", "prompt_sha1", "alt_letter_mass"], head)


def test_without_the_setting_the_old_part2_rule_decides(tmp_path, fake, monkeypatch):
    b = mk_bundle(tmp_path / "b", stateless_rows(), n_stateless=3, n_cross=4, models_edit=no_part2)
    fake("qwen3_vl_8b", b)
    no_carry_over(monkeypatch)
    a = args_for(b, tmp_path / "out", "stateless_check")
    with pytest.raises(RuntimeError, match=r"part 2: only 0/3 items changed by > 0.001"):
        run_stateless(a, cross_gpu=same_on_gpu1)
    rep = json.loads((rdir_of(a) / "stateless_report.json").read_text(encoding="utf-8"))
    check(rep["passed"] is False and rep["part2_shared_context"]["decides"] is True, rep["part2_shared_context"])


def test_part1_failure_still_fails_under_d15(tmp_path, fake, monkeypatch):
    b = mk_bundle(tmp_path / "b", stateless_rows(), n_stateless=3, n_cross=4)
    fake("qwen3_vl_8b", b)
    orig, calls = mgpu_fakes.fake_logits, collections.Counter()

    def drifting(text, let):   # the second identical call gives other letter probabilities: not stateless
        calls[text] += 1
        x = orig(text, let).clone()
        if calls[text] == 2:
            x[let["A"]] += 0.5
        return x
    monkeypatch.setattr(mgpu_fakes, "fake_logits", drifting)
    a = args_for(b, tmp_path / "out", "stateless_check")
    with pytest.raises(RuntimeError, match="part 1: 6 of 6 repeated separate calls differ"):
        run_stateless(a, cross_gpu=same_on_gpu1)
    rep = json.loads((rdir_of(a) / "stateless_report.json").read_text(encoding="utf-8"))
    check(rep["passed"] is False and [f for f in rep["failures"] if not f.startswith("part 1")] == [], rep["failures"])


def test_part3_and_part4_still_decide_under_d15(tmp_path, fake, monkeypatch):
    rows = stateless_rows()
    for r in rows:         # English only: the other spelling of the letters carries the mass (A4a fails in EN_EN)
        t = json.loads(r["texts"])
        t["en"]["question"] = "BADSPELL " + t["en"]["question"]
        r["texts"] = json.dumps(t, ensure_ascii=False)
    b = mk_bundle(tmp_path / "b", rows, n_stateless=3, n_cross=4)
    fake("qwen3_vl_8b", b)
    with pytest.raises(RuntimeError, match=r"part 3 \(A4a\): in EN_EN"):
        run_stateless(args_for(b, tmp_path / "out", "stateless_check"), cross_gpu=same_on_gpu1)

    def shifted(tasks, gpu0, letters, s):
        g1 = {k: ({**ren, "A": ren["A"] + 3e-4, "B": ren["B"] - 3e-4}, ch) for k, (ren, ch) in gpu0.items()}
        return compare_cross_gpu(gpu0, g1, tasks, 1e-4)
    b2 = mk_bundle(tmp_path / "b2", stateless_rows(), n_stateless=3, n_cross=4)
    with pytest.raises(RuntimeError, match="part 4"):
        run_stateless(args_for(b2, tmp_path / "out2", "stateless_check"), cross_gpu=shifted)


def test_part2_decides_false_needs_d15_confirmed(tmp_path, fake):
    b = mk_bundle(tmp_path / "b", stateless_rows(), n_stateless=3, n_cross=4, study_drop=("D15",))
    fake("qwen3_vl_8b", b)
    with pytest.raises(ValueError, match="no decision D15 with status exactly"):
        run_stateless(args_for(b, tmp_path / "out", "stateless_check"), cross_gpu=same_on_gpu1)


def test_part2_record_counts_and_thresholds():
    rows = [{"max_abs_diff_renorm": d, "choice_changed": c, "shared_choice_equals_en": True,
             "separate_zh_equals_en": True, "moved_toward_en": m}
            for d, c, m in ((0.002, True, True), (0.001, False, True), (0.0, False, False), (0.5, False, True))]
    rec, fail = part2_record(rows, 1e-3, 0.5, False, "D15 note")
    check((rec["n_changed"], rec["share_changed"], rec["below_planned_share"], rec["n_moved_toward_en"],
           rec["n_choice_changed"], fail, rec["decision"]) == (2, 0.5, False, 3, 1, None, "D15 note"), rec)
    rec, fail = part2_record(rows[1:3], 1e-3, 0.5, True, "D15 note")
    check(rec["below_planned_share"] and fail == "part 2: only 0/2 items changed by > 0.001 in a shared context "
                                                 "(need share >= 0.5)" and rec["decision"] is None, (rec, fail))
    rec, fail = part2_record(rows[1:3], 1e-3, 0.5, False, "D15 note")
    check(rec["below_planned_share"] and fail is None, (rec, fail))


# ---------------------------------------------------------------- part 5: the outside-mass preview
def test_part5_numbers_top5_and_the_warning(tmp_path, fake, capsys):
    rows = stateless_rows()
    for r in rows[:2]:     # 2 of 3 items: English text puts about 2/3 of the mass outside the letters
        t = json.loads(r["texts"])
        t["en"]["question"] = "LOWMASS " + t["en"]["question"]
        r["texts"] = json.dumps(t, ensure_ascii=False)
    b = mk_bundle(tmp_path / "b", rows, n_stateless=3, n_cross=4)
    fake("qwen3_vl_8b", b)
    a = args_for(b, tmp_path / "out", "stateless_check")
    rep = run_stateless(a, cross_gpu=same_on_gpu1)
    p5 = rep["part5_outside_mass"]
    check(rep["passed"] and p5["decides"] is False and p5["max_outside_mass"] == 0.30
          and p5["max_share_above_outside_mass"] == 0.10, (rep["failures"], {k: p5[k] for k in p5 if k != "first_calls"}))
    first = [r for r in read_csv(rdir_of(a) / "stateless_rows.csv") if r["pass_label"] == "separate_call_1"]
    for cond, n_above in (("EN_EN", 2), ("ZH_ZH", 0)):
        lm = [float(r["letter_mass"]) for r in first if r["condition"] == cond]
        v = p5["per_condition"][cond]
        want = {"n": 3, "letter_mass_mean": statistics.fmean(lm), "letter_mass_median": statistics.median(lm),
                "letter_mass_min": min(lm), "n_outside_mass_above": n_above, "share_outside_mass_above": n_above / 3,
                "main_rule_would_stop": n_above / 3 > 0.10}
        check(v == want and sum(1 for x in lm if 1 - x > 0.30) == n_above, (cond, v, want))
    check(len(p5["first_calls"]) == 6 and all(len(c["top5_tokens"]) == 5 and
                                              [t["p"] for t in c["top5_tokens"]] ==
                                              sorted((t["p"] for t in c["top5_tokens"]), reverse=True)
                                              for c in p5["first_calls"]), p5["first_calls"][:1])
    out = capsys.readouterr().out
    warn = [ln for ln in out.splitlines() if ln.startswith("WARNING")]
    check(len(warn) == 1 and "EN_EN" in warn[0] and "2 of 3 items" in warn[0] and "would stop at its end" in warn[0]
          and "Send this output to Claude" in warn[0], warn)
    lines5 = [ln for ln in out.splitlines() if "part 5 (reported, not a stop rule)" in ln]
    check(len(lines5) == 2 and "within the limit" in [ln for ln in lines5 if "ZH_ZH" in ln][0], lines5)


def test_part5_function_uses_the_main_run_comparison():
    calls = [{"item_id": f"i{k}", "condition": "EN_EN", "letter_mass": m, "outside_mass": 1 - m, "top5_tokens": []}
             for k, m in enumerate([0.75, 0.69, 0.9, 0.95, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99])]
    p = part5_outside_mass(calls, 0.30, 0.10)["per_condition"]
    # 1 of 10 items above 0.30: a share of 0.10 is not above the limit 0.10 (strict, as checks.py)
    check(p["EN_EN"]["n_outside_mass_above"] == 1 and p["EN_EN"]["main_rule_would_stop"] is False
          and p["ZH_ZH"]["n"] == 0 and p["ZH_ZH"]["main_rule_would_stop"] is False, p)


# ---------------------------------------------------------------- D16 in run_config.json, summaries and resume
@pytest.mark.parametrize("n,tamper", [(1, "missing"), (1, "other"), (2, "missing")])
def test_resume_across_the_prompt_change_is_refused(tmp_path, fake, n, tamper):
    b = mk_bundle(tmp_path / "b", rows_main_slake())
    fake("qwen3_vl_8b", b)
    a = args_for(b, tmp_path / "out", "main")
    s = run(a, 1)
    rd = rdir_of(a)
    cfg = json.loads((rd / "run_config.json").read_text(encoding="utf-8"))
    check(s["status"] == "complete" and s["prompt_instruction_line"] == LINE and cfg["prompt_instruction_line"] == LINE
          and cfg["study_values"]["prompt_instruction_line"] == LINE, (s["status"], cfg.get("prompt_instruction_line")))
    # the earlier session as runner 1.4.0 left it (no instruction line), or made with another line; keys left to run
    if tamper == "missing":
        cfg.pop("prompt_instruction_line")
    else:
        cfg["prompt_instruction_line"] = "another instruction line"
    (rd / "run_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    with open(rd / "raw_predictions.csv", encoding="utf-8", newline="") as fh:
        lines = fh.read().splitlines(keepends=True)
    (rd / "raw_predictions.csv").write_text("".join(lines[:5]), encoding="utf-8")
    (rd / "summary.json").unlink()
    with pytest.raises(RuntimeError, match="prompt_instruction_line"):
        run(a, n)
    check(len(read_csv(rd / "raw_predictions.csv")) == 4 and not (rd / "summary.json").exists(),
          "a refused resume adds no row and writes no summary")


def test_pilot_summary_records_the_line(tmp_path, fake):
    from test_multi_gpu import accepted_prep, rows_pilot

    b = mk_bundle(tmp_path / "b", rows_pilot(), accepted_prep())
    fake("qwen3_vl_8b", b)
    for n in (1, 2):
        a = args_for(b, tmp_path / f"out{n}", "pilot", override="")
        s = run(a, n)
        disk = json.loads((rdir_of(a) / "summary.json").read_text(encoding="utf-8"))
        check(s["status"] == "complete" and disk["prompt_instruction_line"] == LINE
              and disk["prompt_instruction_line_decision"] == "D16" and len(disk["prompt_instruction_line_sha1"]) == 40,
              {k: disk.get(k) for k in ("status", "prompt_instruction_line")})
