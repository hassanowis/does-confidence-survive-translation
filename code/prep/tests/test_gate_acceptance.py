"""Gate-acceptance contract (user decision D12, 2026-11-10), the decision records D1-D17 (SPEC section 2 shape; D15 and
D16 of 2026-11-11, config version 4; D17 of 2026-11-11, appended after the pilots with --append-decision) and the
corrected version-2 deviation. Checks raise AssertionError with the actual values (no bare assert)."""
import copy
import json
import re
from pathlib import Path

import pytest

from prep import build_items, verify_outputs, write_config
from prep.common import (ACCEPTING_STATUS, GATE_FAILED, GATE_PASSED, Paths, evaluate_failed_gates, gate_acceptance,
                         load_json, ordered_gate_entry)

PATHS = Paths()
VALUES = {"count": 466, "count_buildable": 454, "count_strict_image_subset": 371, "threshold": 500}


def check(cond, what):
    if not cond:
        raise AssertionError(what)


def gate(count=466, threshold=500, strict=371, status=GATE_FAILED, **extra):
    return {"count": count, "threshold": threshold, "status": status, "count_strict_image_subset": strict, **extra}


def cfg_with(*decisions):
    return {"user_decisions": list(decisions)}


def d12(status=ACCEPTING_STATUS, values=None, gate_name="min_clean_closed_pairs", did="D12"):
    return {"id": did, "date": "2026-11-10", "status": status, "timing": "t", "what": "w", "why": "y",
            "values": {"accepts_failed_gate": gate_name,
                       "gate_values_at_decision": dict(VALUES if values is None else values)}}


# ------------------------------------------------------------------------------------- the rule (common.py)
def test_statuses_are_lower_case_as_the_contract_says():
    check((GATE_FAILED, GATE_PASSED, ACCEPTING_STATUS) == ("failed", "passed", "confirmed by user decision"),
          (GATE_FAILED, GATE_PASSED, ACCEPTING_STATUS))


def test_accepted_when_one_confirmed_decision_names_the_gate_with_its_values():
    gates = {"min_clean_closed_pairs": gate(), "empty_golds_in_kept_pairs": {"count": 0, "status": GATE_PASSED}}
    failed, acc, not_acc = evaluate_failed_gates(gates, cfg_with(d12()))
    e = gates["min_clean_closed_pairs"]
    check((failed, acc, not_acc) == (["min_clean_closed_pairs"], {"min_clean_closed_pairs": "D12"}, {}),
          (failed, acc, not_acc))
    check(e["status"] == "failed" and e["count"] == 466 and e["accepted_by"] == "D12"
          and e["acceptance"]["date"] == "2026-11-10", e)
    check("accepted_by" not in gates["empty_golds_in_kept_pairs"], gates["empty_golds_in_kept_pairs"])


@pytest.mark.parametrize("decisions, reason", [
    ([], "no decision"),
    ([d12(status="user decision")], "not exactly"),
    ([d12(status="confirmed by user decision; later revised")], "not exactly"),
    ([d12(status="Confirmed by user decision")], "not exactly"),
    ([d12(values={**VALUES, "count": 470})], "other gate values"),
    ([d12(values={**VALUES, "threshold": 450})], "other gate values"),
    ([d12(values={**VALUES, "count_strict_image_subset": 373})], "other gate values"),
    ([d12(values={"count": 466})], "no gate_values_at_decision with count and threshold"),
    ([d12(), d12(did="D99")], "2 decisions name"),
    ([d12(gate_name="empty_golds_in_kept_pairs")], "no decision"),
])
def test_refused_otherwise_and_the_reason_is_recorded(decisions, reason):
    gates = {"min_clean_closed_pairs": gate()}
    failed, acc, not_acc = evaluate_failed_gates(gates, cfg_with(*decisions))
    e = gates["min_clean_closed_pairs"]
    check(acc == {} and reason in not_acc.get("min_clean_closed_pairs", "") and "accepted_by" not in e
          and e["status"] == "failed" and reason in e["acceptance_refused"], (acc, not_acc, e))


def test_a_changed_build_loses_the_acceptance():
    """The acceptance never carries over to other counts: 465 pairs, or a lowered threshold in the entry."""
    for g in (gate(count=465), gate(threshold=450)):
        _, acc, not_acc = evaluate_failed_gates({"min_clean_closed_pairs": g}, cfg_with(d12()))
        check(acc == {} and "other gate values" in not_acc["min_clean_closed_pairs"], (g, not_acc))


def test_buildable_count_is_checked_once_it_is_known():
    _, acc, _ = evaluate_failed_gates({"min_clean_closed_pairs": gate()}, cfg_with(d12()))
    check(acc == {"min_clean_closed_pairs": "D12"}, acc)            # pairing stage: not known yet
    _, acc, not_acc = evaluate_failed_gates({"min_clean_closed_pairs": gate(count_buildable=454)}, cfg_with(d12()))
    check(acc == {"min_clean_closed_pairs": "D12"}, (acc, not_acc))
    _, acc, not_acc = evaluate_failed_gates({"min_clean_closed_pairs": gate(count_buildable=453)}, cfg_with(d12()))
    check(acc == {} and "count_buildable" in not_acc["min_clean_closed_pairs"], (acc, not_acc))


def test_stale_acceptance_keys_are_replaced_and_passed_gates_carry_none():
    g = gate(status=GATE_PASSED, count=520, accepted_by="D12", acceptance={"id": "D12"}, acceptance_refused="x")
    failed, acc, not_acc = evaluate_failed_gates({"min_clean_closed_pairs": g}, cfg_with(d12()))
    check(failed == [] and acc == {} and not any(k in g for k in ("accepted_by", "acceptance", "acceptance_refused")),
          g)


def test_acceptance_is_never_asked_for_a_passed_gate_and_a_status_is_required():
    with pytest.raises(ValueError, match="status 'passed'"):
        gate_acceptance("min_clean_closed_pairs", gate(status=GATE_PASSED), cfg_with(d12()))
    with pytest.raises(ValueError, match="no status"):
        evaluate_failed_gates({"g": {"count": 1}}, cfg_with(d12()))
    with pytest.raises(ValueError, match="list of objects"):
        evaluate_failed_gates({"min_clean_closed_pairs": gate()}, {"user_decisions": "D12"})


def test_entry_order_puts_the_buildable_count_next_to_the_pair_count():
    e = ordered_gate_entry({"rule": "r", "status": "failed", "count_strict_image_subset": 371, "count": 466,
                            "count_buildable": 454, "threshold": 500})
    check(list(e)[:5] == ["count", "count_buildable", "count_strict_image_subset", "threshold", "status"], list(e))


# ------------------------------------------------------------------------------------- build_items.py
def psum_for(gates, cfg):
    g = copy.deepcopy(gates)
    failed, acc, not_acc = evaluate_failed_gates(g, cfg)
    return {"gates": g, "gates_failed": failed, "gates_failed_accepted": acc, "gates_failed_not_accepted": sorted(not_acc)}


def test_gate_state_rechecks_the_pairing_stage_and_adds_the_buildable_count():
    cfg = cfg_with(d12())
    ps = psum_for({"min_clean_closed_pairs": gate()}, cfg)
    gs = build_items.gate_state(ps, cfg, 454)
    e = gs["gates"]["min_clean_closed_pairs"]
    check(gs["accepted"] == {"min_clean_closed_pairs": "D12"} and e["count_buildable"] == 454
          and list(e)[:2] == ["count", "count_buildable"], gs)
    gs = build_items.gate_state(ps, cfg, 450)
    check(gs["accepted"] == {} and "min_clean_closed_pairs" in gs["not_accepted"], gs)


def test_gate_state_refuses_a_pair_summary_from_before_the_contract_or_one_that_disagrees():
    cfg = cfg_with(d12())
    ps = psum_for({"min_clean_closed_pairs": gate()}, cfg)
    old = {k: v for k, v in ps.items() if k != "gates_failed_accepted"}
    with pytest.raises(RuntimeError, match="gates_failed_accepted"):
        build_items.gate_state(old, cfg, None)
    with pytest.raises(RuntimeError, match="differs from pair_summary.json"):
        build_items.gate_state(ps, cfg_with(d12(status="user decision")), None)


def test_gate_decisions_text_names_gate_values_decision_and_date():
    cfg = {**cfg_with(d12()), "gate_acceptance": {"accepting_status": ACCEPTING_STATUS}}
    gs = build_items.gate_state(psum_for({"min_clean_closed_pairs": gate(rule="design")}, cfg), cfg, 454)
    txt = build_items.gate_decisions_text(gs, cfg)
    for need in ("failed gate: min_clean_closed_pairs", "status: failed", "accepted_by: D12", "decision date: 2026-11-10",
                 '"count": 466', '"count_buildable": 454', '"count_strict_image_subset": 371', '"threshold": 500'):
        check(need in txt, (need, txt))
    gs_dev = build_items.gate_state(psum_for({"min_clean_closed_pairs": gate()}, cfg_with()), cfg_with(), 454)
    with pytest.raises(RuntimeError, match="only when every failed gate is accepted"):
        build_items.gate_decisions_text(gs_dev, cfg)


# ------------------------------------------------------------------------------------- verify_outputs.py
@pytest.fixture(scope="module")
def real():
    """The real outputs of the last chain run (read only; mutated copies only)."""
    rep = load_json(PATHS.results / "verify_report.json")
    return {"cfg": load_json(PATHS.config), "models": load_json(PATHS.root / "code" / "config" / "models.json"),
            "psum": load_json(PATHS.res_pairing / "pair_summary.json"), "bsum": load_json(PATHS.derived / "summary.json"),
            "man": load_json(PATHS.bundle / "MANIFEST.json"),
            "manual": (PATHS.derived / "construction_manual.md").read_text(encoding="utf-8"),
            "gd": (PATHS.bundle / "GATE_DECISIONS.txt").read_text(encoding="utf-8"),
            "rec": rep["facts"]["gate_contract"]["recounted"]}


def run_check(r, tmp_path, mutate=None, files=("GATE_DECISIONS.txt",)):
    r = copy.deepcopy(r)
    if mutate:
        mutate(r)
    for f in ("GATE_DECISIONS.txt", "GATES_FAILED.txt"):
        if (tmp_path / f).exists():
            (tmp_path / f).unlink()
    for f in files:
        (tmp_path / f).write_text(r["gd"] if f == "GATE_DECISIONS.txt" else "dev", encoding="utf-8")
    probs, _ = verify_outputs.check_gate_contract(r["cfg"], r["models"], r["psum"], r["bsum"], r["man"], tmp_path,
                                                  r["manual"], r["rec"])
    return probs


def test_real_outputs_satisfy_the_contract(real, tmp_path):
    probs = run_check(real, tmp_path)
    check(probs == [], probs)
    check(real["bsum"]["cleared_for_main_run"] is True and real["bsum"]["cleared_by"] == ["D12"]
          and real["bsum"]["gates_failed_in_pairing"] == ["min_clean_closed_pairs"]
          and real["bsum"]["gates"]["min_clean_closed_pairs"]["status"] == "failed"
          and real["bsum"]["gates"]["min_clean_closed_pairs"]["accepted_by"] == "D12"
          and real["psum"]["gates"]["min_clean_closed_pairs"]["accepted_by"] == "D12"
          and real["bsum"]["build_kind"] == "normal" and not (PATHS.bundle / "GATES_FAILED.txt").exists()
          and (PATHS.bundle / "GATE_DECISIONS.txt").exists(),
          {k: real["bsum"].get(k) for k in ("cleared_for_main_run", "cleared_by", "build_kind")})
    e = real["bsum"]["gates"]["min_clean_closed_pairs"]
    check((e["count"], e["count_buildable"], e["count_strict_image_subset"], e["threshold"]) == (466, 454, 371, 500), e)


def _set(path, value):
    def f(r):
        cur = r
        for k in path[:-1]:
            cur = cur[k]
        cur[path[-1]] = value
    return f


def _dec(r, did):
    return [d for d in r["cfg"]["user_decisions"] if d["id"] == did][0]


TAMPER = {
    "not cleared": _set(("bsum", "cleared_for_main_run"), False),
    "cleared_by empty": _set(("bsum", "cleared_by"), []),
    "cleared as a string": _set(("bsum", "cleared_by"), "D12"),
    "status passed in summary": _set(("bsum", "gates", "min_clean_closed_pairs", "status"), "passed"),
    "status upper case": _set(("psum", "gates", "min_clean_closed_pairs", "status"), "FAILED"),
    "count changed": _set(("bsum", "gates", "min_clean_closed_pairs", "count"), 500),
    "buildable changed": _set(("bsum", "gates", "min_clean_closed_pairs", "count_buildable"), 466),
    "accepted_by missing": lambda r: r["psum"]["gates"]["min_clean_closed_pairs"].pop("accepted_by"),
    "failed list hidden": _set(("bsum", "gates_failed_in_pairing"), []),
    "manifest still development": _set(("man", "build_kind"), "development"),
    "development flag": _set(("bsum", "development_build_with_failed_gates"), True),
    "threshold weakened": _set(("cfg", "min_clean_closed_pairs"), 450),
    "D12 not confirmed": lambda r: _dec(r, "D12").update(status="user decision"),
    "D12 for other values": lambda r: _dec(r, "D12")["values"]["gate_values_at_decision"].update(count=470),
    "D14 as a user decision": lambda r: _dec(r, "D14").update(status=ACCEPTING_STATUS),
    "D3 snapshot stale": lambda r: _dec(r, "D3").update(models_json_status_field="proposed"),
    "D9 snapshot stale": lambda r: _dec(r, "D9").update(models_json_status_field="proposed"),
    "D5 values differ": lambda r: _dec(r, "D5")["values"].update(pilot_models=["qwen3_vl_8b", "internvl3_8b"]),
    "D7 top level lost": lambda r: _dec(r, "D7").pop("failure_scope"),
    "D6 without why": lambda r: _dec(r, "D6").pop("why"),
    "D8 without values": lambda r: _dec(r, "D8").pop("values"),
    "D13 counts wrong": lambda r: _dec(r, "D13")["values"]["counts_at_decision"].update(n_U_main_set=21),
    "D13 in a Holm family": lambda r: _dec(r, "D13")["values"].update(in_holm_family=True),
    "D14 counts wrong": lambda r: _dec(r, "D14")["values"]["counts_at_decision"].update(masked_twins=37),
    "deviation D13 missing": lambda r: r["bsum"].update(deviations=[x for x in r["bsum"]["deviations"]
                                                                    if "D13" not in x]),
    "version-2 label wrong": lambda r: r["bsum"].update(deviations=[
        re.sub(r"in this build \(version 3", "in this build (version 2", x) for x in r["bsum"]["deviations"]]),
    "manual silent": lambda r: r.update(manual=r["manual"].replace("ACCEPTED BY USER DECISION", "")),
    "decisions file without the date": lambda r: r.update(gd=r["gd"].replace("decision date: 2026-11-10", "")),
}


@pytest.mark.parametrize("name", sorted(TAMPER))
def test_every_breach_of_the_contract_or_the_records_is_found(real, tmp_path, name):
    probs = run_check(real, tmp_path, TAMPER[name])
    check(probs, f"{name}: no problem found")


def test_bundle_files_must_follow_the_build_kind(real, tmp_path):
    check(run_check(real, tmp_path, files=()), "GATE_DECISIONS.txt missing was not found")
    check(run_check(real, tmp_path, files=("GATE_DECISIONS.txt", "GATES_FAILED.txt")),
          "GATES_FAILED.txt next to GATE_DECISIONS.txt was not found")


def test_a_consistent_development_build_is_accepted_by_the_contract_check(real, tmp_path):
    """Without a confirmed decision the same outputs must say development everywhere; then only the D12 record itself
    (not confirmed) is reported."""
    def to_dev(r):
        _dec(r, "D12").update(status="user decision")
        for s in (r["psum"], r["bsum"]):
            s["gates"]["min_clean_closed_pairs"].pop("accepted_by")
            s["gates"]["min_clean_closed_pairs"].pop("acceptance")
            s["gates_failed_accepted"] = {}
            s["build_kind"] = "development"
        r["bsum"].update(gates_failed_not_accepted=["min_clean_closed_pairs"], development_build_with_failed_gates=True,
                         cleared_for_main_run=False, cleared_by=[])
        r["man"].update(gates_failed_accepted={}, build_kind="development")
    probs = run_check(real, tmp_path, to_dev, files=("GATES_FAILED.txt",))
    check(len(probs) == 1 and probs[0].startswith("D12 status"), probs)


# ------------------------------------------------------------------------------------- the decision records
SHAPE = ("id", "date", "status", "timing", "what", "why", "values")
# analysis keys looked up at ANY depth of study_config.json (code/analysis/config.py): a decision must not repeat them
ANALYSIS_ANY_DEPTH_KEYS = ("seed", "alpha", "equivalence_margin", "bootstrap_resamples", "ece_bins", "max_outside_mass",
                           "min_letter_mass", "max_tie_share", "max_skip_share", "min_masked_frac", "small_mask_cut",
                           "list_stratum_descriptive_below", "max_share_above_outside_mass", "skip_balance_alpha",
                           "pilot_decline_min", "pilot_decline_max", "ece_range", "skip_balance_test_alpha",
                           "pilot_decline_range", "holm_family_models", "holm_family_h2", "holm_family_interaction_m",
                           "option_d_text", "none_of_the_above_text", "reduced_design")


def _keys(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield k
            yield from _keys(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _keys(v)


def test_every_decision_has_the_spec_shape(cfg):
    ids = [d["id"] for d in cfg["user_decisions"]]
    check(ids == [f"D{i}" for i in range(1, 18)], ids)
    bad = [(d["id"], [k for k in SHAPE if d.get(k) in (None, "")]) for d in cfg["user_decisions"]]
    check(all(not b for _, b in bad) and all(isinstance(d["values"], dict) for d in cfg["user_decisions"]), bad)
    clash = sorted(set(_keys(cfg["user_decisions"])) & set(ANALYSIS_ANY_DEPTH_KEYS))
    check(not clash, f"decision records repeat analysis keys {clash}")


def test_d5_and_d7_keep_their_top_level_keys_for_the_runner(cfg):
    by = {d["id"]: d for d in cfg["user_decisions"]}
    check(by["D5"]["pilot_models"] == by["D5"]["values"]["pilot_models"] == cfg["pilot_models"]
          == ["qwen3_vl_8b", "medgemma_4b"], by["D5"])
    check(by["D7"]["failure_scope"] == by["D7"]["values"]["failure_scope"] == "model x dataset", by["D7"])


def test_d3_d9_snapshots_equal_models_json_now(cfg):
    m = load_json(PATHS.root / "code" / "config" / "models.json")
    by = {d["id"]: d for d in cfg["user_decisions"]}
    got = (by["D3"]["models_json_status_field"], by["D9"]["models_json_status_field"])
    check(got == (m["input_limits"]["status"], m["repro"]["status"]) == ("confirmed", "confirmed"),
          (got, m["input_limits"]["status"], m["repro"]["status"]))


def test_d12_d13_d14_are_recorded_as_decided(cfg):
    by = {d["id"]: d for d in cfg["user_decisions"]}
    check(all(by[i]["date"] == "2026-11-10" for i in ("D12", "D13", "D14")), [by[i]["date"] for i in ("D12", "D13", "D14")])
    check(by["D12"]["status"] == by["D13"]["status"] == "confirmed by user decision", (by["D12"]["status"],
                                                                                     by["D13"]["status"]))
    check(by["D14"]["status"] == "orchestrator decision" and "user" not in by["D14"]["status"]
          and "not the user" in by["D14"]["decided_by"], by["D14"])
    v12 = by["D12"]["values"]
    check(v12["accepts_failed_gate"] == "min_clean_closed_pairs" and v12["gate_values_at_decision"] == VALUES
          and v12["threshold_changed"] is False and cfg["min_clean_closed_pairs"] == 500, v12)
    v13 = by["D13"]["values"]
    check(v13["h3_mode"] == "descriptive" and v13["in_holm_family"] is False and v13["hypothesis_verdict"] is False
          and v13["p_values_decide"] is False and v13["counts_at_decision"] == {"n_U_main_set": 20, "J_U_main_set": 15,
                                                                                 "n_silhouette_cue": 17}, v13)
    check("BEFORE any SLAKE main-run output is inspected" in by["D13"]["what"]
          and "separate run" in by["D13"]["what"], by["D13"]["what"])
    v14 = by["D14"]["values"]
    check(v14["pilot_item_set"].startswith("all masked twins") and v14["counts_at_decision"] ==
          {"masked_twins": 38, "main_set": 20, "silhouette_cue": 17, "out_of_main_set_twin_flagged": 1}
          and v14["gate_range_unchanged"] == [cfg["pilot_decline_min"], cfg["pilot_decline_max"]], v14)
    check(cfg["gate_acceptance"]["accepting_status"] == "confirmed by user decision", cfg["gate_acceptance"])
    ch = [c for c in cfg["config_changes"] if c.startswith("version 3, decisions D12-D14")]
    check(len(ch) == 1 and "2026-11-10" in ch[0] and "orchestrator decision" in ch[0], ch)


LINE = "Answer with the option's letter from the given choices directly."


def test_d15_d16_and_the_instruction_line_are_recorded(cfg):
    """Version 4 (2026-11-11): D15 (stateless part 2 reported) and D16 (the instruction line) as confirmed user
    decisions with the numbers they were decided on; prompt_template carries the line, its position and source."""
    by = {d["id"]: d for d in cfg["user_decisions"]}
    for did in ("D15", "D16"):
        d = by[did]
        check(d["date"] == "2026-11-11" and d["status"] == "confirmed by user decision"
              and "before any pilot" in d["timing"] and "letter masses only" in d["timing"], d)
    v15 = by["D15"]["values"]
    check(v15["part2_decides"] is False and v15["thresholds_unchanged"] == {"changed_min_abs_diff": 0.001,
                                                                           "min_share_changed": 0.5}
          and len(v15["models"]) == 5 and v15["observed_in_the_check_decided_on"]["part2_n_changed"] == 9
          and v15["observed_in_the_check_decided_on"]["part2_n_moved_toward_en"] == 20, v15)
    v16 = by["D16"]["values"]
    check(v16["instruction_line"] == LINE and v16["repro_prompt_changed"] is False
          and v16["assistant_cue_unchanged"] == "Answer:" and "model_vqa_mmbench.py" in v16["source"]
          and "ce1aa08d129bd7df931a7067bcb79cf3cb3a1af5" in v16["source"]
          and v16["observed_in_the_check_decided_on"]["en_en_items_outside_above_0_30"] == 14, v16)
    # as D12 and D13: each record names the design text it deviates from; D15 has its own timing (part-2 letter
    # probabilities, not only letter masses)
    check("design_v1.tex" in by["D15"]["deviation_from"] and "one context changes the output" in
          by["D15"]["deviation_from"] and "stateless_check" in by["D15"]["deviation_from"], by["D15"].get("deviation_from"))
    check("design_v1.tex" in by["D16"]["deviation_from"] and "paper.tex Section IV" in by["D16"]["deviation_from"]
          and "never changed after a result is seen" in by["D16"]["deviation_from"], by["D16"].get("deviation_from"))
    check("part-2 renormalised letter probabilities" in by["D15"]["timing"]
          and "part-2" not in by["D16"]["timing"], (by["D15"]["timing"], by["D16"]["timing"]))
    pt = cfg["prompt_template"]
    check(pt["instruction_line"] == LINE and pt["assistant_prefill"] == "Answer:"
          and pt["user_turn"].endswith("\\nD) <opt D>\\n<instruction_line>'")
          and pt["instruction_line_decision"].startswith("D16") and "single_pred_prompt" in pt["instruction_line_source"],
          pt)
    check(cfg["config_version"] == 4, cfg["config_version"])
    ch = [c for c in cfg["config_changes"] if c.startswith("version 4, decisions D15 and D16")]
    check(len(ch) == 1 and "2026-11-11" in ch[0] and "byte-identical" in ch[0], ch)


MEDGEMMA_PILOT = PATHS.runs / "medgemma_4b_pilot" / "summary.json"


def test_d17_is_recorded_as_the_narrow_acceptance_of_one_pilot_gate(cfg):
    """D17 (2026-11-11): the failed decline-rate gate of the medgemma_4b pilot, accepted with the summary's values."""
    by = {d["id"]: d for d in cfg["user_decisions"]}
    d = by["D17"]
    check(d["date"] == "2026-11-11" and d["status"] == "confirmed by user decision"
          and d["timing"] == ("user decision after the medgemma_4b pilot on bundle 72209f075bf34e36 (runner 1.5.0) and "
                              "before any main, fp16_control or added run"), d)
    v = d["values"]
    check(v["accepts_failed_gate"] == "pilot_decline_rate:medgemma_4b" and v["threshold_changed"] is False
          and v["gate_values_at_decision"] == {
              "model_key": "medgemma_4b", "decline_rate": 0.02631578947368421, "rows": 76, "n_declined": 2,
              "range": [0.2, 0.95],
              "summary_sha256": "c644e0704123306c82761623eabf6eac2852928f2dff50f109383c6750fe6749",
              "bundle_content_id": "72209f075bf34e36",
              "item_files_sha256": {"eval_items.csv": "89fb0c7ebaf7b7ab7ecbd9fe07dce43c6f484565946bc7850d0d3a76dd24f2ee"}}
          and v["other_pilot_for_context"]["decline_rate"] == 0.6052631578947368, v)
    check("design_v1.tex lines 165-166" in d["deviation_from"] and "for either model" in d["deviation_from"]
          and "paper.tex Section IV" in d["deviation_from"], d["deviation_from"])
    # the design sentence quoted verbatim (design_v1.tex line 165-166)
    check("'A pilot of two models must find decline rates between 0.20 and 0.95, or the study stops.'"
          in d["deviation_from"] and "`min_pilot_abstention`" in d["deviation_from"], d["deviation_from"])
    # where it is applied, and that the analysis module does not read it yet (an open item, not a claim)
    check("gates.py pilot_gate_acceptance" in d["applied_in"] and "make_bundle.py" in d["applied_in"]
          and "Not yet in the analysis (open item" in d["applied_in"]
          and "the analysis reports it" not in d["applied_in"], d["applied_in"])
    # the range is the pre-registered one, which stays unchanged
    check(v["gate_values_at_decision"]["range"] == [cfg["pilot_decline_min"], cfg["pilot_decline_max"]],
          (v["gate_values_at_decision"]["range"], cfg["pilot_decline_min"], cfg["pilot_decline_max"]))
    # only D12 and D17 accept a failed gate, each a different one
    acc = {x["id"]: x["values"].get("accepts_failed_gate") for x in cfg["user_decisions"]
           if isinstance(x.get("values"), dict) and x["values"].get("accepts_failed_gate")}
    check(acc == {"D12": "min_clean_closed_pairs", "D17": "pilot_decline_rate:medgemma_4b"}, acc)
    # config version 4 kept (no pre-registered value, prompt or item rule changed); one change entry
    check(cfg["config_version"] == 4, cfg["config_version"])
    ch = [c for c in cfg["config_changes"] if c.startswith("version 4, decision D17")]
    check(len(ch) == 1 and "byte-identical" in ch[0] and "--append-decision D17" in ch[0]
          and cfg["config_changes"][-1] == ch[0], ch)


@pytest.mark.skipif(not MEDGEMMA_PILOT.is_file(), reason="the medgemma_4b pilot output is not in results/")
def test_d17_values_equal_the_real_pilot_summary(cfg):
    """The recorded values are the pilot summary's own (read only; the gate values, nothing else is computed)."""
    import hashlib

    raw = MEDGEMMA_PILOT.read_bytes()
    s = json.loads(raw)
    pdr = s["two_proportion_skip_tests"]["pilot_decline_rate"]
    at = [d for d in cfg["user_decisions"] if d["id"] == "D17"][0]["values"]["gate_values_at_decision"]
    now = {"model_key": s["model_key"], "decline_rate": pdr["pooled"], "rows": pdr["rows"],
           "n_declined": round(pdr["pooled"] * pdr["rows"]), "range": pdr["range"],
           "summary_sha256": hashlib.sha256(raw).hexdigest(), "bundle_content_id": s["gates"]["bundle_content_id"],
           "item_files_sha256": s["item_files_sha256"]}
    check(at == now, (at, now))
    check(s["check_failures"] == s["check_failures_stopping"] == [write_config.D17_FAILURE], s["check_failures"])


def _without_d17(cfg):
    old = copy.deepcopy(cfg)
    old["user_decisions"] = [d for d in old["user_decisions"] if d["id"] != "D17"]
    old["config_changes"] = old["config_changes"][:-1]
    return old


APPEND_BREACH = {
    "a pre-registered value": lambda n: n.update(pilot_decline_min=0.0),
    "the config version": lambda n: n.update(config_version=5),
    "an earlier decision": lambda n: n["user_decisions"][11].update(status="user decision"),
    "D17 only 'confirmed'": lambda n: n["user_decisions"][-1].update(status="confirmed"),
    "a second change entry": lambda n: n["config_changes"].append("version 4, D17 again"),
    "an earlier change entry": lambda n: n["config_changes"].__setitem__(0, "rewritten"),
    "the prompt": lambda n: n["prompt_template"].update(instruction_line="Answer."),
}


def test_append_only_accepts_exactly_the_d17_append(cfg):
    check(write_config.append_only_problems(_without_d17(cfg), cfg, ["D17"]) == [],
          write_config.append_only_problems(_without_d17(cfg), cfg, ["D17"]))
    why = write_config.append_only_problems(_without_d17(cfg), cfg, ["D18"])
    check(why and "not ['D18']" in why[0], why)
    check(write_config.append_only_problems(cfg, cfg, ["D17"]), "an empty append must not pass")


@pytest.mark.parametrize("name", sorted(APPEND_BREACH))
def test_append_only_refuses_any_other_change(cfg, name):
    new = copy.deepcopy(cfg)
    APPEND_BREACH[name](new)
    why = write_config.append_only_problems(_without_d17(cfg), new, ["D17"])
    check(why, f"{name}: not refused")


class _TmpPaths(Paths):
    root_override = None

    def __init__(self, root=None):
        super().__init__(self.root_override)


def _tmp_project(tmp_path, monkeypatch, cfg, runs=("medgemma_4b_pilot", "medgemma_4b_pilot/workers/w0"),
                 new=None):
    """A project root holding the config without D17 and the given run folders with a raw_predictions.csv; main()
    builds `new` (default: the real config with D17)."""
    _TmpPaths.root_override = tmp_path
    monkeypatch.setattr(write_config, "Paths", _TmpPaths)
    inventory = {"zh_closed_golds_in_pair_map": {}, "zh_closed_golds_outside_pair_map": {},
                 "pair_map_strings_never_a_gold": []}
    monkeypatch.setattr(write_config, "build_config", lambda paths: (copy.deepcopy(new or cfg), inventory))
    p = _TmpPaths()
    p.config.parent.mkdir(parents=True)
    p.config.write_text(json.dumps(_without_d17(cfg), ensure_ascii=False), encoding="utf-8")
    for r in runs:
        (p.runs / r).mkdir(parents=True, exist_ok=True)
        (p.runs / r / "raw_predictions.csv").write_text("run_mode\n", encoding="utf-8")
    return p


def test_main_appends_d17_only_with_the_flag_while_only_pilots_exist(cfg, tmp_path, monkeypatch):
    p = _tmp_project(tmp_path, monkeypatch, cfg)
    for argv in ([], ["--overwrite"]):
        with pytest.raises(RuntimeError, match="never edited after a result exists"):
            write_config.main(argv)
    check(load_json(p.config) == _without_d17(cfg), "the config changed although main() raised")
    check(write_config.main(["--append-decision", "D17"]) == 0, "main did not return 0")
    check(load_json(p.config) == cfg, "the config is not the one with D17")
    check(write_config.main([]) == 0, "a second run with the same config must change nothing")


def test_main_refuses_the_append_after_a_main_run_result(cfg, tmp_path, monkeypatch):
    p = _tmp_project(tmp_path, monkeypatch, cfg, runs=("medgemma_4b_pilot", "qwen3_vl_8b"))
    with pytest.raises(RuntimeError, match="outside the pilot run folders"):
        write_config.main(["--append-decision", "D17"])
    check(load_json(p.config) == _without_d17(cfg), "the config changed")


def test_main_refuses_an_append_that_changes_more(cfg, tmp_path, monkeypatch):
    new = copy.deepcopy(cfg)
    new["pilot_decline_min"] = 0.0
    p = _tmp_project(tmp_path, monkeypatch, cfg, new=new)
    with pytest.raises(RuntimeError, match="more than appending"):
        write_config.main(["--append-decision", "D17"])
    check(load_json(p.config) == _without_d17(cfg), "the config changed")


def test_main_append_flag_is_not_for_a_config_without_results(cfg, tmp_path, monkeypatch):
    _tmp_project(tmp_path, monkeypatch, cfg, runs=())
    with pytest.raises(RuntimeError, match="use --overwrite"):
        write_config.main(["--append-decision", "D17"])


def test_user_decisions_raises_on_a_record_without_the_shape(monkeypatch):
    status = {"input_limits_status_in_models_json": "confirmed", "repro_status_in_models_json": "confirmed",
              "input_limits_why": "w", "repro_status_note": "n"}
    recs = write_config._decision_records(status)
    monkeypatch.setattr(write_config, "_decision_records",
                        lambda s: [{k: v for k, v in d.items() if not (d["id"] == "D6" and k == "why")} for d in recs])
    with pytest.raises(RuntimeError, match="'D6', \\['why'\\]"):
        write_config.user_decisions(status)


# ------------------------------------------------------------------------------------- the corrected deviation
def _excluded_question_mismatch(log_rel):
    text = (PATHS.root / log_rel).read_text(encoding="utf-8")
    obj, _ = json.JSONDecoder().raw_decode(text[text.index("{"):])
    return obj["pairs_kept_images"]["excluded_by_reason"]["question_mismatch"], obj


def test_question_mismatch_history_matches_the_logs():
    for k, h in build_items.QUESTION_MISMATCH_HISTORY.items():
        n, _ = _excluded_question_mismatch(h["log"])
        check(n == h["count"], (k, n, h))
    v2_log = (PATHS.root / build_items.QUESTION_MISMATCH_HISTORY["version_2_build"]["log"]).read_text(encoding="utf-8")
    check('"pairs_in_kept_images_n0": 1282' in v2_log, "the version-2 log is not the strict-rule build")


def test_version_2_deviation_no_longer_gives_the_version_3_count_as_version_2():
    s = load_json(PATHS.derived / "summary.json")
    v2 = [x for x in s["deviations"] if x.startswith("Version 2 (after an independent check")]
    now = s["pairing"]["excluded_pairs_by_reason"]["question_mismatch"]
    check(len(v2) == 1 and "It excluded 41 pairs in the version-2 build" in v2[0]
          and "865 on the version-3 pairing (D1) with the first-pass review only" in v2[0]
          and f"in this build (version 3, D1 pairing with the D10 review merge) it excludes {now} pairs" in v2[0],
          v2)
