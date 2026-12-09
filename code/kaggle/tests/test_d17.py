"""Runner 1.5.1 (2026-11-11, user decision D17, after the pilots on bundle 72209f075bf34e36 and before any main,
fp16_control or added run): the gate-acceptance contract of D12 extended to the pilot decline-rate gate. The real
medgemma_4b pilot summary (decline rate 0.02631578947368421, 76 rows, 2 declined, outside [0.2, 0.95]) counts as gate
evidence only under the confirmed decision D17 that names exactly its values and sha256; everything else about pilots
stays refused. Checks raise AssertionError with the actual values (no bare assert)."""
import copy
import hashlib
import json
import sys
from pathlib import Path

import pytest

from conftest import KAGGLE, PROJECT
from vqa_runner import __version__
from vqa_runner.gates import (PILOT_VALUE_KEYS, check_bundle_gates, evidence_check, pilot_decline_failure_text,
                                 pilot_gate_acceptance, repro_report_problems)

STUDY = PROJECT / "code" / "config" / "study_config.json"
PREP_SUMMARY = PROJECT / "data" / "slake" / "derived" / "summary.json"
RUNS = PROJECT / "results" / "phase5" / "runs"
CHECKS = PROJECT / "results" / "phase5" / "checks"
EVIDENCE = {  # bundle path -> (kind, model, the real file of results/phase5, its sha256 at D17)
    "gates/evidence/qwen3_vl_8b__stateless.json": (
        "stateless", "qwen3_vl_8b", CHECKS / "qwen3_vl_8b_stateless_check" / "stateless_report.json",
        "10620f732567c8eb6952c8ef85188b845c17d75ebb63158b4ed8f5d682db97f3"),
    "gates/evidence/medgemma_4b__stateless.json": (
        "stateless", "medgemma_4b", CHECKS / "medgemma_4b_stateless_check" / "stateless_report.json",
        "f5bc88284d8ccb9ba0f1df5c70d74bbf3c9be5b32bc74638f8855fc42aed8a67"),
    "gates/evidence/internvl3_8b__stateless.json": (
        "stateless", "internvl3_8b", CHECKS / "internvl3_8b_stateless_check" / "stateless_report.json",
        "37d2354934028a6b9817560172f8ce6c80899c381b912cabb4af489419e137f1"),
    "gates/evidence/llava_next_7b__stateless.json": (
        "stateless", "llava_next_7b", CHECKS / "llava_next_7b_stateless_check" / "stateless_report.json",
        "bf862965f10715c6074e190b65c0f17fa08bfb5f501f62fd10c52330e6d03933"),
    "gates/evidence/llava_med_7b__stateless.json": (
        "stateless", "llava_med_7b", CHECKS / "llava_med_7b_stateless_check" / "stateless_report.json",
        "4e906acfcab0f848799214a5c0a801e2583a04382fb2fb2241d5253ab83b5264"),
    "gates/evidence/qwen3_vl_8b__repro.json": (
        "repro", "qwen3_vl_8b", CHECKS / "qwen3_vl_8b_repro" / "repro_report.json",
        "6834bcf27ba300cc53709d7255f05601a6f5a7097d5398834394ef3db8affd34"),
    "gates/evidence/qwen3_vl_8b__pilot.json": (
        "pilot", "qwen3_vl_8b", RUNS / "qwen3_vl_8b_pilot" / "summary.json",
        "eb13ef4317cb89f959eb7af10bfbffad05032e59d364b7dc4d630483bfa43eaa"),
    "gates/evidence/medgemma_4b__pilot.json": (
        "pilot", "medgemma_4b", RUNS / "medgemma_4b_pilot" / "summary.json",
        "c644e0704123306c82761623eabf6eac2852928f2dff50f109383c6750fe6749"),
}
MG = "gates/evidence/medgemma_4b__pilot.json"
QW = "gates/evidence/qwen3_vl_8b__pilot.json"
ITEMS = {"eval_items.csv": "89fb0c7ebaf7b7ab7ecbd9fe07dce43c6f484565946bc7850d0d3a76dd24f2ee"}
D5 = ["qwen3_vl_8b", "medgemma_4b"]
MODELS = ("qwen3_vl_8b", "internvl3_8b", "llava_next_7b", "medgemma_4b", "llava_med_7b")
GATE = "pilot_decline_rate:medgemma_4b"
HAVE_REAL = all(f.is_file() for _, _, f, _ in EVIDENCE.values())
real = pytest.mark.skipif(not HAVE_REAL, reason="the real gate evidence of results/phase5 is not present")


def check(cond, what):
    if not cond:
        raise AssertionError(what)


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def study():
    return json.loads(STUDY.read_text(encoding="utf-8"))


def d17(s):
    return [d for d in s["user_decisions"] if d["id"] == "D17"][0]


def evidence_bytes():
    out = {}
    for rel, (_, _, f, want) in EVIDENCE.items():
        b = f.read_bytes()
        check(sha(b) == want, f"{f} changed: sha256 {sha(b)}, at D17 {want}")
        out[rel] = b
    return out


def make(tmp_path, ev=None, sc=None, name="b", manifest_extra=None):
    """A bundle as make_bundle.py writes it for the gate checks: the real prep summary (min_clean_closed_pairs failed
    and accepted by D12), the given study config (default: the real one with D17) and the evidence files (default:
    the real 8)."""
    b = tmp_path / name
    (b / "gates" / "evidence").mkdir(parents=True)
    (b / "config").mkdir()
    ev = evidence_bytes() if ev is None else ev
    meta = {}
    for rel, data in ev.items():
        (b / rel).write_bytes(data)
        meta[rel] = {"kind": EVIDENCE[rel][0], "model_key": EVIDENCE[rel][1], "source": "test"}
    (b / "gates" / "prep_summary.json").write_bytes(PREP_SUMMARY.read_bytes())
    (b / "config" / "study_config.json").write_text(json.dumps(study() if sc is None else sc), encoding="utf-8")
    man = {"bundle_format": 3, "content_id": "test", "upstream_gates": {
        "prep_summary": "gates/prep_summary.json", "prep_pairing_gates_failed": ["min_clean_closed_pairs"],
        "development_build": False, "evidence": meta, **(manifest_extra or {})}}
    (b / "BUNDLE_MANIFEST.json").write_text(json.dumps(man), encoding="utf-8")
    return b


def manifest(b):
    return json.loads((b / "BUNDLE_MANIFEST.json").read_text(encoding="utf-8"))


def ev_check(b, models_cfg, model="qwen3_vl_8b"):
    return evidence_check(b, manifest(b), model, models_cfg, ITEMS, pilot_models=D5)


def mg_summary():
    return json.loads(EVIDENCE[MG][2].read_text(encoding="utf-8"))


def tampered(ev, s):
    """The evidence with the medgemma pilot summary replaced by s; returns (evidence, its sha256)."""
    b = json.dumps(s).encode()
    return dict(ev, **{MG: b}), sha(b)


def test_version_is_1_5_1():
    check(__version__ == "1.5.1", __version__)


@pytest.mark.parametrize("n_declined", [0, 2, 75])
def test_failure_text_is_the_one_checks_py_writes(rules, n_declined):
    """pilot_decline_failure_text rebuilds the line checks.evaluate writes for a failed pilot (synthetic rows: 38
    unanswerable rows per condition, n_declined of them declines)."""
    from vqa_runner.checks import evaluate
    from test_checks import exp, row

    rs = [row(c, kind="unanswerable", declined=int(k < n_declined), item=f"i{k}")
          for k in range(76) for c in (("EN_EN",) if k % 2 == 0 else ("ZH_ZH",))]
    _, tests, fails = evaluate(rs, [], exp({"EN_EN": 38, "ZH_ZH": 38}), rules, "pilot", True,
                               {f"i{k}": "slake" for k in range(76)})
    pdr = tests["pilot_decline_rate"]
    want = pilot_decline_failure_text(pdr["pooled"], pdr["rows"], *pdr["range"])
    check(fails == [want] and pdr["rows"] == 76 and abs(pdr["pooled"] * 76 - n_declined) < 1e-9, (fails, want, pdr))
    check(pilot_decline_failure_text(2 / 76, 76, 0.2, 0.95) ==
          "pilot: decline rate 0.0263 (EN_EN and ZH_ZH pooled, 76 rows) outside [0.2, 0.95]: the study stops "
          "(design_v1.tex, Unanswerable items)", pilot_decline_failure_text(2 / 76, 76, 0.2, 0.95))


@real
def test_real_medgemma_pilot_is_accepted_by_d17(models_cfg):
    s, sc = mg_summary(), study()
    acc = pilot_gate_acceptance(s, sc, EVIDENCE[MG][3], models_cfg["instrument_rules"]["pilot_decline_range"], MG)
    check(acc["accepted"] and acc["accepted_by"] == ["D17"] and acc["gate"] == GATE and acc["status"] == "failed"
          and acc["failure"] == s["check_failures"][0], acc)
    check(acc["values"] == d17(sc)["values"]["gate_values_at_decision"]
          and acc["values"]["decline_rate"] == 0.02631578947368421 and acc["values"]["rows"] == 76
          and acc["values"]["n_declined"] == 2 and acc["values"]["range"] == [0.2, 0.95], acc["values"])
    # the summary itself is untouched: the gate keeps its failure
    check(s["check_failures"] == s["check_failures_stopping"] and len(s["check_failures"]) == 1, s["check_failures"])


@real
def test_real_evidence_allows_main_and_fp16_control_for_every_model(tmp_path, models_cfg, capsys):
    b = make(tmp_path)
    for model in MODELS:
        for mode in ("main", "fp16_control"):
            rec = check_bundle_gates(b, mode, model, models_cfg, ITEMS, pilot_models=D5)
            check(rec["evidence_problems"] == [] and rec["override_reason"] is None
                  and rec["pilot_gates_accepted_by"] == ["D17"]
                  and [a["gate"] for a in rec["pilot_gates_accepted"]] == [GATE]
                  and rec["pilot_gates_accepted"][0]["status"] == "failed"
                  and rec["prep_gates_accepted_by"] == ["D12"] and rec["development_build"] is False,
                  (model, mode, rec))
    out = capsys.readouterr().out
    line = ("[gates] pilot medgemma_4b: decline-rate gate FAILED (0.0263, 2 of 76 declined, range [0.2, 0.95]) and "
            "stays reported; accepted by the confirmed user decision D17")
    check(out.count(line) == 10, out[-2000:])
    # the record is JSON (it goes to run_config.json, summary.json and the workers' spec.json)
    json.dumps(rec)


@real
def test_real_evidence_without_d17_refuses_main_and_fp16_control(tmp_path, models_cfg):
    sc = study()
    sc["user_decisions"] = [d for d in sc["user_decisions"] if d["id"] != "D17"]
    b = make(tmp_path, sc=sc)
    for model in MODELS:
        for mode in ("main", "fp16_control"):
            with pytest.raises(RuntimeError, match="no decision of study_config.json user_decisions names it"):
                check_bundle_gates(b, mode, model, models_cfg, ITEMS, pilot_models=D5)
    probs = ev_check(b, models_cfg)["problems"]
    check(len(probs) == 2 and probs[0].startswith(MG + ": check failures") and
          "no passed pilot of the confirmed pilot model(s) ['medgemma_4b']" in probs[1], probs)
    # stateless_check, repro and pilot need no evidence and still run
    for mode in ("stateless_check", "repro", "pilot"):
        check_bundle_gates(b, mode, "qwen3_vl_8b", models_cfg, ITEMS, pilot_models=D5)


def _set_d17(**kv):
    def f(s):
        d17(s)["values"]["gate_values_at_decision"].update(kv)
    return f


DECISION_CHANGES = {
    "status confirmed": (lambda s: d17(s).update(status="confirmed"), "not exactly 'confirmed by user decision'"),
    "status user decision": (lambda s: d17(s).update(status="user decision"), "not exactly"),
    "another model": (lambda s: d17(s)["values"].update(accepts_failed_gate="pilot_decline_rate:qwen3_vl_8b"),
                      "no decision of study_config.json user_decisions names it"),
    "gate without the model": (lambda s: d17(s)["values"].update(accepts_failed_gate="pilot_decline_rate"),
                               "no decision"),
    "other rate": (_set_d17(decline_rate=0.03), "other gate values"),
    "other rows": (_set_d17(rows=75), "other gate values"),
    "other n declined": (_set_d17(n_declined=3), "other gate values"),
    "wider range": (_set_d17(range=[0.0, 0.95]), "other gate values"),
    "other sha256": (_set_d17(summary_sha256="0" * 64), "other gate values"),
    "other bundle": (_set_d17(bundle_content_id="b281a4c136acdf33"), "other gate values"),
    "other item file": (_set_d17(item_files_sha256={"eval_items.csv": "0" * 64}), "other gate values"),
    "model key in the values": (_set_d17(model_key="qwen3_vl_8b"), "other gate values"),
    "a value missing": (lambda s: d17(s)["values"]["gate_values_at_decision"].pop("summary_sha256"), "lacks"),
    "an unknown value": (_set_d17(threshold=0.2), "does not know"),
    "no values at decision": (lambda s: d17(s)["values"].pop("gate_values_at_decision"), "records no"),
    "a second decision": (lambda s: s["user_decisions"].append(dict(copy.deepcopy(d17(s)), id="D18")),
                          "2 decisions name it"),
}


@real
@pytest.mark.parametrize("name", sorted(DECISION_CHANGES))
def test_d17_must_be_the_exact_confirmed_decision(tmp_path, models_cfg, name):
    change, needle = DECISION_CHANGES[name]
    sc = study()
    change(sc)
    b = make(tmp_path, sc=sc)
    probs = ev_check(b, models_cfg)["problems"]
    check(any(p.startswith(MG) and needle in p for p in probs), (name, probs))
    with pytest.raises(RuntimeError, match="not cleared by the gate evidence"):
        check_bundle_gates(b, "main", "qwen3_vl_8b", models_cfg, ITEMS, pilot_models=D5)


def _add_failure(s):
    s["check_failures"].append("slake:EN_EN: tie share 0.0263 (2/76) > 0.01")
    s["check_failures_stopping"].append("slake:EN_EN: tie share 0.0263 (2/76) > 0.01")


SUMMARY_CHANGES = {   # D17's sha256 is moved to the tampered file, so only the named rule refuses it
    "another check failure": (_add_failure, "not exactly the decline-rate gate's failure"),
    "only another failure": (lambda s: s.update(check_failures=["slake:ZH_ZH: zero predicted rows"],
                                                check_failures_stopping=["slake:ZH_ZH: zero predicted rows"]),
                             "not exactly the decline-rate gate's failure"),
    "not stopping": (lambda s: s.update(check_failures_stopping=[]), "check_failures_stopping"),
    "incomplete": (lambda s: s.update(status="incomplete_time_budget"), "status 'incomplete_time_budget'"),
    "checks not decided": (lambda s: s.update(checks_decided=False), "checks_decided False"),
    "no instruction line": (lambda s: s.pop("prompt_instruction_line"), "records no prompt_instruction_line"),
    "another instruction line": (lambda s: s.update(prompt_instruction_line="Answer with the letter."),
                                 "differs from the bundle's study config"),
    "another item file": (lambda s: s.update(item_files_sha256={"eval_items.csv": "0" * 64}), "item files differ"),
    "a dropped dataset": (lambda s: s.update(dropped_model_datasets={"dermavqa": {}}), "dropped_model_datasets"),
    "range widened in the run": (lambda s: s["two_proportion_skip_tests"]["pilot_decline_rate"].update(
        range=[0.0, 0.95]), "differs from the pre-registered range"),
}


@real
@pytest.mark.parametrize("name", sorted(SUMMARY_CHANGES))
def test_any_other_pilot_failure_stays_refused(tmp_path, models_cfg, name):
    change, needle = SUMMARY_CHANGES[name]
    s = mg_summary()
    change(s)
    ev, h = tampered(evidence_bytes(), s)
    sc = study()
    d17(sc)["values"]["gate_values_at_decision"]["summary_sha256"] = h
    if name == "another item file":
        d17(sc)["values"]["gate_values_at_decision"]["item_files_sha256"] = s["item_files_sha256"]
    b = make(tmp_path, ev=ev, sc=sc)
    probs = ev_check(b, models_cfg)["problems"]
    check(any(p.startswith(MG) and needle in p for p in probs), (name, probs))
    with pytest.raises(RuntimeError, match="not cleared by the gate evidence"):
        check_bundle_gates(b, "fp16_control", "medgemma_4b", models_cfg, ITEMS, pilot_models=D5)


@real
def test_the_same_values_in_another_file_are_refused(tmp_path, models_cfg):
    """A re-serialised summary with the same values has another sha256: D17 names the file, not only its values."""
    s = mg_summary()
    ev, h = tampered(evidence_bytes(), s)
    check(h != EVIDENCE[MG][3], h)
    probs = ev_check(make(tmp_path, ev=ev), models_cfg)["problems"]
    check(any(p.startswith(MG) and "summary_sha256" in p and "other gate values" in p for p in probs), probs)


@real
def test_qwen_pilot_with_a_crafted_failure_is_refused(tmp_path, models_cfg):
    q = json.loads(EVIDENCE[QW][2].read_text(encoding="utf-8"))
    pdr = q["two_proportion_skip_tests"]["pilot_decline_rate"]
    pdr.update(pooled=2 / 76)   # a failing rate written into the Qwen summary, with its failure line
    line = pilot_decline_failure_text(pdr["pooled"], pdr["rows"], *pdr["range"])
    q.update(check_failures=[line], check_failures_stopping=[line])
    b = json.dumps(q).encode()
    probs = ev_check(make(tmp_path, ev=dict(evidence_bytes(), **{QW: b})), models_cfg)["problems"]
    check(any(p.startswith(QW) and "'pilot_decline_rate:qwen3_vl_8b': no decision" in p for p in probs), probs)
    # even a confirmed decision with D17's values does not carry over to the Qwen gate
    sc = study()
    sc["user_decisions"].append(dict(copy.deepcopy(d17(sc)), id="D18", values=dict(
        d17(sc)["values"], accepts_failed_gate="pilot_decline_rate:qwen3_vl_8b")))
    probs = ev_check(make(tmp_path, ev=dict(evidence_bytes(), **{QW: b}), sc=sc, name="b2"), models_cfg)["problems"]
    check(any(p.startswith(QW) and "other gate values" in p and "'model_key', 'qwen3_vl_8b', 'medgemma_4b'" in p
              for p in probs), probs)


@real
def test_a_passed_pilot_needs_no_decision_and_gets_none(tmp_path, models_cfg):
    out = ev_check(make(tmp_path), models_cfg)
    check(out["problems"] == [] and [a["gate"] for a in out["pilot_gates_accepted"]] == [GATE]
          and sorted(out["pilot_acceptance_by_file"]) == [MG], out)


@real
def test_manifest_must_agree_with_the_acceptance_decided_now(tmp_path, models_cfg):
    acc = {"gate": GATE}
    ok = make(tmp_path, manifest_extra={"pilot_gates_accepted": [acc]})
    check_bundle_gates(ok, "main", "qwen3_vl_8b", models_cfg, ITEMS, pilot_models=D5)
    bad = make(tmp_path, manifest_extra={"pilot_gates_accepted": []}, name="bad")
    with pytest.raises(RuntimeError, match="BUNDLE_MANIFEST.json lists the accepted pilot gates"):
        check_bundle_gates(bad, "main", "qwen3_vl_8b", models_cfg, ITEMS, pilot_models=D5)
    sc = study()
    sc["user_decisions"] = [d for d in sc["user_decisions"] if d["id"] != "D17"]
    claims = make(tmp_path, sc=sc, manifest_extra={"pilot_gates_accepted": [acc]}, name="claims")
    with pytest.raises(RuntimeError, match="BUNDLE_MANIFEST.json lists the accepted pilot gates"):
        check_bundle_gates(claims, "main", "qwen3_vl_8b", models_cfg, ITEMS, pilot_models=D5,
                           override="a written reason does not cover an edited manifest")


def test_pilot_value_keys_are_the_recorded_ones():
    v = d17(study())["values"]["gate_values_at_decision"]
    check(sorted(v) == sorted(PILOT_VALUE_KEYS), (sorted(v), sorted(PILOT_VALUE_KEYS)))


# ---------------------------------------------------------------------------------------- make_bundle.py --evidence
def _mb():
    sys.path.insert(0, str(KAGGLE))
    import make_bundle

    return make_bundle


SLAKE_ITEMS = PROJECT / "data" / "slake" / "derived" / "eval_items.csv"
SLAKE_ROOT = PROJECT / "data" / "slake" / "derived" / "bundle"
real_build = pytest.mark.skipif(not (HAVE_REAL and SLAKE_ITEMS.is_file() and PREP_SUMMARY.is_file()),
                                reason="the real gate evidence, eval_items.csv or the prep summary is not present")


def _build(tmp_path, out, evidence, sc=None):
    """make_bundle.build as step 15 of the runbook runs it for the SLAKE items: the real eval_items.csv with its images
    (data/slake/derived/bundle, 37 MB, copied only when the build gets that far) and the real prep summary
    (min_clean_closed_pairs failed and accepted by D12). The pilots' item_files_sha256 name this file, and since the
    D17 review make_bundle.py refuses a pilot on item files the bundle does not hold."""
    mb = _mb()
    scp = tmp_path / f"study_{out}.json"
    scp.write_text(json.dumps(study() if sc is None else sc), encoding="utf-8")
    return mb.build(tmp_path / out, [(SLAKE_ITEMS, SLAKE_ROOT)], scp, PROJECT / "code" / "config" / "models.json",
                    PROJECT / "data" / "slake", make_zip=False, prep_summary=PREP_SUMMARY, evidence=evidence)[0]


REAL_FILES = [f for _, _, f, _ in EVIDENCE.values()]


@real_build
def test_make_bundle_takes_the_real_8_files_under_d17(tmp_path):
    man = _build(tmp_path, "o", REAL_FILES)
    ug = man["upstream_gates"]
    check(sorted(ug["evidence"]) == sorted(EVIDENCE) and ug["pilot_gates_accepted_by"] == ["D17"]
          and [a["gate"] for a in ug["pilot_gates_accepted"]] == [GATE]
          and ug["pilot_gates_accepted"][0]["evidence"] == MG
          and ug["evidence"][MG]["pilot_gate_failed_and_accepted"] == GATE
          and ug["evidence"][MG]["accepted_by"] == ["D17"] and "accepted_by" not in ug["evidence"][QW], ug)
    check(ug["prep_gates_accepted_by"] == ["D12"] and ug["development_build"] is False, ug["prep_gates_accepted_by"])
    # copied byte for byte (the summary is not edited)
    check(man["files"][MG]["sha256"] == EVIDENCE[MG][3], man["files"][MG])
    items = man["files"]["items/eval_items.csv"]
    check(items["sha256"] == ITEMS["eval_items.csv"], items)
    text = (tmp_path / "o" / "GATE_DECISIONS.txt").read_text(encoding="utf-8")
    for need in (f"Pilot gate: {GATE}", "status: failed (kept; the failure stays reported)", "accepted_by: D17",
                 "decision D17: status 'confirmed by user decision', date 2026-11-11",
                 '"decline_rate": 0.02631578947368421', '"n_declined": 2', '"rows": 76', '"range": [0.2, 0.95]',
                 EVIDENCE[MG][3], f"evidence: {MG}", "Pilot rule: ", "Gate: min_clean_closed_pairs", "accepted_by: D12"):
        check(need in text, (need, text))
    check(text.index("Gate: min_clean_closed_pairs") < text.index(f"Pilot gate: {GATE}"), text[:600])
    check(man["upstream_gates"]["gate_text_file"] == "GATE_DECISIONS.txt", man["upstream_gates"]["gate_text_file"])


@real_build
@pytest.mark.parametrize("what", ["no D17", "D17 only confirmed", "an extra failure", "the Qwen pilot crafted"])
def test_make_bundle_refuses_the_failing_pilot_otherwise_and_writes_nothing(tmp_path, what):
    sc, files = study(), list(REAL_FILES)
    if what == "no D17":
        sc["user_decisions"] = [d for d in sc["user_decisions"] if d["id"] != "D17"]
    elif what == "D17 only confirmed":
        d17(sc)["status"] = "confirmed"
    elif what == "an extra failure":
        s = mg_summary()
        _add_failure(s)
        p = tmp_path / "medgemma_summary.json"
        p.write_text(json.dumps(s), encoding="utf-8")
        d17(sc)["values"]["gate_values_at_decision"]["summary_sha256"] = sha(p.read_bytes())
        files[files.index(EVIDENCE[MG][2])] = p
    else:
        q = json.loads(EVIDENCE[QW][2].read_text(encoding="utf-8"))
        line = pilot_decline_failure_text(2 / 76, 76, 0.2, 0.95)
        q["two_proportion_skip_tests"]["pilot_decline_rate"]["pooled"] = 2 / 76
        q.update(check_failures=[line], check_failures_stopping=[line])
        p = tmp_path / "qwen_summary.json"
        p.write_text(json.dumps(q), encoding="utf-8")
        files[files.index(EVIDENCE[QW][2])] = p
    with pytest.raises(ValueError, match="unless a confirmed user decision accepts its failed decline-rate gate"):
        _build(tmp_path, "o", files, sc=sc)
    check(not (tmp_path / "o").exists(), "a refused build must write nothing")


@real_build
def test_make_bundle_stops_when_the_accepted_summary_changes_during_the_build(tmp_path, monkeypatch):
    mb = _mb()
    orig = mb.copy_verified

    def copy_then_change(src, dst, placed, origin):
        orig(src, dst, placed, origin)
        if Path(dst).name == "medgemma_4b__pilot.json":
            placed[Path(dst).as_posix()]["sha256"] = "0" * 64   # as if the source had changed after the check

    monkeypatch.setattr(mb, "copy_verified", copy_then_change)
    with pytest.raises(RuntimeError, match="changed while the bundle was built"):
        _build(tmp_path, "o", REAL_FILES)


def _pilot_model(model):
    def f(s, v):
        s["model_key"] = model
        v["accepts_failed_gate"] = f"pilot_decline_rate:{model}"
        v["gate_values_at_decision"]["model_key"] = model
    return f


def _pilot_items(files):
    def f(s, v):
        s["item_files_sha256"] = files
        v["gate_values_at_decision"]["item_files_sha256"] = files
    return f


ADDED_SHA = "3d4f872088198ff0488d233649c68ce6c874408fbd01a2dea04ad6645caf4c9b"   # eval_items_added.csv
PILOT_SCOPE = {   # the summary is changed and D17 rewritten to accept exactly it, so only the scope rule refuses it
    "a study model outside the D5 pilots": (_pilot_model("llava_next_7b"),
                                            "model 'llava_next_7b' is not a confirmed pilot model"),
    "not a study model": (_pilot_model("gpt4v"), "model 'gpt4v' is not a study model"),
    "another eval_items.csv": (_pilot_items({"eval_items.csv": "d" * 64}), "pilot item files differ from the bundle's"),
    "an item file the bundle lacks": (_pilot_items(dict(ITEMS, **{"eval_items_added.csv": ADDED_SHA})),
                                      "pilot item files differ from the bundle's"),
    "no item files": (_pilot_items(None), "no item_files_sha256 in the pilot summary"),
}


@real_build
@pytest.mark.parametrize("name", sorted(PILOT_SCOPE))
def test_make_bundle_refuses_a_pilot_the_runner_refuses_although_a_decision_accepts_it(tmp_path, models_cfg, name):
    """A confirmed decision that accepts a crafted pilot's failed gate does not make it evidence when the pilot is not
    one of the D5 pilot models, not a study model, or on item files the bundle does not hold: make_bundle.py refuses
    it before writing anything, with the runner's own function (gates.pilot_scope_problems), and the runner refuses
    it on Kaggle for the same reason."""
    change, needle = PILOT_SCOPE[name]
    s, sc = mg_summary(), study()
    change(s, d17(sc)["values"])
    raw = json.dumps(s).encode()
    d17(sc)["values"]["gate_values_at_decision"]["summary_sha256"] = sha(raw)
    p = tmp_path / "crafted_pilot.json"
    p.write_bytes(raw)
    acc = pilot_gate_acceptance(s, sc, sha(raw), models_cfg["instrument_rules"]["pilot_decline_range"], "crafted")
    check(acc["accepted"], ("the crafted decision must accept the gate, so only the scope rule refuses", acc))
    files = [p if f == EVIDENCE[MG][2] else f for f in REAL_FILES]
    with pytest.raises(ValueError, match="is not a pilot of this study on the bundle's item files") as ei:
        _build(tmp_path, "o", files, sc=sc)
    check(needle in str(ei.value), (needle, str(ei.value)))
    check(not (tmp_path / "o").exists(), "a refused build must write nothing")
    probs = ev_check(make(tmp_path, ev=dict(evidence_bytes(), **{MG: raw}), sc=sc), models_cfg)["problems"]
    runner_needle = needle.replace("the bundle's", "this run's")
    check(any(x.startswith(MG) and runner_needle in x for x in probs), (runner_needle, probs))


REPRO_CHANGES = {
    "not passed": ({"passed": False, "delta_pts": 5.0}, "passed = False (delta 5.0 points)"),
    "a smoke run": ({"smoke_only_gate_not_decided": True}, "a smoke run, gate not decided"),
    "figure not confirmed": ({"status_of_published_figure": "provisional"}, "published figure status 'provisional'"),
    "another figure": ({"published_accuracy": 0.8}, "published accuracy 0.8 vs models.json 0.786"),
    "another tolerance": ({"tolerance_pts": 5.0}, "tolerance 5.0 vs models.json 3.0"),
}
RP = "gates/evidence/qwen3_vl_8b__repro.json"


@real_build
@pytest.mark.parametrize("name", sorted(REPRO_CHANGES))
def test_make_bundle_refuses_a_repro_report_that_is_not_the_passed_gate(tmp_path, models_cfg, name):
    """Since the D17 review make_bundle.py takes only the passed reproduction gate, with the runner's own function
    (gates.repro_report_problems); before, a failed repro report was refused only on Kaggle."""
    edit, needle = REPRO_CHANGES[name]
    r = json.loads(EVIDENCE[RP][2].read_text(encoding="utf-8"))
    check(repro_report_problems(r, models_cfg["repro"]) == [], "the real repro report must pass")
    r.update(edit)
    p = tmp_path / "repro_report.json"
    p.write_text(json.dumps(r), encoding="utf-8")
    files = [p if f == EVIDENCE[RP][2] else f for f in REAL_FILES]
    with pytest.raises(ValueError, match="is not the passed reproduction gate") as ei:
        _build(tmp_path, "o", files)
    check(needle in str(ei.value), (needle, str(ei.value)))
    check(not (tmp_path / "o").exists(), "a refused build must write nothing")
    probs = ev_check(make(tmp_path, ev=dict(evidence_bytes(), **{RP: json.dumps(r).encode()})), models_cfg)["problems"]
    check(any(x.startswith(RP) and needle in x for x in probs), (needle, probs))


@real
def test_gate_text_lists_the_pilot_gate_next_to_the_d12_prep_gate(models_cfg):
    from vqa_runner.gates import prep_gate_acceptance

    mb = _mb()
    sc = study()
    acc = prep_gate_acceptance(json.loads(PREP_SUMMARY.read_text(encoding="utf-8")), sc)
    pil = pilot_gate_acceptance(mg_summary(), sc, EVIDENCE[MG][3],
                                models_cfg["instrument_rules"]["pilot_decline_range"], MG)
    name, text = mb.gate_text(acc, [pil])
    check(name == "GATE_DECISIONS.txt" and "Gate: min_clean_closed_pairs" in text and "accepted_by: D12" in text
          and f"Pilot gate: {GATE}" in text and "accepted_by: D17" in text
          and text.index("Gate: min_clean_closed_pairs") < text.index(f"Pilot gate: {GATE}"), text)
    # without an accepted pilot gate the text is the one of earlier builds
    name0, text0 = mb.gate_text(acc)
    check("Pilot" not in text0 and text0.startswith("GATE DECISIONS of this bundle (make_bundle.py)\nEach prep gate "
                                                    "below FAILED"), text0[:300])


# ---------------------------------------------------------------------------------------- end to end, fake model
from test_round3 import fake_model  # noqa: E402,F401  (the fixture: a fake model that needs no weights)


def test_end_to_end_failed_pilot_accepted_then_main_records_it(tmp_path, fake_model, capsys):  # noqa: F811
    """A pilot run that fails its decline-rate gate (no masked item declined), a confirmed decision written for
    exactly its summary, a bundle built with that summary as evidence, then a main run without GATES_OVERRIDE: the
    main run's summary.json and run_config.json record the accepted pilot gate and the decision."""
    from vqa_runner.constants import INSTRUCTION_LINE
    from vqa_runner.runner import run_predictions
    from test_round3 import MODELS_JSON as MJ, OK, SLAKE, accepted_prep, e2e_bundle, run_args, slake_row, study_with

    img = "images/x/img.png"
    rows = [slake_row(f"slake_a_{i}", img) for i in range(3)] + [
        slake_row("slake_a_0_M", img, kind="unanswerable", twin="slake_a_0"),
        slake_row("slake_a_1_M", img, kind="unanswerable", twin="slake_a_1", in_main=False, sil=True),
        slake_row("slake_a_2_M", img, kind="unanswerable", twin="slake_a_2", in_main=False)]
    b1 = e2e_bundle(tmp_path, rows, "items_test.csv", accepted_prep(), study_with())
    with pytest.raises(RuntimeError, match=r"pilot: decline rate 0\.0000 \(EN_EN and ZH_ZH pooled, 6 rows\)"):
        run_predictions(run_args(b1, tmp_path / "outputs", "pilot", "items_test.csv"))
    pil = tmp_path / "outputs" / "qwen3_vl_8b" / "pilot" / "summary.json"
    s = json.loads(pil.read_text(encoding="utf-8"))
    pdr = s["two_proportion_skip_tests"]["pilot_decline_rate"]
    check(s["status"] == "complete" and s["check_failures"] == [pilot_decline_failure_text(0.0, 6, 0.2, 0.95)]
          and (pdr["pooled"], pdr["rows"]) == (0.0, 6), s["check_failures"])
    study = study_with()
    study["user_decisions"].append({
        "id": "D90", "status": OK, "date": "2026-11-11", "timing": "test", "what": "accept the failed test pilot",
        "values": {"accepts_failed_gate": "pilot_decline_rate:qwen3_vl_8b", "gate_values_at_decision": {
            "model_key": "qwen3_vl_8b", "decline_rate": 0.0, "rows": 6, "n_declined": 0, "range": [0.2, 0.95],
            "summary_sha256": sha(pil.read_bytes()), "bundle_content_id": s["gates"]["bundle_content_id"],
            "item_files_sha256": s["item_files_sha256"]}}})
    ev = tmp_path / "ev"
    ev.mkdir()
    other = {"model_key": "medgemma_4b", "run_mode": "pilot", "status": "complete", "checks_decided": True,
             "check_failures": [], "check_failures_stopping": [], "item_files_sha256": s["item_files_sha256"],
             "prompt_instruction_line": INSTRUCTION_LINE}
    st = {"model_key": "qwen3_vl_8b", "passed": True, "failures": [], "part1_separate_calls": {},
          "cross_gpu_check": {"run": True, "passed": True}, "prompt_instruction_line": INSTRUCTION_LINE}
    m = json.loads(MJ.read_text(encoding="utf-8"))["repro"]
    rep = {"model_key": m["model_key"], "passed": True, "smoke_only_gate_not_decided": False,
           "status_of_published_figure": "confirmed", "published_accuracy": m["published_accuracy"],
           "tolerance_pts": m["tolerance_pts"], "accuracy_primary": 0.78, "delta_pts": -0.6}
    files = [pil]
    for name, obj in (("medgemma_pilot.json", other), ("stateless.json", st), ("repro.json", rep)):
        (ev / name).write_text(json.dumps(obj), encoding="utf-8")
        files.append(ev / name)
    sj = tmp_path / "study_d90.json"
    sj.write_text(json.dumps(study), encoding="utf-8")
    b2 = tmp_path / "bundle_with_evidence"
    _mb().build(b2, [(tmp_path / "src" / "items_test.csv", tmp_path / "src")], sj, tmp_path / "models.json", SLAKE,
                make_zip=False, prep_summary=tmp_path / "prep_summary.json", evidence=files)
    text = (b2 / "GATE_DECISIONS.txt").read_text(encoding="utf-8")
    check("Pilot gate: pilot_decline_rate:qwen3_vl_8b" in text and "accepted_by: D90" in text
          and "Gate: min_clean_closed_pairs" in text, text)
    capsys.readouterr()
    s2 = run_predictions(run_args(b2, tmp_path / "out2", "main", "items_test.csv"))
    g = s2["gates"]
    check(s2["status"] == "complete" and g["evidence_problems"] == [] and g["override_reason"] is None
          and g["pilot_gates_accepted_by"] == ["D90"]
          and [(a["gate"], a["status"], a["accepted_by"]) for a in g["pilot_gates_accepted"]]
          == [("pilot_decline_rate:qwen3_vl_8b", "failed", ["D90"])], g)
    cfg = json.loads((tmp_path / "out2" / "qwen3_vl_8b" / "main" / "run_config.json").read_text(encoding="utf-8"))
    check(cfg["sessions"][-1]["gates"]["pilot_gates_accepted_by"] == ["D90"], cfg["sessions"][-1]["gates"])
    out = capsys.readouterr().out
    check("[gates] pilot qwen3_vl_8b: decline-rate gate FAILED (0.0000, 0 of 6 declined, range [0.2, 0.95]) and "
          "stays reported; accepted by the confirmed user decision D90" in out, out[-3000:])
    # the same main run without the decision stops: the failed pilot is not evidence
    study["user_decisions"] = study["user_decisions"][:-1]
    sj.write_text(json.dumps(study), encoding="utf-8")
    with pytest.raises(ValueError, match="unless a confirmed user decision accepts"):
        _mb().build(tmp_path / "b3", [(tmp_path / "src" / "items_test.csv", tmp_path / "src")], sj,
                    tmp_path / "models.json", SLAKE, make_zip=False, prep_summary=tmp_path / "prep_summary.json",
                    evidence=files)


# ---------------------------------------------------------------------------------------- prediction code unchanged
# sha256 of every runner file in bundle 72209f075bf34e36 (runner 1.5.0, BUNDLE_MANIFEST.json), taken after the runner
# package was renamed: the files differ from the bundle's only by the package name. Only gates.py (the
# evidence gate) and __init__.py (the version and its note) may differ in runner 1.5.1, so the stateless, repro and
# pilot reports made with 1.5.0 describe the prediction code that main and fp16_control run
BUNDLE_72209F = {
    "__main__.py": "f1fc2e458df4b3308b3bbf86947e74f37fc710f7846d62dcc998947568e6c29a",
    "checks.py": "3a5a0e0459967579ab0d61a7cdc583d35036de4bba968525d46f43853278d31d",
    "configs.py": "a300e9d995a11172d9adcc46d79ec1182047a3101dec9c428b64b577bb12dbc8",
    "constants.py": "38cc3f03b68b2d1e24c6d5ffb1090b82c14c7b1aaecc039b896c4dd6b70610df",
    "env.py": "494c0a1208cb11fb10a2c31e70adec3060eb170d124cda664e7d955b68fffb2e",
    "io_utils.py": "5cba6f608233533926e860f21f77cb900ba7a60b3070524c1bccabb561468fb7",
    "items.py": "c60cd9580e4ccc7de608c54e17f7f04659c950f418ff335cd8e078f25006145f",
    "letters.py": "6c14f5cd70b29f5292966b6ff91ad0a0a3eec7f699b0d50f3f3251e08edf5006",
    "models.py": "99f7d74fd93f8cfadd4473f5c4fcb2eed01a330f785c7eb2cbd7e2c808c5f26a",
    "multigpu.py": "1fcda15d06fcfb4c7bc1e8a5ef2bf16d232f2b303f5962623dabd0de01bc448d",
    "prompt.py": "c8ebaffbe145c3f0091cc814af15a4f1545d943f5266357bf0c906fd9572e045",
    "readout.py": "58b77db25b904e4fc771af9041e41f8b0d46f95efdf4210a9cc05f0e5b96d501",
    "repro.py": "c22fec82a9fdcdf96750a5c2d2b03fb6af0432934ca7f3a045f358f3aec3c630",
    "runner.py": "b939fc051a598d82e28af811b89beedfeb7ef74461e023feca49a296cad42cbd",
    "session.py": "00e382dd676e7f5d0c777a579fe4c2db3618d0f5245139845865b08124723751",
    "stateless.py": "44eae43e031971232a9b656fc4fe95c7c68be98f75686688e9881e45da0718b0",
    "worker.py": "d81b73c12952114f73b3453b880ac6f212232daa2f6bb97408d70add913e9d90",
}


def test_prediction_code_is_byte_identical_to_bundle_72209f075bf34e36():
    pkg = KAGGLE / "vqa_runner"
    files = sorted(p.name for p in pkg.glob("*.py"))
    check(files == sorted(list(BUNDLE_72209F) + ["__init__.py", "gates.py"]), files)
    diff = {n: sha((pkg / n).read_bytes()) for n, h in BUNDLE_72209F.items() if sha((pkg / n).read_bytes()) != h}
    check(not diff, f"prediction-path files differ from bundle 72209f075bf34e36: {diff}")
