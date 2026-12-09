"""User decisions D16 and D17 in the analysis, the run provenance and the blind --validate-only mode (2026-11-13).

D17: a pilot whose only failure is its decline-rate gate is accepted ONLY through the runner's own
    vqa_runner.gates.pilot_gate_acceptance with the run folder's summary.json and the confirmed D17 record, and only
    when the analysis's own pooled recount equals D17's values; everything else still stops. The gate stays failed,
    statistics.json gets design_deviation_D17 and that model's H3 decline comparison is labelled.
D16: every analysed run summary records the study config's instruction line (with its sha1 and D16).
Provenance: run_config.json study_config_sha256 is the analysed config, or for a pilot on the D17 bundle the config
    before D17, rebuilt with the prep serialiser.
validate-only: gate values only, a strict key whitelist, exit code 0 only when every gate is passed or accepted.

The synthetic data plant a failing pilot (m2, decline probability 0.03) accepted by a synthetic D17 and a passing
pilot (m1), each in its own <model>_pilot folder made with the config before D17 on its own bundle. The real study
config and the real pilot summaries and run configs are read only (no row of any real run is read here).
"""
import hashlib
import json
import re
import shutil
from pathlib import Path

import pandas as pd
import pytest

from analysis.config import DEV_INSTRUCTION_LINE, load_study_config
from analysis.loading import load_items, load_run_summaries, load_runs, read_run_summary
from analysis.pilot_gates import H3_FLOOR_LABEL, accept_failed_pilot
from analysis.provenance import config_provenance, run_provenance
from analysis.run_analysis import parse_args, run
from analysis.shared_code import prep_write_config, runner_gates
from analysis.synthetic import EXCLUDED_HEADER, ModelSpec, summary_d16_fields, write_dataset, write_run_config
from analysis.validate import check_rows, check_run_summaries, instrument_gates, pilot_gate
from analysis.validate_only import ALLOWED_KEYS, NAME_PARENTS, REPORT_JSON, REPORT_MD, enforce_whitelist

PROJECT = Path(__file__).resolve().parents[3]
REAL_CONFIG = PROJECT / "code" / "config" / "study_config.json"
REAL_RUNS = PROJECT / "results" / "phase5" / "runs"
REAL_CONFIG_SHA = "8b5d2253b961a1263f5be07d040a0ef9d89c5a9c0ed38dfe2f8dd98e5433b211"
REAL_PRE_D17_SHA = "71152765f64e12ad87e373e977eeee2b2659ade50e67626985534c19ab0c236b"
REAL_MEDGEMMA_PILOT_SHA = "c644e0704123306c82761623eabf6eac2852928f2dff50f109383c6750fe6749"
LINE_SHA1 = "05d40751f3951f98f58cab3ce30aa8e9fef7444e"
PILOT_BUNDLE = "pilotbundle00001"
RAW_DTYPES = {"item_id": str, "chosen": str, "gold_letter": str, "twin_id": str, "top5_tokens": str}
B_TEST = 100


def _sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _write_json(p, obj):
    Path(p).write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")


def _read_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def _d17_record(v, items_sha, did="D17", status="confirmed by user decision", gate="pilot_decline_rate:m2"):
    return {"id": did, "date": "2026-11-11", "status": status,
            "timing": "SYNTHETIC: after the pilots, before any main run", "topic": "failed pilot gate of m2 accepted",
            "what": "SYNTHETIC copy for the development data: the failed pilot decline-rate gate of m2 is accepted",
            "why": "synthetic copy", "deviation_from": "design_v1.tex, Unanswerable items (synthetic copy)",
            "values": {"accepts_failed_gate": gate,
                       "gate_values_at_decision": {"model_key": "m2", "decline_rate": v["rate"], "rows": v["rows"],
                                                   "n_declined": v["n_declined"], "range": [0.2, 0.95],
                                                   "summary_sha256": v["summary_sha256"],
                                                   "bundle_content_id": PILOT_BUNDLE,
                                                   "item_files_sha256": {"eval_items.csv": items_sha}}}}


def _write_config(dst, body) -> str:
    """The config written with the prep serialiser; every non-pilot run_config.json points at it."""
    prep_write_config().write_json(Path(dst) / "study_config.json", body)
    sha = _sha(Path(dst) / "study_config.json")
    for p in (Path(dst) / "runs").glob("*/run_config.json"):
        rc = _read_json(p)
        if rc["run_mode"] != "pilot":
            rc["study_config_sha256"] = sha
            _write_json(p, rc)
    return sha


def _pilot_summary(mk, raw_pil, items_sha):
    dec = raw_pil["declined"].astype(int)
    n, k, rate = int(len(dec)), int(dec.sum()), float(dec.mean())
    fails = [] if 0.2 <= rate <= 0.95 else [runner_gates().pilot_decline_failure_text(rate, n, 0.2, 0.95)]
    return ({"status": "complete", "run_mode": "pilot", "model_key": mk, "checks_decided": True,
             "check_failures": fails, "check_failures_stopping": list(fails), "dropped_model_datasets": {},
             "two_proportion_skip_tests": {"pilot_decline_rate": {"pooled": rate, "rows": n, "range": [0.2, 0.95]}},
             "gates": {"bundle_content_id": PILOT_BUNDLE}, "item_files_sha256": {"eval_items.csv": items_sha},
             "session_hours": 0.1, **summary_d16_fields()},
            {"rate": rate, "rows": n, "n_declined": k})


@pytest.fixture(scope="module")
def d17(tmp_path_factory):
    d = tmp_path_factory.mktemp("d17_data")
    info = write_dataset(d, specs=[ModelSpec("m1"), ModelSpec("m2", dec0=0.03), ModelSpec("m3")], n_images=40,
                         n_answerable=400, n_unanswerable=80, with_added=False)
    items_sha = _sha(info["items"][0])
    pre = _read_json(d / "study_config.json")
    pre["pilot_models"] = ["m1", "m2"]
    pre["config_changes"] = ["synthetic config, first version (the one the pilots ran with)"]
    prep_write_config().write_json(d / "study_config.json", pre)
    pre_sha = _sha(d / "study_config.json")
    vals = {}
    for mk in ("m1", "m2"):
        src = d / "runs" / mk
        raw = pd.read_csv(src / "raw_predictions.csv", dtype=RAW_DTYPES, keep_default_na=False)
        pil = raw["run_mode"] == "pilot"
        new = d / "runs" / f"{mk}_pilot"
        new.mkdir()
        raw[pil].to_csv(new / "raw_predictions.csv", index=False, encoding="utf-8")
        raw[~pil].to_csv(src / "raw_predictions.csv", index=False, encoding="utf-8")
        pd.DataFrame(columns=["item_id", "condition", "reason", "run_mode", "model_key"]).to_csv(
            new / "skips.csv", index=False, encoding="utf-8")
        pd.DataFrame(columns=EXCLUDED_HEADER).to_csv(new / "excluded.csv", index=False, encoding="utf-8")
        s = _read_json(src / "summary.json")
        s["run_modes"] = sorted(set(s["run_modes"]) - {"pilot"})
        _write_json(src / "summary.json", s)
        summ, v = _pilot_summary(mk, raw[pil], items_sha)
        _write_json(new / "summary.json", summ)
        write_run_config(new, "pilot", mk, pre_sha, runner_version="1.5.0", bundle=PILOT_BUNDLE)
        vals[mk] = {**v, "summary_sha256": _sha(new / "summary.json")}
    assert vals["m2"]["rate"] < 0.2 <= vals["m1"]["rate"] <= 0.95
    body = json.loads(json.dumps(pre))
    body["user_decisions"].append(_d17_record(vals["m2"], items_sha))
    body["config_changes"].append("decision D17 (synthetic copy): the failed pilot gate of m2 accepted")
    sha = _write_config(d, body)
    return {"dir": d, "info": info, "pre_sha": pre_sha, "sha": sha, "vals": vals, "items_sha": items_sha,
            "body": body}


@pytest.fixture(scope="module")
def loaded(d17):
    d = d17["dir"]
    items = load_items([str(d / "items" / "eval_items.csv")])
    raw, skips, excluded, _, _ = load_runs(d / "runs")
    return {"items": items, "skips": skips, "excluded": excluded, "rows": check_rows(raw, items),
            "settings": load_study_config(d / "study_config.json"), "summaries": load_run_summaries(d / "runs")}


@pytest.fixture(scope="module")
def full(d17, tmp_path_factory):
    out = tmp_path_factory.mktemp("d17_full_out")
    S = run(parse_args(_args(d17["dir"], out)))
    return S, out


def _args(dst, out, extra=("--resamples", str(B_TEST), "--skip-mixed")):
    return ["--runs", str(Path(dst) / "runs"), "--items", str(Path(dst) / "items" / "eval_items.csv"), "--config",
            str(Path(dst) / "study_config.json"), "--prep-summary", str(Path(dst) / "prep_summary.json"), "--out",
            str(out), "--synthetic", *extra]


def _copy(d17, tmp_path):
    dst = tmp_path / "data"
    shutil.copytree(d17["dir"], dst)
    return dst, json.loads(json.dumps(d17["body"]))


def _decision(body, did):
    return next(d for d in body["user_decisions"] if d["id"] == did)


def _edit_pilot_summary(dst, body, mk="m2", **changes):
    """Edit a pilot summary; D17 is pointed at the new file's sha256 so that only the edited field differs."""
    p = dst / "runs" / f"{mk}_pilot" / "summary.json"
    s = _read_json(p)
    s.update(changes)
    _write_json(p, s)
    d17 = next((d for d in body["user_decisions"] if d["id"] == "D17"), None)
    if d17 is not None and mk == "m2":
        d17["values"]["gate_values_at_decision"]["summary_sha256"] = _sha(p)
    _write_config(dst, body)
    return s


# ============================================================================================ D17 accepted
def test_d17_accepts_the_failed_pilot_through_the_runner_function(d17, loaded):
    rep, _ = check_run_summaries(loaded["summaries"], loaded["rows"], loaded["settings"])
    acc = rep["m2_pilot"]["pilot_gate_failed_and_accepted"]
    v = d17["vals"]["m2"]
    assert acc["gate"] == "pilot_decline_rate:m2" and acc["status"] == "failed" and acc["accepted_by"] == ["D17"]
    assert acc["values"]["decline_rate"] == v["rate"] and acc["values"]["n_declined"] == v["n_declined"]
    assert acc["summary_sha256"] == v["summary_sha256"]
    assert acc["recount"] == {"rows": v["rows"], "n_declined": v["n_declined"], "decline_rate": v["rate"]}
    assert "pilot_gate_failed_and_accepted" not in rep["m1_pilot"]
    pil, rule = pilot_gate(loaded["rows"], loaded["skips"], loaded["excluded"], loaded["items"], loaded["settings"],
                           run_summaries=loaded["summaries"])
    assert pil["m2"]["gate_status"] == "failed" and pil["m2"]["accepted_by"] == ["D17"]
    assert pil["m2"]["decline_rate"] == v["rate"] and pil["m2"]["acceptance"]["gate"] == "pilot_decline_rate:m2"
    assert pil["m1"]["gate_status"] == "passed" and pil["m1"]["accepted_by"] == []
    # without the run summaries (no evidence) the failed gate is refused as before D17
    with pytest.raises(RuntimeError, match="pilot gate failed .*no run summaries given"):
        pilot_gate(loaded["rows"], loaded["skips"], loaded["excluded"], loaded["items"], loaded["settings"])
    # a direct call without the study config (the kaggle module's two-argument use) never accepts it either
    with pytest.raises(RuntimeError, match=r"m2_pilot.*check_failures_stopping is not empty"):
        check_run_summaries(loaded["summaries"], loaded["rows"])


def test_full_synthetic_analysis_reports_d17_d16_and_the_h3_label(d17, full):
    S, out = full
    dev = S["design_deviation_D17"]
    assert [g["gate"] for g in dev["pilot_gates"]] == ["pilot_decline_rate:m2"]
    g = dev["pilot_gates"][0]
    assert g["status"] == "failed" and g["accepted_by"] == ["D17"] and g["values"]["rows"] == d17["vals"]["m2"]["rows"]
    assert dev["decision_record"]["id"] == "D17" and "DEVIATING FROM THE DESIGN" in dev["statement"]
    assert dev["h3_label"]["models"] == ["m2"]
    assert S["instrument"]["pilot"]["m2"]["gate_status"] == "failed"
    assert S["instrument"]["pilot"]["m1"]["gate_status"] == "passed"
    for key in ("H3", "H3_silhouette_cue"):
        assert S["per_model"]["m2"][key]["interpretation"] == H3_FLOOR_LABEL == "not interpreted (floor; D17)"
        assert S["verdicts"]["m2"][key]["verdict"].endswith(H3_FLOOR_LABEL)
        for m in ("m1", "m3"):
            assert "interpretation" not in S["per_model"][m][key]
            assert H3_FLOOR_LABEL not in S["verdicts"][m][key]["verdict"]
    stats = json.loads((out / "statistics.json").read_text(encoding="utf-8"))
    ids = [d["id"] for d in stats["meta"]["analysis_deviations"]]
    assert ids[-4:] == ["D16", "D17", "free-generation-not-run", "post-unblinding-corrections"]
    assert {"D12", "D13", "D14", "fp16-gates"} <= set(ids)
    assert stats["design_deviation_D17"]["pilot_gates"][0]["gate"] == "pilot_decline_rate:m2"
    assert "_study_config" not in stats["meta"]["settings"]
    prov = stats["meta"]["run_provenance"]
    assert prov["m2_pilot"]["study_config_rule"].startswith("the analysed study config before D17")
    assert prov["m1"]["study_config_rule"] == "equals the sha256 of the analysed study config"
    assert stats["meta"]["study_config_before_d17"]["sha256"] == d17["pre_sha"]
    assert stats["meta"]["user_decisions_reported"]["D16"]["instruction_line"]["sha1"] == LINE_SHA1
    rep = (out / "analysis_report.md").read_text(encoding="utf-8")
    assert "## Design deviation: failed pilot decline-rate gate, accepted by user decision D17" in rep
    assert "## Decisions recorded in the study config that this report relies on (D15, D16, D17)" in rep
    assert "**D15**" in rep and "the analysis reads no stateless check" in rep and "**D16**" in rep
    assert rep.count("EN-ZH comparison not interpreted (floor; D17)") == 3   # H3 main, silhouette_cue, key numbers
    assert "gate **failed**, **accepted by D17**" in rep
    rq3 = (out / "tables" / "rq3.tex").read_text(encoding="utf-8")
    assert "\\dagger" in rq3 and "not interpreted (floor)" in rq3 and "D17" not in rq3   # no id in tables (v7-6)


# ============================================================================================ D17 refusals
def _expect_stop(dst, tmp_path, match):
    with pytest.raises(RuntimeError, match=match):
        run(parse_args(_args(dst, tmp_path / "out")))


@pytest.mark.parametrize("case,match", [
    ("d17_missing", "no decision of study_config.json user_decisions names it"),
    ("status_not_exact", "not exactly .{1,2}confirmed by user decision"),
    ("second_decision", "2 decisions name it"),
    ("other_values", "was made for other gate values"),
    ("other_sha256", "was made for other gate values.*summary_sha256"),
    ("accepted_by_other_id", r"accepts a failed pilot gate only by \[.{1,2}D17"),
])
def test_d17_decision_problems_stop_the_analysis(d17, tmp_path, case, match):
    dst, body = _copy(d17, tmp_path)
    d = _decision(body, "D17")
    if case == "d17_missing":
        body["user_decisions"].remove(d)
        body["config_changes"] = body["config_changes"][:-1]
    elif case == "status_not_exact":
        d["status"] = "confirmed"
    elif case == "second_decision":
        body["user_decisions"].append({**json.loads(json.dumps(d)), "id": "D18"})
    elif case == "other_values":
        d["values"]["gate_values_at_decision"]["rows"] += 2
    elif case == "other_sha256":
        d["values"]["gate_values_at_decision"]["summary_sha256"] = "0" * 64
    elif case == "accepted_by_other_id":
        d["id"] = "D18"
        body["config_changes"][-1] = "decision D18 (synthetic copy)"
    _write_config(dst, body)
    _expect_stop(dst, tmp_path, match)


@pytest.mark.parametrize("changes,match", [
    ({"status": "incomplete"}, "a complete pilot with its checks decided is required"),
    ({"checks_decided": False}, "a complete pilot with its checks decided is required"),
    ("extra_failure", "are not exactly the decline-rate gate.{1,2}s failure"),
    ("other_failure", "are not exactly the decline-rate gate.{1,2}s failure"),
    ({"dropped_model_datasets": {"jmmmu": {"model_key": "m2", "failures": ["x"]}}}, "dropped_model_datasets"),
])
def test_d17_pilot_summary_problems_stop_the_analysis(d17, tmp_path, changes, match):
    dst, body = _copy(d17, tmp_path)
    s = _read_json(dst / "runs" / "m2_pilot" / "summary.json")
    if changes == "extra_failure":
        extra = "slake:EN_EN: tie share 0.0300 (9/300) > 0.01"
        changes = {"check_failures": s["check_failures"] + [extra],
                   "check_failures_stopping": s["check_failures_stopping"] + [extra]}
    elif changes == "other_failure":
        changes = {"check_failures": ["slake:EN_EN: tie share 0.0300 (9/300) > 0.01"],
                   "check_failures_stopping": ["slake:EN_EN: tie share 0.0300 (9/300) > 0.01"]}
    _edit_pilot_summary(dst, body, **changes)
    _expect_stop(dst, tmp_path, match)


def test_another_models_failing_pilot_stops_the_analysis(d17, tmp_path):
    """m1's pilot replaced by m2's failing rows under m1's key: D17 names m2's gate only."""
    dst, body = _copy(d17, tmp_path)
    raw = pd.read_csv(dst / "runs" / "m2_pilot" / "raw_predictions.csv", dtype=RAW_DTYPES, keep_default_na=False)
    raw["model_key"], raw["model_id"] = "m1", "synthetic/m1"
    raw.to_csv(dst / "runs" / "m1_pilot" / "raw_predictions.csv", index=False, encoding="utf-8")
    summ, _ = _pilot_summary("m1", raw, d17["items_sha"])
    _write_json(dst / "runs" / "m1_pilot" / "summary.json", summ)
    _expect_stop(dst, tmp_path, r"m1_pilot.*pilot_decline_rate:m1.{1,2}: no decision of study_config.json")


def test_a_recount_that_differs_stops_the_analysis(loaded):
    """The summary and D17 agree, but the pilot rows give one more decline: refused by both checks."""
    rows = loaded["rows"].copy()
    i = rows.index[(rows["run_mode"] == "pilot") & (rows["model_key"] == "m2") & (rows["declined"] == 0)][0]
    rows.loc[i, "declined"] = 1
    with pytest.raises(RuntimeError, match="recount from the pilot rows .* differs .*n_declined"):
        check_run_summaries(loaded["summaries"], rows, loaded["settings"])
    with pytest.raises(RuntimeError, match="pilot gate failed.*recount from the pilot rows .* differs"):
        pilot_gate(rows, loaded["skips"], loaded["excluded"], loaded["items"], loaded["settings"],
                   run_summaries=loaded["summaries"])


def test_a_summary_without_its_file_is_no_evidence(loaded):
    s = {k: v for k, v in loaded["summaries"]["m2_pilot"].items() if k != "_file"}
    rec = accept_failed_pilot(s, loaded["settings"], {"rows": 1, "n_declined": 0, "decline_rate": 0.0}, "m2_pilot")
    assert not rec["accepted"] and "no summary.json of the run folder" in rec["not_accepted_because"][0]


# ============================================================================================ D16
@pytest.mark.parametrize("folder,changes,match", [
    ("m3", {"prompt_instruction_line": None}, "records no prompt_instruction_line"),
    ("m3", {"prompt_instruction_line": "Answer with the letter."}, "differs from the bundle.{1,2}s study config"),
    ("m3", {"prompt_instruction_line_sha1": "0" * 40}, "prompt_instruction_line_sha1"),
    ("m3", {"prompt_instruction_line_decision": "D15"}, "prompt_instruction_line_decision"),
    ("m1_pilot", {"prompt_instruction_line": None}, "m1_pilot.*records no prompt_instruction_line"),
])
def test_d16_line_must_match_the_study_config(loaded, folder, changes, match):
    summ = {k: dict(v) for k, v in loaded["summaries"].items()}
    for k, v in changes.items():
        if v is None:
            summ[folder].pop(k)
        else:
            summ[folder][k] = v
    with pytest.raises(RuntimeError, match=match):
        check_run_summaries(summ, loaded["rows"], loaded["settings"])
    with pytest.raises(RuntimeError, match=match):
        instrument_gates(loaded["rows"], loaded["skips"], loaded["items"], loaded["settings"], loaded["excluded"],
                         run_summaries=summ)


def test_d16_line_must_be_in_the_config(d17, tmp_path):
    body = json.loads(json.dumps(d17["body"]))
    body["prompt_template"]["instruction_line"] = "Answer with the letter."
    p = tmp_path / "c.json"
    prep_write_config().write_json(p, body)
    with pytest.raises(ValueError, match="instruction_line"):
        load_study_config(p)
    body = json.loads(json.dumps(d17["body"]))
    _decision(body, "D16")["status"] = "confirmed"
    prep_write_config().write_json(p, body)
    with pytest.raises(ValueError, match="D16"):
        load_study_config(p)


# ============================================================================================ provenance
def test_provenance_accepts_current_and_pre_d17_pilot_hashes(d17, loaded):
    st = loaded["settings"]
    assert st["config_sha256"] == d17["sha"]
    pre = st["config_provenance"]["pre_d17"]
    assert pre["applicable"] and pre["sha256"] == d17["pre_sha"] and pre["bundle_content_id"] == PILOT_BUNDLE
    for rd in ("m1", "m2", "m3", "m1_pilot", "m2_pilot"):
        rec, problems = run_provenance(rd, loaded["summaries"][rd], st, ["pilot" if rd.endswith("_pilot") else "main"])
        assert problems == [], (rd, problems)
    assert run_provenance("m2_pilot", loaded["summaries"]["m2_pilot"], st, ["pilot"])[0]["runner_version"] == "1.5.0"


@pytest.mark.parametrize("folder,edit,match", [
    ("m1", lambda rc: rc.update(study_config_sha256="f" * 64), "differs from the analysed study config"),
    ("m1", "pre_d17", "accepted on pilot runs only"),
    ("m1_pilot", lambda rc: rc.update(sessions=[{"gates": {"bundle_content_id": "otherbundle"}}]),
     "may carry only on the bundle"),
    ("m3", "missing", "no run_config.json"),
    ("m3", lambda rc: rc.update(model_key="m9"), "run_config.json model_key"),
])
def test_provenance_refusals_stop_that_run(d17, tmp_path, folder, edit, match):
    dst, _ = _copy(d17, tmp_path)
    p = dst / "runs" / folder / "run_config.json"
    if edit == "missing":
        p.unlink()
    else:
        rc = _read_json(p)
        if edit == "pre_d17":
            rc["study_config_sha256"] = d17["pre_sha"]
        else:
            edit(rc)
        _write_json(p, rc)
    _expect_stop(dst, tmp_path, f"{folder}.*{match}")


def test_folder_names_follow_spec_5_3(d17, tmp_path):
    dst, _ = _copy(d17, tmp_path)
    (dst / "runs" / "m1_pilot").rename(dst / "runs" / "m1_pilots")
    _expect_stop(dst, tmp_path, r"folder name .{1,2}m1_pilots.{1,2} does not follow SPEC 5.3")


def test_serialiser_and_the_real_config(tmp_path):
    """The prep serialiser reproduces the REAL study config byte for byte; without D17 and its entry it gives the
    sha256 the pilots recorded (read only)."""
    data = REAL_CONFIG.read_bytes()
    raw = json.loads(data.decode("utf-8"))
    rec = config_provenance(REAL_CONFIG, raw, data)
    assert rec["config_sha256"] == REAL_CONFIG_SHA
    pre = rec["pre_d17"]
    assert pre["applicable"] and pre["sha256"] == REAL_PRE_D17_SHA and pre["bundle_content_id"] == "72209f075bf34e36"
    # a config the serialiser does not reproduce gives no pre-D17 hash
    p = tmp_path / "c.json"
    p.write_text(json.dumps(raw, indent=1, ensure_ascii=False), encoding="utf-8")
    other = config_provenance(p, raw, p.read_bytes())
    assert not other["pre_d17"]["applicable"] and "does not reproduce" in other["pre_d17"]["why"]
    st = load_study_config(REAL_CONFIG)
    assert st["instruction_line"]["sha1"] == LINE_SHA1 and st["config_sha256"] == REAL_CONFIG_SHA


def _real_pilot(name):
    """The real pilot folder's summary.json (without the blocks the analysis never keeps) and run_config.json."""
    rec = read_run_summary(REAL_RUNS / name)
    assert "per_group" not in rec and "two_proportion_skip_tests" not in rec
    return rec


def test_real_pilot_summaries_with_the_real_config():
    """D17 decided on the REAL medgemma_4b pilot summary with the real config (read only): accepted with the
    decision's own values as the recount, refused with any other recount; the real qwen3_vl_8b pilot passed with no
    failure; both carry the D16 line and the pre-D17 config hash on the D17 bundle."""
    st = load_study_config(REAL_CONFIG)
    at = next(d for d in st["_study_config"]["user_decisions"] if d["id"] == "D17")["values"]["gate_values_at_decision"]
    med = _real_pilot("medgemma_4b_pilot")
    assert med["_sha256"] == REAL_MEDGEMMA_PILOT_SHA == at["summary_sha256"]
    good = {"rows": at["rows"], "n_declined": at["n_declined"], "decline_rate": at["decline_rate"]}
    rec = accept_failed_pilot(med, st, good, "medgemma_4b_pilot")
    assert rec["accepted"] and rec["accepted_by"] == ["D17"] and rec["gate"] == "pilot_decline_rate:medgemma_4b"
    assert rec["status"] == "failed"
    bad = accept_failed_pilot(med, st, {**good, "n_declined": good["n_declined"] + 1}, "medgemma_4b_pilot")
    assert not bad["accepted"] and "recount" in " ".join(bad["not_accepted_because"])
    qwen = _real_pilot("qwen3_vl_8b_pilot")
    assert qwen["check_failures"] == [] and qwen["check_failures_stopping"] == []
    from analysis.validate import instruction_line_problems
    for s, name in ((med, "medgemma_4b_pilot"), (qwen, "qwen3_vl_8b_pilot")):
        assert instruction_line_problems(s, st) == []
        prov, problems = run_provenance(name, s, st, ["pilot"])
        assert problems == [] and prov["study_config_sha256"] == REAL_PRE_D17_SHA
        assert prov["runner_version"] == "1.5.0" and prov["bundle_content_ids"] == ["72209f075bf34e36"]


# ============================================================================================ validate-only
FORBIDDEN = re.compile(r"accura|correct|confid|\bece\b|auroc|brier|coverage|risk|per_condition|per_subset|"
                       r"per_group|minus|mean_d\b|overconfid", re.I)


def _keys_with_parents(obj, names=0, out=None):
    out = [] if out is None else out
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.append((k, names > 0))
            _keys_with_parents(v, names - 1 if names > 0 else len(NAME_PARENTS.get(k, ())), out)
    elif isinstance(obj, list):
        for v in obj:
            _keys_with_parents(v, 0, out)
    return out


def test_validate_only_writes_two_whitelisted_files(d17, tmp_path):
    out = tmp_path / "v"
    rep = run(parse_args(_args(d17["dir"], out, extra=("--validate-only",))))
    assert rep["result"] == "passed" and rep["exit_code"] == 0 and rep["problems"] == []
    assert sorted(p.name for p in out.iterdir()) == sorted([REPORT_JSON, REPORT_MD])
    js = (out / REPORT_JSON).read_text(encoding="utf-8")
    md = (out / REPORT_MD).read_text(encoding="utf-8")
    doc = json.loads(js)
    for k, is_name in _keys_with_parents(doc):
        assert is_name or k in ALLOWED_KEYS, k
        assert not FORBIDDEN.search(k), k
    for text in (js, md):
        assert not FORBIDDEN.search(text), FORBIDDEN.search(text).group(0)
    assert "per_condition" not in js and "per_subset_descriptive" not in js
    pg = doc["pilot_gate"]
    assert pg["m2"]["gate_status"] == "failed" and pg["m2"]["accepted_by"] == ["D17"]
    assert pg["m2"]["decline_rate_pooled"] == d17["vals"]["m2"]["rate"] and pg["m1"]["gate_status"] == "passed"
    assert doc["run_folders"]["m2_pilot"]["pilot_gate_failed_and_accepted"]["accepted_by"] == ["D17"]
    assert doc["run_folders"]["m2_pilot"]["study_config_rule"].startswith("the analysed study config before D17")
    assert doc["instruction_line"]["sha1"] == LINE_SHA1
    assert doc["prep_gate"]["build"] == "normal"
    assert "m3_added" in doc["expected_run_folders"]["not_run_yet"]
    assert doc["fp16_control"] == "not run yet"
    assert "a4a" in doc["instrument_gates"]["m1"]["groups"]["slake:EN_EN"]
    assert "Result: passed" in md


def test_validate_only_fails_with_the_problems_listed(d17, tmp_path):
    dst, _ = _copy(d17, tmp_path)
    p = dst / "runs" / "m3" / "summary.json"
    s = _read_json(p)
    s.pop("prompt_instruction_line")
    _write_json(p, s)
    out = tmp_path / "v"
    rep = run(parse_args(_args(dst, out, extra=("--validate-only",))))
    assert rep["result"] == "failed" and rep["exit_code"] == 1
    assert any("m3" in x and "records no prompt_instruction_line" in x for x in rep["problems"])
    assert sorted(p.name for p in out.iterdir()) == sorted([REPORT_JSON, REPORT_MD])
    from analysis.run_analysis import main
    assert main(_args(dst, tmp_path / "v2", extra=("--validate-only",))) == 1


def test_blind_mode_computes_gate_values_only(loaded):
    """instrument_gates(blind=True): no per-condition or per-subset pilot rate, no EN-ZH outside-mass difference and
    no count of non-letter top tokens is computed (the full analysis keeps them)."""
    args = (loaded["rows"], loaded["skips"], loaded["items"], loaded["settings"], loaded["excluded"])
    blind = instrument_gates(*args, run_summaries=loaded["summaries"], collect=True, blind=True)
    full = instrument_gates(*args, run_summaries=loaded["summaries"])
    assert blind["problems"] == []
    for mk, v in blind["pilot"].items():
        assert set(v) == set(full["pilot"][mk]) - {"per_condition", "per_subset_descriptive"}
        assert v["decline_rate"] == full["pilot"][mk]["decline_rate"]
    for mk, r in blind["models"].items():
        assert "outside_mass_mean_EN_EN_minus_ZH_ZH" not in r and "outside_mass_mean_EN_EN_minus_ZH_ZH" in \
            full["models"][mk]
        assert all("top_token_not_letter" not in pc for pc in r["per_condition"].values())
    assert all("_not_kept" in s and "per_group" not in s for s in loaded["summaries"].values())


@pytest.mark.parametrize("bad", [
    {"accuracy": 0.8},
    {"run_folders": {"m1": {"per_condition": {"EN_EN": 0.5}}}},
    {"pilot_gate": {"m1": {"decline_rate": 0.5}}},
    {"instrument_gates": {"m1": {"outside_mass_mean_EN_EN_minus_ZH_ZH": 0.1}}},
    {"problems": ["mean confidence 0.7, accuracy 0.6"]},
    {"run_folders": {"accuracy_EN": {}}},
])
def test_whitelist_refuses_hypothesis_quantities(bad):
    with pytest.raises(ValueError, match="outside the blind whitelist"):
        enforce_whitelist(bad)
