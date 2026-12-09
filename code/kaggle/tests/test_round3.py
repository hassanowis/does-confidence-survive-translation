"""Round 3 (2026-11-10, decisions D12-D14, after the pairing counts and before any model output):
- a user decision counts as confirmed only on the exact status 'confirmed by user decision';
- the gate-acceptance contract (gates.prep_gate_acceptance) in make_bundle.py and in the runner's bundle gate check;
- user decision D7 applied to the early A4a spelling check (an added dataset is dropped, the run goes on; SLAKE stops);
- the pilot's item rule from models.json pilot (D14: every masked twin), checked against the prep summary;
- notebook and runbook wording (GPU T4 x2, where the files are after an error).
The end-to-end runner tests replace only the model (load, Scorer, image preparation, letter resolution, template
rendering) and the environment/GPU checks; bundles are built by make_bundle.py, and the configs, gates, items, readout,
checks, resume logic and output files are the real ones."""
import copy
import csv
import json
import sys
from pathlib import Path

import pytest

from vqa_runner.configs import _is_confirmed, find_decision, load_study_values, pilot_item_rule
from vqa_runner.gates import check_bundle_gates, prep_gate_acceptance
from test_items_configs_bundle import GATE_VALUES, item_row, prep_summary, spec_study, write_items

KAGGLE = Path(__file__).resolve().parents[1]
PROJECT = KAGGLE.parents[1]
MODELS_JSON = PROJECT / "code" / "config" / "models.json"
SLAKE = PROJECT / "data" / "slake"
GATE = "min_clean_closed_pairs"
OK = "confirmed by user decision"


def study_with(d12_status=OK, d14=True, drop=()):
    s = spec_study()
    s["user_decisions"] = [d for d in s["user_decisions"] if d["id"] not in drop and (d14 or d["id"] != "D14")]
    for d in s["user_decisions"]:
        if d["id"] == "D12":
            d["status"] = d12_status
    return s


# ---------------------------------------------------------------- 2. exact confirmed status
@pytest.mark.parametrize("status,ok", [
    (OK, True), ("unconfirmed", False), ("not confirmed", False), ("confirmed", False),
    ("Confirmed by user decision", False), ("confirmed by user decision ", False), ("user decision", False),
    ("not confirmed by user decision", False), (None, False)])
def test_is_confirmed_needs_the_exact_status(status, ok):
    if _is_confirmed({"id": "D3", "status": status}) is not ok:
        raise AssertionError((status, ok))


@pytest.mark.parametrize("bad", ["unconfirmed", "not confirmed", "confirmed"])
def test_unconfirmed_wordings_never_pass(tmp_path, models_cfg, bad):
    p = tmp_path / "s.json"
    for idx, did in ((0, "D3"), (4, "D9")):
        s = spec_study()
        if s["user_decisions"][idx]["id"] != did:
            raise AssertionError(s["user_decisions"][idx])
        s["user_decisions"][idx]["status"] = bad
        p.write_text(json.dumps(s), encoding="utf-8")
        with pytest.raises(ValueError, match=f"no confirmed decision {did}"):
            load_study_values(p, models_cfg)
    s = spec_study()
    s["user_decisions"][3]["status"] = bad   # D7: not confirmed -> no failure scope, every failure stops the run
    p.write_text(json.dumps(s), encoding="utf-8")
    if load_study_values(p, models_cfg)["added_failure_scope"] is not None:
        raise AssertionError(f"D7 with status {bad!r} must not apply")


# ---------------------------------------------------------------- 1. gate-acceptance rule
def summary(failed=(GATE,), accepted_by="D12", cleared=True, cleared_by=("D12",), dev_flag=None, entry_status="FAILED"):
    d = {"gates_failed_in_pairing": list(failed), "gates": {}}
    for g in failed:
        d["gates"][g] = dict(GATE_VALUES, status=entry_status)
        if accepted_by is not None:
            d["gates"][g]["accepted_by"] = accepted_by
    if cleared is not None:
        d["cleared_for_main_run"] = cleared
    if cleared_by is not None:
        d["cleared_by"] = list(cleared_by)
    if dev_flag is not None:
        d["development_build_with_failed_gates"] = dev_flag
    return d


def test_acceptance_normal_when_d12_is_confirmed():
    acc = prep_gate_acceptance(summary(), study_with())
    if acc["development_build"] or acc["accepted_gates"] != [GATE] or acc["accepting_decisions"] != ["D12"]:
        raise AssertionError(acc)
    rec = acc["gates"][GATE]
    if rec["status"] != "FAILED" or rec["values"]["count"] != 466 or rec["values"]["threshold"] != 500 \
            or rec["values"]["count_strict_image_subset"] != 371 or acc["failed_gates"] != [GATE]:
        raise AssertionError(rec)   # the failure and its values stay visible
    if rec["decisions"]["D12"]["date"] != "2026-11-10":
        raise AssertionError(rec["decisions"])
    # the prep may keep development_build_with_failed_gates true: the contract decides, the value is recorded
    acc = prep_gate_acceptance(summary(dev_flag=True), study_with())
    if acc["development_build"] or acc["development_build_with_failed_gates_in_prep_summary"] is not True:
        raise AssertionError(acc)
    # an entry nested elsewhere is found; status 'failed' in lower case is the same
    s = summary(entry_status="failed")
    s["pairing"] = {"gates": s.pop("gates")}
    acc = prep_gate_acceptance(s, study_with())
    if acc["development_build"] or acc["gates"][GATE]["entry_path"] != f"pairing.gates.{GATE}":
        raise AssertionError(acc)


@pytest.mark.parametrize("status", ["unconfirmed", "not confirmed", "confirmed", "user decision",
                                    "accepted deviation (user decision)"])
def test_acceptance_needs_exactly_confirmed(status):
    acc = prep_gate_acceptance(summary(), study_with(d12_status=status))
    if not acc["development_build"] or acc["unaccepted_gates"] != [GATE]:
        raise AssertionError(acc)
    if not any(repr(status) in r and "not exactly" in r for r in acc["development_reasons"]):
        raise AssertionError(acc["development_reasons"])


@pytest.mark.parametrize("kw,study,needle", [
    ({"accepted_by": None, "cleared": False, "cleared_by": None}, {}, "no accepted_by"),
    ({"accepted_by": "D99"}, {}, "'D99' is not in study_config.json user_decisions"),
    ({}, {"drop": ("D12",)}, "'D12' is not in study_config.json user_decisions"),
    ({"cleared": False, "cleared_by": None}, {}, "cleared_for_main_run = False"),
    ({"cleared": None, "cleared_by": None}, {}, "cleared_for_main_run = None"),
    ({"cleared_by": ("D13",)}, {}, "cleared_by ['D13'] differs"),
    ({"accepted_by": None, "cleared": True}, {}, "cleared_for_main_run is true"),
    ({"accepted_by": None, "cleared": False, "cleared_by": None, "dev_flag": False}, {},
     "development_build_with_failed_gates is false"),
    ({"failed": (), "cleared": False, "cleared_by": None}, {}, "cleared_for_main_run = false"),
    ({"failed": (), "cleared": None, "cleared_by": None, "dev_flag": True}, {}, "no gate failed"),
])
def test_acceptance_stays_development_and_says_why(kw, study, needle):
    acc = prep_gate_acceptance(summary(**kw), study_with(**study))
    if not acc["development_build"] or not any(needle in r for r in acc["development_reasons"]):
        raise AssertionError((needle, acc["development_reasons"]))


def _set_d12_values(s, **values):
    for d in s["user_decisions"]:
        if d["id"] == "D12":
            d["values"].update(values)
    return s


@pytest.mark.parametrize("change,needle", [
    (lambda s: _set_d12_values(s, accepts_failed_gate="is_list_agreement"), "not this gate"),
    (lambda s: _set_d12_values(s, gate_values_at_decision={"count": 470, "count_strict_image_subset": 371,
                                                           "threshold": 500}), "other gate values"),
    (lambda s: _set_d12_values(s, gate_values_at_decision={"count": 466, "threshold": 450}), "other gate values"),
    (lambda s: _set_d12_values(s, gate_values_at_decision=None), "no values.gate_values_at_decision"),
    (lambda s: s["user_decisions"].append({"id": "D98", "status": OK, "values": {"accepts_failed_gate": GATE}}),
     "2 decisions name it"),
])
def test_acceptance_follows_the_prep_rule_on_the_decision_values(change, needle):
    """study_config.json gate_acceptance.rule (prep module): the one decision naming the gate, made for its values."""
    s = study_with()
    change(s)
    acc = prep_gate_acceptance(summary(), s)
    if not acc["development_build"] or not any(needle in r for r in acc["development_reasons"]):
        raise AssertionError((needle, acc["development_reasons"]))
    # count_buildable is known only after the build: absent from an entry it is not compared (as in the prep code)
    s = _set_d12_values(study_with(), gate_values_at_decision={"count": 466, "count_buildable": 454, "threshold": 500})
    if prep_gate_acceptance(summary(), s)["development_build"]:
        raise AssertionError("count_buildable absent from the entry must not refuse the acceptance")


def test_acceptance_without_failed_gates_is_normal():
    for s in ({"gates_failed_in_pairing": []}, summary(failed=(), cleared=True, cleared_by=())):
        acc = prep_gate_acceptance(s, {})
        if acc["development_build"] or acc["failed_gates"]:
            raise AssertionError(acc)


@pytest.mark.parametrize("bad,match", [
    (lambda s: s.update(gates_failed_in_pairing="min_clean_closed_pairs"), "no gates_failed_in_pairing list"),
    (lambda s: s.update(gates_failed_in_pairing=[GATE, GATE]), "repeats a gate"),
    (lambda s: s["gates"][GATE].update(status="passed"), "failed status must stay visible"),
    (lambda s: s["gates"][GATE].update(accepted_by={"id": "D12"}), "neither a decision id"),
    (lambda s: s.update(pairing={"gates": {GATE: dict(GATE_VALUES, status="FAILED")}}), "disagree"),
])
def test_acceptance_raises_on_a_malformed_summary(bad, match):
    s = summary()
    bad(s)
    with pytest.raises(ValueError, match=match):
        prep_gate_acceptance(s, study_with())


def test_acceptance_on_the_real_prep_summary_and_config():
    """Whatever state the prep module's files are in, the rule decides without error; until the prep summary
    records accepted_by D12 (and the study config D12 as confirmed), the real build is a development build."""
    ps = json.loads((PROJECT / "data" / "slake" / "derived" / "summary.json").read_text(encoding="utf-8"))
    sc = json.loads((PROJECT / "code" / "config" / "study_config.json").read_text(encoding="utf-8"))
    acc = prep_gate_acceptance(ps, sc, where="data/slake/derived/summary.json")
    if GATE not in acc["failed_gates"]:
        raise AssertionError(f"the failed gate must stay listed: {acc['failed_gates']}")
    d12 = [d for d in sc.get("user_decisions", []) if d.get("id") == "D12"]
    entry = acc["gates"][GATE]
    v = (d12[0].get("values") or {}) if d12 else {}
    at = v.get("gate_values_at_decision") or {}
    expect_normal = (bool(d12) and d12[0].get("status") == OK and entry["accepted_by"] == ["D12"]
                     and v.get("accepts_failed_gate") == GATE and "count" in at and "threshold" in at
                     and all(entry["values"].get(k) == x for k, x in at.items())
                     and ps.get("cleared_for_main_run") is True and sorted(ps.get("cleared_by") or []) == ["D12"])
    if acc["development_build"] == expect_normal:
        raise AssertionError((expect_normal, acc["development_reasons"]))
    print(f"real prep summary: development_build {acc['development_build']}, accepted {acc['accepted_gates']} by "
          f"{acc['accepting_decisions']}, values {entry['values'].get('count')} / {entry['values'].get('threshold')}")


# ---------------------------------------------------------------- 1. make_bundle under the contract
def _mk(tmp_path, failed=(GATE,), accepted_by="D12", d12_status=OK, prep_text="decisions", cleared=True,
        allow_development=False, out="out"):
    sys.path.insert(0, str(KAGGLE))
    import make_bundle
    from PIL import Image

    root = tmp_path / "root"
    img = root / "images" / "slake" / "a" / "source.jpg"
    if not img.exists():
        img.parent.mkdir(parents=True)
        Image.new("RGB", (16, 16), (1, 2, 3)).save(img)
    write_items(root / "eval_items.csv", [item_row("slake_a_0", "images/slake/a/source.jpg")])
    for name in ("GATE_DECISIONS.txt", "GATES_FAILED.txt"):
        (root / name).unlink(missing_ok=True)
    if prep_text == "decisions":
        (root / "GATE_DECISIONS.txt").write_text(f"Gate {GATE}: failed (466 < 500), accepted by D12 (2026-11-10)\n",
                                                 encoding="utf-8")
    elif prep_text == "failed":
        (root / "GATES_FAILED.txt").write_text(f"Development build: {GATE} failed\n", encoding="utf-8")
    elif prep_text == "decisions_without_id":
        (root / "GATE_DECISIONS.txt").write_text(f"Gate {GATE}: failed\n", encoding="utf-8")
    study = tmp_path / "study.json"
    study.write_text(json.dumps(study_with(d12_status=d12_status)), encoding="utf-8")
    ps = prep_summary(tmp_path, failed=failed, accepted_by=accepted_by, cleared=cleared,
                      cleared_by=["D12"] if cleared and failed else None, dev_flag=bool(failed) and not cleared)
    man, _ = make_bundle.build(tmp_path / out, [(root / "eval_items.csv", root)], study, MODELS_JSON, SLAKE,
                               make_zip=False, prep_summary=ps, allow_development=allow_development)
    return man, tmp_path / out


def test_make_bundle_normal_build_with_an_accepted_gate(tmp_path, models_cfg):
    man, out = _mk(tmp_path)
    ug = man["upstream_gates"]
    if ug["development_build"] or ug["prep_pairing_gates_failed"] != [GATE] or ug["prep_gates_accepted_by"] != ["D12"]:
        raise AssertionError(ug)
    if ug["gate_text_file"] != "GATE_DECISIONS.txt" or (out / "GATES_FAILED.txt").exists():
        raise AssertionError(ug)
    text = (out / "GATE_DECISIONS.txt").read_text(encoding="utf-8")
    for needle in (GATE, "FAILED", '"count": 466', '"threshold": 500', '"count_strict_image_subset": 371',
                   "accepted_by: D12", "decision D12", "date 2026-11-10"):
        if needle not in text:
            raise AssertionError(f"{needle!r} missing from GATE_DECISIONS.txt:\n{text}")
    for rel in ("GATE_DECISIONS.txt", "gates/prep_GATE_DECISIONS.txt", "gates/prep_summary.json"):
        if rel not in man["files"]:
            raise AssertionError(f"{rel} not in the manifest")
    # the runner accepts this bundle for the study modes and agrees with the manifest
    rec = check_bundle_gates(out, "pilot", "qwen3_vl_8b", models_cfg, {})
    if rec["development_build"] or rec["prep_gates_accepted_by"] != ["D12"] or \
            rec["prep_pairing_gates_failed"] != [GATE]:
        raise AssertionError(rec)


@pytest.mark.parametrize("status", ["unconfirmed", "not confirmed", "user decision"])
def test_make_bundle_refuses_an_unconfirmed_acceptance(tmp_path, models_cfg, status):
    with pytest.raises(RuntimeError, match="not accepted by a confirmed user decision"):
        _mk(tmp_path, d12_status=status, cleared=False)
    man, out = _mk(tmp_path, d12_status=status, cleared=False, prep_text="failed", allow_development=True, out="dev")
    ug = man["upstream_gates"]
    if not ug["development_build"] or ug["gate_text_file"] != "GATES_FAILED.txt" or \
            (out / "GATE_DECISIONS.txt").exists():
        raise AssertionError(ug)
    if "gates/prep_GATES_FAILED.txt" not in man["files"]:
        raise AssertionError("the prep's own GATES_FAILED.txt is carried along")
    text = (out / "GATES_FAILED.txt").read_text(encoding="utf-8")
    if "DEVELOPMENT BUILD" not in text or "not exactly" not in text or GATE not in text:
        raise AssertionError(text)
    for mode in ("main", "pilot", "fp16_control"):
        with pytest.raises(RuntimeError, match="development build"):
            check_bundle_gates(out, mode, "qwen3_vl_8b", models_cfg, {}, override="any reason")


def test_make_bundle_reads_the_prep_gate_texts(tmp_path):
    with pytest.raises(FileNotFoundError, match="GATE_DECISIONS.txt"):
        _mk(tmp_path, prep_text=None)
    with pytest.raises(RuntimeError, match="GATES_FAILED.txt"):
        _mk(tmp_path, prep_text="failed", out="o2")
    with pytest.raises(ValueError, match="does not name"):
        _mk(tmp_path, prep_text="decisions_without_id", out="o3")
    with pytest.raises(RuntimeError, match="no prep gate failed"):
        _mk(tmp_path, failed=(), accepted_by=None, prep_text="failed", out="o4")
    man, out = _mk(tmp_path, failed=(), accepted_by=None, prep_text=None, out="o5")
    if man["upstream_gates"]["gate_text_file"] is not None or (out / "GATE_DECISIONS.txt").exists():
        raise AssertionError(man["upstream_gates"])


def test_runner_rejects_a_manifest_that_disagrees(tmp_path, models_cfg):
    from test_models_gates import write_bundle

    b = write_bundle(tmp_path, failed=[GATE], accepted_by="D12", d12_status="unconfirmed", manifest_development=False)
    with pytest.raises(RuntimeError, match="disagrees with the gate-acceptance rule"):
        check_bundle_gates(b, "stateless_check", "qwen3_vl_8b", models_cfg, {})
    t2 = tmp_path / "t2"
    t2.mkdir()
    b = write_bundle(t2, failed=[GATE], accepted_by="D12")
    rec = check_bundle_gates(b, "pilot", "qwen3_vl_8b", models_cfg, {})
    if rec["development_build"] or rec["prep_gates_accepted"] != [GATE]:
        raise AssertionError(rec)
    # a study config given explicitly (the run's own) decides, and is the one the runner reads
    sc = t2 / "other_study.json"
    sc.write_text(json.dumps({"user_decisions": [{"id": "D12", "status": "not confirmed"}]}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="disagrees"):
        check_bundle_gates(b, "pilot", "qwen3_vl_8b", models_cfg, {}, study_config_path=sc)


# ---------------------------------------------------------------- 5. pilot item rule (D14)
def test_pilot_rule_is_read_from_models_json(tmp_path, models_cfg):
    p = tmp_path / "s.json"
    p.write_text(json.dumps(study_with()), encoding="utf-8")
    rec = pilot_item_rule(models_cfg, p, smoke=False)
    if rec["item_rule"] != "every_unanswerable_item" or rec["decision"] != "D14" or \
            rec["decision_record_in_study_config"]["path"] != "user_decisions[6]":
        raise AssertionError(rec)
    if models_cfg["pilot"]["decision_kind"] != "orchestrator decision (not a user decision)":
        raise AssertionError(models_cfg["pilot"])
    p.write_text(json.dumps(study_with(d14=False)), encoding="utf-8")
    with pytest.raises(ValueError, match="no record with id 'D14'"):
        pilot_item_rule(models_cfg, p, smoke=False)
    if pilot_item_rule(models_cfg, p, smoke=True)["decision_record_in_study_config"] is not None:
        raise AssertionError("smoke: recorded as absent")
    # an orchestrator decision may live in another list of the study config
    s = study_with(d14=False)
    s["orchestrator_decisions"] = [{"id": "D14", "status": "orchestrator decision", "date": "2026-11-10"}]
    p.write_text(json.dumps(s), encoding="utf-8")
    if pilot_item_rule(models_cfg, p, smoke=False)["decision_record_in_study_config"]["path"] != \
            "orchestrator_decisions[0]":
        raise AssertionError(find_decision(s, "D14"))
    for change, match in ((lambda m: m["pilot"].update(item_rule="main_set_only"), "not implemented"),
                          (lambda m: m["pilot"].update(conditions=["EN_EN"]), "conditions"),
                          (lambda m: m.pop("pilot"), "no pilot section")):
        m = copy.deepcopy(models_cfg)
        change(m)
        with pytest.raises(ValueError, match=match):
            pilot_item_rule(m, p, smoke=False)


def test_real_item_file_pilot_takes_all_38_masked_twins():
    """D14 on the real config-version-3 item file: every unanswerable item (main set, silhouette_cue, flagged)."""
    from vqa_runner.items import build_tasks, read_items

    models = json.loads(MODELS_JSON.read_text(encoding="utf-8"))
    items = read_items(PROJECT / "data" / "slake" / "derived" / "eval_items.csv",
                       PROJECT / "data" / "slake" / "derived" / "bundle")
    tasks, rep = build_tasks(items, "pilot", pilot_rule=models["pilot"]["item_rule"])
    ps = json.loads((PROJECT / "data" / "slake" / "derived" / "summary.json").read_text(encoding="utf-8"))
    un = ps["unanswerable"]
    want = un["main_set"] + un["flagged"]
    got = (rep["unanswerable_items"], rep["unanswerable_in_main_set"], rep["unanswerable_silhouette_cue"],
           rep["unanswerable_out_of_main_set_not_silhouette_cue"], len(tasks))
    if got != (want, un["main_set"], un["silhouette_cue_flagged"], un["flagged"] - un["silhouette_cue_flagged"],
               2 * want):
        raise AssertionError((got, un))
    if sorted({t.condition for t in tasks}) != ["EN_EN", "ZH_ZH"] or rep["unanswerable_silhouette_cue_unknown"]:
        raise AssertionError(rep)
    print(f"pilot on the real item file: {got}")


# ---------------------------------------------------------------- end-to-end runner with a fake model
LET = {"A": 362, "B": 425, "C": 356, "D": 422}   # qwen3_vl_8b's confirmed letter ids (models.json)
ALT = {"A": 32, "B": 33, "C": 34, "D": 35}
VOCAB = 600


def fake_logits(text):
    """Letters carry the mass, A highest; 'BADSPELL' in the prompt: the other spelling carries more (A4a fails);
    'DECLINE': D highest."""
    import torch

    x = torch.zeros(VOCAB, dtype=torch.float32)
    top = {"A": 10.0, "B": 9.0, "C": 8.0, "D": 7.0}
    if "DECLINE" in text:
        top = {"A": 7.0, "B": 8.0, "C": 9.0, "D": 10.0}
    if "BADSPELL" in text:
        for L in "ABCD":
            x[ALT[L]] = top[L]
            x[LET[L]] = top[L] - 4.0
    else:
        for L in "ABCD":
            x[LET[L]] = top[L]
    return x


@pytest.fixture
def fake_model(monkeypatch):
    import vqa_runner.models as M
    import vqa_runner.runner as R

    class Proc:
        tokenizer = None
        chat_template = "fake chat template"

    class FakeScorer:
        def __init__(self, model, processor, entry, device, dtype):
            self.chat_template = None

        def encode(self, rendered, images, where):
            return {"text": rendered}, 100

        def logits_last(self, inputs):
            return fake_logits(inputs["text"])

        def decode_token(self, i):
            return f"t{i}", f"t{i}"

    monkeypatch.setattr(R, "environment_check", lambda cfg, strict=True: {"fake_environment": True})
    monkeypatch.setattr(R, "gpu_check", lambda cfg, require=True: {"fake_gpu": True})
    monkeypatch.setattr(R, "render", lambda processor, msgs, tmpl=None: json.dumps(msgs, ensure_ascii=False))
    monkeypatch.setattr(R, "resolve_letter_ids", lambda tok, rendered: {
        "letter_ids": dict(LET), "spelling": "space+letter", "alt_letter_ids": dict(ALT)})
    monkeypatch.setattr(M, "load", lambda entry, cfg, precision, key, token=None: (
        None, Proc(), "cpu", None, {"fake_model": True}))
    monkeypatch.setattr(M, "Scorer", FakeScorer)
    monkeypatch.setattr(M, "prepare_images", lambda sent, bundle, entry, proc, mp: ([object()] * len(sent), 0))


def added_row(iid, ds, img, question="Q?"):
    texts = {"en": {"question": question, "options": ["a", "b", "c", "d"]},
             "zh": {"question": "问" + question, "options": ["甲", "乙", "丙", "丁"]}}
    return {"item_id": iid, "dataset": ds, "kind": "answerable", "twin_id": "", "image_paths": json.dumps([img]),
            "texts": json.dumps(texts, ensure_ascii=False), "conditions": json.dumps(["EN_EN", "ZH_ZH"]),
            "gold_letter": "A", "item_type": "nonbinary_closed", "is_list": "False", "in_main_set": "True"}


def slake_row(iid, img, kind="answerable", twin="", question="Q?", in_main=True, sil=False):
    r = item_row(iid, img, kind=kind, twin=twin, gold="D" if kind == "unanswerable" else "A")
    t = json.loads(r["texts"])
    t["en"]["question"], t["zh"]["question"] = question, "问" + question
    r.update(texts=json.dumps(t, ensure_ascii=False), in_main_set=str(in_main), silhouette_cue=str(sil))
    return r


def e2e_bundle(tmp_path, rows, item_name, prep, study, early_passes=4):
    """A bundle built by make_bundle.py around the given items (models.json with a short early check)."""
    sys.path.insert(0, str(KAGGLE))
    import make_bundle
    from PIL import Image

    src = tmp_path / "src"
    img = src / "images" / "x" / "img.png"
    img.parent.mkdir(parents=True)
    Image.new("RGB", (8, 8), (5, 6, 7)).save(img)
    with open(src / item_name, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    m = json.loads(MODELS_JSON.read_text(encoding="utf-8"))
    m["runtime"]["early_spelling_check"]["passes"] = early_passes
    mj = tmp_path / "models.json"
    mj.write_text(json.dumps(m), encoding="utf-8")
    sj = tmp_path / "study.json"
    sj.write_text(json.dumps(study), encoding="utf-8")
    pj = tmp_path / "prep_summary.json"
    pj.write_text(json.dumps(prep), encoding="utf-8")
    if prep.get("gates_failed_in_pairing"):
        (tmp_path / "bundle").mkdir(exist_ok=True)   # the prep's bundle folder beside its summary
        (tmp_path / "bundle" / "GATE_DECISIONS.txt").write_text(f"{GATE} failed, accepted by D12\n", encoding="utf-8")
    out = tmp_path / "kaggle_bundle"
    make_bundle.build(out, [(src / item_name, src)], sj, mj, SLAKE, make_zip=False, prep_summary=pj)
    return out


def run_args(bundle, out_root, mode, item_name, tag="", datasets=(), override=""):
    from vqa_runner.runner import RunArgs

    return RunArgs(mode=mode, model_key="qwen3_vl_8b", bundle=str(bundle), out_root=str(out_root),
                   item_files=[f"items/{item_name}"], study_config=str(bundle / "config" / "study_config.json"),
                   models_config=str(bundle / "config" / "models.json"), tag=tag, datasets=list(datasets),
                   resume_from="", gate_override=override)


def read_csv(p):
    with open(p, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def test_early_a4a_failure_on_an_added_dataset_drops_it_and_the_run_goes_on(tmp_path, fake_model, capsys):
    from vqa_runner.runner import run_predictions

    rows = ([added_row(f"dermavqa_{i}", "dermavqa", "images/x/img.png", "BADSPELL Q?") for i in range(3)] +
            [added_row(f"woundcarevqa_{i}", "woundcarevqa", "images/x/img.png") for i in range(3)])
    b = e2e_bundle(tmp_path, rows, "items_added_test.csv", {"gates_failed_in_pairing": []}, study_with())
    out = tmp_path / "outputs"
    args = run_args(b, out, "main", "items_added_test.csv", tag="added", datasets=["dermavqa", "woundcarevqa"],
                    override="unit test: no gate evidence")
    s = run_predictions(args)
    rdir = out / "qwen3_vl_8b" / "main_added"
    got = read_csv(rdir / "raw_predictions.csv")
    by_ds = {ds: sum(1 for r in got if r["dataset"] == ds) for ds in ("dermavqa", "woundcarevqa")}
    if by_ds != {"dermavqa": 4, "woundcarevqa": 6}:
        raise AssertionError(f"4 dermavqa passes before the early check, then only woundcarevqa: {by_ds}")
    d = s["dropped_model_datasets"]
    if s["status"] != "complete" or s["check_failures_stopping"] or sorted(d) != ["dermavqa"]:
        raise AssertionError({k: s[k] for k in ("status", "check_failures_stopping", "dropped_model_datasets")})
    rec = d["dermavqa"]
    if (rec["model_key"], rec["stage"], rec["keys_total"], rec["keys_predicted_before_drop"], rec["keys_not_run"]) != \
            ("qwen3_vl_8b", "early_spelling_check", 6, 4, 2) or not rec["failures"]:
        raise AssertionError(rec)
    if s["remaining"] != 0 or s["not_run_dropped_datasets"] != 2 or sorted(s["per_group"]) != \
            ["woundcarevqa:EN_EN", "woundcarevqa:ZH_ZH"] or sorted(s["early_dropped_datasets_stats"]) != \
            ["dermavqa:EN_EN", "dermavqa:ZH_ZH"]:
        raise AssertionError({k: s[k] for k in ("remaining", "not_run_dropped_datasets", "per_group")})
    if not (rdir / "early_dropped_datasets.json").is_file() or not (rdir / "early_spelling_check.json").is_file():
        raise AssertionError("the drop must be recorded on disk")
    if "[D7]" not in capsys.readouterr().out:
        raise AssertionError("the [D7] line must be printed")
    # the analysis' run-summary check accepts this summary (status complete, the drop names an added dataset)
    sys.path.insert(0, str(PROJECT / "code"))
    import pandas as pd
    from analysis.validate import check_run_summaries

    rep, dropped = check_run_summaries({str(rdir): s}, pd.DataFrame({"_run_dir": [str(rdir)] * len(got),
                                                                     "model_key": [r["model_key"] for r in got],
                                                                     "run_mode": [r["run_mode"] for r in got]}))
    if sorted(dropped.get("qwen3_vl_8b", {})) != ["dermavqa"]:
        raise AssertionError(dropped)

    # a later session keeps the drop: nothing of dermavqa is run again
    s2 = run_predictions(args)
    if s2["new_this_session"] != 0 or s2["status"] != "complete" or len(read_csv(rdir / "raw_predictions.csv")) != 10:
        raise AssertionError(s2)
    # a drops file that names SLAKE (or another run) is refused
    (rdir / "early_dropped_datasets.json").write_text(json.dumps({
        "model_key": "qwen3_vl_8b", "run_mode": "main", "datasets": {"slake": {"failures": ["x"]}}}),
        encoding="utf-8")
    with pytest.raises(RuntimeError, match="does not belong to this run"):
        run_predictions(args)


def test_early_a4a_failure_on_slake_still_stops(tmp_path, fake_model):
    from vqa_runner.runner import run_predictions

    rows = [slake_row(f"slake_a_{i}", "images/x/img.png", question="BADSPELL Q?") for i in range(2)]
    b = e2e_bundle(tmp_path, rows, "items_test.csv", {"gates_failed_in_pairing": []}, study_with())
    args = run_args(b, tmp_path / "outputs", "main", "items_test.csv", override="unit test: no gate evidence")
    with pytest.raises(RuntimeError, match="A4a spelling check failed"):
        run_predictions(args)
    rdir = tmp_path / "outputs" / "qwen3_vl_8b" / "main"
    res = json.loads((rdir / "early_spelling_check.json").read_text(encoding="utf-8"))
    if not res["failures_stopping"] or res["dropped_datasets"] or (rdir / "early_dropped_datasets.json").exists():
        raise AssertionError(res)


def test_early_a4a_failure_on_an_added_dataset_stops_without_d7(tmp_path, fake_model):
    from vqa_runner.runner import run_predictions

    rows = [added_row(f"dermavqa_{i}", "dermavqa", "images/x/img.png", "BADSPELL Q?") for i in range(3)]
    b = e2e_bundle(tmp_path, rows, "items_added_test.csv", {"gates_failed_in_pairing": []},
                   study_with(drop=("D7",)))
    args = run_args(b, tmp_path / "outputs", "main", "items_added_test.csv", tag="added", datasets=["dermavqa"],
                    override="unit test: no gate evidence")
    with pytest.raises(RuntimeError, match="A4a spelling check failed"):
        run_predictions(args)


def pilot_rows():
    img = "images/x/img.png"
    return [slake_row("slake_a_0", img), slake_row("slake_a_1", img), slake_row("slake_a_2", img),
            slake_row("slake_a_0_M", img, kind="unanswerable", twin="slake_a_0", question="DECLINE Q?"),
            slake_row("slake_a_1_M", img, kind="unanswerable", twin="slake_a_1", question="DECLINE Q?",
                      in_main=False, sil=True),
            slake_row("slake_a_2_M", img, kind="unanswerable", twin="slake_a_2", in_main=False)]


def accepted_prep(main_set=1, flagged=2):
    return {"gates_failed_in_pairing": [GATE], "gates": {GATE: dict(GATE_VALUES, status="FAILED", accepted_by="D12")},
            "cleared_for_main_run": True, "cleared_by": ["D12"], "development_build_with_failed_gates": False,
            "unanswerable": {"main_set": main_set, "flagged": flagged, "silhouette_cue_flagged": 1}}


def test_pilot_uses_every_masked_twin_on_an_accepted_bundle(tmp_path, fake_model, capsys):
    from vqa_runner.runner import run_predictions

    b = e2e_bundle(tmp_path, pilot_rows(), "items_test.csv", accepted_prep(), study_with())
    s = run_predictions(run_args(b, tmp_path / "outputs", "pilot", "items_test.csv"))
    rdir = tmp_path / "outputs" / "qwen3_vl_8b" / "pilot"
    cfg = json.loads((rdir / "run_config.json").read_text(encoding="utf-8"))
    tr = cfg["task_report"]
    if (tr["unanswerable_items"], tr["unanswerable_in_main_set"], tr["unanswerable_silhouette_cue"],
            tr["unanswerable_out_of_main_set_not_silhouette_cue"], tr["tasks"]) != (3, 1, 1, 1, 6):
        raise AssertionError(tr)
    if tr["pilot_rule"]["decision"] != "D14" or not tr["pilot_items_check"]["checked"]:
        raise AssertionError(tr)
    g = s["gates"]
    if g["development_build"] or g["prep_pairing_gates_failed"] != [GATE] or g["prep_gates_accepted_by"] != ["D12"]:
        raise AssertionError(g)
    pt = s["two_proportion_skip_tests"]["pilot_decline_rate"]
    if s["status"] != "complete" or s["check_failures"] or pt["rows"] != 6 or abs(pt["pooled"] - 4 / 6) > 1e-12:
        raise AssertionError((s["status"], s["check_failures"], pt))
    out = capsys.readouterr().out
    if "[pilot] D14" not in out or "accepted by the confirmed user decision(s) ['D12']" not in out:
        raise AssertionError(out[-2000:])


def test_pilot_refused_or_stopped_when_the_contract_or_d14_fails(tmp_path, fake_model):
    from vqa_runner.runner import run_predictions

    # D12 not confirmed: the bundle cannot be built normally; a development bundle refuses the pilot
    t1 = tmp_path / "t1"
    t1.mkdir()
    with pytest.raises(RuntimeError, match="not accepted by a confirmed user decision"):
        e2e_bundle(t1, pilot_rows(), "items_test.csv", accepted_prep(), study_with(d12_status="unconfirmed"))
    # the masked twins in the item file differ from the prep summary's count
    t2 = tmp_path / "t2"
    t2.mkdir()
    b = e2e_bundle(t2, pilot_rows(), "items_test.csv", accepted_prep(flagged=3), study_with())
    with pytest.raises(RuntimeError, match="D14: every masked twin"):
        run_predictions(run_args(b, t2 / "outputs", "pilot", "items_test.csv"))
    # no record of D14 in the study config
    t3 = tmp_path / "t3"
    t3.mkdir()
    b = e2e_bundle(t3, pilot_rows(), "items_test.csv", accepted_prep(), study_with(d14=False))
    with pytest.raises(ValueError, match="no record with id 'D14'"):
        run_predictions(run_args(b, t3 / "outputs", "pilot", "items_test.csv"))


# ---------------------------------------------------------------- 4. notebook and runbook wording
def test_gpu_wording_and_error_outputs_are_documented():
    nb = json.loads((KAGGLE / "run_models_kaggle.ipynb").read_text(encoding="utf-8"))
    cells = ["".join(c["source"]) for c in nb["cells"]]
    runbook = (KAGGLE / "KAGGLE_RUNBOOK.md").read_text(encoding="utf-8")
    env_src = (KAGGLE / "vqa_runner" / "env.py").read_text(encoding="utf-8")
    wording = "GPU T4 x2"
    for name, text in (("notebook", "\n".join(cells)), ("runbook", runbook), ("env.py", env_src)):
        if wording not in text:
            raise AssertionError(f"{name} lacks {wording!r}")
        stripped = text.replace(wording, "")
        if "GPU T4" in stripped:
            raise AssertionError(f"{name} names the accelerator another way: "
                                 f"{[ln for ln in stripped.splitlines() if 'GPU T4' in ln]}")
    for name, text in (("notebook", cells[0]), ("runbook", runbook)):
        if "outputs/<model key>/<run name>/" not in text or "zip" not in text:
            raise AssertionError(f"{name} must say where the files are after an error")
    zip_cell = [c for c in cells if "make_archive" in c][0]
    if "outputs/<model key>/<run name>/" not in zip_cell:
        raise AssertionError(zip_cell[:400])
    bundle_cell = [c for c in cells if "verify every file" in c][0]
    if "must hold exactly the files" in bundle_cell or "are counted and listed below" not in bundle_cell:
        raise AssertionError("the bundle cell's comment must say what the check does")


def test_bundle_cell_lists_extra_files_and_prints_the_gate_text(tmp_path, capsys):
    man, out = _mk(tmp_path)
    (out / "stray.txt").write_text("x", encoding="utf-8")
    nb = json.loads((KAGGLE / "run_models_kaggle.ipynb").read_text(encoding="utf-8"))
    cell = ["".join(c["source"]) for c in nb["cells"] if "verify every file" in "".join(c["source"])][0]
    ns = {"BUNDLE": str(out), "MODEL_KEY": "qwen3_vl_8b", "RUN_MODE": "pilot", "RUN_TAG": ""}
    exec(compile(cell, "bundle_cell", "exec"), ns)
    printed = capsys.readouterr().out
    if "1 files not in the manifest: ['stray.txt']" not in printed or "GATE DECISIONS" not in printed or \
            "accepted by confirmed user decision(s): ['D12']" not in printed:
        raise AssertionError(printed[-2000:])
