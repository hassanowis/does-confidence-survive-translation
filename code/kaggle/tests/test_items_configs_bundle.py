import copy
import csv
import json
import sys
from pathlib import Path

import pytest

from vqa_runner.configs import load_models_config, load_study_values
from vqa_runner.constants import INSTRUCTION_LINE, OPTION_D_TEXT, SLAKE_CONDITIONS
from vqa_runner.items import build_tasks, read_items

KAGGLE = Path(__file__).resolve().parents[1]
PROJECT = KAGGLE.parents[1]


def item_row(iid, img, kind="answerable", twin="", gold="A", conds=None, d_en=None, opts_en=None):
    texts = {"en": {"question": "Q?", "options": (opts_en or ["Yes", "No", "None of the above"]) +
                    [d_en or OPTION_D_TEXT["en"]]},
             "zh": {"question": "问？", "options": ["是的", "不是", "以上都不是", OPTION_D_TEXT["zh"]]}}
    return {"item_id": iid, "dataset": "slake", "kind": kind, "twin_id": twin, "image_paths": json.dumps([img]),
            "texts": json.dumps(texts, ensure_ascii=False),
            "conditions": json.dumps(conds or list(SLAKE_CONDITIONS)), "gold_letter": gold,
            "item_type": "binary_closed", "is_list": "False", "in_main_set": "True"}


def write_items(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


@pytest.fixture
def bundle(tmp_path):
    from PIL import Image

    for n in ("a", "b"):
        p = tmp_path / "images" / "slake" / n / "source.jpg"
        p.parent.mkdir(parents=True)
        Image.new("RGB", (32, 32), (10, 20, 30)).save(p)
    return tmp_path


def test_read_items_and_tasks(bundle):
    rows = [item_row("slake_a_0", "images/slake/a/source.jpg"),
            item_row("slake_a_0_M", "images/slake/b/source.jpg", kind="unanswerable", twin="slake_a_0", gold="D")]
    write_items(bundle / "items.csv", rows)
    items = read_items(bundle / "items.csv", bundle)
    tasks, rep = build_tasks(items, "main")
    if len(tasks) != 8 or rep["tasks_by_condition"] != {c: 2 for c in SLAKE_CONDITIONS}:
        raise AssertionError(rep)
    tasks, rep = build_tasks(items, "pilot", pilot_rule="every_unanswerable_item")
    if len(tasks) != 2 or rep["answerable_items_not_in_pilot"] != 1:
        raise AssertionError(rep)
    with pytest.raises(ValueError, match="pilot item rule"):
        build_tasks(items, "pilot")
    tasks, rep = build_tasks(items, "fp16_control")
    if sorted(t.condition for t in tasks) != ["EN_EN", "ZH_ZH"] or rep["items_not_in_control"] != 1:
        raise AssertionError(rep)


@pytest.mark.parametrize("bad,match", [
    ({"d_en": "Unknown"}, "option D"),
    ({"opts_en": ["Yes", "No"]}, "four non-empty strings"),
    ({"opts_en": ["Yes", "Yes", "No"]}, "repeat"),
    ({"gold": "E"}, "gold_letter"),
    ({"conds": ["EN_EN", "ZH_ZH"]}, "SLAKE conditions"),
    ({"conds": ["EN_PT", "EN_EN", "ZH_EN", "ZH_ZH"]}, "needs languages"),
])
def test_bad_rows_are_collected_and_raise(bundle, bad, match):
    rows = [item_row("slake_a_0", "images/slake/a/source.jpg", **bad), item_row("slake_b_0", "images/slake/b/source.jpg")]
    write_items(bundle / "items.csv", rows)
    with pytest.raises(ValueError, match=match):
        read_items(bundle / "items.csv", bundle)


def test_missing_image_and_orphan_twin_raise(bundle):
    write_items(bundle / "items.csv", [item_row("slake_a_0", "images/slake/zzz/source.jpg")])
    with pytest.raises(FileNotFoundError, match="missing"):
        read_items(bundle / "items.csv", bundle)
    write_items(bundle / "items.csv", [item_row("x_M", "images/slake/a/source.jpg", kind="unanswerable",
                                                twin="nope", gold="D")])
    with pytest.raises(ValueError, match="twin_id"):
        read_items(bundle / "items.csv", bundle)


def test_models_json_is_complete_and_pinned():
    cfg = load_models_config(PROJECT / "code" / "config" / "models.json")
    for k, m in cfg["models"].items():
        if m["letter_ids"]["status"] not in ("confirmed", "provisional"):
            raise AssertionError((k, m["letter_ids"]))
    if cfg["repro"]["tolerance_pts"] != 3.0:
        raise AssertionError("repro tolerance")


def test_models_json_unpinned_revision_raises(tmp_path, models_cfg):
    bad = copy.deepcopy(models_cfg)
    bad["models"]["qwen3_vl_8b"]["revision"] = "main"
    p = tmp_path / "m.json"
    p.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="40-hex"):
        load_models_config(p)


def decisions(models=None):
    """The user decisions of 2026-11-09 (study_config.json user_decisions) with the values of models.json."""
    m = models or json.loads((PROJECT / "code" / "config" / "models.json").read_text(encoding="utf-8"))
    il, rep = m["input_limits"], m["repro"]
    return {"pilot_models": ["qwen3_vl_8b", "medgemma_4b"], "user_decisions": [
        {"id": "D3", "status": "confirmed by user decision",
         "values": {"max_image_pixels": il["max_image_pixels"],
                    "max_input_tokens": {k: il["max_input_tokens"][k] for k in m["models"]}}},
        {"id": "D4", "status": "confirmed by user decision",
         "values": {"model_key": "medgemma_4b", "nf4_bnb_4bit_compute_dtype": "float32",
                    "nf4_non_quantised_dtype": "float32", "control_run_mode": "fp16_control",
                    "control_precision": "bf16", "control_dtype": "bfloat16"}},
        {"id": "D5", "status": "confirmed by user decision", "pilot_models": ["qwen3_vl_8b", "medgemma_4b"]},
        {"id": "D7", "status": "confirmed by user decision", "failure_scope": "model x dataset"},
        {"id": "D9", "status": "confirmed by user decision",
         "values": {"model_key": rep["model_key"], "published_accuracy": rep["published_accuracy"],
                    "n_questions": rep["subset"]["expected_n"], "tolerance_points": rep["tolerance_pts"]}},
        # round 3 (2026-11-10): D12 accepts the failed pairing gate; D14 is an orchestrator decision (pilot items)
        {"id": "D12", "status": "confirmed by user decision", "date": "2026-11-10",
         "timing": "after the pairing counts, before any model output",
         "what": "min_clean_closed_pairs failed (466 < 500); the user accepts continuing",
         "values": {"accepts_failed_gate": "min_clean_closed_pairs",
                    "gate_values_at_decision": {"count": 466, "count_strict_image_subset": 371, "threshold": 500}}},
        {"id": "D14", "status": "orchestrator decision", "date": "2026-11-10",
         "what": "the pilot decline-rate gate uses all 38 masked twins"},
        # 2026-11-11: D15 (stateless part 2 reported, models.json part2_decides false) and D16 (the instruction line)
        {"id": "D15", "status": "confirmed by user decision", "date": "2026-11-11",
         "what": "stateless check part 2 reported, not a stop rule", "values": {"part2_decides": False}},
        {"id": "D16", "status": "confirmed by user decision", "date": "2026-11-11",
         "what": "one fixed English instruction line after the option D line",
         "values": {"instruction_line": INSTRUCTION_LINE}}]}


PROMPT_TEMPLATE = {"assistant_prefill": "Answer:", "instruction_line": INSTRUCTION_LINE,
                   "instruction_line_decision": "D16 (user_decisions), 2026-11-11"}


def spec_study(**over):
    d = {"seed": 20261109, "min_letter_mass": 1e-3, "max_outside_mass": 0.30, "max_tie_share": 0.01,
         "max_skip_share": 0.01, "repro_tolerance_pts": 3.0, "prompt_template": dict(PROMPT_TEMPLATE)}
    d.update(decisions())
    d.update(over)
    return d


def test_study_values_cross_checked(tmp_path, models_cfg):
    p = tmp_path / "s.json"
    p.write_text(json.dumps({"nested": spec_study(), **decisions(), "prompt_template": PROMPT_TEMPLATE}),
                 encoding="utf-8")
    v = load_study_values(p, models_cfg)
    if v["seed"] != 20261109 or v["pilot_decline_range"] != [0.2, 0.95]:
        raise AssertionError(v)
    p.write_text(json.dumps(spec_study(max_outside_mass=0.5)), encoding="utf-8")
    with pytest.raises(ValueError, match="differ from design"):
        load_study_values(p, models_cfg)
    d = spec_study()
    del d["seed"]
    p.write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(ValueError, match="lacks the keys"):
        load_study_values(p, models_cfg)
    p.write_text(json.dumps(spec_study(pilot_decline_range=[0.1, 0.9])), encoding="utf-8")
    with pytest.raises(ValueError, match="pilot_decline_range"):
        load_study_values(p, models_cfg)


def test_prep_names_are_cross_checked(tmp_path, models_cfg):
    p = tmp_path / "s.json"
    for bad in ({"skip_balance_alpha": 0.1}, {"pilot_decline_min": 0.1}, {"pilot_decline_max": 0.9},
                {"repro_published_figure": 0.5}):
        p.write_text(json.dumps(spec_study(**bad)), encoding="utf-8")
        with pytest.raises(ValueError):
            load_study_values(p, models_cfg)
    p.write_text(json.dumps(spec_study(skip_balance_alpha=0.05, pilot_decline_min=0.2, pilot_decline_max=0.95,
                                       repro_published_figure=None)), encoding="utf-8")
    v = load_study_values(p, models_cfg)
    if not v["_skip_balance_alpha_crosschecked"]:
        raise AssertionError(v)


@pytest.mark.skipif(not (PROJECT / "code" / "config" / "study_config.json").exists(),
                    reason="the prep module has not written study_config.json yet")
def test_real_study_config_is_readable(models_cfg):
    v = load_study_values(PROJECT / "code" / "config" / "study_config.json", models_cfg)
    if v["seed"] != 20261109:
        raise AssertionError(v["seed"])


@pytest.mark.skipif(not (PROJECT / "code" / "config" / "study_config.json").exists(),
                    reason="the prep module has not written study_config.json yet")
def test_real_study_config_carries_the_confirmed_decisions(models_cfg):
    """Round 2 (2026-11-09): D3 and D9 confirmed in both files, D5 pilot models, D7 scope read by the runner."""
    v = load_study_values(PROJECT / "code" / "config" / "study_config.json", models_cfg)
    if models_cfg["input_limits"]["status"] != "confirmed" or models_cfg["repro"]["status"] != "confirmed":
        raise AssertionError((models_cfg["input_limits"]["status"], models_cfg["repro"]["status"]))
    if v["pilot_models"] != ["qwen3_vl_8b", "medgemma_4b"] or v["added_failure_scope"] != "model x dataset":
        raise AssertionError({k: v[k] for k in ("pilot_models", "added_failure_scope")})
    for d in ("D3", "D4", "D5", "D7", "D9"):
        if d not in v["_decisions_present"]:
            raise AssertionError(v["_decisions_present"])


@pytest.mark.parametrize("change,match", [
    (lambda s: s["user_decisions"].pop(0), "no confirmed decision D3"),
    (lambda s: s["user_decisions"][0]["values"].update(max_image_pixels=2_000_000), "D3 max_image_pixels"),
    (lambda s: s["user_decisions"][0]["values"]["max_input_tokens"].update(llava_med_7b=8192),
     "D3 max_input_tokens.llava_med_7b"),
    (lambda s: s["user_decisions"][0].update(status="proposed"), "no confirmed decision D3"),
    (lambda s: s["user_decisions"].pop(4), "no confirmed decision D9"),
    (lambda s: s["user_decisions"][4]["values"].update(published_accuracy=0.8), "D9 published_accuracy"),
    (lambda s: s["user_decisions"][4]["values"].update(n_questions=354), "D9 n_questions"),
    (lambda s: s["user_decisions"][1]["values"].update(control_precision="fp16"), "D4 control_precision"),
    (lambda s: s["user_decisions"][1]["values"].update(nf4_bnb_4bit_compute_dtype="float16"),
     "D4 nf4_bnb_4bit_compute_dtype"),
    (lambda s: s.pop("pilot_models"), "no pilot_models"),
    (lambda s: s.update(pilot_models=["qwen3_vl_8b", "qwen3_vl_8b"]), "two different study models"),
    (lambda s: s.update(pilot_models=["qwen3_vl_8b", "internvl3_8b"]), "D5 pilot_models"),
    (lambda s: s["user_decisions"][3].update(failure_scope="model"), "D7 failure_scope"),
])
def test_confirmed_decisions_are_cross_checked(tmp_path, models_cfg, change, match):
    s = spec_study()
    change(s)
    p = tmp_path / "s.json"
    p.write_text(json.dumps(s), encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        load_study_values(p, models_cfg)


def test_unconfirmed_models_json_needs_no_decision(tmp_path, models_cfg):
    """A models.json whose input limits and repro figure are still proposed reads a config without D3/D9; D7 absent
    means no failure scope (every failed check stops the run)."""
    m = copy.deepcopy(models_cfg)
    m["input_limits"]["status"] = m["repro"]["status"] = "proposed_needs_user_confirmation"
    s = spec_study()
    s["user_decisions"] = [d for d in s["user_decisions"] if d["id"] not in ("D3", "D7", "D9")]
    p = tmp_path / "s.json"
    p.write_text(json.dumps(s), encoding="utf-8")
    v = load_study_values(p, m)
    if v["added_failure_scope"] is not None or v["pilot_models"] != ["qwen3_vl_8b", "medgemma_4b"]:
        raise AssertionError(v)


def test_smoke_relaxation_needs_marker(tmp_path, models_cfg):
    p = tmp_path / "s.json"
    p.write_text(json.dumps(spec_study()), encoding="utf-8")
    with pytest.raises(ValueError, match="_smoke_test_config"):
        load_study_values(p, models_cfg, smoke=True)


GATE_VALUES = {"count": 466, "threshold": 500, "count_strict_image_subset": 371,
               "rule": "design_v1.tex: the study stops if fewer than 500 clean natively closed pairs remain"}


def prep_summary(tmp_path, failed=(), sha=None, accepted_by=None, cleared=None, cleared_by=None, dev_flag="auto",
                 name="prep_summary.json"):
    """A prep summary as the prep module writes it (gate-acceptance contract of 2026-11-10): each failed gate has an
    entry under gates with status FAILED and its values, plus accepted_by when a decision accepts it."""
    p = tmp_path / name
    d = {"gates_failed_in_pairing": list(failed),
         "development_build_with_failed_gates": bool(failed) if dev_flag == "auto" else dev_flag}
    if failed:
        d["gates"] = {g: dict(GATE_VALUES, status="FAILED") for g in failed}
        if accepted_by is not None:
            for g in failed:
                d["gates"][g]["accepted_by"] = accepted_by
    if cleared is not None:
        d["cleared_for_main_run"] = cleared
    if cleared_by is not None:
        d["cleared_by"] = cleared_by
    if sha:
        d["bundle"] = {"sha256_eval_items": sha}
    p.write_text(json.dumps(d), encoding="utf-8")
    return p


MODELS_JSON = PROJECT / "code" / "config" / "models.json"
SLAKE = PROJECT / "data" / "slake"


def test_make_bundle_copies_verifies_and_refuses_missing(bundle, tmp_path, models_cfg):
    sys.path.insert(0, str(KAGGLE))
    import make_bundle

    write_items(bundle / "items.csv", [item_row("slake_a_0", "images/slake/a/source.jpg")])
    study = tmp_path / "study.json"
    study.write_text(json.dumps(spec_study()), encoding="utf-8")
    out = tmp_path / "out"
    ps = prep_summary(tmp_path)
    man, z = make_bundle.build(out, [(bundle / "items.csv", bundle)], study, MODELS_JSON, SLAKE, make_zip=True,
                               prep_summary=ps)
    if "images/slake/a/source.jpg" not in man["files"] or "code/vqa_runner/runner.py" not in man["files"]:
        raise AssertionError(sorted(man["files"])[:10])
    if "code/vqa_runner/gates.py" not in man["files"] or "gates/prep_summary.json" not in man["files"]:
        raise AssertionError(sorted(man["files"])[:10])
    if man["upstream_gates"]["development_build"] or man["upstream_gates"]["prep_pairing_gates_failed"]:
        raise AssertionError(man["upstream_gates"])
    if man["counts"]["repro"] != {"questions": 355, "images": 96}:
        raise AssertionError(man["counts"])
    if not z.exists():
        raise AssertionError("zip")
    with pytest.raises(RuntimeError, match="not empty"):
        make_bundle.build(out, [(bundle / "items.csv", bundle)], study, MODELS_JSON, SLAKE, make_zip=False,
                          prep_summary=ps)
    write_items(bundle / "items2.csv", [item_row("slake_c_0", "images/slake/c/source.jpg")])
    with pytest.raises(FileNotFoundError):
        make_bundle.build(tmp_path / "out2", [(bundle / "items2.csv", bundle)], study, MODELS_JSON, SLAKE,
                          make_zip=False, prep_summary=ps)


def test_make_bundle_enforces_the_prep_gate(bundle, tmp_path):
    sys.path.insert(0, str(KAGGLE))
    import make_bundle

    write_items(bundle / "eval_items.csv", [item_row("slake_a_0", "images/slake/a/source.jpg")])
    study = tmp_path / "study.json"
    study.write_text(json.dumps(spec_study()), encoding="utf-8")
    failed = prep_summary(tmp_path, failed=["min_clean_closed_pairs"])
    with pytest.raises(RuntimeError, match="failed pairing gates"):
        make_bundle.build(tmp_path / "o1", [(bundle / "eval_items.csv", bundle)], study, MODELS_JSON, SLAKE,
                          make_zip=False, prep_summary=failed)
    man, _ = make_bundle.build(tmp_path / "o2", [(bundle / "eval_items.csv", bundle)], study, MODELS_JSON, SLAKE,
                               make_zip=False, prep_summary=failed, allow_development=True)
    if not man["upstream_gates"]["development_build"]:
        raise AssertionError(man["upstream_gates"])
    # a summary written for another eval_items.csv is refused
    other = prep_summary(tmp_path, sha="0" * 64)
    with pytest.raises(RuntimeError, match="does not belong"):
        make_bundle.build(tmp_path / "o3", [(bundle / "eval_items.csv", bundle)], study, MODELS_JSON, SLAKE,
                          make_zip=False, prep_summary=other)


def test_make_bundle_checks_the_added_build_report(bundle, tmp_path):
    import hashlib

    sys.path.insert(0, str(KAGGLE))
    import make_bundle

    r = item_row("dermavqa_x", "images/slake/a/source.jpg")
    r.update(dataset="dermavqa", conditions=json.dumps(["EN_EN", "ZH_ZH"]))
    write_items(bundle / "eval_items_added.csv", [r])
    study = tmp_path / "study.json"
    study.write_text(json.dumps(spec_study(config_version=3)), encoding="utf-8")
    rep = tmp_path / "build_report.json"
    rep.write_text(json.dumps({"item_file_sha256": "0" * 64}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="does not belong"):
        make_bundle.build(tmp_path / "o1", [(bundle / "eval_items_added.csv", bundle)], study, MODELS_JSON, SLAKE,
                          make_zip=False, prep_summary=prep_summary(tmp_path), added_report=rep)
    with pytest.raises(FileNotFoundError, match="build report"):
        make_bundle.build(tmp_path / "o2", [(bundle / "eval_items_added.csv", bundle)], study, MODELS_JSON, SLAKE,
                          make_zip=False, prep_summary=prep_summary(tmp_path), added_report=tmp_path / "none.json")
    sha = hashlib.sha256((bundle / "eval_items_added.csv").read_bytes()).hexdigest()
    rep.write_text(json.dumps({"item_file_sha256": sha, "items_total": 1}), encoding="utf-8")
    man, _ = make_bundle.build(tmp_path / "o3", [(bundle / "eval_items_added.csv", bundle)], study, MODELS_JSON,
                               SLAKE, make_zip=False, prep_summary=prep_summary(tmp_path), added_report=rep)
    if man["counts"]["added_build_report"]["item_file_sha256"] != sha or man["counts"]["study_config_version"] != 3:
        raise AssertionError(man["counts"])


def test_make_bundle_evidence_and_language_images(bundle, tmp_path):
    from PIL import Image

    sys.path.insert(0, str(KAGGLE))
    import make_bundle

    p = bundle / "images" / "jmmmu" / "x_jmmmu.png"
    p.parent.mkdir(parents=True)
    Image.new("RGB", (8, 8), (1, 2, 3)).save(p)
    r = item_row("slake_a_0", "images/slake/a/source.jpg")
    r["image_paths_by_lang"] = json.dumps({"en": ["images/slake/a/source.jpg"], "zh": ["images/jmmmu/x_jmmmu.png"]})
    write_items(bundle / "items.csv", [r])
    study = tmp_path / "study.json"
    study.write_text(json.dumps(spec_study()), encoding="utf-8")
    st = tmp_path / "stateless_report.json"
    st.write_text(json.dumps({"model_key": "qwen3_vl_8b", "passed": True, "part1_separate_calls": {},
                              "cross_gpu_check": {"run": True, "passed": True},
                              "prompt_instruction_line": INSTRUCTION_LINE}), encoding="utf-8")
    pil = tmp_path / "summary.json"
    pil.write_text(json.dumps({"model_key": "medgemma_4b", "run_mode": "pilot", "status": "complete",
                               "checks_decided": True, "check_failures": [],
                               "item_files_sha256": {"items.csv": _sha_file(bundle / "items.csv")},
                               "prompt_instruction_line": INSTRUCTION_LINE}), encoding="utf-8")
    man, _ = make_bundle.build(tmp_path / "o", [(bundle / "items.csv", bundle)], study, MODELS_JSON, SLAKE,
                               make_zip=False, prep_summary=prep_summary(tmp_path), evidence=[st, pil])
    if "images/jmmmu/x_jmmmu.png" not in man["files"]:
        raise AssertionError("the language-specific image must be copied")
    if man["counts"]["item_files"]["items.csv"]["images_only_in_image_paths_by_lang"] != 1:
        raise AssertionError(man["counts"])
    ev = man["upstream_gates"]["evidence"]
    if set(ev) != {"gates/evidence/qwen3_vl_8b__stateless.json", "gates/evidence/medgemma_4b__pilot.json"}:
        raise AssertionError(ev)
    junk = tmp_path / "junk.json"
    junk.write_text(json.dumps({"model_key": "x"}), encoding="utf-8")
    with pytest.raises(ValueError, match="not a stateless_report"):
        make_bundle.build(tmp_path / "o4", [(bundle / "items.csv", bundle)], study, MODELS_JSON, SLAKE,
                          make_zip=False, prep_summary=prep_summary(tmp_path), evidence=[junk])


@pytest.mark.parametrize("xg", [None, {"run": False, "passed": None}, {"run": True, "passed": False}, "not run"])
def test_make_bundle_refuses_stateless_evidence_without_a_passed_cross_gpu_check(bundle, tmp_path, xg):
    """Main and fp16_control split their items over both GPUs, so a stateless report is evidence only when its
    cross-GPU check (part 4) ran and passed; --allow-no-cross-gpu (a study run on one GPU) takes it anyway."""
    sys.path.insert(0, str(KAGGLE))
    import make_bundle

    write_items(bundle / "items.csv", [item_row("slake_a_0", "images/slake/a/source.jpg")])
    study = tmp_path / "study.json"
    study.write_text(json.dumps(spec_study()), encoding="utf-8")
    rep = {"model_key": "qwen3_vl_8b", "passed": True, "part1_separate_calls": {},
           "prompt_instruction_line": INSTRUCTION_LINE}
    if xg is not None:
        rep["cross_gpu_check"] = xg
    st = tmp_path / "stateless_report.json"
    st.write_text(json.dumps(rep), encoding="utf-8")
    with pytest.raises(ValueError, match="no passed cross-GPU check") as ei:
        make_bundle.build(tmp_path / "o", [(bundle / "items.csv", bundle)], study, MODELS_JSON, SLAKE,
                          make_zip=False, prep_summary=prep_summary(tmp_path), evidence=[st])
    # the message points to the bundled runner, not to runner 1.4.0, whose reports D16 refuses
    if "bundled runner (1.5.0 or later)" not in str(ei.value) or "1.4.0" in str(ei.value):
        raise AssertionError(str(ei.value))
    if (tmp_path / "o" / "gates" / "evidence").exists() and any((tmp_path / "o" / "gates" / "evidence").iterdir()):
        raise AssertionError("a refused report must not be copied")
    man, _ = make_bundle.build(tmp_path / "o2", [(bundle / "items.csv", bundle)], study, MODELS_JSON, SLAKE,
                               make_zip=False, prep_summary=prep_summary(tmp_path), evidence=[st],
                               allow_no_cross_gpu=True)
    if set(man["upstream_gates"]["evidence"]) != {"gates/evidence/qwen3_vl_8b__stateless.json"}:
        raise AssertionError(man["upstream_gates"]["evidence"])


# ---------------------------------------------------------------- D16 (2026-11-11): the instruction line
@pytest.mark.parametrize("change,match", [
    (lambda s: s.pop("prompt_template"), "no prompt_template.instruction_line"),
    (lambda s: s["prompt_template"].pop("instruction_line"), "no prompt_template.instruction_line"),
    (lambda s: s["prompt_template"].update(instruction_line=INSTRUCTION_LINE + " "), "differs from the runner"),
    (lambda s: s["prompt_template"].update(instruction_line="Answer with the letter."), "differs from the runner"),
    (lambda s: s["user_decisions"].pop(-1), "no decision D16 with status exactly"),
    (lambda s: s["user_decisions"][-1].update(status="user decision"), "no decision D16 with status exactly"),
])
def test_study_config_instruction_line_must_equal_the_runner_constant(tmp_path, models_cfg, change, match):
    """Every session reads the bundle's study config through load_study_values: a missing or different instruction
    line (or, in a real config, D16 without the exact confirmed status) raises before any model is loaded."""
    s = spec_study()
    if s["user_decisions"][-1]["id"] != "D16":
        raise AssertionError(s["user_decisions"][-1])
    v = load_study_values(_write(tmp_path / "ok.json", s), models_cfg)
    if v["prompt_instruction_line"] != INSTRUCTION_LINE:
        raise AssertionError(v["prompt_instruction_line"])
    change(s)
    with pytest.raises(ValueError, match=match):
        load_study_values(_write(tmp_path / "s.json", s), models_cfg)


def test_smoke_config_needs_the_line_but_not_the_decision(tmp_path, models_cfg):
    base = {"_smoke_test_config": True, "seed": 1, "min_letter_mass": 0.0, "max_outside_mass": 1.0,
            "max_tie_share": 0.01, "max_skip_share": 0.01, "repro_tolerance_pts": 3.0,
            "max_share_above_outside_mass": 0.1, "skip_balance_test_alpha": 0.05, "pilot_decline_range": [0, 1]}
    with pytest.raises(ValueError, match="no prompt_template.instruction_line"):
        load_study_values(_write(tmp_path / "a.json", base), models_cfg, smoke=True)
    v = load_study_values(_write(tmp_path / "b.json", dict(base, prompt_template={"instruction_line": INSTRUCTION_LINE})),
                          models_cfg, smoke=True)
    if v["prompt_instruction_line"] != INSTRUCTION_LINE:
        raise AssertionError(v)


@pytest.mark.skipif(not (PROJECT / "code" / "config" / "study_config.json").exists(),
                    reason="the prep module has not written study_config.json yet")
def test_real_study_config_carries_the_instruction_line(models_cfg):
    raw = json.loads((PROJECT / "code" / "config" / "study_config.json").read_text(encoding="utf-8"))
    v = load_study_values(PROJECT / "code" / "config" / "study_config.json", models_cfg)
    by = {d["id"]: d for d in raw["user_decisions"]}
    if v["prompt_instruction_line"] != INSTRUCTION_LINE or raw["prompt_template"]["instruction_line"] != INSTRUCTION_LINE \
            or by["D16"]["values"]["instruction_line"] != INSTRUCTION_LINE or not v["_d15_confirmed"]:
        raise AssertionError((v["prompt_instruction_line"], raw["prompt_template"], by["D16"]["status"]))
    from vqa_runner.constants import INSTRUCTION_LINE_SOURCE

    # the runner's record of the source is the prep module's (commit included)
    if raw["prompt_template"]["instruction_line_source"] != INSTRUCTION_LINE_SOURCE \
            or by["D16"]["values"]["source"] != INSTRUCTION_LINE_SOURCE:
        raise AssertionError((raw["prompt_template"]["instruction_line_source"], INSTRUCTION_LINE_SOURCE))


def _write(p, obj):
    p.write_text(json.dumps(obj), encoding="utf-8")
    return p


def _sha_file(p):
    import hashlib

    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def test_make_bundle_refuses_a_study_config_without_the_runners_line(bundle, tmp_path):
    sys.path.insert(0, str(KAGGLE))
    import make_bundle

    write_items(bundle / "items.csv", [item_row("slake_a_0", "images/slake/a/source.jpg")])
    for k, s in enumerate(({k: v for k, v in spec_study().items() if k != "prompt_template"},
                           spec_study(prompt_template={"instruction_line": "Answer with the letter."}))):
        with pytest.raises(ValueError, match="instruction_line"):
            make_bundle.build(tmp_path / f"o{k}", [(bundle / "items.csv", bundle)], _write(tmp_path / "st.json", s),
                              MODELS_JSON, SLAKE, make_zip=False, prep_summary=prep_summary(tmp_path))
        if (tmp_path / f"o{k}").exists():
            raise AssertionError("nothing is written before the study config is checked")
    man, _ = make_bundle.build(tmp_path / "ok", [(bundle / "items.csv", bundle)],
                               _write(tmp_path / "st.json", spec_study()), MODELS_JSON, SLAKE, make_zip=False,
                               prep_summary=prep_summary(tmp_path))
    if man["counts"]["prompt_instruction_line"] != INSTRUCTION_LINE:
        raise AssertionError(man["counts"])


def _d16(s):
    return [d for d in s["user_decisions"] if d["id"] == "D16"][0]


@pytest.mark.parametrize("change", [
    lambda s: _d16(s).update(status="confirmed"),
    lambda s: _d16(s).update(status="user decision"),
    lambda s: s.update(user_decisions=[d for d in s["user_decisions"] if d["id"] != "D16"]),
])
def test_make_bundle_needs_d16_confirmed_in_a_real_config(bundle, tmp_path, change):
    """A real (unmarked) study config with the right line but D16 not exactly 'confirmed by user decision' (or absent)
    is refused at build time, as every real session on Kaggle would refuse it at its start; a marked local smoke
    config needs the line only."""
    sys.path.insert(0, str(KAGGLE))
    import make_bundle

    write_items(bundle / "items.csv", [item_row("slake_a_0", "images/slake/a/source.jpg")])
    s = spec_study()
    change(s)
    if s["prompt_template"]["instruction_line"] != INSTRUCTION_LINE:
        raise AssertionError(s["prompt_template"])
    with pytest.raises(ValueError, match="no decision D16 with status exactly 'confirmed by user decision'"):
        make_bundle.build(tmp_path / "o", [(bundle / "items.csv", bundle)], _write(tmp_path / "st.json", s),
                          MODELS_JSON, SLAKE, make_zip=False, prep_summary=prep_summary(tmp_path))
    if (tmp_path / "o").exists():
        raise AssertionError("nothing is written before the study config is checked")
    smoke = {"_smoke_test_config": True, "prompt_template": {"instruction_line": INSTRUCTION_LINE}}
    man, _ = make_bundle.build(tmp_path / "o_smoke", [(bundle / "items.csv", bundle)],
                               _write(tmp_path / "smoke.json", smoke), MODELS_JSON, SLAKE, make_zip=False,
                               prep_summary=prep_summary(tmp_path))
    if man["counts"]["prompt_instruction_line"] != INSTRUCTION_LINE:
        raise AssertionError(man["counts"])


@pytest.mark.parametrize("kind,edit,match", [
    ("stateless", {"passed": False, "failures": ["part 1: 3 of 40 repeated separate calls differ"]},
     r"did not pass \(passed = False, failures \['part 1: 3 of 40"),
    ("stateless", {"passed": None}, r"did not pass \(passed = None"),
    ("pilot", {"status": "stopped"}, r"status 'stopped', checks_decided True, check_failures \[\]"),
    ("pilot", {"checks_decided": False}, r"checks_decided False"),
    ("pilot", {"check_failures": ["slake:EN_EN: tie share 0.02 > 0.01"]}, r"check_failures \['slake:EN_EN"),
])
def test_make_bundle_takes_only_passed_reports(bundle, tmp_path, kind, edit, match):
    """make_bundle.py --evidence refuses, before any upload, what the runner's gates.evidence_problems refuses on
    Kaggle: a stateless report with passed not true (since D15 it passes on parts 1, 3 and 4) and a pilot summary that
    is not complete, not decided or has check failures. Nothing is copied."""
    sys.path.insert(0, str(KAGGLE))
    import make_bundle

    write_items(bundle / "items.csv", [item_row("slake_a_0", "images/slake/a/source.jpg")])
    rep = ({"model_key": "qwen3_vl_8b", "passed": True, "failures": [], "part1_separate_calls": {},
            "cross_gpu_check": {"run": True, "passed": True}, "prompt_instruction_line": INSTRUCTION_LINE}
           if kind == "stateless" else
           {"model_key": "medgemma_4b", "run_mode": "pilot", "status": "complete", "checks_decided": True,
            "check_failures": [], "item_files_sha256": {"items.csv": _sha_file(bundle / "items.csv")},
            "prompt_instruction_line": INSTRUCTION_LINE})
    good = make_bundle.build(tmp_path / "ok", [(bundle / "items.csv", bundle)],
                             _write(tmp_path / "st.json", spec_study()), MODELS_JSON, SLAKE, make_zip=False,
                             prep_summary=prep_summary(tmp_path), evidence=[_write(tmp_path / "good.json", rep)])[0]
    if [m["kind"] for m in good["upstream_gates"]["evidence"].values()] != [kind]:
        raise AssertionError(good["upstream_gates"]["evidence"])
    rep.update(edit)
    with pytest.raises(ValueError, match=match):
        make_bundle.build(tmp_path / "o", [(bundle / "items.csv", bundle)], _write(tmp_path / "st.json", spec_study()),
                          MODELS_JSON, SLAKE, make_zip=False, prep_summary=prep_summary(tmp_path),
                          evidence=[_write(tmp_path / "bad.json", rep)])
    if (tmp_path / "o" / "gates" / "evidence").exists() and any((tmp_path / "o" / "gates" / "evidence").iterdir()):
        raise AssertionError("a refused report must not be copied")


@pytest.mark.parametrize("kind,line", [("stateless", None), ("stateless", "Answer with the letter."),
                                       ("pilot", None), ("pilot", INSTRUCTION_LINE + ".")])
def test_make_bundle_refuses_evidence_made_with_another_prompt(bundle, tmp_path, kind, line):
    """D16: a stateless report or pilot summary is evidence only when it records the bundle's instruction line (reports
    of runner 1.4.0 record none). A repro report is not affected."""
    sys.path.insert(0, str(KAGGLE))
    import make_bundle

    write_items(bundle / "items.csv", [item_row("slake_a_0", "images/slake/a/source.jpg")])
    rep = ({"model_key": "qwen3_vl_8b", "passed": True, "part1_separate_calls": {},
            "cross_gpu_check": {"run": True, "passed": True}} if kind == "stateless" else
           {"model_key": "medgemma_4b", "run_mode": "pilot", "status": "complete", "checks_decided": True,
            "check_failures": []})
    if line is not None:
        rep["prompt_instruction_line"] = line
    with pytest.raises(ValueError, match="prompt_instruction_line"):
        make_bundle.build(tmp_path / "o", [(bundle / "items.csv", bundle)], _write(tmp_path / "st.json", spec_study()),
                          MODELS_JSON, SLAKE, make_zip=False, prep_summary=prep_summary(tmp_path),
                          evidence=[_write(tmp_path / "rep.json", rep)])
    if (tmp_path / "o" / "gates" / "evidence").exists() and any((tmp_path / "o" / "gates" / "evidence").iterdir()):
        raise AssertionError("a refused report must not be copied")
    # a passed reproduction report (since the D17 review make_bundle.py takes only the passed gate, as the runner)
    repro = {"model_key": "qwen3_vl_8b", "accuracy_primary": 0.78, "published_accuracy": 0.786, "passed": True,
             "smoke_only_gate_not_decided": False, "status_of_published_figure": "confirmed", "tolerance_pts": 3.0}
    man, _ = make_bundle.build(tmp_path / "o2", [(bundle / "items.csv", bundle)],
                               _write(tmp_path / "st.json", spec_study()), MODELS_JSON, SLAKE, make_zip=False,
                               prep_summary=prep_summary(tmp_path), evidence=[_write(tmp_path / "repro.json", repro)])
    if set(man["upstream_gates"]["evidence"]) != {"gates/evidence/qwen3_vl_8b__repro.json"}:
        raise AssertionError(man["upstream_gates"]["evidence"])


SUPERSEDED = (PROJECT / "results" / "phase5" / "checks" / "superseded" /
              "qwen3_vl_8b_stateless_check_runner1.4.0_before_D16" / "stateless_report.json")


@pytest.mark.skipif(not SUPERSEDED.is_file(), reason="the superseded runner 1.4.0 report is not in results/")
def test_make_bundle_refuses_the_real_runner_1_4_0_qwen_report(bundle, tmp_path):
    """The first real Kaggle stateless check (runner 1.4.0, prompt before D16; its cross-GPU check passed) is refused
    as evidence, whatever its own result, because it records no instruction line."""
    sys.path.insert(0, str(KAGGLE))
    import make_bundle

    old = json.loads(SUPERSEDED.read_text(encoding="utf-8"))
    if "prompt_instruction_line" in old or old["cross_gpu_check"]["passed"] is not True:
        raise AssertionError("the superseded report changed")
    write_items(bundle / "items.csv", [item_row("slake_a_0", "images/slake/a/source.jpg")])
    with pytest.raises(ValueError, match="records no prompt_instruction_line"):
        make_bundle.build(tmp_path / "o", [(bundle / "items.csv", bundle)], _write(tmp_path / "st.json", spec_study()),
                          MODELS_JSON, SLAKE, make_zip=False, prep_summary=prep_summary(tmp_path),
                          evidence=[SUPERSEDED])


def test_image_paths_by_lang_selects_the_question_language(bundle):
    from PIL import Image

    from vqa_runner.items import images_for
    from vqa_runner.prompt import single_turn_messages

    for name in ("en.png", "ja1.png", "ja2.png"):
        p = bundle / "images" / "jmmmu" / name
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (8, 8)).save(p)
    texts = {"en": {"question": "Q?", "options": ["a", "b", "c", "d"]},
             "ja": {"question": "問？", "options": ["あ", "い", "う", "え"]}}
    row = {"item_id": "jmmmu_1", "dataset": "jmmmu", "kind": "answerable", "twin_id": "",
           "image_paths": json.dumps(["images/jmmmu/en.png"]), "texts": json.dumps(texts, ensure_ascii=False),
           "conditions": json.dumps(["EN_EN", "JA_JA"]), "gold_letter": "A", "item_type": "nonbinary_closed",
           "is_list": "False", "in_main_set": "True",
           "image_paths_by_lang": json.dumps({"en": ["images/jmmmu/en.png"],
                                              "ja": ["images/jmmmu/ja1.png", "images/jmmmu/ja2.png"]})}
    write_items(bundle / "items.csv", [row])
    it = read_items(bundle / "items.csv", bundle)[0]
    if images_for(it, "EN_EN") != ("images/jmmmu/en.png",):
        raise AssertionError(images_for(it, "EN_EN"))
    if images_for(it, "JA_JA") != ("images/jmmmu/ja1.png", "images/jmmmu/ja2.png"):
        raise AssertionError(images_for(it, "JA_JA"))
    msgs, _ = single_turn_messages(it, "JA_JA")
    if [c["type"] for c in msgs[0]["content"]] != ["image", "image", "text"]:
        raise AssertionError("the prompt must carry one placeholder per image sent")
    row["image_paths_by_lang"] = json.dumps({"en": ["images/jmmmu/en.png"]})  # no entry for ja
    write_items(bundle / "items.csv", [row])
    with pytest.raises(ValueError, match="lacks the question language"):
        read_items(bundle / "items.csv", bundle)
    row["image_paths_by_lang"] = json.dumps({"en": ["images/jmmmu/en.png"], "ja": ["images/jmmmu/nope.png"]})
    write_items(bundle / "items.csv", [row])
    with pytest.raises(FileNotFoundError, match="missing"):
        read_items(bundle / "items.csv", bundle)
