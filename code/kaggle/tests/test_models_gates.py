"""Review round 1: float32 head logits, NF4 dtypes per model, pixel cap, forbidden packages, upstream gates,
excluded keys, image_paths_by_lang."""
import copy
import json
import types
from pathlib import Path

import pytest
import torch

from vqa_runner.env import present_but_forbidden
from vqa_runner.gates import check_bundle_gates, check_input_limits_status, evidence_problems
from vqa_runner.io_utils import AppendCSV, load_excluded
from vqa_runner.constants import EXCLUDED_COLUMNS, INSTRUCTION_LINE
from vqa_runner.models import Scorer, capped_size, nf4_dtypes, prepare_images
from vqa_runner.readout import probs_from_logits


# ---------------------------------------------------------------- float32 head logits (models.json quantisation.logits)
class _Cfg:
    def __init__(self, cap=None):
        self.final_logit_softcapping = cap

    def get_text_config(self):
        return self


class FakeLM(torch.nn.Module):
    """Embedding -> output head on the last position; optional soft-capping and an extra scale after the head."""

    def __init__(self, emb, head, dtype, cap_in_model=None, cap_in_config=None, post_scale=1.0):
        super().__init__()
        self.emb = torch.nn.Embedding(emb.shape[0], emb.shape[1]).to(dtype)
        self.lm_head = torch.nn.Linear(head.shape[1], head.shape[0], bias=False).to(dtype)
        with torch.no_grad():
            self.emb.weight.copy_(emb.to(dtype))
            self.lm_head.weight.copy_(head.to(dtype))
        self.config = _Cfg(cap_in_config)
        self.cap_in_model, self.post_scale = cap_in_model, post_scale

    def get_output_embeddings(self):
        return self.lm_head

    def forward(self, input_ids, logits_to_keep=1, use_cache=False):
        h = self.emb(input_ids)
        logits = self.lm_head(h[:, -logits_to_keep:, :])
        if self.cap_in_model:
            logits = torch.tanh(logits / self.cap_in_model) * self.cap_in_model
        return types.SimpleNamespace(logits=logits * self.post_scale)


def scorer_for(model, dtype):
    proc = types.SimpleNamespace(tokenizer=None)
    entry = {"chat_template_override": None}
    return Scorer(model, proc, entry, torch.device("cpu"), dtype)


def tie_case():
    # hidden state of the last token = [20, 1]; letter rows give logits 20.0 and 20.0234375 in float32,
    # which bfloat16 output rounding (step 0.125 at 20) turns into one value
    emb = torch.tensor([[0.0, 0.0], [20.0, 1.0]])
    head = torch.tensor([[1.0, 0.0], [1.0, 0.0234375], [0.0, 0.0], [0.0, 1.0]])
    return emb, head


def test_float32_head_removes_ties_made_by_rounding():
    emb, head = tie_case()
    m = FakeLM(emb, head, torch.bfloat16)
    sc = scorer_for(m, torch.bfloat16)
    inputs = {"input_ids": torch.tensor([[0, 1]])}
    with torch.inference_mode():
        own = m(**inputs).logits[0, -1].float()
    if float(own[0]) != float(own[1]):
        raise AssertionError(f"the bfloat16 head should round both to one value: {own[:2].tolist()}")
    lg = sc.logits_last(inputs)
    if lg.dtype != torch.float32 or abs(float(lg[1] - lg[0]) - 0.0234375) > 1e-6:
        raise AssertionError(lg[:2].tolist())
    p = probs_from_logits(lg)
    if not float(p[1]) > float(p[0]):
        raise AssertionError("float32 logits must separate the two letters")
    if sc.last_head_check["model_logits_dtype"] != "torch.bfloat16":
        raise AssertionError(sc.last_head_check)


def test_softcapping_is_reproduced_and_unknown_steps_stop():
    emb, head = tie_case()
    m = FakeLM(emb, head * 3, torch.float32, cap_in_model=30.0, cap_in_config=30.0)
    lg = scorer_for(m, torch.float32).logits_last({"input_ids": torch.tensor([[0, 1]])})
    with torch.inference_mode():
        own = m(input_ids=torch.tensor([[0, 1]])).logits[0, -1]
    if float((lg - own).abs().max()) > 1e-5:
        raise AssertionError((lg, own))
    m = FakeLM(emb, head, torch.float32, post_scale=2.0)  # a step after the head that the config does not name
    with pytest.raises(RuntimeError, match="disagree"):
        scorer_for(m, torch.float32).logits_last({"input_ids": torch.tensor([[0, 1]])})
    m = FakeLM(emb, head, torch.float32, cap_in_model=30.0, cap_in_config=None)  # soft-capping not in the config
    with pytest.raises(RuntimeError, match="disagree"):
        scorer_for(m, torch.float32).logits_last({"input_ids": torch.tensor([[0, 1]])})


def test_non_finite_model_logits_stop():
    emb, head = tie_case()
    m = FakeLM(emb, head, torch.float32, post_scale=float("inf"))
    with pytest.raises(FloatingPointError):
        scorer_for(m, torch.float32).logits_last({"input_ids": torch.tensor([[0, 1]])})


# ---------------------------------------------------------------- NF4 dtypes, pixel cap, forbidden packages
def test_nf4_dtypes_per_model(models_cfg):
    if nf4_dtypes(models_cfg, "medgemma_4b")["bnb_4bit_compute_dtype"] != "float32":
        raise AssertionError("MedGemma must compute in float32 (Gemma 3 overflows float16)")
    if nf4_dtypes(models_cfg, "medgemma_4b")["non_quantised_dtype"] != "float32":
        raise AssertionError("MedGemma unquantised modules in float32")
    for k in ("qwen3_vl_8b", "internvl3_8b", "llava_next_7b", "llava_med_7b"):
        d = nf4_dtypes(models_cfg, k)
        if (d["bnb_4bit_compute_dtype"], d["non_quantised_dtype"]) != ("float16", "float16"):
            raise AssertionError((k, d))
    if models_cfg["runtime"]["fp16_control_precision"] != "bf16" or \
            "bf16" not in models_cfg["models"]["medgemma_4b"]["allowed_precisions"]:
        raise AssertionError("the 16-bit control is pre-registered as bfloat16")
    bad = copy.deepcopy(models_cfg)
    bad["quantisation"]["nf4"]["per_model"]["medgemma_4b"]["bnb_4bit_compute_dtype"] = "float8"
    with pytest.raises(ValueError, match="float8"):
        nf4_dtypes(bad, "medgemma_4b")


def test_capped_size_and_prepare_images(tmp_path):
    cap = 1024 * 1024
    if capped_size(1024, 1024, cap) != (1024, 1024):
        raise AssertionError("SLAKE's largest images must stay unchanged")
    for w, h in [(1400, 1000), (4032, 3024), (3000, 50), (1025, 1024)]:
        nw, nh = capped_size(w, h, cap)
        if nw * nh > cap or abs(nw / nh - w / h) > 0.05 * w / h:
            raise AssertionError((w, h, nw, nh))
    from PIL import Image

    Image.new("RGB", (2000, 1500), (10, 20, 30)).save(tmp_path / "big.jpg")
    Image.new("RGB", (512, 512), (10, 20, 30)).save(tmp_path / "small.jpg")
    entry = {"image_preprocessing": "processor_default"}
    imgs, n = prepare_images(["big.jpg", "small.jpg"], tmp_path, entry, None, cap)
    if n != 1 or imgs[0].size[0] * imgs[0].size[1] > cap or imgs[1].size != (512, 512):
        raise AssertionError((n, [i.size for i in imgs]))


def test_forbidden_packages(models_cfg):
    if present_but_forbidden(models_cfg, {"torchaudio": "2.11.0+cu130", "torchcodec": None}) != \
            {"torchaudio": "2.11.0+cu130"}:
        raise AssertionError("torchaudio must be reported")
    if present_but_forbidden(models_cfg, {}) != {}:
        raise AssertionError("nothing installed, nothing reported")


# ---------------------------------------------------------------- gates
def write_bundle(tmp_path, failed=(), evidence=None, accepted_by=None, d12_status="confirmed by user decision",
                 manifest_development=None, unanswerable=None):
    """A bundle as make_bundle.py writes it, for the gate checks: BUNDLE_MANIFEST.json, gates/prep_summary.json
    (gate-acceptance contract: a failed gate keeps its FAILED entry; accepted_by names the accepting decision) and
    config/study_config.json with the decision D12."""
    b = tmp_path / "b"
    (b / "gates" / "evidence").mkdir(parents=True)
    (b / "config").mkdir()
    ev_meta = {}
    for name, (kind, mk, data) in (evidence or {}).items():
        rel = f"gates/evidence/{name}"
        (b / rel).write_text(json.dumps(data), encoding="utf-8")
        ev_meta[rel] = {"kind": kind, "model_key": mk, "source": "test"}
    accepted = bool(failed) and accepted_by is not None and d12_status == "confirmed by user decision"
    ps = {"gates_failed_in_pairing": list(failed),
          "gates": {g: {"status": "FAILED", "count": 466, "threshold": 500} for g in failed},
          "cleared_for_main_run": (not failed) or accepted}
    if accepted_by is not None:
        for g in failed:
            ps["gates"][g]["accepted_by"] = accepted_by
        if accepted:
            ps["cleared_by"] = [accepted_by]
    if unanswerable is not None:
        ps["unanswerable"] = unanswerable
    (b / "gates" / "prep_summary.json").write_text(json.dumps(ps), encoding="utf-8")
    (b / "config" / "study_config.json").write_text(json.dumps({"user_decisions": [
        {"id": "D12", "status": d12_status, "date": "2026-11-10",
         "values": {"accepts_failed_gate": "min_clean_closed_pairs",
                    "gate_values_at_decision": {"count": 466, "threshold": 500}}}],
        "prompt_template": {"instruction_line": INSTRUCTION_LINE}}), encoding="utf-8")
    dev = (bool(failed) and not accepted) if manifest_development is None else manifest_development
    man = {"bundle_format": 3, "content_id": "x", "upstream_gates": {
        "prep_summary": "gates/prep_summary.json",
        "prep_pairing_gates_failed": list(failed), "development_build": dev, "evidence": ev_meta}}
    (b / "BUNDLE_MANIFEST.json").write_text(json.dumps(man), encoding="utf-8")
    return b


SHA = {"eval_items.csv": "abc"}


def good_evidence(models_cfg, model="qwen3_vl_8b"):
    rep = models_cfg["repro"]
    pilot = {"run_mode": "pilot", "status": "complete", "checks_decided": True, "check_failures": [],
             "item_files_sha256": SHA, "prompt_instruction_line": INSTRUCTION_LINE}
    return {
        f"{model}__stateless.json": ("stateless", model, {"model_key": model, "passed": True, "failures": [],
                                                          "part1_separate_calls": {},
                                                          "prompt_instruction_line": INSTRUCTION_LINE}),
        f"{rep['model_key']}__repro.json": ("repro", rep["model_key"], {
            "model_key": rep["model_key"], "passed": True, "smoke_only_gate_not_decided": False,
            "status_of_published_figure": "confirmed", "published_accuracy": rep["published_accuracy"],
            "tolerance_pts": rep["tolerance_pts"], "accuracy_primary": 0.78, "delta_pts": -0.6}),
        "qwen3_vl_8b__pilot.json": ("pilot", "qwen3_vl_8b", dict(pilot, model_key="qwen3_vl_8b")),
        "medgemma_4b__pilot.json": ("pilot", "medgemma_4b", dict(pilot, model_key="medgemma_4b")),
    }


def test_development_bundle_refuses_study_runs(tmp_path, models_cfg):
    b = write_bundle(tmp_path, failed=["min_clean_closed_pairs"], evidence=good_evidence(models_cfg))
    for mode in ("main", "pilot", "fp16_control"):
        with pytest.raises(RuntimeError, match="development build"):
            check_bundle_gates(b, mode, "qwen3_vl_8b", models_cfg, SHA, override="any reason")
    for mode in ("stateless_check", "repro"):
        rec = check_bundle_gates(b, mode, "qwen3_vl_8b", models_cfg, SHA)
        if not rec["development_build"]:
            raise AssertionError(rec)


def test_main_needs_evidence_or_a_recorded_override(tmp_path, models_cfg):
    b = write_bundle(tmp_path, evidence=good_evidence(models_cfg))
    rec = check_bundle_gates(b, "main", "qwen3_vl_8b", models_cfg, SHA)
    if rec["evidence_problems"] or rec["override_reason"] is not None:
        raise AssertionError(rec)
    # another model has no stateless report in the bundle
    with pytest.raises(RuntimeError, match="no stateless_check report of internvl3_8b"):
        check_bundle_gates(b, "main", "internvl3_8b", models_cfg, SHA)
    rec = check_bundle_gates(b, "main", "internvl3_8b", models_cfg, SHA, override="user decision 2026-11-20")
    if rec["override_reason"] != "user decision 2026-11-20" or not rec["evidence_problems"]:
        raise AssertionError(rec)
    # the pilot does not need evidence
    tmp2 = tmp_path / "empty"
    tmp2.mkdir()
    check_bundle_gates(write_bundle(tmp2), "pilot", "qwen3_vl_8b", models_cfg, SHA)


@pytest.mark.parametrize("name,field,value,match", [
    ("qwen3_vl_8b__repro.json", "passed", False, "passed = False"),
    ("qwen3_vl_8b__repro.json", "status_of_published_figure", "proposed_needs_user_confirmation", "status"),
    ("qwen3_vl_8b__repro.json", "smoke_only_gate_not_decided", True, "smoke"),
    ("qwen3_vl_8b__repro.json", "published_accuracy", 0.5, "published accuracy"),
    ("medgemma_4b__pilot.json", "check_failures", ["pilot: decline rate 0.99"], "check failures"),
    ("medgemma_4b__pilot.json", "item_files_sha256", {"eval_items.csv": "other"}, "item files differ"),
    ("medgemma_4b__pilot.json", "status", "incomplete_time_budget", "status"),
    ("qwen3_vl_8b__stateless.json", "passed", False, "stateless check"),
])
def test_each_failing_evidence_is_named(tmp_path, models_cfg, name, field, value, match):
    ev = good_evidence(models_cfg)
    kind, mk, data = ev[name]
    data = dict(data)
    data[field] = value
    ev[name] = (kind, mk, data)
    b = write_bundle(tmp_path, evidence=ev)
    probs = evidence_problems(b, json.loads((b / "BUNDLE_MANIFEST.json").read_text()), "qwen3_vl_8b", models_cfg, SHA)
    if not any(match in p for p in probs):
        raise AssertionError(probs)


@pytest.mark.parametrize("name,value,match", [
    ("qwen3_vl_8b__stateless.json", None, "records no prompt_instruction_line"),
    ("qwen3_vl_8b__stateless.json", "Answer with the letter.", "differs from the bundle's study config"),
    ("medgemma_4b__pilot.json", None, "records no prompt_instruction_line"),
    ("qwen3_vl_8b__pilot.json", INSTRUCTION_LINE.lower(), "differs from the bundle's study config"),
])
def test_evidence_made_with_another_prompt_is_refused(tmp_path, models_cfg, name, value, match):
    """D16 (2026-11-11): the runner's evidence gate refuses a stateless report or pilot summary whose instruction line
    is missing (runner 1.4.0) or differs from the bundle's study config; main stops (no override given)."""
    ev = good_evidence(models_cfg)
    kind, mk, data = ev[name]
    data = dict(data)
    if value is None:
        data.pop("prompt_instruction_line")
    else:
        data["prompt_instruction_line"] = value
    ev[name] = (kind, mk, data)
    b = write_bundle(tmp_path, evidence=ev)
    probs = evidence_problems(b, json.loads((b / "BUNDLE_MANIFEST.json").read_text()), "qwen3_vl_8b", models_cfg, SHA)
    # a refused pilot also leaves one passed pilot too few (listed as a second problem)
    if not any(match in p and name in p for p in probs) or len(probs) != (1 if "stateless" in name else 2):
        raise AssertionError(probs)
    with pytest.raises(RuntimeError, match="prompt_instruction_line"):
        check_bundle_gates(b, "main", "qwen3_vl_8b", models_cfg, SHA)
    # the repro report carries no instruction line (its prompt is the published study's) and still counts
    rec = check_bundle_gates(write_bundle(tmp_path / "ok", evidence=good_evidence(models_cfg)), "main",
                             "qwen3_vl_8b", models_cfg, SHA)
    if rec["evidence_problems"] or rec["prompt_instruction_line"] != INSTRUCTION_LINE:
        raise AssertionError(rec)


def test_evidence_gate_needs_the_line_in_the_bundles_study_config(tmp_path, models_cfg):
    b = write_bundle(tmp_path, evidence=good_evidence(models_cfg))
    sc = b / "config" / "study_config.json"
    raw = json.loads(sc.read_text(encoding="utf-8"))
    raw.pop("prompt_template")
    sc.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="no prompt_template.instruction_line"):
        check_bundle_gates(b, "main", "qwen3_vl_8b", models_cfg, SHA)


def test_input_limits_status_gates_added_datasets(models_cfg):
    # confirmed by the user (D3, 2026-11-09): the added datasets run
    if models_cfg["input_limits"]["status"] != "confirmed":
        raise AssertionError(models_cfg["input_limits"]["status"])
    rec = check_input_limits_status(models_cfg, {"slake", "dermavqa", "woundcarevqa"}, local_smoke=False)
    if rec["status"] != "confirmed" or rec["datasets_other_than_slake"] != ["dermavqa", "woundcarevqa"]:
        raise AssertionError(rec)
    # the gate itself is kept: an unconfirmed status still refuses them
    m = copy.deepcopy(models_cfg)
    m["input_limits"]["status"] = "proposed_needs_user_confirmation"
    check_input_limits_status(m, {"slake"}, local_smoke=False)
    with pytest.raises(RuntimeError, match="input_limits"):
        check_input_limits_status(m, {"slake", "dermavqa"}, local_smoke=False)
    check_input_limits_status(m, {"dermavqa"}, local_smoke=True)


def test_pilot_evidence_counts_only_the_confirmed_pilot_models(tmp_path, models_cfg):
    """D5: qwen3_vl_8b and medgemma_4b. A passed pilot of another model does not count."""
    D5 = ["qwen3_vl_8b", "medgemma_4b"]
    b = write_bundle(tmp_path, evidence=good_evidence(models_cfg))
    rec = check_bundle_gates(b, "main", "qwen3_vl_8b", models_cfg, SHA, pilot_models=D5)
    if rec["evidence_problems"] or rec["pilot_models"] != D5:
        raise AssertionError(rec)
    ev = good_evidence(models_cfg)
    _, _, data = ev.pop("medgemma_4b__pilot.json")
    ev["internvl3_8b__pilot.json"] = ("pilot", "internvl3_8b", dict(data, model_key="internvl3_8b"))
    tmp2 = tmp_path / "other"
    tmp2.mkdir()
    b2 = write_bundle(tmp2, evidence=ev)
    probs = evidence_problems(b2, json.loads((b2 / "BUNDLE_MANIFEST.json").read_text()), "qwen3_vl_8b", models_cfg,
                              SHA, pilot_models=D5)
    if not any("not a confirmed pilot model" in p for p in probs) or \
            not any("no passed pilot of the confirmed pilot model(s) ['medgemma_4b']" in p for p in probs):
        raise AssertionError(probs)
    # without D5 (local smoke configs) any two study models count, as before
    if evidence_problems(b2, json.loads((b2 / "BUNDLE_MANIFEST.json").read_text()), "qwen3_vl_8b", models_cfg, SHA):
        raise AssertionError("two passed pilots of study models must clear the evidence without D5")
    with pytest.raises(RuntimeError, match="not cleared"):
        check_bundle_gates(b2, "main", "qwen3_vl_8b", models_cfg, SHA, pilot_models=D5)


def test_d7_failures_of_one_added_dataset_do_not_stop_the_run():
    from vqa_runner.checks import split_failures_by_scope

    fails = ["dermavqa:EN_EN: tie share 0.0200 (2/100) > 0.01",
             "dermavqa:ZH_ZH: zero predicted rows",
             "woundcarevqa:EN_EN: the alternative letter spelling carries more mass on average (0.3) than the frozen "
             "one (0.2) over 50 rows",
             "slake:EN_EN: tie share 0.0200 (2/100) > 0.01",
             "skip rates differ between slake:EN_EN and slake:ZH_ZH: 9/100 vs 0/100, two-proportion p=0.002 < 0.05",
             "pilot: decline rate 0.9900 (EN_EN and ZH_ZH pooled, 76 rows) outside [0.2, 0.95]: the study stops"]
    hard, dropped = split_failures_by_scope(fails, "model x dataset")
    if hard != fails[3:] or sorted(dropped) != ["dermavqa", "woundcarevqa"] or len(dropped["dermavqa"]) != 2:
        raise AssertionError((hard, dropped))
    hard, dropped = split_failures_by_scope(fails, None)   # no D7 in the config: everything stops
    if hard != fails or dropped:
        raise AssertionError((hard, dropped))
    with pytest.raises(ValueError, match="not implemented"):
        split_failures_by_scope(fails, "dataset")


# ---------------------------------------------------------------- excluded keys
def test_load_excluded(tmp_path):
    keys = {("a", "EN_EN"), ("a", "ZH_ZH"), ("b", "EN_EN"), ("b", "ZH_ZH")}
    p = tmp_path / "excluded.csv"
    w = AppendCSV(p, EXCLUDED_COLUMNS)
    for c in ("EN_EN", "ZH_ZH"):
        w.write({"item_id": "a", "condition": c, "reason": "over_token_ceiling", "n_input_tokens": 20000,
                 "ceiling": 16384, "run_mode": "main", "model_key": "m"})
    w.close()
    if load_excluded(p, keys, set(), set()) != {("a", "EN_EN"), ("a", "ZH_ZH")}:
        raise AssertionError("excluded keys")
    with pytest.raises(RuntimeError, match="also predicted"):
        load_excluded(p, keys, {("a", "EN_EN")}, set())
    w = AppendCSV(p, EXCLUDED_COLUMNS)
    w.write({"item_id": "b", "condition": "EN_EN", "reason": "over_token_ceiling", "n_input_tokens": 20000,
             "ceiling": 16384, "run_mode": "main", "model_key": "m"})
    w.close()
    with pytest.raises(RuntimeError, match="only some of their conditions"):
        load_excluded(p, keys, set(), set())
