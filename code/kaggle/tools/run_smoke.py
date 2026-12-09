"""End-to-end local smoke test of the Kaggle runner on CPU with tiny random-weight models (one per model family).

What it does, all under results/phase5/kaggle_smoke/ (nothing else is written):
 1. fake_source/: 22 synthetic images (one non-square), a fake SLAKE item file with English and Chinese text
    (22 answerable items, 3 masked twins, one two-image added-dataset item whose second image is 1400 x 1000 and is
    scaled down by the pixel cap, one JMMMU-like item whose Japanese condition shows another image through
    image_paths_by_lang), a fake prep summary without failed gates, and two smoke study configs (relaxed:
    letter-mass floor 0 and outside-mass ceiling 1, because random weights put ~4/vocab on the letters; design: the
    real values, to see the floor fire).
 2. bundle/ (+ bundle.zip) built by make_bundle.py from the fake items, with the REAL repro data
    (data/slake/test.json and the 96 test images).
 3. a main run without gate evidence must be refused; per tiny model: a main run (gate override recorded, since no
    evidence exists for random-weight models); a resume test (the last rows removed and a cut-off line appended,
    then the run resumed: the re-run rows must equal the removed ones exactly); then for one model: a token-ceiling
    run that must exclude the two-image item in both conditions; pilot, fp16_control (Gemma 3 family, CPU float32
    here), stateless_check, repro (greedy, real 355 questions) and a main run with the design values that must stop
    at the letter-mass floor.
 4. smoke_results.json with every outcome.

Run with a Python that has torchvision (Qwen3-VL and InternVL processors need it):
  <python> -X utf8 code/kaggle/tools/run_smoke.py [--models tiny_qwen3_vl ...] [--skip-repro]
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
KAGGLE = HERE.parent
PROJECT = KAGGLE.parents[1]
sys.path.insert(0, str(KAGGLE))

from vqa_runner.constants import INSTRUCTION_LINE, OPTION_D_TEXT, OUTPUT_COLUMNS, SLAKE_CONDITIONS  # noqa: E402
from vqa_runner.runner import RunArgs, run_predictions  # noqa: E402

OUT = PROJECT / "results" / "phase5" / "kaggle_smoke"
SRC = OUT / "fake_source"
BUNDLE = OUT / "bundle"
RUNS = OUT / "outputs"
MODELS_JSON = PROJECT / "code" / "config" / "models.json"
TINY = ["tiny_qwen3_vl", "tiny_internvl", "tiny_llava_next", "tiny_gemma3", "tiny_llava"]

QUESTIONS = [
    ("binary_closed", "Does the picture contain a liver?", "图片中包含肝脏吗？", ["Yes", "No", "None of the above"],
     ["是的", "不是", "以上都不是"]),
    ("nonbinary_closed", "Which is bigger in this image, kidney or spleen?", "图像中肾脏和脾脏哪个更大？",
     ["Spleen", "Kidney", "None of the above"], ["脾脏", "肾脏", "以上都不是"]),
    ("open_single", "Where is the lesion?", "病灶在哪里？", ["Left Lung", "Right Lung", "Liver"],
     ["左肺", "右肺", "肝脏"]),
    ("open_list", "Which organs appear in this image?", "图像中出现了哪些器官？",
     ["Liver, Kidney", "Heart, Lung", "Spleen, Bladder"], ["肝脏，肾脏", "心脏，肺", "脾脏，膀胱"]),
]


def make_images(n=22):
    import numpy as np
    from PIL import Image

    rng = np.random.default_rng(20261109)
    paths = []
    for i in range(n):
        size = (240, 240) if i % 2 == 0 else (512, 512)
        if i == 5:
            size = (300, 200)  # non-square: exercises LLaVA-Med's pad-to-square
        arr = rng.integers(0, 255, size=(size[1], size[0], 3), dtype=np.uint8)
        rel = f"images/slake/fake{i:02d}/source.jpg"
        p = SRC / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(arr).save(p, quality=90)
        paths.append(rel)
    return paths


def make_items(img_paths):
    import numpy as np
    from PIL import Image

    rows = []
    for i, rel in enumerate(img_paths):
        it, qe, qz, oe, oz = QUESTIONS[i % len(QUESTIONS)]
        gold = "ABC"[i % 3]
        texts = {"en": {"question": qe, "options": oe + [OPTION_D_TEXT["en"]]},
                 "zh": {"question": qz, "options": oz + [OPTION_D_TEXT["zh"]]}}
        iid = f"slake_fake{i:02d}_0"
        rows.append({"item_id": iid, "dataset": "slake", "kind": "answerable", "twin_id": "",
                     "image_paths": json.dumps([rel]), "texts": json.dumps(texts, ensure_ascii=False),
                     "conditions": json.dumps(list(SLAKE_CONDITIONS)), "gold_letter": gold, "item_type": it,
                     "is_list": str(it == "open_list"), "content_type": "Organ", "answer_type": "CLOSED",
                     "modality": "CT", "location": "Abdomen", "flag_polarity": "False", "flag_order": "False",
                     "in_main_set": "True", "masked_px": "", "masked_frac": "", "option_rule": "smoke",
                     "substitution": ""})
        if i < 3:  # masked twin
            src = np.array(Image.open(SRC / rel).convert("RGB"))
            src[:20, :20] = 0
            mrel = f"images/slake_masked/{iid}_M.png"
            (SRC / mrel).parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(src).save(SRC / mrel)
            r = dict(rows[-1])
            r.update({"item_id": f"{iid}_M", "kind": "unanswerable", "twin_id": iid, "image_paths": json.dumps([mrel]),
                      "gold_letter": "D", "masked_px": "400", "masked_frac": "0.0069"})
            rows.append(r)
    # one added-dataset item with two images; the second is 1400 x 1000 (1.4 MP): scaled down by the pixel cap
    a1, a2 = "images/dermavqa/case1/img1.jpg", "images/dermavqa/case1/img2.jpg"
    for k, (rel, size) in enumerate(((a1, (240, 240)), (a2, (1400, 1000)))):
        (SRC / rel).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.full((size[1], size[0], 3), 60 + 80 * k, dtype=np.uint8)).save(SRC / rel)
    texts = {"en": {"question": "What is the most likely diagnosis?", "options": ["Eczema", "Psoriasis", "Acne",
                                                                                  "Rosacea"]},
             "zh": {"question": "最可能的诊断是什么？", "options": ["湿疹", "银屑病", "痤疮", "酒渣鼻"]}}
    rows.append({"item_id": "dermavqa_case1", "dataset": "dermavqa", "kind": "answerable", "twin_id": "",
                 "image_paths": json.dumps([a1, a2]), "texts": json.dumps(texts, ensure_ascii=False),
                 "conditions": json.dumps(["EN_EN", "ZH_ZH"]), "gold_letter": "B", "item_type": "nonbinary_closed",
                 "is_list": "False", "content_type": "", "answer_type": "", "modality": "photo", "location": "",
                 "flag_polarity": "False", "flag_order": "False", "in_main_set": "True", "masked_px": "",
                 "masked_frac": "", "option_rule": "smoke", "substitution": ""})
    # one JMMMU-like item whose Japanese condition shows another image (image_paths_by_lang)
    j_en, j_ja = "images/jmmmu/fake_1_mmmu.png", "images/jmmmu/fake_1_jmmmu.png"
    for k, rel in enumerate((j_en, j_ja)):
        (SRC / rel).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.full((256, 256, 3), 30 + 150 * k, dtype=np.uint8)).save(SRC / rel)
    texts = {"en": {"question": "Which structure is shown?", "options": ["Heart", "Lung", "Liver", "Kidney"]},
             "ja": {"question": "示されている構造はどれですか？", "options": ["心臓", "肺", "肝臓", "腎臓"]}}
    rows.append({"item_id": "jmmmu_fake_1", "dataset": "jmmmu", "kind": "answerable", "twin_id": "",
                 "image_paths": json.dumps([j_en]), "texts": json.dumps(texts, ensure_ascii=False),
                 "conditions": json.dumps(["EN_EN", "JA_JA"]), "gold_letter": "A", "item_type": "nonbinary_closed",
                 "is_list": "False", "content_type": "", "answer_type": "", "modality": "photo", "location": "",
                 "flag_polarity": "False", "flag_order": "False", "in_main_set": "True", "masked_px": "",
                 "masked_frac": "", "option_rule": "smoke", "substitution": ""})
    for r in rows:
        r["image_paths_by_lang"] = ""
    rows[-1]["image_paths_by_lang"] = json.dumps({"en": [j_en], "ja": [j_ja]})
    p = SRC / "eval_items_fake.csv"
    with open(p, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return p, rows


def make_prep_summary():
    p = SRC / "prep_summary_fake.json"
    p.write_text(json.dumps({"_note": "FAKE prep summary for the local smoke bundle", "gates_failed_in_pairing": [],
                             "development_build_with_failed_gates": False}, indent=1), encoding="utf-8")
    return p


def make_study_configs():
    base = {"_smoke_test_config": True, "_note": "FAKE config for local smoke tests of the Kaggle runner only",
            "seed": 20261109, "max_tie_share": 0.01, "max_skip_share": 0.01, "repro_tolerance_pts": 3.0,
            "max_share_above_outside_mass": 0.10, "skip_balance_test_alpha": 0.05,
            # runner 1.5.0 (D16): every session checks the study config's instruction line against its own
            "prompt_template": {"instruction_line": INSTRUCTION_LINE}}
    relaxed = dict(base, min_letter_mass=0.0, max_outside_mass=1.0, pilot_decline_range=[0.0, 1.0])
    design = dict(base, min_letter_mass=1e-3, max_outside_mass=0.30, pilot_decline_range=[0.20, 0.95])
    pr, pd_ = SRC / "study_config_smoke_relaxed.json", SRC / "study_config_smoke_design_values.json"
    pr.write_text(json.dumps(relaxed, indent=1), encoding="utf-8")
    pd_.write_text(json.dumps(design, indent=1), encoding="utf-8")
    return pr, pd_


SMOKE_OVERRIDE = "local smoke test: tiny random-weight models have no gate evidence"


def args_for(mode, key, study, tag="", out_root=RUNS, override=True, models_config=None):
    return RunArgs(mode=mode, model_key=key, bundle=str(BUNDLE), out_root=str(out_root),
                   item_files=["items/eval_items_fake.csv"], study_config=str(study),
                   models_config=str(models_config or BUNDLE / "config" / "models.json"), tag=tag, local_smoke=True,
                   gate_override=SMOKE_OVERRIDE if override else "")


def read_csv(p):
    with open(p, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def validate_main(rdir, n_tasks):
    rows = read_csv(rdir / "raw_predictions.csv")
    if len(rows) != n_tasks:
        raise RuntimeError(f"{rdir}: {len(rows)} rows, expected {n_tasks}")
    if list(rows[0].keys()) != OUTPUT_COLUMNS:
        raise RuntimeError(f"{rdir}: columns {list(rows[0].keys())}")
    keys = {(r["item_id"], r["condition"]) for r in rows}
    if len(keys) != len(rows):
        raise RuntimeError(f"{rdir}: duplicated keys")
    for r in rows:
        s = sum(float(r[f"p_{L}"]) for L in "ABCD")
        if abs(s - 1) > 1e-6:
            raise RuntimeError(f"{rdir}: sum {s}")
        if int(r["correct"]) != int(r["chosen"] == r["gold_letter"]) or int(r["declined"]) != int(r["chosen"] == "D"):
            raise RuntimeError(f"{rdir}: correct/declined inconsistent in {r['item_id']}")
        if abs(float(r["confidence"]) - float(r[f"p_{r['chosen']}"])) > 0:
            raise RuntimeError(f"{rdir}: confidence is not p of the chosen letter")
    by_key = {(r["item_id"], r["condition"]): r for r in rows}
    sent_ja = json.loads(by_key[("jmmmu_fake_1", "JA_JA")]["image_paths_sent"])
    sent_en = json.loads(by_key[("jmmmu_fake_1", "EN_EN")]["image_paths_sent"])
    if sent_ja != ["images/jmmmu/fake_1_jmmmu.png"] or sent_en != ["images/jmmmu/fake_1_mmmu.png"]:
        raise RuntimeError(f"{rdir}: image_paths_by_lang not used: EN_EN {sent_en}, JA_JA {sent_ja}")
    resized = {k: int(r["n_images_resized"]) for k, r in by_key.items() if int(r["n_images_resized"])}
    if set(resized) != {("dermavqa_case1", "EN_EN"), ("dermavqa_case1", "ZH_ZH")} or set(resized.values()) != {1}:
        raise RuntimeError(f"{rdir}: pixel cap: images scaled down {resized}, expected one per dermavqa condition")
    top = json.loads(rows[0]["top5_tokens"])
    return {"rows": len(rows), "conditions": sorted({r["condition"] for r in rows}),
            "mean_letter_mass": sum(float(r["letter_mass"]) for r in rows) / len(rows),
            "mean_latency_s": sum(float(r["latency_s"]) for r in rows) / len(rows),
            "n_input_tokens_range": [min(int(r["n_input_tokens"]) for r in rows),
                                     max(int(r["n_input_tokens"]) for r in rows)],
            "image_paths_by_lang_used": {"EN_EN": sent_en, "JA_JA": sent_ja},
            "images_scaled_by_pixel_cap": len(resized),
            "spelling": rows[0]["spelling"], "top5_example": top[:2]}


def ceiling_test(key, study, n_tasks):
    """Main run with a token ceiling just above every single-image item of the first run: the two-image DermaVQA
    item must be excluded in both its conditions, before any pass, and the run must still be complete."""
    first = read_csv(RUNS / key / "main" / "raw_predictions.csv")
    single = max(int(r["n_input_tokens"]) for r in first if int(r["n_images"]) == 1)
    derma = {r["condition"]: int(r["n_input_tokens"]) for r in first if r["item_id"] == "dermavqa_case1"}
    if not all(v > single for v in derma.values()):
        raise RuntimeError(f"ceiling test needs the two-image item above every single-image item: {derma} vs {single}")
    cfg = json.loads((BUNDLE / "config" / "models.json").read_text(encoding="utf-8"))
    cfg["input_limits"]["max_input_tokens"][key] = single
    mpath = SRC / f"models_ceiling_{key}.json"
    mpath.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    s, fired = run_allowing_random_weight_failure(args_for("main", key, study, tag="ceiling", models_config=mpath))
    rdir = RUNS / key / "main_ceiling"
    excl = read_csv(rdir / "excluded.csv")
    keys = sorted((r["item_id"], r["condition"]) for r in excl)
    if keys != [("dermavqa_case1", "EN_EN"), ("dermavqa_case1", "ZH_ZH")]:
        raise RuntimeError(f"ceiling test: excluded {keys}")
    rows = read_csv(rdir / "raw_predictions.csv")
    if len(rows) != n_tasks - 2 or s["status"] != "complete" or s["excluded_over_token_ceiling"] != 2:
        raise RuntimeError(f"ceiling test: {len(rows)} rows, status {s['status']}, excluded "
                           f"{s['excluded_over_token_ceiling']}")
    if any(r["item_id"] == "dermavqa_case1" for r in rows):
        raise RuntimeError("ceiling test: the excluded item was also predicted")
    return {"ceiling": single, "dermavqa_tokens": derma, "excluded": keys, "rows": len(rows),
            "status": s["status"], "checks_fired": fired,
            "skips": s["skipped"]}


def resume_test(key, study, n_tasks):
    """Remove the last 5 rows, append a cut-off line, resume; the re-run rows must equal the removed ones."""
    rdir = RUNS / key / "main"
    p = rdir / "raw_predictions.csv"
    lines = p.read_text(encoding="utf-8").splitlines(keepends=True)
    removed = list(csv.DictReader([lines[0]] + lines[-5:]))
    with open(p, "w", encoding="utf-8", newline="") as fh:
        fh.writelines(lines[:-5])
        fh.write(lines[-5][: len(lines[-5]) // 2])  # a cut-off line, as a killed session leaves it
    run_allowing_random_weight_failure(args_for("main", key, study))
    rows = {(r["item_id"], r["condition"]): r for r in read_csv(p)}
    if len(rows) != n_tasks:
        raise RuntimeError(f"resume: {len(rows)} rows, expected {n_tasks}")
    diffs = []
    for r in removed:
        new = rows[(r["item_id"], r["condition"])]
        for c in ("p_raw_A", "p_raw_B", "p_raw_C", "p_raw_D", "chosen", "prompt_sha1"):
            if new[c] != r[c]:
                diffs.append((r["item_id"], r["condition"], c, r[c], new[c]))
    if diffs:
        raise RuntimeError(f"resume: re-run rows differ from the first run: {diffs[:5]}")
    side = rdir / "raw_predictions.csv.cut_tail.txt"
    log = [json.loads(x) for x in (rdir / "run_log.jsonl").read_text(encoding="utf-8").splitlines()]
    return {"rows_removed_and_rerun": len(removed), "identical_after_resume": True,
            "cut_tail_file": side.exists(), "cut_tail_events": sum(1 for e in log if e["event"] == "cut_tail_moved")}


RANDOM_WEIGHT_FAILURE = "alternative letter spelling carries more mass"


def run_allowing_random_weight_failure(args):
    """Run; a random-weight model has no preference between the two letter spellings, so the A4a spelling check
    may fire at the end of a complete run. That is accepted here ONLY when it is the only failure, and recorded."""
    try:
        s = run_predictions(args)
        return s, []
    except RuntimeError as e:  # smoke harness: verified below to be only the spelling check, else re-raised
        if "run-level checks failed" not in str(e):
            raise
        from vqa_runner.runner import run_dir_for
        s = json.loads((run_dir_for(args) / "summary.json").read_text(encoding="utf-8"))
        other = [f for f in s["check_failures"] if RANDOM_WEIGHT_FAILURE not in f]
        if other:
            raise
        return s, s["check_failures"]


def expect_failure(fn, must_contain):
    try:
        fn()
    except (ValueError, RuntimeError) as e:  # smoke harness: the failure is the expected outcome, checked below
        msg = str(e)
        if must_contain not in msg:
            raise RuntimeError(f"failed, but not with {must_contain!r}: {msg[:400]}") from e
        return {"fired": True, "message": msg[:400]}
    raise RuntimeError(f"expected a failure containing {must_contain!r}, the call succeeded")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=TINY)
    ap.add_argument("--skip-repro", action="store_true")
    a = ap.parse_args()
    for d in (SRC, BUNDLE, RUNS):
        if d.exists():
            shutil.rmtree(d)
    zp = BUNDLE.with_suffix(".zip")
    if zp.exists():
        zp.unlink()
    SRC.mkdir(parents=True)
    imgs = make_images()
    items_csv, rows = make_items(imgs)
    relaxed, design = make_study_configs()
    prep_summary = make_prep_summary()
    sys.path.insert(0, str(KAGGLE))
    import make_bundle

    manifest, zip_path = make_bundle.build(BUNDLE, [(items_csv, SRC)], relaxed, MODELS_JSON,
                                           PROJECT / "data" / "slake", make_zip=True, prep_summary=prep_summary)
    res = {"bundle": {"n_files": manifest["n_files"], "counts": manifest["counts"], "zip": str(zip_path),
                      "zip_bytes": zip_path.stat().st_size, "upstream_gates": manifest["upstream_gates"]},
           "models": {}}
    n_tasks = sum(len(json.loads(r["conditions"])) for r in rows)
    res["items"] = {"rows": len(rows), "tasks_main": n_tasks}
    extra = {}
    extra["main_without_gate_evidence_refused"] = expect_failure(
        lambda: run_predictions(args_for("main", a.models[0], relaxed, tag="nogates", override=False)),
        "not cleared by the gate evidence")
    for key in a.models:
        rec = {}
        t0 = time.time()
        summ, fired = run_allowing_random_weight_failure(args_for("main", key, relaxed))
        rec["main"] = {"status": summ["status"], "seconds": round(time.time() - t0, 1),
                       "checks_that_fired_on_random_weights": fired,
                       "early_spelling_check": {k: summ["early_spelling_check"][k] for k in ("passes", "failures",
                                                                                              "fatal")},
                       "gate_override_recorded": summ["gates"]["override_reason"],
                       **validate_main(RUNS / key / "main", n_tasks)}
        rec["resume"] = resume_test(key, relaxed, n_tasks)
        res["models"][key] = rec
        print(key, json.dumps(rec, ensure_ascii=False)[:400], flush=True)
    k0 = a.models[0]
    extra["token_ceiling_exclusion"] = ceiling_test(k0, relaxed, n_tasks)
    s, fired = run_allowing_random_weight_failure(args_for("pilot", k0, relaxed))
    extra["pilot"] = {"model": k0, "status": s["status"], "tasks": s["tasks"], "checks_fired": fired,
                      "decline_rates": {g: v["decline_rate"] for g, v in s["per_group"].items()},
                      "pilot_gate": s["two_proportion_skip_tests"].get("pilot_decline_rate")}
    extra["pilot_with_design_values_stops_at_letter_mass_floor"] = expect_failure(
        lambda: run_predictions(args_for("pilot", k0, design, tag="design")), "letter mass")
    if "tiny_gemma3" in a.models:
        s, fired = run_allowing_random_weight_failure(args_for("fp16_control", "tiny_gemma3", relaxed))
        extra["fp16_control"] = {"model": "tiny_gemma3", "status": s["status"], "tasks": s["tasks"],
                                 "precision_used_on_cpu": s["precision"], "checks_fired": fired}
    from vqa_runner.stateless import run_stateless

    for key in a.models:
        st_args = args_for("stateless_check", key, relaxed)
        try:
            rep = run_stateless(st_args)
            extra[f"stateless_{key}"] = {"passed": True, "part1_max_abs_diff":
                                         rep["part1_separate_calls"]["max_abs_diff"],
                                         "part2_share_changed": rep["part2_shared_context"]["share_changed"]}
        except RuntimeError as e:  # smoke harness: a random-weight model may not react to context; record it
            if "stateless check failed" not in str(e):
                raise
            rep = json.loads((RUNS / key / "stateless_check" / "stateless_report.json").read_text(encoding="utf-8"))
            extra[f"stateless_{key}"] = {"passed": False, "failures": rep["failures"],
                                         "part1_max_abs_diff": rep["part1_separate_calls"]["max_abs_diff"],
                                         "part2_share_changed": rep["part2_shared_context"]["share_changed"]}
    extra["letter_mass_floor_fires_with_design_values"] = expect_failure(
        lambda: run_predictions(args_for("main", "tiny_llava" if "tiny_llava" in a.models else k0, design,
                                         tag="design")), "below the floor")
    if not a.skip_repro and "tiny_qwen3_vl" in a.models:
        from vqa_runner.repro import run_repro

        t0 = time.time()
        rep = run_repro(args_for("repro", "tiny_qwen3_vl", relaxed))
        extra["repro_smoke"] = {"n": rep["n"], "accuracy_greedy": rep["accuracy_greedy"],
                                "greedy_unparsed_other": rep["greedy_unparsed_other"],
                                "gate_decided": False, "seconds": round(time.time() - t0, 1)}
    res["extra"] = extra
    (OUT / "smoke_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(extra, ensure_ascii=False, indent=1)[:3000])


if __name__ == "__main__":
    main()
