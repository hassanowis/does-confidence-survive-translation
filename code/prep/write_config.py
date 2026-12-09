"""Write code/config/study_config.json: every pre-registered value (SPEC.md section 2) plus the prep rules.

Run BEFORE pair_slake.py and build_items.py, and before any model run. The file is never edited after a result
exists: if it already exists with different content this script raises, and --overwrite is refused as soon as any
raw_predictions.csv exists under results/phase5/runs/ (the one exception, --append-decision, is described under D17).

Derived from the data (not typed by hand):
  * organ_to_legend_values: legend values read from data/slake/mask.txt by name (a SET per organ; JSON list), and
    a coverage check: every label of mask.txt must belong to an organ set or be a lesion label (version 3).
  * the Chinese yes/no pair map is fixed below after inspecting every CLOSED gold of SLAKE; this script prints
    and saves that inventory (results/phase5/prep/config_gold_inventory.json) so the choice can be audited.

Version 3 (2026-11-09, user decisions D1-D11, after the pairing counts were seen and before any model output): the
values the kaggle module wrote for D3, D4, D5 and D9 are cross-checked against code/config/models.json (read only)
and the script raises if they differ, so the confirmed values are exactly the kaggle module's.

D10 merge (version 3, 2026-11-09, before any model output): question_screen.second_review pins the blind file, its
key, the second verdicts, the third review's blind file and verdicts (template-sample combinations) and the merged
table (merge_question_review.py) by sha256; the script raises if one is missing. Order:
merge_question_review.py -> write_config.py --overwrite -> pair_slake.py -> build_items.py.

D12-D14 (2026-11-10, after the pairing counts were seen and before any model output; same config version, no item
rule changes): D12 accepts the failed gate min_clean_closed_pairs under the gate-acceptance contract (gate_acceptance;
code/prep/common.py evaluate_failed_gates), D13 makes H3 descriptive only, D14 (an orchestrator decision) puts all
masked twins into the pilot decline-rate gate. Every decision record has the SPEC section 2 shape {id, date, status,
timing, what, why, values}; user_decisions() raises if one lacks a key.

Version 4 (2026-11-11, user decisions D15 and D16, after the first Qwen3-VL-8B stateless check and before any pilot or
main run; decided from letter masses and, for D15, part-2 letter probabilities only; each record has deviation_from):
the verbatim prompt changes, so the version is raised. D16 adds the
instruction line to prompt_template (the kaggle runner raises when it differs from its own line); D15 makes part 2 of
the stateless check a reported result (code/config/models.json stateless_check.part2_decides). No pairing or item
rule, filter, threshold or other pre-registered value changes; pairs.csv and the item files stay byte-identical
(pair_slake.py and build_items.py are re-run only because build_items.py refuses a config whose sha256 differs from
the one the pairing recorded).

D17 (2026-11-11, user decision after the medgemma_4b pilot and before any main, fp16_control or added run; config
version stays 4): the failed pilot decline-rate gate of medgemma_4b is accepted as a reported deviation under the
gate-acceptance contract of D12, extended to that gate (the kaggle runner and make_bundle.py read the record). Model
results (the two pilots) exist, so the config may change only through --append-decision D17: every key other than
user_decisions and config_changes must stay equal, the old records and entries unchanged, the appended records
confirmed user decisions with exactly the ids given, one config_changes entry appended, and every raw_predictions.csv
under results/phase5/runs/ must lie in a pilot run folder (<model_key>_pilot); otherwise it raises as before.

Usage: python code/prep/write_config.py [--overwrite] [--append-decision ID] [--project-root PATH]
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prep.common import (ACCEPTING_STATUS, Paths, SPLITS, load_json, log, sha256_file,  # noqa: E402
                         write_json)

# Organ (as named in questions) -> legend NAMES in mask.txt; values are looked up from the file.
ORGAN_TO_LEGEND_NAMES = {
    "Liver": ["Liver"],
    "Lung": ["Left Lung", "Right Lung"],
    "Left Lung": ["Left Lung"],
    "Right Lung": ["Right Lung"],
    "Kidney": ["Left Kidney", "Right Kidney"],
    "Left Kidney": ["Left Kidney"],
    "Right Kidney": ["Right Kidney"],
    "Heart": ["Heart"],
    "Spleen": ["Spleen"],
    "Stomach": ["Stomach"],
    "Colon": ["Colon"],
    "Small Bowel": ["Small Bowel"],
    "Rectum": ["Rectum"],
    "Bladder": ["Bladder"],
    "Duodenum": ["Duodenum"],
    "Esophagus": ["Esophagus"],
    "Trachea": ["Trachea"],
    "Larynx": ["Larynx"],
    "Spinal Cord": ["Spinal Cord"],
    "Brain Stem": ["Brain Stem"],
    "Tooth": ["Tooth"],
    "Eye": ["Left Eye", "Right Eye"],
    "Left Eye": ["Left Eye"],
    "Right Eye": ["Right Eye"],
    "Ear": ["Left Ear", "Right Ear"],
    "Left Ear": ["Left Ear"],
    "Right Ear": ["Right Ear"],
    "Temporal Lobe": ["Left Temporal Lobe", "Right Temporal Lobe"],
    "Left Temporal Lobe": ["Left Temporal Lobe"],
    "Right Temporal Lobe": ["Right Temporal Lobe"],
    "Mandible": ["Left Mandible", "Right Mandible"],
    "Parotid": ["Left Parotid", "Right Parotid"],
    "Femoral Head": ["Left Femoral Head", "Right Femoral Head"],
    "Humerus Head": ["Left Humerus Head", "Right Humerus Head"],
}
# Lesion labels drawn inside an organ: zeroed together with the organ when present (not required to be present),
# so a tumour island cannot remain visible inside a blacked-out organ.
ORGAN_LESION_NAMES = {
    "Liver": ["Liver Cancer"],
    "Lung": ["Lung Cancer"],
    "Left Lung": ["Lung Cancer"],
    "Right Lung": ["Lung Cancer"],
    "Kidney": ["Kidney Cancer"],
    "Left Kidney": ["Kidney Cancer"],
    "Right Kidney": ["Kidney Cancer"],
}
# Organs that questions name but the legend does not label (no value set exists): masking fails "organ not in map".
ORGANS_WITHOUT_LEGEND = ["Brain"]
# Legend labels that are lesions, not organs. The brain has no organ label in mask.txt (only Brain Stem and the
# temporal lobes, plus these three lesion labels), so 'Brain' cannot be given a value set (version-3 check).
LESION_LABELS_WITHOUT_ORGAN = ["Brain Edema", "Brain Enhancing Tumor", "Brain Non-enhancing Tumor"]

# Organ names in questions -> canonical organ. Longest match wins; English on word boundaries.
QUESTION_ORGAN_TERMS = {
    "Left Lung": {"en": ["left lung"], "zh": ["左肺"]},
    "Right Lung": {"en": ["right lung"], "zh": ["右肺"]},
    "Lung": {"en": ["lung", "lungs"], "zh": ["肺", "肺部", "肺脏"]},
    "Left Kidney": {"en": ["left kidney"], "zh": ["左肾", "左肾脏", "左侧肾脏"]},
    "Right Kidney": {"en": ["right kidney"], "zh": ["右肾", "右肾脏", "右侧肾脏"]},
    "Kidney": {"en": ["kidney", "kidneys"], "zh": ["肾", "肾脏"]},
    "Liver": {"en": ["liver"], "zh": ["肝", "肝脏"]},
    "Heart": {"en": ["heart"], "zh": ["心脏"]},
    "Spleen": {"en": ["spleen"], "zh": ["脾", "脾脏"]},
    "Stomach": {"en": ["stomach"], "zh": ["胃"]},
    "Colon": {"en": ["colon"], "zh": ["结肠"]},
    "Small Bowel": {"en": ["small bowel", "small intestine"], "zh": ["小肠"]},
    "Rectum": {"en": ["rectum"], "zh": ["直肠"]},
    "Bladder": {"en": ["bladder"], "zh": ["膀胱"]},
    "Duodenum": {"en": ["duodenum"], "zh": ["十二指肠"]},
    "Esophagus": {"en": ["esophagus", "oesophagus"], "zh": ["食管", "食道"]},
    "Trachea": {"en": ["trachea"], "zh": ["气管"]},
    "Larynx": {"en": ["larynx"], "zh": ["喉"]},
    "Spinal Cord": {"en": ["spinal cord"], "zh": ["脊髓"]},
    "Brain Stem": {"en": ["brain stem", "brainstem"], "zh": ["脑干"]},
    "Brain": {"en": ["brain", "brian"], "zh": ["脑", "大脑"]},
    "Tooth": {"en": ["tooth", "teeth"], "zh": ["牙", "牙齿"]},
    "Left Eye": {"en": ["left eye"], "zh": ["左眼"]},
    "Right Eye": {"en": ["right eye"], "zh": ["右眼"]},
    "Eye": {"en": ["eye", "eyes", "eyeball", "eyeballs"], "zh": ["眼", "眼睛", "眼球"]},
    "Left Ear": {"en": ["left ear"], "zh": ["左耳"]},
    "Right Ear": {"en": ["right ear"], "zh": ["右耳"]},
    "Ear": {"en": ["ear", "ears"], "zh": ["耳", "耳朵"]},
    "Left Temporal Lobe": {"en": ["left temporal lobe"], "zh": ["左颞叶"]},
    "Right Temporal Lobe": {"en": ["right temporal lobe"], "zh": ["右颞叶"]},
    "Temporal Lobe": {"en": ["temporal lobe", "temporal lobes"], "zh": ["颞叶"]},
    "Mandible": {"en": ["mandible", "mandibles"], "zh": ["下颌骨"]},
    "Parotid": {"en": ["parotid", "parotids", "parotid gland", "parotid glands"], "zh": ["腮腺"]},
    "Femoral Head": {"en": ["femoral head", "femoral heads"], "zh": ["股骨头"]},
    "Humerus Head": {"en": ["humerus head", "humeral head", "humerus heads"], "zh": ["肱骨头"]},
}

# Terms that may be named as options in a non-binary closed question, mapped to one concept in both languages.
CLOSED_OPTION_TERMS = {
    "Lung": {"en": ["lung", "lungs"], "zh": ["肺", "肺部", "肺脏"]},
    "Left Lung": {"en": ["left lung"], "zh": ["左肺"]},
    "Right Lung": {"en": ["right lung"], "zh": ["右肺"]},
    "Liver": {"en": ["liver"], "zh": ["肝脏", "肝"]},
    "Heart": {"en": ["heart"], "zh": ["心脏"]},
    "Kidney": {"en": ["kidney", "kidneys"], "zh": ["肾脏", "肾"]},
    "Left Kidney": {"en": ["left kidney"], "zh": ["左肾脏", "左肾", "左侧肾脏"]},
    "Right Kidney": {"en": ["right kidney"], "zh": ["右肾脏", "右肾", "右侧肾脏"]},
    "Spleen": {"en": ["spleen"], "zh": ["脾脏", "脾"]},
    "Stomach": {"en": ["stomach"], "zh": ["胃"]},
    "Colon": {"en": ["colon"], "zh": ["结肠"]},
    "Small Bowel": {"en": ["small bowel", "small intestine"], "zh": ["小肠"]},
    "Rectum": {"en": ["rectum"], "zh": ["直肠"]},
    "Bladder": {"en": ["bladder"], "zh": ["膀胱"]},
    "Brain": {"en": ["brain"], "zh": ["大脑", "脑"]},
    "Esophagus": {"en": ["esophagus"], "zh": ["食管", "食道"]},
    "Trachea": {"en": ["trachea"], "zh": ["气管"]},
    "Spinal Cord": {"en": ["spinal cord"], "zh": ["脊髓"]},
    "Transverse Plane": {"en": ["transverse plane", "transverse section", "transverse", "axial plane"],
                         "zh": ["横断面", "横截面", "轴状面"]},
    "Coronal Plane": {"en": ["coronal plane", "coronal section", "coronal"], "zh": ["冠状面"]},
    "Sagittal Plane": {"en": ["sagittal plane", "sagittal section", "sagittal"], "zh": ["矢状面"]},
    "CT": {"en": ["ct"], "zh": ["ct"]},
    "MRI": {"en": ["mri"], "zh": ["mri", "核磁共振"]},
    "X-Ray": {"en": ["x-ray", "xray"], "zh": ["x光", "x-ray"]},
    "T1": {"en": ["t1"], "zh": ["t1"]},
    "T2": {"en": ["t2"], "zh": ["t2"]},
}

# Affirmative/negative pairs of Chinese closed golds. Fixed after inspecting every CLOSED gold of SLAKE (the
# inventory this script saves). Each string is in exactly one pair, so an item's pair is the one that contains its
# own Chinese gold. 不健康 and 有异常 do not occur as SLAKE golds; they are study-written complements.
ZH_YES_NO_PAIRS = [
    ["是的", "不是"],
    ["是", "否"],
    ["包含", "不包含"],
    ["包括", "不包括"],
    ["有", "没有"],
    ["可以", "不可以"],
    ["存在", "不存在"],
    ["正常", "不正常"],
    ["健康", "不健康"],
    ["有异常", "无异常"],
]

# Question screen (pairing): extra terms merged per concept with QUESTION_ORGAN_TERMS. A pair whose two questions
# name different concept sets holds two different questions in one slot. Disease names that contain an organ in
# Chinese (心脏肥大, 肺不张) and sub-lobe lung names (左下肺) point to that organ, so that they do not create a false
# difference. Added 2026-11-09 after the check found different-question pairs in the main set, before any model run.
QUESTION_SCREEN_EXTRA_TERMS = {
    "Heart": {"en": ["cardiomegaly"], "zh": ["心脏肥大", "心脏扩大", "心脏增大"]},
    "Lung": {"en": ["atelectasis", "pneumonia"], "zh": ["肺不张", "肺炎"]},
    "Left Lung": {"en": ["lower left lung", "upper left lung"], "zh": ["左下肺", "左上肺"]},
    "Right Lung": {"en": ["lower right lung", "upper right lung"], "zh": ["右下肺", "右上肺"]},
    "Modality CT": {"en": ["ct"], "zh": ["ct"]},
    "Modality MRI": {"en": ["mri", "mr"], "zh": ["mri", "核磁共振", "磁共振"]},
    "Modality X-Ray": {"en": ["x-ray", "xray", "x ray"], "zh": ["x光", "x-ray", "x射线"]},
    "Plane transverse": {"en": ["transverse", "axial"], "zh": ["横断面", "横截面", "轴状面", "轴位"]},
    "Plane coronal": {"en": ["coronal"], "zh": ["冠状面"]},
    "Plane sagittal": {"en": ["sagittal"], "zh": ["矢状面"]},
    "Region chest": {"en": ["chest"], "zh": ["胸腔", "胸部"]},
    "Region abdomen": {"en": ["abdomen"], "zh": ["腹部", "腹腔"]},
    "Region neck": {"en": ["neck"], "zh": ["颈部"]},
    "Region pelvic cavity": {"en": ["pelvic cavity", "pelvis"], "zh": ["盆腔"]},
    "System circulatory": {"en": ["circulatory system"], "zh": ["循环系统"]},
    "System respiratory": {"en": ["respiratory system"], "zh": ["呼吸系统"]},
    "System nervous": {"en": ["nervous system"], "zh": ["神经系统"]},
    "System digestive": {"en": ["digestive system"], "zh": ["消化系统"]},
    "System lymphatic": {"en": ["lymphatic system"], "zh": ["淋巴系统"]},
    "System urinary": {"en": ["urinary system"], "zh": ["泌尿系统"]},
}

# Framing of yes/no questions: a pair whose two questions are framed oppositely (healthy vs abnormal) and whose
# golds have opposite polarity is a polarity flip (consistent); a pair whose framing and gold polarity disagree
# (opposite framing with the same gold, or the same framing with opposite golds) has contradictory golds.
QUESTION_FRAMING = {
    "en": {"negative": ["abnormal", "abnormality", "abnormalities", "unhealthy", "not healthy", "not normal"],
           "positive": ["healthy", "normal"]},
    "zh": {"negative": ["异常", "不健康", "不正常"], "positive": ["健康", "正常"]},
}

# Body regions: answers to 'which part of the body' (Position). Used to split the Position distractor pool and to
# reject a distractor equal to the image's own body region (its location field mapped below).
BODY_REGIONS = {
    "Chest": {"en": ["chest"], "zh": ["胸腔", "胸部"]},
    "Abdomen": {"en": ["abdomen"], "zh": ["腹部", "腹腔"]},
    "Brain": {"en": ["brain", "head"], "zh": ["大脑", "脑", "头部"]},
    "Neck": {"en": ["neck"], "zh": ["颈部"]},
    "Pelvic Cavity": {"en": ["pelvic cavity"], "zh": ["盆腔"]},
}
LOCATION_TO_BODY_REGION = {"Abdomen": "Abdomen", "Brain": "Brain", "Lung": "Chest", "Chest_lung": "Chest",
                           "Chest_heart": "Chest", "Neck": "Neck", "Pelvic Cavity": "Pelvic Cavity",
                           "Brain_Tissue": "Brain", "Brain_Face": "Brain", "Chest_mediastinal": "Chest"}

REVIEW_FILE = Path(__file__).resolve().parent / "question_pair_review.json"


def read_review(path: Path = REVIEW_FILE) -> dict:
    """The bilingual review of question pairs, checked for shape (item_id -> entry). Version 3: the ids added in
    version 3 are listed in 'entries_added_in_version_3'; every other entry dates from version 2."""
    doc = load_json(path)
    entries = doc.get("entries")
    if not isinstance(entries, list) or not entries:
        raise RuntimeError(f"{path}: 'entries' is not a non-empty list")
    out = {}
    for e in entries:
        missing = [k for k in ("item_id", "question_en", "question_zh", "verdict", "override_auto", "note")
                   if k not in e]
        if missing:
            raise RuntimeError(f"{path}: entry {e.get('item_id')!r} lacks {missing}")
        if e["verdict"] not in ("same", "different"):
            raise RuntimeError(f"{path}: entry {e['item_id']} has verdict {e['verdict']!r}")
        if e["override_auto"] and e["verdict"] != "same":
            raise RuntimeError(f"{path}: entry {e['item_id']} overrides the automatic screen but is not 'same'")
        if e["item_id"] in out:
            raise RuntimeError(f"{path}: entry {e['item_id']} appears twice")
        out[e["item_id"]] = {k: e[k] for k in ("question_en", "question_zh", "verdict", "override_auto", "note")}
    v3 = doc.get("entries_added_in_version_3")
    if not isinstance(v3, list):
        raise RuntimeError(f"{path}: 'entries_added_in_version_3' is not a list")
    unknown = sorted(set(v3) - set(out))
    if unknown or len(set(v3)) != len(v3):
        raise RuntimeError(f"{path}: entries_added_in_version_3 names unknown or repeated ids: {unknown[:10]}")
    if any(out[i]["override_auto"] for i in v3):
        raise RuntimeError(f"{path}: a version-3 entry sets override_auto (D10: a review never overrides the "
                           f"automatic screen)")
    added = {i: (3 if i in set(v3) else 2) for i in out}
    return {"reviewer": doc.get("reviewer", ""), "about": doc.get("_about", ""), "entries": out,
            "added_in_version": added}


# ---------------------------------------------------------------------------------------- version 3 (D1-D11)
DECISION_DATE = "2026-11-09"
DECISION_TIMING = "user decision, after the pairing counts were seen and before any model output"
# 2026-11-10 (D12-D14), still before any model output; the decision records of D1-D11 completed the same day
DECISION_DATE_2 = "2026-11-10"
ORCHESTRATOR_TIMING = "orchestrator decision, after the pairing counts were seen and before any model output"
ORCHESTRATOR_STATUS = "orchestrator decision"
# A why written when the decision records were completed (2026-11-10), for decisions whose reason was not recorded in
# the user's words: derived from the design documents and the decision's effect, and marked as such.
WHY_SOURCE_PREP = ("written 2026-11-10 by the prep module when the decision records were completed (SPEC section 2 "
                   "shape), from the design documents and the decision's effect; not the user's words")
# D12: the counts of the build the user decided on (pairing of config version 3 after the D10 merge and third review;
# pair_summary.json and summary.json of 2026-11-09). The gate-acceptance contract compares them with the gate's
# values, so the acceptance never carries over to a build with other counts; verify_outputs.py recounts them.
D12_GATE = "min_clean_closed_pairs"
D12_GATE_VALUES = {"count": 466, "count_buildable": 454, "count_strict_image_subset": 371, "threshold": 500}
D12_COUNTS = {"main_set_answerable_items": 1866, "main_set_answerable_items_strict_image": 1124,
              "J_kept_images": 303, "J_images_with_a_main_set_item": 302}
# D13 / D14: the masked twins of that build (summary.json unanswerable; verify_outputs.py recounts them)
D13_COUNTS = {"n_U_main_set": 20, "J_U_main_set": 15, "n_silhouette_cue": 17}
D13_PLANNED_N_U = 500                                # design_v1.tex: "About 500 items are planned"; n_U = 500
D14_COUNTS = {"masked_twins": 38, "main_set": 20, "silhouette_cue": 17, "out_of_main_set_twin_flagged": 1}

# Version 4 (2026-11-11): D15 and D16, decided after the first Qwen3-VL-8B stateless check (runner 1.4.0, Kaggle GPU
# T4 x2, bundle b281a4c136acdf33) from its letter masses only, before any pilot or main run and before any correctness,
# accuracy or confidence-versus-correctness quantity was computed. Its output is kept, superseded, in SUPERSEDED_CHECK.
DECISION_DATE_3 = "2026-11-11"
DECISION_TIMING_3 = ("user decision, after the first Qwen3-VL-8B stateless check (runner 1.4.0) and decided from its "
                     "letter masses only, before any pilot, main or fp16_control run and before any correctness, "
                     "accuracy or confidence-versus-correctness quantity was computed")
# D15 was decided from part 2's renormalised letter probabilities (shared vs separate calls), the model's own choices
# and the separate Chinese top probabilities, beside the letter masses; none of them is a correctness quantity
DECISION_TIMING_3_D15 = ("user decision, after the first Qwen3-VL-8B stateless check (runner 1.4.0) and decided from its "
                         "part-2 renormalised letter probabilities, the model's own choices and its letter masses only, "
                         "before any pilot, main or fp16_control run and before any correctness, accuracy or "
                         "confidence-versus-correctness quantity was computed")
SUPERSEDED_CHECK = "results/phase5/checks/superseded/qwen3_vl_8b_stateless_check_runner1.4.0_before_D16/"
# D16: the line and its source (verified verbatim on 2026-11-11); the kaggle runner holds the same line
# (code/kaggle/vqa_runner/constants.py INSTRUCTION_LINE) and raises when the two differ
INSTRUCTION_LINE = "Answer with the option's letter from the given choices directly."
INSTRUCTION_LINE_SOURCE = ("LLaVA-1.5 evaluation code, github.com/haotian-liu/LLaVA llava/eval/model_vqa_mmbench.py "
                           "lines 95-99 (single_pred_prompt, English branch; LLaVA appends it as qs + '\\n' + line "
                           "after the options), at commit ce1aa08d129bd7df931a7067bcb79cf3cb3a1af5 (2023-10-11, "
                           "'Release evaluation scripts.'; lines 95-99 the same at "
                           "0a16dea493ac62083c6c2d875de2398391f0f4a3, 2024-01-31, the latest commit touching the file); "
                           "verified verbatim on 2026-11-11")
# the design text D15 and D16 deviate from (deviation_from, as D12 and D13)
D15_DEVIATION_FROM = ("design_v1.tex (Reproducibility): 'a check confirms that the same question asked in two separate "
                      "calls gives the same output, and that asking two questions in one context changes the output' "
                      "and docs/AGENT_BRIEF.md T3 ('deliberately ask two different questions in one context and show "
                      "the output differs'), which the kaggle module made a stop rule before D15 (code/config/models.json "
                      "stateless_check: part 2 must move a renormalised letter probability by more than 1e-3 in at "
                      "least half of the 20 items). paper.tex Section IV states only the first half (two separate "
                      "calls give the same output), which part 1 still decides")
D16_DEVIATION_FROM = ("design_v1.tex and paper.tex Section IV, Prompt and readout: 'The prompt holds the image, the "
                      "question, the four lettered options and the cue Answer:' (it now also holds the instruction "
                      "line); design_v1.tex and paper.tex Section IV, Reproducibility: the configuration file records "
                      "the verbatim prompts and 'is never changed after a result is seen' (the verbatim prompt changed, "
                      "config version 4, after the letter masses of an instrument check were seen, before any pilot, "
                      "main or fp16_control run)")
INSTRUCTION_LINE_POSITION = ("its own line after the option D line: the user turn's text ends '...\\nD) <option D>\\n"
                             "<instruction line>' ('\\n' + line), before the assistant cue 'Answer:'")
D15_OBSERVED = {"model_key": "qwen3_vl_8b", "runner_version": "1.4.0", "items": 20,
                "part1_identical_pairs": 40, "part1_pairs": 40, "part1_max_abs_diff": 0.0,
                "part2_n_changed": 9, "part2_share_changed": 0.45, "part2_n_moved_toward_en": 20,
                "part2_n_shared_choice_equals_en": 20, "part2_n_choice_changed": 1,
                "part2_choice_changed_item": "slake_xmlab48_2", "part2_n_unchanged": 11,
                "part2_unchanged_min_separate_zh_top_p": 0.99962, "cross_gpu_max_abs_diff": 0.0,
                "part3_spelling": "passed"}
D16_OBSERVED = {"model_key": "qwen3_vl_8b", "runner_version": "1.4.0", "items_per_condition": 20,
                "en_en_letter_mass_mean": 0.529, "en_en_letter_mass_median": 0.575, "en_en_letter_mass_min": 0.057,
                "en_en_items_outside_above_0_30": 14, "en_en_share_outside_above_0_30": 0.70,
                "zh_zh_letter_mass_mean": 0.920, "zh_zh_letter_mass_median": 0.985, "zh_zh_letter_mass_min": 0.583,
                "zh_zh_items_outside_above_0_30": 2, "zh_zh_share_outside_above_0_30": 0.10,
                "main_run_share_limit": 0.10}

# D17 (2026-11-11, user decision, option A): the medgemma_4b pilot on bundle 72209f075bf34e36 (runner 1.5.0) failed the
# pilot decline-rate gate; the failure is accepted as a reported deviation, as D12 accepted the failed pairing gate.
# The values are those of results/phase5/runs/medgemma_4b_pilot/summary.json (never edited; its sha256 below): the
# kaggle runner and make_bundle.py accept the gate only while a pilot summary has exactly these values and this sha256
# (code/kaggle/vqa_runner/gates.py pilot_gate_acceptance). No pre-registered value, prompt or item rule changes, so
# config_version stays 4, as D12-D14 kept version 3. The record is appended after model results (the two pilots)
# exist, which main() allows only through --append-decision D17 (append_only_problems, pilot_results_only).
DECISION_DATE_D17 = "2026-11-11"
DECISION_TIMING_D17 = ("user decision after the medgemma_4b pilot on bundle 72209f075bf34e36 (runner 1.5.0) and before "
                       "any main, fp16_control or added run")
D17_GATE = "pilot_decline_rate:medgemma_4b"
D17_GATE_VALUES = {"model_key": "medgemma_4b", "decline_rate": 0.02631578947368421, "rows": 76, "n_declined": 2,
                   "range": [0.2, 0.95],
                   "summary_sha256": "c644e0704123306c82761623eabf6eac2852928f2dff50f109383c6750fe6749",
                   "bundle_content_id": "72209f075bf34e36",
                   "item_files_sha256": {"eval_items.csv": ("89fb0c7ebaf7b7ab7ecbd9fe07dce43c6f484565946bc7850d0d3a76d"
                                                            "d24f2ee")}}
D17_SUMMARY = "results/phase5/runs/medgemma_4b_pilot/summary.json"
D17_FAILURE = ("pilot: decline rate 0.0263 (EN_EN and ZH_ZH pooled, 76 rows) outside [0.2, 0.95]: the study stops "
               "(design_v1.tex, Unanswerable items)")
# the other pilot (D5), for context only: it passed its gate on the same bundle, items and prompt
D17_OTHER_PILOT = {"model_key": "qwen3_vl_8b", "decline_rate": 0.6052631578947368, "rows": 76, "n_declined": 46,
                   "gate_status": "passed", "summary": "results/phase5/runs/qwen3_vl_8b_pilot/summary.json",
                   "summary_sha256": "eb13ef4317cb89f959eb7af10bfbffad05032e59d364b7dc4d630483bfa43eaa"}
D17_DEVIATION_FROM = ("results/merge/design_v1.tex lines 165-166 and paper.tex Section IV, Unanswerable items: 'A pilot "
                      "of two models must find decline rates between 0.20 and 0.95, or the study stops.' (paper.tex: "
                      "'a pilot on two models'); docs/AGENT_BRIEF.md T2 step 5, lines 917-919: 'raise if the "
                      "abstention rate on the unanswerable items falls below `min_pilot_abstention` (e.g. 0.20) or "
                      "rises above 0.95 for either model' (lines 920-921 add that 97% answered confidently is a broken "
                      "instrument); the "
                      "kaggle runner applies the rule per model (code/kaggle/ics500_runner/checks.py), so the medgemma_4b "
                      "pilot stops the study under the plan")

# D2: unanswerable twins whose question asks where the masked organ is, how big or what shape it is, or compares its
# size: the black mask keeps the organ's outline, which can still answer them. English: regular expressions on the
# lower-cased question; Chinese: regular expressions on the question. A match in either language flags the twin.
SILHOUETTE_CUE = {
    "en": [r"\bwhere\b", r"\bposition(ed|s)?\b", r"\blocat(e|ed|ion)\b", r"\bwhich side\b", r"\b(left|right) side\b",
           r"\bleft or right\b", r"\bsize\b", r"\b(bigger|biggest|larger|largest|smaller|smallest)\b", r"\bshape\b"],
    "zh": [r"哪里", r"在哪", r"位置", r"位于", r"部位", r"哪侧", r"哪一侧", r"哪边", r"哪一边", r"左侧还是右侧", r"大小",
           r"形状", r"更大", r"更小", r"较大", r"较小", r"最大", r"最小", r"体积"],
}
# D2: a masked twin whose mask would cover a reference organ instead of the structure the question asks about is
# excluded and listed: (a) the gold names an organ whose legend values are not all inside the masked organs' values
# (e.g. 'organ on the left of the right kidney' -> Liver), or (b) the question asks for the organ next to a named
# organ (relational patterns; one such question exists in SLAKE, slake_xmlab19_14).
REFERENCE_ORGAN_PATTERNS = {
    "en": [r"\b(organ|organs|structure|tissue) (on|to|at) the (left|right|top|bottom) of the\b",
           r"\b(organ|organs|structure|tissue) (next to|adjacent to|beside|above|below|near)\b"],
    "zh": [r"(左边|右边|左侧|右侧|旁边|上方|下方|附近)的(器官|组织|结构)"],
}

# D3, D4, D5, D9: the kaggle module's values (code/config/models.json), confirmed by the user; cross-checked below.
INPUT_LIMITS_CONFIRMED = {"max_image_pixels": 1048576,
                          "max_input_tokens": {"qwen3_vl_8b": 16384, "internvl3_8b": 16384, "llava_next_7b": 16384,
                                               "medgemma_4b": 16384, "llava_med_7b": 16384}}
MEDGEMMA_PRECISION_CONFIRMED = {"model_key": "medgemma_4b", "nf4_bnb_4bit_compute_dtype": "float32",
                                "nf4_non_quantised_dtype": "float32", "control_run_mode": "fp16_control",
                                "control_precision": "bf16", "control_dtype": "bfloat16"}
PILOT_MODELS_CONFIRMED = ["qwen3_vl_8b", "medgemma_4b"]
REPRO_CONFIRMED = {
    "model_key": "qwen3_vl_8b",
    "published_accuracy": 0.786,
    "n_questions": 355,
    "subset": "SLAKE-EN test split, closed-ended (yes/no) questions",
    "tolerance_points": 3.0,
    "study": ("Byun et al. 2026, arXiv:2604.02543v2, \"Overconfidence and Calibration in Medical VQA: Empirical "
              "Findings and Hallucination-Aware Mitigation\""),
    "source_verbatim": ("Table 12, caption \"Effect of model scale on accuracy, confidence, and calibration "
                        "(sampling-based confidence) on SLAKE-EN\", row \"Closed | Qwen3-VL-8B | 0.786 | 0.984 | "
                        "0.198 | 0.206 | 0.198 | 0.560\""),
    "verified": "verified verbatim against the paper on 2026-11-09 (user decision D9)",
}


# D10: the second, blind question review and its merge with the first pass (merge_question_review.py)
SECOND_REVIEW_REVIEWER = ("two independent model reviews (first pass during the build, second blind), no human "
                          "reader; for the repeated-template combinations, which had no first-pass review, the two "
                          "reviews are the blind second review and a blind third review by another independent agent")
SECOND_REVIEW_FILES = {"blind": "results/phase5/prep/pairing/question_pairs_blind.csv",
                       "key": "results/phase5/prep/pairing/question_pairs_blind_key.csv",
                       "second": "results/phase5/prep/pairing/question_pair_review_second.csv",
                       "third_blind": "results/phase5/prep/pairing/question_pairs_blind_templates.csv",
                       "third": "results/phase5/prep/pairing/question_pair_review_third.csv",
                       "merged": "results/phase5/prep/pairing/question_pair_review_merged.csv"}
THIRD_REVIEW_PROVENANCE = "results/phase5/prep/pairing/third_review_provenance.json"
# The third review (2026-11-09, before any model output): the counts it was added for, counted with code on the build
# before it (data/slake/derived/pairs.csv of the merge with the second review only, sha256 below; 1,346 pairs of the
# kept images use the 44 combinations, 1,341 of them listed in the blind key, 5 already excluded as
# answer_type_mismatch). The merge summary recounts the clean pairs of these combinations (third_review).
THIRD_REVIEW_REASON_COUNTS = {"combinations": 44, "pairs_listed_in_blind_key": 1341, "pairs_using_them": 1346,
                              "clean_pairs_before": 1235, "clean_natively_closed_pairs_before": 379,
                              "counted_on": "data/slake/derived/pairs.csv of the build before the third review, "
                                            "sha256 2739007007c8cb245589385f92ed230dd31979f1e6d545fa90060057b4bd3ac5"}


def second_review_block(paths: Paths) -> dict:
    """question_screen.second_review: the D10 merge, with the four review files pinned by sha256 (pair_slake.py
    refuses files that differ). Raises if a file is missing: run merge_question_review.py first."""
    missing = [rel for rel in SECOND_REVIEW_FILES.values() if not (paths.root / rel).exists()]
    if missing:
        raise RuntimeError(f"question-review files missing: {missing}; the merged table is written by "
                           f"code/prep/merge_question_review.py")
    return {
        "merged": True,
        "decision": "D10 (user_decisions)",
        "date": DECISION_DATE,
        "timing": "merged after the second review was written and before any model output",
        "second_reviewer": ("an independent agent (Claude, a separate session from the first pass), blind: it read "
                            "only question_pairs_blind.csv (image, slot, content type, both questions, both golds; "
                            "no first-pass verdict, no screen result, no key, rows in seeded random order) and wrote "
                            "question_pair_review_second.csv (review_id, verdict, reason; every row with a reason); "
                            "no human reader"),
        "third_reviewer": ("an independent agent that is neither the first-pass nor the second reviewer: a separate "
                           "Claude session (claude -p) started for this review only, with no tools, no MCP servers and "
                           "a replaced system prompt, blind: it saw only the instructions and the 44 rows of "
                           "question_pairs_blind_templates.csv (the template-sample rows of the blind file, same "
                           "columns and order; no verdict, no key, no screen result) and gave a verdict and a reason "
                           "for each, copied verbatim into question_pair_review_third.csv; prompt, model and session "
                           f"in {THIRD_REVIEW_PROVENANCE}; no human reader"),
        "third_review_reason": ("D10 counts a combination as the same question only if BOTH model reviews say same. "
                                "The repeated-template combinations had been accepted by the repetition rule (seen "
                                "at least min_template_count times in the strict images) without a first-pass review, "
                                "so after the second review their 'same question' status rested on one model review "
                                "plus the repetition rule (and the second review judged one of them different). The "
                                "third review gives every template combination a second model review"),
        "third_review_counts_before": dict(THIRD_REVIEW_REASON_COUNTS),
        "third_review_provenance": THIRD_REVIEW_PROVENANCE,
        "verdict_scale": {"same": "the two questions ask the same thing",
                          "same_flipped": "the same question asked with the opposite framing (e.g. healthy / "
                                          "abnormal); counts as same, and must agree with the framing rule",
                          "different": "the slot holds two different questions"},
        "merge_rule": ("reviewed combinations (kind singleton or repeated_outside_strict_images in the key): a pair is "
                       "the same question only if its first-pass verdict is 'same' AND the second verdict of its "
                       "combination is 'same' or 'same_flipped'; both 'different' -> different; one same and one "
                       "different -> review_disagreement; both exclude the pair as question_mismatch. Template-sample "
                       "combinations (no first-pass verdict): the second verdict and the third, blind verdict of the "
                       "combination; both 'same' or 'same_flipped' -> same question; both 'different' -> "
                       "template_different; one same and one different -> review_disagreement; in both exclusion "
                       "cases every pair of the kept images using that combination is excluded as question_mismatch. "
                       "'same_flipped' (from either review) must agree with the framing rule (yes/no in both "
                       "languages and opposite "
                       "framing terms in the two questions, so flag_polarity or contradictory_gold applies); "
                       "otherwise same_flipped_framing_disagrees: reported and kept out of the main set "
                       "(flag_review_framing). An automatic screen hit excludes whatever both reviews say."),
        "code": "code/prep/review_merge.py (rule), code/prep/merge_question_review.py (step), pair_slake.py (use)",
        "files": dict(SECOND_REVIEW_FILES),
        "sha256": {k: sha256_file(paths.root / rel) for k, rel in SECOND_REVIEW_FILES.items()},
        "summary_file": "results/phase5/prep/pairing/question_review_merge_summary.json",
    }


def check_against_models_json(path: Path) -> dict:
    """D3/D4/D5/D9: the confirmed values must equal what the kaggle module wrote in models.json (read only)."""
    if not path.exists():
        raise RuntimeError(f"{path} not found: the confirmed values of D3, D4 and D9 are cross-checked against it")
    m = load_json(path)
    bad = []
    il = m["input_limits"]
    if il["max_image_pixels"] != INPUT_LIMITS_CONFIRMED["max_image_pixels"]:
        bad.append(("input_limits.max_image_pixels", il["max_image_pixels"]))
    for k, v in INPUT_LIMITS_CONFIRMED["max_input_tokens"].items():
        if il["max_input_tokens"].get(k) != v:
            bad.append((f"input_limits.max_input_tokens.{k}", il["max_input_tokens"].get(k)))
    nf4 = m["quantisation"]["nf4"]["per_model"].get("medgemma_4b", {})
    if nf4.get("bnb_4bit_compute_dtype") != MEDGEMMA_PRECISION_CONFIRMED["nf4_bnb_4bit_compute_dtype"] or \
            nf4.get("non_quantised_dtype") != MEDGEMMA_PRECISION_CONFIRMED["nf4_non_quantised_dtype"]:
        bad.append(("quantisation.nf4.per_model.medgemma_4b", nf4))
    rt = m["runtime"]
    if rt["fp16_control_model_key"] != "medgemma_4b" or rt["fp16_control_precision"] != "bf16":
        bad.append(("runtime.fp16_control_*", (rt["fp16_control_model_key"], rt["fp16_control_precision"])))
    if m["quantisation"]["bf16"]["dtype"] != "bfloat16":
        bad.append(("quantisation.bf16.dtype", m["quantisation"]["bf16"]["dtype"]))
    rep = m["repro"]
    for k, want in (("model_key", REPRO_CONFIRMED["model_key"]),
                    ("published_accuracy", REPRO_CONFIRMED["published_accuracy"]),
                    ("tolerance_pts", REPRO_CONFIRMED["tolerance_points"])):
        if rep.get(k) != want:
            bad.append((f"repro.{k}", rep.get(k)))
    if rep.get("subset", {}).get("expected_n") != REPRO_CONFIRMED["n_questions"]:
        bad.append(("repro.subset.expected_n", rep.get("subset", {}).get("expected_n")))
    for key in PILOT_MODELS_CONFIRMED:
        if key not in m["models"]:
            bad.append(("models", f"pilot model {key} missing"))
    if bad:
        raise RuntimeError(f"the user-confirmed values differ from code/config/models.json: {bad}")
    for name, block, key in (("input_limits", il, "why"), ("repro", rep, "status_note")):
        if not isinstance(block.get(key), str) or not block[key].strip():
            raise RuntimeError(f"code/config/models.json {name}.{key} is missing or empty; the decision record quotes "
                               f"it as the reason (got {block.get(key)!r})")
    return {"input_limits_status_in_models_json": il.get("status"), "repro_status_in_models_json": rep.get("status"),
            "input_limits_why": il["why"], "repro_status_note": rep["status_note"]}


DECISION_KEYS = ("id", "date", "status", "timing", "what", "why", "values")    # SPEC section 2 shape


def user_decisions(models_status: dict) -> list:
    """D1-D17 as recorded in study_config.json, each with the SPEC section 2 shape {id, date, status, timing, what,
    why, values} (plus topic and other record keys); the values are the ones the code applies. D5 and D7 also keep
    their values at the top level (pilot_models, failure_scope), which the kaggle runner reads. Raises if a record
    lacks a key of the shape or repeats an id."""
    decs = _decision_records(models_status)
    bad = [(d.get("id"), [k for k in DECISION_KEYS if k not in d or d[k] in (None, "")]) for d in decs]
    bad = [b for b in bad if b[1]]
    ids = [d["id"] for d in decs]
    if bad or len(set(ids)) != len(ids):
        raise RuntimeError(f"user decision records lack keys of the SPEC section 2 shape {bad} or repeat an id {ids}")
    if any(not isinstance(d["values"], dict) for d in decs):
        raise RuntimeError(f"user decision values must be objects: {[(d['id'], type(d['values']).__name__) for d in decs]}")
    return decs


def _decision_records(models_status: dict) -> list:
    base = {"date": DECISION_DATE, "status": "user decision", "timing": DECISION_TIMING}
    base2 = {"date": DECISION_DATE_2, "status": ACCEPTING_STATUS, "timing": DECISION_TIMING}
    base3 = {"date": DECISION_DATE_3, "status": ACCEPTING_STATUS, "timing": DECISION_TIMING_3}
    return [
        {**base, "id": "D1", "topic": "SLAKE pairing (option A)",
         "what": ("an image enters if both languages have the same number of questions and the same content_type "
                  "sequence; answer_type is checked per position pair: a pair whose English and Chinese answer_type "
                  "differ is excluded (answer_type_mismatch, listed in results/phase5/prep/pairing/"
                  "answer_type_mismatches.csv) and the other pairs of the image stay; column strict_image (pairs.csv, "
                  "eval_items.csv) marks images that pass the original image-level rule; the analysis repeats the "
                  "primary tests on strict_image = True as a sensitivity analysis; every other filter and gate is "
                  "unchanged (500 clean natively closed pairs)"),
         "deviation_from": "design_v1.tex: 'the same sequences of question type and answer type'",
         "why": ("the planning estimate (about 280 images) checked only question types, and SLAKE's Chinese "
                 "answer_type labels disagree with the English ones for the same question (e.g. 'Which organ is "
                 "abnormal, heart or lung?' CLOSED vs '图中哪个器官是不正常的?' OPEN); the strict rule kept 139 "
                 "images and 373 clean natively closed pairs, below the gate of 500"),
         "values": {"image_rule": "equal question counts and the same content_type sequence",
                    "pair_level_exclusion": "answer_type_mismatch",
                    "sensitivity_column": "strict_image",
                    "config_keys": ["pairing_rule"]},
         "applied_in": "code/prep/pair_slake.py (pairing_rule)"},
        {**base, "id": "D2", "topic": "masked items: silhouette cue and reference organ",
         "what": ("an unanswerable twin whose question (English or Chinese) asks about the masked organ's position, "
                  "location or side, its size or shape, or compares its size with another organ gets "
                  "silhouette_cue = True and in_main_set = False (a separate reported subset); a masked twin whose "
                  "mask covers a reference organ instead of the organ the question asks about is excluded and listed "
                  "(results/phase5/prep/items/reference_organ_excluded.csv)"),
         "why": "the black mask keeps the organ's outline, which can still answer such questions",
         "values": {"silhouette_cue_twins_in_main_set": False,
                    "reference_organ_twins": "not built; listed",
                    "config_keys": ["silhouette_cue", "reference_organ"]},
         "applied_in": "code/prep/build_items.py (silhouette_cue, reference_organ)"},
        {**base, "id": "D3", "topic": "input limits", "status": "confirmed by user decision",
         "what": "1,048,576-pixel cap per image and a 16,384-token ceiling, as the kaggle module proposed",
         "why": ("the kaggle module's reason, confirmed by the user (code/config/models.json input_limits.why): "
                 + models_status["input_limits_why"]),
         "values": INPUT_LIMITS_CONFIRMED,
         "source": "code/config/models.json input_limits (kaggle module), values kept exactly (cross-checked)",
         "models_json_status_field": models_status["input_limits_status_in_models_json"],
         "models_json_status_field_note": ("code/config/models.json input_limits.status, re-read by write_config.py "
                                           "each time this file is written; verify_outputs.py checks that it still "
                                           "equals models.json")},
        {**base, "id": "D4", "topic": "MedGemma-4B precision", "status": "confirmed by user decision",
         "what": ("NF4 with float32 compute; the 16-bit control runs in bfloat16 (run mode fp16_control, precision "
                  "bf16)"),
         "why": "Gemma models overflow in float16 on a T4 (activations above the float16 maximum)",
         "values": MEDGEMMA_PRECISION_CONFIRMED,
         "source": "code/config/models.json quantisation.nf4.per_model.medgemma_4b, quantisation.bf16, runtime"},
        {**base, "id": "D5", "topic": "pilot models", "status": "confirmed by user decision",
         "what": ("the pilot of two models (decline rate of the unanswerable items in EN_EN and ZH_ZH, design_v1.tex) "
                  "runs on Qwen3-VL-8B (qwen3_vl_8b) and MedGemma-4B (medgemma_4b); the gate evidence before a main "
                  "run counts only complete, passed pilots of exactly these two models"),
         "why": ("design_v1.tex asks for a pilot of two models without naming them, and the runner needs them named "
                 "before any pilot runs; the user chose one general model (Qwen3-VL-8B) and one medical model "
                 "(MedGemma-4B) of the five"),
         "why_source": WHY_SOURCE_PREP,
         "values": {"pilot_models": PILOT_MODELS_CONFIRMED},
         "pilot_models": PILOT_MODELS_CONFIRMED,
         "top_level_keys_note": ("pilot_models is kept at the top level of this record as well as under values: the "
                                 "kaggle runner (code/kaggle/ics500_runner/configs.py) reads D5's top-level "
                                 "pilot_models")},
        {**base, "id": "D6", "topic": "Chinese list separators", "status": "accepted deviation (user decision)",
         "what": "',' and '，' are Chinese list separators besides 、 and 和 (list_separators)",
         "why": ("with the AGENT_BRIEF T1 set (、 和 only) every list-valued pair of the type-matched images was "
                 "classed English-list / Chinese-single in the exploration; the Chinese golds use the ASCII comma "
                 "579 times and the full-width comma 7 times against 、 20 times (list_separators_note)"),
         "values": {"zh_list_separators_added": [",", "，"],
                    "config_keys": ["list_separators", "list_separators_agent_brief_t1", "list_separators_note"]},
         "deviation_from": "AGENT_BRIEF T1 (、 和 only)"},
        {**base, "id": "D7", "topic": "added datasets: gate failures", "status": "confirmed by user decision",
         "what": "a model's gate failure on one added dataset drops only that model x dataset",
         "why": ("design_v1.tex fixes the gates but not what a failure confined to one added dataset does; the "
                 "hypotheses are tested on the paired SLAKE items and the added datasets are used only in a secondary "
                 "analysis (rq_hypotheses_v1.tex), so such a failure leaves out that model x dataset instead of "
                 "stopping the model's SLAKE results and other datasets; any SLAKE, skip-test or pilot failure still "
                 "stops the run"),
         "why_source": WHY_SOURCE_PREP,
         "values": {"failure_scope": "model x dataset"},
         "failure_scope": "model x dataset",
         "top_level_keys_note": ("failure_scope is kept at the top level of this record as well as under values: the "
                                 "kaggle runner (code/kaggle/ics500_runner/configs.py) reads D7's top-level "
                                 "failure_scope")},
        {**base, "id": "D8", "topic": "DermaVQA", "status": "user decision; applied by the added-datasets module",
         "what": ("unflagged_majority_fallback off (the 18 cases without a flagged response stay excluded); case "
                  "ENC00967 excluded and listed (its gold option is 'Agreed.')"),
         "why": ("the gold rule fixed before the build (only responses the dataset flags as the most frequent answer "
                 "give the correct option) stands; ENC00967's flagged responses are all agreement-only replies, so "
                 "its correct option would be 'Agreed.', not a diagnosis (code/added/added_config.json dermavqa)"),
         "values": {"unflagged_majority_fallback": False, "excluded_cases": ["ENC00967"],
                    "config": "code/added/added_config.json dermavqa"},
         "applied_in": "code/added (not this config)"},
        {**base, "id": "D9", "topic": "reproduction check", "status": "confirmed by user decision",
         "what": ("the reproduction gate compares Qwen3-VL-8B's SLAKE-EN closed (yes/no) accuracy on the 355 test "
                  "yes/no questions with the published 0.786; a difference of more than 3.0 points means no main run"),
         "why": ("design_v1.tex requires a reproduction check against a published figure; the kaggle module's record "
                 "of the source, verified verbatim and confirmed by the user (code/config/models.json "
                 "repro.status_note): " + models_status["repro_status_note"]),
         "values": REPRO_CONFIRMED,
         "source": "code/config/models.json repro (kaggle module), values kept exactly (cross-checked)",
         "models_json_status_field": models_status["repro_status_in_models_json"],
         "models_json_status_field_note": ("code/config/models.json repro.status, re-read by write_config.py each "
                                           "time this file is written; verify_outputs.py checks that it still equals "
                                           "models.json")},
        {**base, "id": "D10", "topic": "Chinese checks without a human reader",
         "what": ("every question-pair verdict gets a blind second review by an independent agent; a question "
                  "combination counts as the same question only if both reviews say same and no automatic screen "
                  "hit; any disagreement excludes it as question_mismatch (reason review_disagreement); "
                  "WoundcareVQA Chinese labels get a second independent review (added-datasets module)"),
         "why": ("no human bilingual reader is available, so two independent model reviews replace the human check "
                 "(config_changes, version 3, D10 completed)"),
         "values": {"model_reviews_needed_for_same_question": 2, "automatic_screen_hit_overridable": False,
                    "human_reader": False, "config_keys": ["question_screen"]},
         "applied_here": ("version 3 of this config: an automatic screen hit can no longer be overridden by a "
                          "review (question_screen.review_can_override_automatic_screen = false); the first-pass "
                          "verdicts are in the review; the blind file for the second review is "
                          "results/phase5/prep/pairing/question_pairs_blind.csv; the second verdicts "
                          "(question_pair_review_second.csv) are merged with the first pass by "
                          "code/prep/merge_question_review.py into question_pair_review_merged.csv, which "
                          "pair_slake.py reads (question_screen.second_review, files pinned by sha256). The "
                          "repeated-template combinations (accepted by the repetition rule, never given a first-pass "
                          "review) get a third, blind review by another independent agent "
                          "(question_pairs_blind_templates.csv -> question_pair_review_third.csv), so that for them "
                          "too 'same question' needs two model reviews that both say same"),
         "third_review": {
             "what": ("a blind third review of the 44 template-sample combinations by an independent agent that is "
                      "neither the first-pass nor the second reviewer; for these combinations the second and the "
                      "third review are the two reviews D10 asks for (both same -> same question; both different -> "
                      "template_different; one same and one different -> review_disagreement; an exclusion covers "
                      "every pair using the combination)"),
             "why": ("the template combinations had no first-pass review: their 'same question' status rested on "
                     "one model review plus the repetition rule, which D10's wording does not allow, and the second "
                     "review had judged one template combination different, so repetition alone is no proof"),
             "when": "2026-11-09, after the blind second review and before any model output",
             "counts_before": dict(THIRD_REVIEW_REASON_COUNTS),
             "not_a_change_of": ("the D10 rule itself or any other filter or gate; it completes D10 for the "
                                 "combinations the first pass never reviewed"),
         },
         "reviewer_record": SECOND_REVIEW_REVIEWER,
         "merged": "2026-11-09, before any model output",
         "applied_in": ("code/prep/review_merge.py, merge_question_review.py, pair_slake.py; WoundcareVQA in "
                        "code/added")},
        {**base, "id": "D11", "topic": "is_list disagreement",
         "what": ("a pair whose English and Chinese golds disagree on being a list is excluded at pair level "
                  "(is_list_mismatch, listed) instead of stopping the build; the gate entry reports the count; the "
                  "literal-T1-separator listing is kept for transparency"),
         "why": ("AGENT_BRIEF T1 stops the whole build on any is_list disagreement, although a disagreement concerns "
                 "one pair; excluding and listing that pair keeps the other pairs, like the other pair-level "
                 "exclusions"),
         "why_source": WHY_SOURCE_PREP,
         "values": {"pair_level_exclusion": "is_list_mismatch", "config_keys": ["is_list_mismatch_rule"]},
         "deviation_from": "AGENT_BRIEF T1 (raise on any is_list disagreement)",
         "applied_in": "code/prep/pair_slake.py (is_list_mismatch_rule)"},
        {**base2, "id": "D12", "topic": "failed gate min_clean_closed_pairs accepted",
         "what": ("the pairing gate min_clean_closed_pairs failed: 466 clean natively closed pairs (454 of them "
                  "buildable into main-set items; strict_image subset 371) against the pre-registered threshold of "
                  "500, which stays unchanged. The user accepts continuing: the gate keeps status 'failed' and its "
                  "values everywhere (pair_summary.json, summary.json, construction_manual.md, bundle "
                  "GATE_DECISIONS.txt) and gains accepted_by D12; under the gate-acceptance contract "
                  "(gate_acceptance) the build counts as normal; the primary test H1b uses all main-set answerable "
                  "items (1,866); the strict_image subset is reported as a sensitivity analysis; the power is "
                  "recomputed for the real n and J; the study is reported as deviating from the design"),
         "why": ("the threshold of 500 came from a planning estimate; the primary test H1b uses all 1,866 main-set "
                 "answerable items, not only the natively closed pairs; the strict_image subset is reported as a "
                 "sensitivity analysis; the power is recomputed for the real n and J"),
         "deviation_from": ("design_v1.tex: 'the study stops if fewer than 500 clean pairs of natively closed items "
                            "remain'"),
         "values": {"accepts_failed_gate": D12_GATE,
                    "gate_values_at_decision": dict(D12_GATE_VALUES),
                    "gate_values_note": ("count = clean natively closed pairs (pair_slake.py); count_buildable = those "
                                         "built into main-set items, answer_type CLOSED (build_items.py; the other 12 "
                                         "are unconstructible and listed); count_strict_image_subset = the count on "
                                         "the strict images; threshold = min_clean_closed_pairs, unchanged. The "
                                         "acceptance holds only while the gate's values equal these"),
                    "counts_at_decision": dict(D12_COUNTS),
                    "threshold_changed": False},
         "applied_in": ("code/prep/common.py (evaluate_failed_gates), pair_slake.py, build_items.py, "
                        "verify_outputs.py (independent check); code/kaggle/make_bundle.py and the runner read the "
                        "contract (kaggle module); the analysis reports it")},
        {**base2, "id": "D13", "topic": "H3 descriptive only",
         "what": ("H3 (declines on the unanswerable items, EN_EN vs ZH_ZH) is DESCRIPTIVE only: its measures are "
                  "reported with 95% whole-image bootstrap intervals (the study's seed and bootstrap_resamples, the "
                  "same draws as every other measure) for the main-set masked items and, separately, for the "
                  "silhouette_cue subset; no hypothesis verdict, no p-value used for a decision, H3 in no Holm family; "
                  "the report gives the minimum detectable effect at the real n_U and J to show why. The masked set "
                  "may be extended later (for example from the X-ray colour masks) only by a new decision recorded "
                  "BEFORE any SLAKE main-run output is inspected, and such items would be a separate run"),
         "why": ("n_U = 20 main-set masked items on 15 images is far below the planned ~500 (design_v1.tex: n_U = 500); "
                 "the minimum detectable effect that the analysis reports at the real n_U and J shows the "
                 "consequence"),
         "deviation_from": ("design_v1.tex / rq_hypotheses_v1.tex: H3 tested on the decline-rate difference with an "
                            "image bootstrap and Holm over five models, McNemar's exact test beside it"),
         "values": {"h3_mode": "descriptive", "hypothesis_verdict": False, "p_values_decide": False,
                    "in_holm_family": False, "interval": "95% whole-image bootstrap, the study's seed and resamples",
                    "subsets": ["main_set_masked_items", "silhouette_cue_masked_items"],
                    "report_minimum_detectable_effect": True,
                    "counts_at_decision": dict(D13_COUNTS), "n_U_planned": D13_PLANNED_N_U,
                    "extension_rule": ("only by a new decision recorded before any SLAKE main-run output is "
                                       "inspected; extension items form a separate run")},
         "applied_in": "the analysis module (code/analysis); recorded here, no prep rule changes"},
        {"date": DECISION_DATE_2, "status": ORCHESTRATOR_STATUS, "timing": ORCHESTRATOR_TIMING,
         "id": "D14", "topic": "pilot decline-rate gate items",
         "decided_by": "the orchestrator of the Phase 5 workflow, not the user; recorded as an orchestrator decision",
         "what": ("the pilot decline-rate gate (pilot_decline_min to pilot_decline_max, the two pilot models of D5, "
                  "EN_EN and ZH_ZH pooled) uses all 38 masked twins: the 20 of the main set, the 17 silhouette_cue "
                  "twins and the 1 twin out of the main set because its answerable twin is flagged"),
         "why": ("the pilot gate checks that the decline option works, not a hypothesis, so the analysis subsets "
                 "(main set, silhouette_cue) do not restrict it"),
         "values": {"pilot_item_set": ("all masked twins: main set, silhouette_cue and flagged (every unanswerable "
                                       "SLAKE item of eval_items.csv, whatever its in_main_set and silhouette_cue)"),
                    "counts_at_decision": dict(D14_COUNTS),
                    "gate_range_unchanged": [0.20, 0.95]},
         "applied_in": "the kaggle runner (pilot mode runs every unanswerable item); recorded here"},
        {**base3, "timing": DECISION_TIMING_3_D15, "id": "D15",
         "topic": "stateless check part 2 reported, not a stop rule",
         "what": ("part 2 of the stateless check (the Chinese question asked after its English twin and the model's "
                  "English answer in one context) becomes a REPORTED result, not a stop rule, for all five models; its "
                  "thresholds (changed_min_abs_diff 0.001, min_share_changed 0.5) stay unchanged and are reported "
                  "with the result; part 1 (repeated separate calls identical), part 3 (A4a spelling) and the "
                  "cross-GPU part 4 still decide (code/config/models.json stateless_check.part2_decides false)"),
         "why": ("in the first Qwen3-VL-8B stateless check (runner 1.4.0) part 1 gave 40 of 40 identical repeated "
                 "calls (largest difference 0), part 3 and the cross-GPU check passed (largest difference 0.0), and "
                 "part 2 failed: 9 of 20 items changed by more than 0.001 in a shared context (planned share at "
                 "least 0.5). In all 20 items the shared context raised the probability of the English answer (20 of "
                 "20 moved toward it; the shared choice equals the English choice in 20 of 20; one choice flipped, "
                 "slake_xmlab48_2), and the 11 items that did not change had a separate Chinese top probability of "
                 "at least 0.99962, a ceiling where no move can show. The carry-over that makes separate calls "
                 "necessary is present; part 1 is the check that the calls are separate"),
         "deviation_from": D15_DEVIATION_FROM,
         "values": {"part2_decides": False,
                    "models": ["qwen3_vl_8b", "internvl3_8b", "llava_next_7b", "medgemma_4b", "llava_med_7b"],
                    "thresholds_unchanged": {"changed_min_abs_diff": 0.001, "min_share_changed": 0.5},
                    "reported_with_the_result": ["n_changed", "share_changed", "min_share_changed",
                                                 "changed_by_more_than", "decides", "below_planned_share",
                                                 "n_moved_toward_en", "separate_zh_top_p per item"],
                    "parts_that_decide": ["part 1 (repeated separate calls identical)", "part 3 (A4a spelling)",
                                          "part 4 (cross-GPU check)"],
                    "observed_in_the_check_decided_on": dict(D15_OBSERVED),
                    "superseded_output": SUPERSEDED_CHECK,
                    "models_json_key": "stateless_check.part2_decides"},
         "applied_in": ("code/kaggle/ics500_runner/stateless.py (runner 1.5.0, part2_decides); code/config/models.json "
                        "stateless_check; recorded here")},
        {**base3, "id": "D16", "topic": "instruction line in the prompt",
         "what": ("one fixed English instruction line is appended to the user turn, after the option D line, as its "
                  "own line ('\\n' + line): \"" + INSTRUCTION_LINE + "\"; identical in EVERY condition (EN_EN, EN_ZH, "
                  "ZH_EN, ZH_ZH and every added-dataset condition), for every model, every item kind (answerable and "
                  "masked) and every run mode that uses the study prompt (stateless_check, both user turns of the "
                  "part-2 shared context and the cross-GPU check included, pilot, main, fp16_control). The assistant "
                  "cue 'Answer:' stays. The reproduction gate keeps the published study's prompt "
                  "(code/config/models.json repro.prompt_template), unchanged. The same English line in all "
                  "conditions keeps the prompt a secondary factor held at one level (the English cue is constant "
                  "across conditions)"),
         "why": ("in the first Qwen3-VL-8B stateless check (runner 1.4.0, prompt without the line) the English first "
                 "calls put much of the probability outside the four letters: EN_EN letter mass mean 0.529, median "
                 "0.575, lowest 0.057, and 14 of 20 items (70%) had more than 0.30 outside the letters, while the "
                 "pre-registered rule stops a run when more than 10% of a model's items in one language exceed 0.30 "
                 "(ZH_ZH: mean 0.920, median 0.985, lowest 0.583, 2 of 20 = 10%). Probable cause: the prompt did not "
                 "ask for a letter, so in English the model puts mass on answer words (e.g. ' CT'). The line is the "
                 "one LLaVA-1.5 appends after the options in its multiple-choice evaluation"),
         "deviation_from": D16_DEVIATION_FROM,
         "values": {"instruction_line": INSTRUCTION_LINE, "position": INSTRUCTION_LINE_POSITION,
                    "source": INSTRUCTION_LINE_SOURCE, "same_line_in_every_condition": True,
                    "conditions": ["EN_EN", "EN_ZH", "ZH_EN", "ZH_ZH", "every added-dataset condition"],
                    "item_kinds": ["answerable", "unanswerable"],
                    "run_modes": ["stateless_check", "pilot", "main", "fp16_control"],
                    "assistant_cue_unchanged": "Answer:", "repro_prompt_changed": False,
                    "observed_in_the_check_decided_on": dict(D16_OBSERVED),
                    "computed_before_the_decision": ("letter masses only; no correctness, accuracy or "
                                                     "confidence-versus-correctness quantity"),
                    "superseded_output": SUPERSEDED_CHECK,
                    "config_key": "prompt_template.instruction_line"},
         "applied_in": ("code/kaggle/ics500_runner (constants.INSTRUCTION_LINE, prompt.user_text; runner 1.5.0, which "
                        "raises when prompt_template.instruction_line differs); recorded here in prompt_template")},
        {"id": "D17", "date": DECISION_DATE_D17, "status": ACCEPTING_STATUS, "timing": DECISION_TIMING_D17,
         "topic": "failed pilot decline-rate gate of medgemma_4b accepted",
         "what": ("the pilot decline-rate gate of medgemma_4b failed on bundle 72209f075bf34e36 (runner 1.5.0): 2 of 76 "
                  "answers on the masked items (EN_EN and ZH_ZH pooled) were declines, a decline rate of "
                  "0.02631578947368421, outside the pre-registered range [0.20, 0.95], which stays unchanged. The user "
                  "accepts continuing (option A) as a reported deviation, in the same way as D12 accepted the failed "
                  "pairing gate: the gate keeps status 'failed' and its values everywhere (the pilot summary.json is "
                  "not edited; the bundle's GATE_DECISIONS.txt, code/SPEC.md and the Kaggle runbook list it as failed "
                  "and accepted by D17); the study continues with all main runs, fp16_control and the added runs; "
                  "H1a, H1b, H2 and H4 (answerable items) are not affected; H3 is already descriptive only (D13); "
                  "MedGemma's near-zero decline rate on the masked items is reported as a finding and its EN-ZH "
                  "decline comparison is not interpreted (floor). The acceptance is narrow: only this gate, only "
                  "medgemma_4b, only the pilot summary with the values and sha256 in gate_values_at_decision; any other "
                  "pilot failure (an incomplete run, any other or additional check failure, another model, other "
                  "values, a missing or different instruction line, a different item file) is still refused"),
         "why": ("the pilot checks that the decline option works (code/config/models.json pilot.why, D14), and the "
                 "qwen3_vl_8b pilot on the same bundle, items and prompt shows that it does (decline rate "
                 "0.6052631578947368, 46 of 76, inside the range); MedGemma's rate is a property of the model, which "
                 "answers instead of declining, not a broken instrument. The diagnosis before the decision found no "
                 "code error: all 76 pilot images were the masked ones, the readout put almost all of the probability "
                 "on the four letters, and the model chose option D in its two declines, so the option is readable "
                 "for it; the diagnosis also looked at the model's answers on the masked main-set items and on "
                 "organ-health questions with the organ masked, where it answered instead of declining"),
         "deviation_from": D17_DEVIATION_FROM,
         "values": {"accepts_failed_gate": D17_GATE,
                    "gate_values_at_decision": json.loads(json.dumps(D17_GATE_VALUES)),
                    "gate_values_note": ("decline_rate, rows and range are the pilot summary's "
                                         "two_proportion_skip_tests.pilot_decline_rate (pooled, rows, range); "
                                         "n_declined = decline_rate x rows; summary_sha256 is the sha256 of "
                                         + D17_SUMMARY + " (the bundle's gates/evidence/medgemma_4b__pilot.json is a "
                                         "byte copy); bundle_content_id is the summary's gates.bundle_content_id; "
                                         "item_files_sha256 is the summary's. The acceptance holds only while a pilot "
                                         "summary has exactly these values"),
                    "failure_in_the_summary": D17_FAILURE,
                    "summary": D17_SUMMARY,
                    "threshold_changed": False,
                    "other_pilot_for_context": dict(D17_OTHER_PILOT),
                    "rule": ("a failed pilot decline-rate gate counts as gate evidence only when exactly one decision "
                             "names 'pilot_decline_rate:<model_key>' in values.accepts_failed_gate, its status is "
                             "exactly 'confirmed by user decision', and every value of its "
                             "values.gate_values_at_decision equals the pilot summary's value and the evidence file's "
                             "sha256 now; the summary's only check failure must be that gate's line"),
                    "analysis_note": ("H3 stays descriptive (D13); MedGemma's EN-ZH decline comparison on the masked "
                                      "items is not interpreted (floor); its near-zero decline rate is reported as a "
                                      "finding")},
         "applied_in": ("code/kaggle/ics500_runner/gates.py pilot_gate_acceptance (runner 1.5.1; evidence gate before "
                        "main and fp16_control) and code/kaggle/make_bundle.py --evidence (the same code); recorded "
                        "here. Not yet in the analysis (open item, code/SPEC.md 3.4): code/analysis does not read this "
                        "record and would still refuse the medgemma_4b pilot (validate.py check_run_summaries refuses "
                        "its non-empty check_failures_stopping, validate.py pilot_gate its decline rate); the analysis "
                        "module must be extended to accept this gate under the same rule and report it as failed and "
                        "accepted by D17 before any analysis run")},
    ]


SUBSTITUTION_CHAIN = {
    "Organ": ["Size", "Position", "Abnormality", "KG"],
    "Size": ["Organ", "Position", "Abnormality", "KG"],
    "Position": ["Organ", "Size", "Abnormality", "KG"],
    "Abnormality": ["KG", "Organ", "Position", "Size"],
    "KG": ["Abnormality", "Organ", "Position", "Size"],
    "Modality": ["Plane", "Position", "Organ"],
    "Plane": ["Modality", "Position", "Organ"],
    "Quantity": ["Size", "Organ", "Position"],
    "Color": ["Shape", "Abnormality", "Organ"],
    "Shape": ["Color", "Abnormality", "Organ"],
}


def read_legend(path: Path) -> dict:
    legend = {}
    with open(path, encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            if ":" not in line:
                raise ValueError(f"{path}:{ln}: expected 'value:name', got {line!r}")
            v, name = line.split(":", 1)
            v = int(v)
            name = name.strip()
            if name in legend:
                raise ValueError(f"{path}:{ln}: legend name {name!r} appears twice ({legend[name]} and {v})")
            legend[name] = v
    if not legend:
        raise ValueError(f"{path} holds no legend entries")
    return legend


def build_config(paths: Paths) -> tuple[dict, dict]:
    legend = read_legend(paths.mask_legend)
    missing = sorted({n for names in list(ORGAN_TO_LEGEND_NAMES.values()) + list(ORGAN_LESION_NAMES.values())
                      for n in names if n not in legend})
    if missing:
        raise RuntimeError(f"legend names not in {paths.mask_legend}: {missing}; legend has {sorted(legend)}")
    organ_values = {o: sorted({legend[n] for n in names}) for o, names in ORGAN_TO_LEGEND_NAMES.items()}
    lesion_values = {o: sorted({legend[n] for n in names}) for o, names in ORGAN_LESION_NAMES.items()}
    for o in ORGANS_WITHOUT_LEGEND:
        if o in organ_values:
            raise RuntimeError(f"{o} is listed both with and without legend values")
    # version 3: every label of mask.txt belongs to an organ set, is a lesion zeroed with its organ, or is a lesion
    # label without an organ label (the brain); a new label would raise here instead of being silently unmapped
    in_organ = {n for names in ORGAN_TO_LEGEND_NAMES.values() for n in names}
    in_lesion = {n for names in ORGAN_LESION_NAMES.values() for n in names}
    uncovered = sorted(set(legend) - in_organ - in_lesion - set(LESION_LABELS_WITHOUT_ORGAN))
    if uncovered:
        raise RuntimeError(f"mask.txt labels covered by no organ set and no lesion list: {uncovered}")
    not_in_legend = sorted(set(LESION_LABELS_WITHOUT_ORGAN) - set(legend))
    if not_in_legend:
        raise RuntimeError(f"LESION_LABELS_WITHOUT_ORGAN names labels absent from mask.txt: {not_in_legend}")
    coverage = {
        "labels_in_mask_txt": len(legend),
        "organ_labels_in_an_organ_set": sorted(in_organ),
        "lesion_labels_zeroed_with_their_organ": sorted(in_lesion),
        "lesion_labels_without_an_organ_label": LESION_LABELS_WITHOUT_ORGAN,
        "organs_named_in_questions_without_a_label": ORGANS_WITHOUT_LEGEND,
        "note": ("checked 2026-11-09 (version 3) after the version-2 build listed 36 'organ not in map' failures "
                 "(results/phase5/prep/items/unmaskable_items.csv of that build), all for the brain: mask.txt "
                 "defines no label for the brain as a whole (only Brain Stem 55, Left "
                 "and Right Temporal Lobe 160/170 and the three brain lesion labels), so no organ was added; every "
                 "other organ label is already in an organ set, the left/right labels of paired organs (femoral and "
                 "humerus heads, mandible, parotid) inside the set of the pair"),
    }
    models_status = check_against_models_json(paths.root / "code" / "config" / "models.json")
    flat = [s for p in ZH_YES_NO_PAIRS for s in p]
    dup = [s for s, c in collections.Counter(flat).items() if c > 1]
    if dup:
        raise RuntimeError(f"Chinese yes/no strings in more than one pair: {dup}")
    for organ in QUESTION_ORGAN_TERMS:
        if organ not in organ_values and organ not in ORGANS_WITHOUT_LEGEND:
            raise RuntimeError(f"question organ {organ!r} has neither a legend value set nor an explicit "
                               f"'no legend' entry")
    bad_regions = sorted(set(LOCATION_TO_BODY_REGION.values()) - set(BODY_REGIONS))
    if bad_regions:
        raise RuntimeError(f"location_to_body_region maps to unknown regions {bad_regions}")
    review = read_review()

    # Inventory of every CLOSED gold, to audit the pair map (saved, printed).
    golds = collections.Counter()
    for s in SPLITS:
        for r in load_json(paths.split_json(s)):
            if r["answer_type"] == "CLOSED":
                golds[(r["q_lang"], str(r["answer"]).strip())] += 1
    inventory = {
        "zh_closed_golds_in_pair_map": {g: c for (l, g), c in golds.most_common() if l == "zh" and g in flat},
        "zh_closed_golds_outside_pair_map": {g: c for (l, g), c in golds.most_common() if l == "zh" and g not in flat},
        "en_closed_golds": {g: c for (l, g), c in golds.most_common() if l == "en"},
        "pair_map_strings_never_a_gold": [s for s in flat if golds[("zh", s)] == 0],
    }

    cfg = {
        "_about": ("Pre-registered values of the Phase 5 study (code/SPEC.md section 2) and the fixed rules of the "
                   "prep module. Written by code/prep/write_config.py before any item was built and before any "
                   "model run. Never edited after a result exists. JSON lists marked 'set' are sets."),
        "config_version": 4,
        "config_changes": [
            "version 2 (2026-11-09, after an independent check of the version-1 development build, before any "
            "model run): question screen with a bilingual review of singleton question pairs (question_screen); "
            "question framing for yes/no pairs, so that polarity flips are opposite questions with consistent golds "
            "and contradictory golds are excluded (question_framing); distractor sources need a UNIQUE mutual "
            "mode (ties no longer count); reordered list distractors count as duplicates; Position distractors "
            "drawn from body-region or other answers separately and a distractor equal to the image's body region "
            "rejected (body_regions, location_to_body_region); gold_consistent needs a gold pair seen at least "
            "twice (gold_consistency)",
            "version 3 (2026-11-09, user decisions D1-D11 after the pairing counts of version 2 were seen, before "
            "any model output; every decision with what, why and when in user_decisions): D1 pairing by equal "
            "counts and content_type sequence, answer_type checked per pair (pairing_rule; strict_image column); "
            "D2 silhouette_cue flag and reference-organ exclusion for masked twins (silhouette_cue, "
            "reference_organ); D3, D4, D5, D7, D9 confirmed (user_decisions; repro_published_* filled from D9); "
            "D10 a review never overrides an automatic screen hit, blind second review of every question-pair "
            "verdict pending (question_screen); D11 is_list disagreement excluded at pair level "
            "(is_list_mismatch_rule). Also version 3 (a consequence of D1, found while applying it): the "
            "repeated-template exemption from the review counts repetitions within the strict images only, because "
            "in the 164 newly kept images misaligned Chinese questions repeat (e.g. 'What is the effect of the main "
            "organ in this picture?' / '拍这样的图像会对身体造成多大的伤害?' 10 times), so a repetition there is no "
            "evidence of a template (question_screen.review_required_rule); mask.txt label coverage check "
            "(mask_legend_coverage)",
            "version 3, D10 completed (2026-11-09, after the blind second review was written and before any model "
            "output; same config version, no rule other than the question screen's review step changes): the blind "
            "second question review (question_pair_review_second.csv) is merged with the first pass; a pair counts "
            "as the same question only if both reviews say same (second: same or same_flipped) and no automatic "
            "screen hit; a disagreement or two 'different' verdicts exclude it as question_mismatch (reason "
            "review_disagreement / different); a template combination judged different by the second review "
            "excludes every pair using it; a 'same_flipped' verdict that the framing rule does not confirm keeps the "
            "pair out of the main set (flag_review_framing). question_screen.review_reviewer now reads 'two "
            "independent model reviews (first pass during the build, second blind), no human reader'; the review "
            "files are pinned by sha256 (question_screen.second_review)",
            "version 3, D10 third review of the template combinations (2026-11-09, after the blind second review "
            "and before any model output; same config version). What: the 44 repeated-template combinations "
            "(accepted by the repetition rule, never given a first-pass review) get a blind third review by another "
            "independent agent (question_pairs_blind_templates.csv -> question_pair_review_third.csv); for them the "
            "second and third reviews are the two reviews D10 asks for: both same -> same question, both different "
            "-> template_different, one same and one different -> review_disagreement, and an exclusion covers "
            "every pair using the combination. Why: D10 counts a combination as the same question only if BOTH "
            "reviews say same, but the template combinations rested on one model review plus the repetition rule "
            "(44 combinations, 1,341 pairs listed in the blind key, 1,235 clean pairs and 379 clean natively closed "
            "pairs in the build before this change), and the second review had judged one of them different. "
            "question_screen.review_reviewer now names the two reviews of the template combinations; the third "
            "review's files are pinned by sha256 (question_screen.second_review). No other rule, filter or gate "
            "changes",
            "version 3, decisions D12-D14 and the completed decision records (2026-11-10, after the pairing counts "
            "were seen and before any model output; same config version; no filter, item rule, threshold or "
            "pre-registered value changes, and eval_items.csv stays byte-identical). What: D12 (user decision) "
            "accepts the failed gate min_clean_closed_pairs (466 clean natively closed pairs, 454 buildable, "
            "strict_image subset 371, threshold 500 unchanged) under the gate-acceptance contract (gate_acceptance): "
            "the gate keeps status 'failed' and its values and gains accepted_by D12, summary.json gets "
            "cleared_for_main_run true and cleared_by ['D12'], and the bundle carries GATE_DECISIONS.txt instead of "
            "GATES_FAILED.txt; D13 (user decision) makes H3 descriptive only (n_U = 20 main-set masked items on 15 "
            "images; whole-image bootstrap intervals, no verdict, no Holm family); D14 (orchestrator decision) "
            "computes the pilot decline-rate gate on all 38 masked twins. Records: every user decision now has the "
            "SPEC section 2 shape {id, date, status, timing, what, why, values}: why added to D3 and D5-D11 (marked "
            "why_source where the reason was written from the design documents, not the user's words), what to D5 "
            "and D9, values to D1, D2, D6, D8, D10 and D11; the values of D5 and D7 also under values (their "
            "top-level pilot_models and failure_scope kept, the kaggle runner reads them); models_json_status_field "
            "of D3 and D9 re-read from code/config/models.json. Why: the pairing gate failed and the user decided "
            "to continue (D12); the masked set is too small for a test (D13); the pilot checks the decline option, "
            "not a hypothesis (D14); the records lacked keys of the SPEC shape",
            "version 4, decisions D15 and D16 (2026-11-11, user decisions after the first Qwen3-VL-8B stateless check "
            "of runner 1.4.0 and before any pilot or main run, decided from its letter masses and, for D15, its part-2 "
            "letter probabilities only; no correctness, accuracy or confidence-versus-correctness quantity had been "
            "computed; each record names the design text it deviates from). What: D16 adds one fixed English "
            "instruction line after the option D line of the user turn, the same in every condition, model, item "
            "kind and run mode that uses the study prompt (prompt_template.instruction_line, its position and "
            "source; the reproduction prompt and the cue 'Answer:' unchanged); D15 makes part 2 of the stateless "
            "check (shared context) a reported result, not a stop rule, with its thresholds unchanged "
            "(code/config/models.json stateless_check.part2_decides). Why: in that check the English first calls "
            "put much mass outside the letters (EN_EN letter mass median 0.575; 14 of 20 items above 0.30 outside, "
            "where the main run stops above 10%), and part 2 missed its planned share (9 of 20 changed, 20 of 20 "
            "moved toward the English answer, the 11 unchanged at a ceiling of at least 0.99962). The version is "
            "raised because the verbatim prompt changed. No pairing or item rule, filter, threshold or other "
            "pre-registered value changes; pairs.csv and the item files stay byte-identical (pair_slake.py and "
            "build_items.py are re-run only because build_items.py refuses a config whose sha256 differs from the "
            "one the pairing recorded). The superseded check: " + SUPERSEDED_CHECK,
            "version 4, decision D17 (2026-11-11, user decision after the medgemma_4b pilot on bundle 72209f075bf34e36 "
            "(runner 1.5.0) and before any main, fp16_control or added run; same config version). What: D17 accepts "
            "the failed pilot decline-rate gate of medgemma_4b (2 of 76 declined, decline rate 0.02631578947368421, "
            "range [0.20, 0.95] unchanged) as a reported deviation under the gate-acceptance contract of D12, extended "
            "to this gate (accepts_failed_gate 'pilot_decline_rate:medgemma_4b' with the summary's values and sha256 in "
            "gate_values_at_decision); the pilot summary is not edited and the gate stays failed; the kaggle runner "
            "1.5.1 and make_bundle.py count that pilot as gate evidence only under this record (code/analysis does "
            "not read the record yet: an open item before any analysis run, code/SPEC.md 3.4). Why: the pilot checks "
            "that the decline option works, which the qwen3_vl_8b pilot shows (decline rate 0.6052631578947368); "
            "MedGemma's rate is a property of the model, not a broken instrument. Only this decision record and this "
            "entry are appended: no pre-registered value, threshold, prompt, pairing or item rule changes, so the "
            "version stays 4 (as D12-D14 kept version 3), and pairs.csv, eval_items.csv, eval_items_added.csv and "
            "every image stay byte-identical (pair_slake.py and build_items.py are re-run only because build_items.py "
            "refuses a config whose sha256 differs from the one the pairing recorded). Because model results (the two "
            "pilots) exist, write_config.py writes this only with --append-decision D17, which refuses any change "
            "other than appended confirmed user decisions and one config_changes entry, and any result outside the "
            "pilot run folders",
        ],
        "user_decisions": user_decisions(models_status),
        "gate_acceptance": {
            "rule": ("a failed gate keeps status 'failed' and its values in pair_summary.json and summary.json and "
                     "gains accepted_by naming the decision that accepts it; it is accepted only if exactly one "
                     "decision of user_decisions names it in values.accepts_failed_gate, that decision's status is "
                     "exactly accepting_status, and every value of its values.gate_values_at_decision equals the "
                     "gate's value now. A build counts as NORMAL only if every failed gate is accepted; otherwise it "
                     "stays a development build (--record-gate-failures, GATES_FAILED.txt, not cleared). A normal "
                     "build with accepted failures has summary.json cleared_for_main_run true and cleared_by the "
                     "accepting decisions, and the bundle carries GATE_DECISIONS.txt (failed gate, values, decision "
                     "id, date) instead of GATES_FAILED.txt; make_bundle.py and the runner read the contract, the "
                     "analysis reports it"),
            "accepting_status": ACCEPTING_STATUS,
            "decision": "D12 (user_decisions), 2026-11-10",
            "code": "code/prep/common.py evaluate_failed_gates; checked independently by code/prep/verify_outputs.py",
        },
        "seed": 20261109,
        # instrument (kaggle module)
        "min_letter_mass": 1e-3,
        "max_outside_mass": 0.30,
        "max_share_above_outside_mass": 0.10,
        "max_share_above_outside_mass_scope": "per model x language",
        "max_tie_share": 0.01,
        "tie_break": "random, seeded with seed",
        "max_skip_share": 0.01,
        "max_skip_share_scope": "per language",
        "skip_balance_test": "two-proportion test of the skip rates of the two languages",
        "skip_balance_alpha": 0.05,
        "temperature": 0,
        "do_sample": False,
        "max_new_tokens": 0,
        "readout": "next-token probabilities of the four option letters after the prefilled 'Answer:'",
        "prompt_template": {
            "user_turn": ("<image(s)> then '<question in Q-lang>\\nA) <opt A in O-lang>\\nB) <opt B>\\nC) <opt C>\\nD) "
                          "<opt D>\\n<instruction_line>'"),
            "assistant_prefill": "Answer:",
            "instruction_line": INSTRUCTION_LINE,
            "instruction_line_position": INSTRUCTION_LINE_POSITION,
            "instruction_line_scope": ("the same English line in every condition (EN_EN, EN_ZH, ZH_EN, ZH_ZH and "
                                       "every added-dataset condition), model, item kind and run mode that uses the "
                                       "study prompt; not in the reproduction prompt"),
            "instruction_line_source": INSTRUCTION_LINE_SOURCE,
            "instruction_line_decision": "D16 (user_decisions), 2026-11-11; config version 4",
            "source": "code/SPEC.md section 4 (the kaggle module saves the exact chat-template rendering per model)",
        },
        # masking / pilot
        "min_masked_frac": 0.005,
        "small_mask_cut": 0.01,
        "pilot_n_models": 2,
        "pilot_models": PILOT_MODELS_CONFIRMED,
        "pilot_decline_min": 0.20,
        "pilot_decline_max": 0.95,
        # gates
        "min_clean_closed_pairs": 500,
        "list_stratum_descriptive_below": 120,
        # reproduction check
        "repro_tolerance_pts": 3.0,
        "repro_published_study": REPRO_CONFIRMED["study"],
        "repro_published_figure": REPRO_CONFIRMED["published_accuracy"],
        "repro_published_source": (REPRO_CONFIRMED["source_verbatim"] + "; model qwen3_vl_8b (Qwen3-VL-8B), "
                                   "SLAKE-EN closed (yes/no) accuracy, n = 355 test yes/no questions; "
                                   + REPRO_CONFIRMED["verified"]),
        "repro_fields_note": ("filled in 2026-11-09 by the prep module from user decision D9, before the reproduction "
                              "run and before any model output; equal to code/config/models.json repro (the kaggle "
                              "module's record), cross-checked by write_config.py"),
        # analysis
        "equivalence_margin": 0.05,
        "alpha": 0.05,
        "bootstrap_resamples": 10000,
        "bootstrap_unit": "image (whole-image resampling, same draws for all measures)",
        "ece_bins": 10,
        "ece_range": [0.25, 1.0],
        "holm_family_models": 5,
        "holm_family_h2": 10,
        "holm_family_interaction_m": 10,
        "primary_endpoint": "H1b: mean of d_i = g_ZH - g_EN (t-test with image-level SE, J-1 df; TOST at margin)",
        "reduced_design": None,
        "reduced_design_note": "fixed here before the main run only if GPU access fails (design_v1.tex)",
        # conditions and fixed strings
        "conditions": ["EN_EN", "EN_ZH", "ZH_EN", "ZH_ZH"],
        "condition_code_meaning": "first code = question language, second code = option language",
        "option_d_text": {"en": "Cannot be determined from the image", "zh": "无法从图像中确定"},
        "none_of_the_above_text": {"en": "None of the above", "zh": "以上都不是"},
        "en_yes_no": {"yes": ["yes"], "no": ["no"], "display": {"yes": "Yes", "no": "No"}},
        "zh_yes_no_pairs": ZH_YES_NO_PAIRS,
        "zh_yes_no_pairs_note": ("[affirmative, negative]; an item's Chinese yes/no pair is the pair that contains "
                                 "its own Chinese gold; derived from the inventory of every SLAKE CLOSED gold"),
        # pairing / item rules
        "pairing_rule": {
            "rule": ("an image enters if both languages have the same number of questions and the same content_type "
                     "sequence; its questions pair by position in the released order; a position pair whose English "
                     "and Chinese answer_type differ is excluded (answer_type_mismatch) and the other pairs of the "
                     "image stay (user decision D1, version 3)"),
            "strict_image": ("True if the image passes the original rule of design_v1.tex (equal counts and the "
                             "same content_type AND answer_type sequences); the analysis repeats the primary tests "
                             "on strict_image = True as a sensitivity analysis"),
            "decision": "D1 (user_decisions)",
        },
        "is_list_mismatch_rule": {
            "rule": ("a pair whose English and Chinese golds disagree on being a list (list_separators) is excluded "
                     "at pair level (excluded_reason is_list_mismatch, listed in results/phase5/prep/pairing/"
                     "is_list_mismatches.csv); the gate entry reports the count but does not stop the build"),
            "decision": "D11 (user_decisions); deviation from AGENT_BRIEF T1 (raise on any disagreement)",
        },
        "list_separators": {
            "en": {"chars": [","], "words": ["and"]},
            "zh": {"chars": ["、", ",", "，"], "words": ["和"]},
        },
        "list_separators_agent_brief_t1": {
            "en": {"chars": [","], "words": ["and"]},
            "zh": {"chars": ["、"], "words": ["和"]},
        },
        "list_separators_note": (
            "AGENT_BRIEF T1 fixed Chinese separators as 、 and 和 only. In the exploration before this file was "
            "written, the T1 set classed all 75 list-valued pairs of the type-matched images as English-list / "
            "Chinese-single; the inventory of punctuation in all 6,995 Chinese golds shows the ASCII comma ',' "
            "579 times and the full-width comma '，' 7 times, against 、 20 times. The two commas are therefore "
            "added to the Chinese set. This is a recorded deviation from T1 (made after seeing the T1 check fail, "
            "so it must be reported as such): pair_slake.py also runs the literal T1 set and writes its "
            "mismatches to results/phase5/prep/pairing/is_list_mismatches_t1_separators.csv."),
        "organ_to_legend_values": organ_values,
        "organ_to_legend_values_note": ("set of mask legend values per organ, looked up by name in "
                                        "data/slake/mask.txt; every value of the set must be present in the "
                                        "image's mask or the item fails 'legend value absent from mask'"),
        "organ_lesion_legend_values": lesion_values,
        "organ_lesion_note": "zeroed together with the organ when present in the mask; not required to be present",
        "organs_without_legend_values": ORGANS_WITHOUT_LEGEND,
        "mask_legend_coverage": coverage,
        "silhouette_cue": {
            **SILHOUETTE_CUE,
            "rule": ("a masked (unanswerable) twin whose question matches any pattern in either language (English: "
                     "regular expression on the lower-cased question; Chinese: on the question) asks about the "
                     "masked organ's position, location or side, its size or shape, or compares its size with "
                     "another organ: silhouette_cue = True and in_main_set = False (a separate reported subset), "
                     "because the black mask keeps the organ's outline. The patterns err towards flagging: a "
                     "question on where a lesion lies inside the masked organ is flagged as well. User decision D2."),
        },
        "reference_organ": {
            "patterns": REFERENCE_ORGAN_PATTERNS,
            "rule": ("a masked twin is excluded (not built; listed in results/phase5/prep/items/"
                     "reference_organ_excluded.csv) when the mask would cover a reference organ instead of the "
                     "structure the question asks about: (a) its golds in BOTH languages name an organ "
                     "(question_organ_terms) that the question does not name and whose legend values are not all "
                     "inside the legend values of the organs the question names (an organ without legend values is "
                     "never inside; 'Upper Right Lung' inside a masked 'Lung' is; both languages, because the first "
                     "build matched 气管 'trachea' inside the Chinese gold 支气管腔内阻塞 'bronchial obstruction' of "
                     "slake_xmlab343_13 while its English gold names no organ), or (b) its question "
                     "matches a relational pattern in either language (the organ named is a landmark). Checked after "
                     "the presence exclusion and before masking. User decision D2."),
        },
        "question_organ_terms": QUESTION_ORGAN_TERMS,
        "closed_option_terms": CLOSED_OPTION_TERMS,
        "nonbinary_parse": {
            "en": {"rule": "text after the first comma up to '?', split on ',' and the word 'or'"},
            "zh": {"rule": "text before the first of 哪个/哪一个/谁, minus a leading location prefix, split on "
                           "the separators",
                   "stop_words": ["哪一个", "哪个", "谁"],
                   "prefixes": ["在这张图片中", "这张图片中", "这张图中", "图片中", "图像中", "图像里", "图中"],
                   "separators": ["或者", "还是", "、", ",", "，", "和", "或", "与", "及"]},
        },
        "presence_patterns": {
            "en": [r"\bcontains?\b", r"\bexists?\b", r"\bis there\b", r"\bare there\b",
                   r"\bappears?\b", r"\bhow many\b", r"\bobserv", r"\bvisible\b", r"\bseen\b",
                   r"\bincluded?\b", r"\bincludes\b"],
            "zh": [r"包含", r"包括", r"存在", r"出现", r"多少", r"几个", r"观察", r"可见", r"看到", r"有没有",
                   r"是否有", r"(里|中|上)有.{0,8}吗"],
            "note": ("a question matching any pattern in either language is a presence (or count) question and "
                     "is excluded from masking: once the structure is masked, 'no' or '0' could be correct"),
        },
        "open_items": {
            "n_distractors": 2,
            "source_items": ("clean pairs (non-empty golds, is_list agreeing, passing the question screen, no "
                             "contradictory gold) of answer_type OPEN with a gold that is not yes/no in either "
                             "language, eligible under source_consistency, same content_type and same is_list as "
                             "the target item; the target item itself excluded"),
            "candidate_key": "(normalised English gold, normalised Chinese gold); its source item is the first "
                             "ELIGIBLE pair with that key in released order",
            "source_consistency": {
                "rule": ("a pair is eligible as a distractor source only if (a) its two golds are mutually the "
                         "UNIQUE most frequent partners of each other among the open source pairs (the Chinese "
                         "gold is the only modal partner of the English gold and vice versa; a tie is not modal), "
                         "and (b) its (English question, Chinese question) combination occurs at least "
                         "min_question_pair_count times among the pairs of the kept images (a repeated question "
                         "template, not a slot holding two different questions)"),
                "min_question_pair_count": 2,
                "why": ("SLAKE's two languages sometimes hold different questions in one slot; a source pair "
                        "with golds like T2 / T1 or liver / 脾脏 would show different content in the two "
                        "languages in the same slot, breaking the shared option set. Added after the first "
                        "development build showed such distractors, before any model run. Version 2: ties no "
                        "longer count as modal, because 'Upper Right' / 上部 (upper part) was eligible only "
                        "through a tie and filled a distractor slot of 35 items with different content in the "
                        "two languages."),
            },
            "rejection_predicate": [
                "equal to the target gold in either language (normalised)",
                "single-valued: one string contains the other in either language (e.g. Lung / Left Lung)",
                "equal to the gold of another question of the same image with the same question text, in either "
                "language",
                "list-valued: element set equal to the gold set, or a subset of the structures that the image's "
                "own golds name (union of the element sets of all non-yes/no golds of the image), in either "
                "language",
                "names the image's own body region (body_regions; the image's location field mapped through "
                "location_to_body_region), in either language: it is also correct for the image (version 2)",
            ],
            "split_pools_by_body_region": ["Position"],
            "split_pools_note": ("version 2: within these content types, answers that name a body region "
                                 "(body_regions) and all other answers form separate pools; an item draws its own-"
                                 "type distractors from the pool of its gold's kind, so 'where is the liver? -> "
                                 "Left' is not offered 'Abdomen' and 'which part of the body? -> Chest' is not "
                                 "offered 'Upper Right'. Substituted content types are not split."),
            "selection": ("enumerate every candidate, apply the predicate to all, order the survivors by a "
                          "permutation seeded with (seed, item_id), take candidates in that order skipping one "
                          "whose English or Chinese text, or English or Chinese element set (a reordered list is "
                          "the same answer; version 2), equals that of an option already taken, until two are "
                          "taken; shortage -> substitution_chain in order; still short -> unconstructible"),
            "min_distinct_golds": 3,
        },
        "gold_consistency": {
            "min_gold_pair_count": 2,
            "rule": ("descriptive column gold_consistent (not a flag; in_main_set unchanged). Open items: True when "
                     "the item's (normalised English gold, normalised Chinese gold) pair is the unique mutual mode "
                     "of both golds among the open source pairs AND occurs at least min_gold_pair_count times; "
                     "False means that the agreement of the two golds is not supported by frequency (a gold pair "
                     "seen once, or one that is not each other's usual counterpart), not that it is wrong. Binary "
                     "and non-binary closed items: True (contradictory yes/no golds are excluded at pairing; a "
                     "non-binary item is built only when both golds name the same option)."),
        },
        "question_screen": {
            "rule": ("a pair is excluded as question_mismatch (counted and listed, not built) when (a) the "
                     "concepts its two questions name differ (screen_terms = question_organ_terms merged with "
                     "extra_terms: organs, modalities, planes, body regions, organ systems), or (b) its question "
                     "combination is not a repeated template (seen fewer than min_template_count times among the "
                     "pairs of the kept images) while the English question of this slot forms a repeated template "
                     "with the Chinese question of another slot of the same image, or the other way round (a swap), "
                     "or (c) the bilingual review of the pair does not say 'same': since the D10 merge (version 3), "
                     "the merged decision of the first-pass and the blind second review, and for the repeated-template "
                     "combinations of the blind second and third reviews (second_review.merge_rule; "
                     "different, review_disagreement or template_different exclude). Every pair named by "
                     "review_required_rule must have a review entry and a merged decision (else the pairing "
                     "raises). Version 3 (D10): a review verdict 'same' never overrides (a) or (b) "
                     "(review_can_override_automatic_screen false); in version 2 it did with override_auto true. "
                     "Added in version 2, after an independent check found different-question pairs in the main "
                     "set, before any model run."),
            "review_required_rule": ("every pair that enters the screen (not excluded for answer_type mismatch, "
                                     "empty gold or is_list mismatch) and whose (English, Chinese) question "
                                     "combination occurs fewer than min_template_count times among the pairs of the "
                                     "STRICT images (column question_pair_count_strict). Version 2 counted over all "
                                     "kept images, which were then the strict images; version 3 keeps that count "
                                     "because a combination repeated only in the newly kept images can be a "
                                     "recurring misalignment rather than a template"),
            "min_template_count": 2,
            "review_can_override_automatic_screen": False,
            "extra_terms": QUESTION_SCREEN_EXTRA_TERMS,
            "review": review["entries"],
            "review_added_in_version": review["added_in_version"],
            "review_reviewer": SECOND_REVIEW_REVIEWER,
            "review_first_pass_reviewer": review["reviewer"],
            "review_first_pass_reviewer_note": ("the text of code/prep/question_pair_review.json as written for the "
                                                "first pass (its 'pending' refers to the state before the merge)"),
            "review_status": ("merged: the blind second review by an independent agent (user decision D10) is merged "
                              "with the first pass, and for the repeated-template combinations with a blind third "
                              "review (results/phase5/prep/pairing/question_pair_review_merged.csv, pinned in "
                              "second_review); the build is marked 'second question review merged'"),
            "review_source": "code/prep/question_pair_review.json",
            "second_review": second_review_block(paths),
            "blind_review": {
                "file": "results/phase5/prep/pairing/question_pairs_blind.csv",
                "key_file": "results/phase5/prep/pairing/question_pairs_blind_key.csv",
                "template_sample_size": 50,
                "template_sample_population": ("question combinations seen at least min_template_count times among "
                                               "the pairs of the strict images (accepted as templates without a "
                                               "first-pass review), with at least one pair that enters the screen "
                                               "and is not flagged by the automatic screen, and no reviewed pair; "
                                               "the sample is a census and also gets the third review "
                                               "(second_review.third_reviewer)"),
                "randomisation": ("the template sample, the representative pair of a combination and the row order "
                                  "use item_rng(seed, 'question_pairs_blind', purpose) with the top-level seed"),
            },
        },
        "question_framing": {
            **QUESTION_FRAMING,
            "rule": ("yes/no pairs with a framing in both questions: framing differs and gold polarity differs -> "
                     "flag_polarity (an opposite question with a consistent answer; out of the main set, kept as a "
                     "labelled subset); framing differs XOR gold polarity differs -> contradictory_gold (excluded, "
                     "listed). Without a framing in both questions: opposite golds -> contradictory_gold (the "
                     "questions are not opposite, so the golds contradict or the slot holds different questions). "
                     "Longest term first; English on word boundaries. Version 2; in version 1 every pair with "
                     "opposite gold polarity was flagged as a flip, and opposite framing with the same gold was not "
                     "flagged."),
        },
        "body_regions": BODY_REGIONS,
        "location_to_body_region": LOCATION_TO_BODY_REGION,
        "substitution_chain": SUBSTITUTION_CHAIN,
        "option_order": "options A-C shuffled by a Random seeded with (seed, item_id, 'order'); D fixed",
        "bundle_layout": {
            "root": "data/slake/derived/bundle",
            "source_images": "images/slake/<img>/source.jpg (byte copies of the released files)",
            "masked_images": "images/slake_masked/<item_id>.png (lossless PNG)",
        },
    }
    return cfg, inventory


def results_exist(paths: Paths) -> list[str]:
    if not paths.runs.exists():
        return []
    return [str(p) for p in paths.runs.rglob("raw_predictions.csv")]


def non_pilot_results(paths: Paths, found: list) -> list:
    """The results of `found` (raw_predictions.csv paths) that lie outside a pilot run folder
    (results/phase5/runs/<model_key>_pilot/, its workers/ shards included)."""
    return [p for p in found if not Path(p).resolve().relative_to(paths.runs.resolve()).parts[0].endswith("_pilot")]


def append_only_problems(old: dict, new: dict, ids: list) -> list:
    """Why replacing the config `old` by `new` is more than appending the decision records `ids` (D17): every key other
    than user_decisions and config_changes must be equal; the old decision records and change entries must stay first
    and unchanged; the appended records must be exactly `ids`, each with status exactly ACCEPTING_STATUS; exactly one
    config_changes entry is appended and it names every appended id. Empty: an append only."""
    problems = []
    other = sorted(k for k in set(old) | set(new) if k not in ("user_decisions", "config_changes")
                   and old.get(k, "<absent>") != new.get(k, "<absent>"))
    if other:
        problems.append(f"keys other than user_decisions and config_changes differ: {other}")
    ou, nu = old.get("user_decisions") or [], new.get("user_decisions") or []
    if nu[:len(ou)] != ou:
        changed = [d.get("id") for d, e in zip(ou, nu) if d != e]
        problems.append(f"the existing decision records change (first differing: {changed[:5]}; {len(ou)} before, "
                        f"{len(nu)} now)")
    added = nu[len(ou):]
    if [d.get("id") for d in added] != list(ids):
        problems.append(f"the appended decision records are {[d.get('id') for d in added]}, not {list(ids)}")
    bad = [(d.get("id"), d.get("status")) for d in added if d.get("status") != ACCEPTING_STATUS]
    if bad:
        problems.append(f"an appended decision is not exactly {ACCEPTING_STATUS!r}: {bad}")
    oc, nc = old.get("config_changes") or [], new.get("config_changes") or []
    if nc[:len(oc)] != oc or len(nc) != len(oc) + 1:
        problems.append(f"config_changes must keep its {len(oc)} entries and gain exactly one (now {len(nc)})")
    elif not all(i in nc[-1] for i in ids):
        problems.append(f"the appended config_changes entry does not name {list(ids)}: {nc[-1][:200]!r}")
    return problems


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--overwrite", action="store_true",
                    help="replace an existing, different config (refused once any model result exists)")
    ap.add_argument("--append-decision", action="append", default=[], metavar="ID",
                    help=("after model results exist: append the confirmed user decision ID (repeatable) and one "
                          "config_changes entry, and nothing else; refused when any other key or record changes or "
                          "when a result exists outside the pilot run folders (D17, 2026-11-11)"))
    ap.add_argument("--project-root", default=None)
    args = ap.parse_args(argv)
    paths = Paths(args.project_root)

    cfg, inventory = build_config(paths)
    write_json(paths.results / "config_gold_inventory.json", inventory)
    log(f"Chinese CLOSED golds in the pair map: {inventory['zh_closed_golds_in_pair_map']}")
    log(f"Chinese CLOSED golds outside the pair map: {inventory['zh_closed_golds_outside_pair_map']}")
    log(f"pair-map strings never a SLAKE gold (study-written): {inventory['pair_map_strings_never_a_gold']}")

    if paths.config.exists():
        old = load_json(paths.config)
        if old == json.loads(json.dumps(cfg, ensure_ascii=False)):
            log(f"{paths.config} already holds exactly this config; not rewritten")
            return 0
        found = results_exist(paths)
        if found and not args.append_decision:
            raise RuntimeError(f"{paths.config} differs from the rules in write_config.py, and model results "
                               f"exist ({found[:3]}...). The config is never edited after a result exists (only a "
                               f"confirmed user decision may be appended while every result is a pilot: "
                               f"--append-decision ID).")
        if found:
            outside = non_pilot_results(paths, found)
            if outside:
                raise RuntimeError(f"--append-decision {args.append_decision}: model results exist outside the pilot "
                                   f"run folders ({outside[:3]}); the config is never edited after such a result")
            why = append_only_problems(old, json.loads(json.dumps(cfg, ensure_ascii=False)), args.append_decision)
            if why:
                raise RuntimeError(f"--append-decision {args.append_decision}: {paths.config} would change by more "
                                   f"than appending these decisions: {why}")
            log(f"appending decision(s) {args.append_decision} to {paths.config}: model results exist only in pilot "
                f"run folders ({len(found)} raw_predictions.csv files) and nothing else changes")
            write_json(paths.config, cfg)
            log(f"wrote {paths.config}")
            return 0
        if args.append_decision:
            raise RuntimeError(f"--append-decision is for a config change after model results exist; none exists, "
                               f"so use --overwrite")
        if not args.overwrite:
            changed = sorted(k for k in set(old) | set(cfg) if old.get(k) != cfg.get(k))
            raise RuntimeError(f"{paths.config} exists and differs in keys {changed}; pass --overwrite (allowed "
                               f"only while no model result exists)")
        log(f"overwriting {paths.config} (no model result exists)")
    write_json(paths.config, cfg)
    log(f"wrote {paths.config}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
