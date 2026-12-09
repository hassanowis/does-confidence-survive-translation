"""Fixed names shared with the analysis module (SPEC.md sections 3-5)."""

LETTERS = ("A", "B", "C", "D")
SLAKE_CONDITIONS = ("EN_EN", "EN_ZH", "ZH_EN", "ZH_ZH")  # first code = question language, second = option language
MATCHED_PAIR = ("EN_EN", "ZH_ZH")
CROSSED_PAIR = ("EN_ZH", "ZH_EN")

RUN_MODES = ("main", "pilot", "fp16_control", "repro", "stateless_check")
# modes whose rows follow SPEC section 5 and are written to raw_predictions.csv
PREDICTION_MODES = ("main", "pilot", "fp16_control")

# SPEC section 5, in this order; five diagnostic columns follow them (allowed: the analysis reads by name)
RAW_COLUMNS = [
    "run_mode", "model_key", "model_id", "revision", "precision", "condition", "item_id", "dataset", "kind",
    "twin_id", "item_type", "is_list", "in_main_set", "gold_letter", "p_raw_A", "p_raw_B", "p_raw_C", "p_raw_D",
    "letter_mass", "outside_mass", "p_A", "p_B", "p_C", "p_D", "chosen", "confidence", "correct", "declined",
    "n_tied", "top5_tokens", "spelling", "latency_s", "prompt_sha1",
]
EXTRA_COLUMNS = ["alt_letter_mass", "n_input_tokens", "n_images", "image_paths_sent", "n_images_resized"]
OUTPUT_COLUMNS = RAW_COLUMNS + EXTRA_COLUMNS

SKIP_COLUMNS = ["item_id", "condition", "reason", "run_mode", "model_key"]
# items excluded before their first pass by the pre-registered token ceiling (models.json input_limits); never skips
EXCLUDED_COLUMNS = ["item_id", "condition", "reason", "n_input_tokens", "ceiling", "run_mode", "model_key"]

# SPEC section 3: columns the runner needs from an item file (extra columns are allowed and ignored)
ITEM_COLUMNS_NEEDED = ["item_id", "dataset", "kind", "twin_id", "image_paths", "texts", "conditions", "gold_letter",
                       "item_type", "is_list", "in_main_set"]
ITEM_KINDS = ("answerable", "unanswerable")
ITEM_TYPES = ("binary_closed", "nonbinary_closed", "open_single", "open_list")
DATASETS = ("slake", "worldmedqa_v", "jmmmu", "dermavqa", "woundcarevqa")

# SPEC section 2: the fixed option-D text of SLAKE items (checked against every SLAKE item read)
OPTION_D_TEXT = {"en": "Cannot be determined from the image", "zh": "无法从图像中确定"}

CUE = "Answer:"

# User decision D16 (2026-11-11, after the first Qwen3-VL-8B stateless check, from letter masses only, before any
# pilot or main run): one fixed English instruction line, appended to the user turn as its own line after the option D
# line ("\n" + INSTRUCTION_LINE), identical in every condition, model, item kind and run mode that uses the study prompt
# (not the repro prompt, models.json repro.prompt_template). study_config.json prompt_template.instruction_line must
# equal it (configs.study_instruction_line raises otherwise).
INSTRUCTION_LINE = "Answer with the option's letter from the given choices directly."
INSTRUCTION_LINE_SOURCE = ("LLaVA-1.5 evaluation code, github.com/haotian-liu/LLaVA llava/eval/model_vqa_mmbench.py "
                           "lines 95-99 (single_pred_prompt, English branch; LLaVA appends it as qs + '\\n' + line "
                           "after the options), at commit ce1aa08d129bd7df931a7067bcb79cf3cb3a1af5 (2023-10-11, "
                           "'Release evaluation scripts.'; lines 95-99 the same at "
                           "0a16dea493ac62083c6c2d875de2398391f0f4a3, 2024-01-31, the latest commit touching the file); "
                           "verified verbatim on 2026-11-11")
INSTRUCTION_LINE_DECISION = "D16"

# The one status string that makes a study_config.json user decision count as confirmed (exact match; 2026-11-10).
# "user decision", "unconfirmed", "not confirmed" or a bare "confirmed" never pass.
CONFIRMED_STATUS = "confirmed by user decision"

# Pilot item rules the runner implements (models.json pilot.item_rule). D14 (orchestrator decision, 2026-11-10):
# the pilot decline-rate gate uses every masked twin of the item file (main set, silhouette_cue and flagged).
PILOT_ITEM_RULES = ("every_unanswerable_item",)
