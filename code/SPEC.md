# Phase 5 code: shared specification (contracts between modules), contract v3

Contract v1 was written on 2026-11-09 before any module was built. v2 and v3 were written the same day, after the
pairing counts were seen and **before any model output**. Every module reads this file. A module that needs a
change to a contract records the request in its report; it never changes a contract silently.

**What changed and when**
- **v2** (2026-11-09, review round 1 of the modules): instrument gates are decided per **dataset x condition**
  group (runner and analysis); `<run dir>/excluded.csv` (items left out before their first pass by the token
  ceiling); extra raw columns `alt_letter_mass`, `n_input_tokens`, `n_images`, `image_paths_sent`,
  `n_images_resized`; precision `bf16` for the MedGemma 16-bit control; item columns `cluster_id`,
  `image_paths_by_lang`, `question_pair_count`; `config_version` in `study_config.json`.
- **v3** (2026-11-09, user decisions D1-D11, recorded with what, why and when in `study_config.json`
  `user_decisions` and `config_changes`, in `data/slake/derived/summary.json` `deviations` and in
  `construction_manual.md`): pairing option A with `strict_image` (D1); `silhouette_cue` and the reference-organ
  exclusion of masked twins (D2); pair-level exclusion reasons `answer_type_mismatch` (D1) and
  `is_list_mismatch` (D11); the blind second question review, whose disagreements exclude a pair as
  `question_mismatch` with `review_final_decision = review_disagreement` (D10); input limits, MedGemma precision,
  pilot models and the reproduction figure confirmed (D3, D4, D5, D9) and read by the runner; added-dataset gate
  failures drop only that model x dataset (D7); `config_version` 3; runner 1.2.0; analysis sensitivity on
  `strict_image` and `excluded.csv` handling; run folders `<model_key>_added`.
- **v3, round 3** (2026-11-10, before any model output; no design rule changes): the repeated-template question
  combinations, which never had a first-pass review, get a blind third review by another independent agent, so
  every "same question" rests on two model reviews as D10 says (3.1); the analysis decides the A4a spelling gate from
  `alt_letter_mass` (now a required raw column) and reads every run folder's `summary.json` (section 6).
- **v3, round 3 decisions** (2026-11-10, after the pairing counts and before any model output; recorded with id,
  date, status, timing, what, why and values in `study_config.json` `user_decisions` and `config_changes`, in
  `data/slake/derived/summary.json` `deviations` and in `construction_manual.md`):
  **D12** (user decision): the failed pairing gate `min_clean_closed_pairs` (466 clean natively closed pairs, 454
  buildable, strict_image subset 371; threshold 500, unchanged) is accepted under the **gate-acceptance contract**
  (3.3); the failure stays visible everywhere and the study is reported as deviating from the design.
  **D13** (user decision): H3 is descriptive only (section 7). **D14** (orchestrator decision, NOT a user decision):
  the pilot decline-rate gate uses all 38 masked twins (section 6). Also: the analysis decides the instrument gates
  on the `fp16_control` rows (fp16 gates, section 6); D7 applies to the early A4a check (early D7, section 6);
  runner 1.3.0; every decision record has {id, date, status, timing, what, why, values}; gate statuses are lower
  case (`passed`, `failed`); the first NORMAL upload bundle (section 8).
- **v3, runner 1.4.0** (2026-11-10, before any model output; user request "use both GPUs"; runner and run folder
  only, no design rule and no gate changed): the two-GPU split of a Kaggle session (`vqa_runner/multigpu.py`,
  notebook parameter `N_GPUS`, section 5.4). `raw_predictions.csv` keeps its columns and order; the analysis needs no
  change. New in the run folder: `task_workers.csv`, `workers/`, `workers_merged/`, the `multi_gpu` records;
  stateless_check gains the cross-GPU check (`models.json` `stateless_check.cross_gpu`, part 4). Review fixes of the
  same day (still runner 1.4.0, before any model output): the resume checks a split session's worker shards against
  the run's identity record (also when its parent died before merging), `task_workers.csv` holds only the current
  split session's assignment, the parent of a split session no longer runs the bf16 probe that allocates on GPU 0
  (each worker records its GPU memory as the driver sees it, to measure the headroom on the first Kaggle run),
  workers stop when their parent dies (section 5.4).
- **v3, runner 1.5.0 and config version 4** (2026-11-11, user decisions **D15** and **D16**, after the first real
  Kaggle run, the Qwen3-VL-8B stateless check of runner 1.4.0, and before any pilot, main or fp16_control run; decided
  from its letter masses only: no correctness, accuracy or confidence-versus-correctness quantity was computed). That
  check gave part 1 40/40 identical (largest difference 0), part 3 and the cross-GPU part 4 passed (largest difference
  0.0), part 2 failed (9/20 items changed by more than 0.001; all 20 moved toward the English answer; the 11 unchanged
  had a separate ZH top probability of at least 0.99962), and EN_EN letter mass mean 0.529, median 0.575, lowest 0.057
  with 14/20 items above 0.30 outside the letters (ZH_ZH mean 0.920, median 0.985, lowest 0.583, 2/20). It is kept,
  superseded and not evidence, in `results/phase5/checks/superseded/qwen3_vl_8b_stateless_check_runner1.4.0_before_D16/`.
  **D16**: one fixed English instruction line after the option D line of every study prompt (section 4);
  `study_config.json` `prompt_template.instruction_line` records it and every session raises when it differs from the
  runner's line; `run_config.json` identity, stateless reports and pilot/main summaries record
  `prompt_instruction_line`; the evidence gates refuse stateless and pilot reports made with another prompt (section
  6). **D15**: part 2 of the stateless check is a reported result, not a stop rule (`models.json`
  `stateless_check.part2_decides` false); new part 5 (outside-mass preview, reported). `config_version` 4 (the
  verbatim prompt changed); pairs.csv, eval_items.csv and every item and image file stay byte-identical (the prep
  pairing and build were re-run only because `build_items.py` refuses a config whose sha256 differs from the one the
  pairing recorded). No threshold or other pre-registered value changed. Every stateless check is run again on the new
  bundle. Review fixes of the same day (still runner 1.5.0 and config version 4, before any pilot or main run; no gate
  weakened): `make_bundle.py` checks D16's confirmed status in a real study config and takes only passed stateless and
  pilot reports (section 6); the D15 and D16 records name the design text they deviate from (`deviation_from`) and D15
  has its own `timing`; the source of the instruction line names the LLaVA commit (section 4); the token counts in
  `models.json` `input_limits.status_note` are marked as measured before D16; `multi_gpu_equivalence.json` records the
  runner version, the instruction line and the study config it was made with.
- **v3, runner 1.5.1, user decision D17** (2026-11-11, after the pilots on bundle `72209f075bf34e36` and before any
  main, fp16_control or added run; config version stays 4). All runs before main are done on that bundle (runner
  1.5.0): the five stateless checks and the reproduction gate passed, the `qwen3_vl_8b` pilot passed (decline rate
  0.6052631578947368, 46 of 76), and the `medgemma_4b` pilot finished complete with one check failure, its
  decline-rate gate: 0.02631578947368421 (2 of 76, EN_EN and ZH_ZH pooled) outside [0.20, 0.95]. **D17** accepts that
  failure as a reported deviation, as D12 accepted the failed pairing gate: the **gate-acceptance contract (3.3) is
  extended to the pilot decline-rate gate** (3.4); the pilot `summary.json` is never edited and the gate stays
  `failed` with its values; the study continues with every main run, fp16_control and the added runs; H1a, H1b, H2
  and H4 are not affected; H3 is already descriptive (D13); MedGemma's near-zero decline rate is reported as a
  finding and its EN-ZH decline comparison is not interpreted (floor). Runner 1.5.1 changes only `gates.py` (and the
  version in `__init__.py`); the other 17 runner files are byte-identical to bundle `72209f075bf34e36`, so the eight
  reports made with 1.5.0 stay the gate evidence. `make_bundle.py --evidence` uses the same acceptance code and now
  checks every report before it writes anything. `models.json` changed only in its gate notes
  (`gates.evidence_before_main`, new `gates.pilot_gate_acceptance`). `study_config.json` gained only the D17 record
  and one `config_changes` entry, written by `write_config.py --append-decision D17` (2.); the prep pairing and build
  were re-run because `build_items.py` refuses a config whose sha256 differs from the one the pairing recorded, and
  `pairs.csv`, `eval_items.csv`, `eval_items_added.csv`, every image and every evidence file are byte-identical (only
  the study config's sha256 in `pair_summary.json` and `summary.json` (`sha256_config`) and in `bundle/MANIFEST.json`,
  the bundle's copy of the study config, `construction_manual.md` (which lists every decision) and `verify_report.json`
  changed, hashed over all of `data/` and `results/phase5/` before and after; `verify_outputs.py` 0 problems).
  Review fixes of the same day (still runner 1.5.1 and config version 4, before any main run; no gate weakened): the
  D17 record was appended again (the pre-D17 config, byte-identical to the one in bundle `72209f075bf34e36`, restored,
  then `write_config.py --append-decision D17`; only its `applied_in` and `deviation_from` texts differ from the first
  append, every value is the same) so that `applied_in` no longer says the analysis reports it and `deviation_from`
  quotes design_v1.tex verbatim; the prep pairing and build were re-run as before (`pairs.csv`, the item files, every
  image and every evidence file byte-identical; only `sha256_config` in `pair_summary.json` and `summary.json`,
  `bundle/MANIFEST.json` and the bundle's copy of the study config changed; `verify_outputs.py` 0 problems).
  `make_bundle.py --evidence` now also refuses a repro report that is not the passed gate and a pilot of a model
  outside the D5 pilot models or on item files the bundle does not hold, with the runner's own functions
  (`gates.repro_report_problems`, `gates.pilot_scope_problems`, factored out of `gates.evidence_check` without a change
  of behaviour), so it never builds a bundle whose evidence the runner refuses for these reasons. **Open item: the
  analysis module (`code/analysis`) does not read D17 yet** and would refuse the `medgemma_4b` pilot (3.4); it must be
  extended before any analysis run. The Kaggle runs do not depend on it. (Closed on 2026-11-13, next entry.)
- **v3, analysis reads D16 and D17** (2026-11-13, after the five main runs on bundle `566cad35b46b50a0` and before any
  statistic of them; `code/analysis` only, no gate weakened, no pre-registered value changed, `code/kaggle`,
  `code/prep` and `code/config` byte-identical): the analysis accepts the failed `medgemma_4b` pilot gate only through
  the runner's own `gates.pilot_gate_acceptance` (imported) plus its own pooled recount (3.4); it checks the D16 line of
  every analysed run summary, the run provenance (study config hash, with the config before D17 rebuilt by the prep
  serialiser for the pilots), and has a blind `--validate-only` mode (sections 6 and 7). `--validate-only` on the seven
  run folders then present (five main runs, two pilots): passed, exit code 0, no problem.
- **v3, review fixes of the analysis** (2026-11-13, same day, before any statistic of the main runs; `code/analysis`
  only, no gate weakened, no pre-registered value changed): the pre-D17 config rule needs a folder whose rows are all
  pilot rows (a summary that only claims `pilot` is refused) and `run_modes` is accepted only under `--synthetic`;
  every D5 pilot model needs its one pilot folder among the analysed runs and D17 needs the pilot it names there
  (leaving a pilot folder out of `--runs` now stops); every run summary's `item_files_sha256` must name the analysed
  item files with equal sha256; `--validate-only` returns exit code 2 for failures the design confines (invalid
  fp16_control, an added dataset left out by D7) and its whitelist accepts only known names and integer counts
  (sections 6 and 7).
- **v3, corrections after the first full analysis** (2026-11-14, AFTER the unblinding: the first full analysis of
  the main runs was made once on 2026-11-14 and is kept unchanged in
  `results/phase5/_work_final_analysis/analysis_v1/`; `code/analysis` and this section 7 only; no gate, threshold,
  family, margin, definition, seed or draw changed; every change and every reported number it changed is listed in
  `results/phase5/analysis_corrections.md`): a review of that output against this plan found places where the code
  did not do what section 7 and design_v1.tex already required. Fixed: the bootstrap interval of agreement's coverage
  (H4) is the percentile interval of k_b / n_b (before: k_b / n with the fixed n; only `coverage_ci95` in
  statistics.json changes); the H3 contrasts of declines a, q and m are printed with their whole-image bootstrap
  intervals and m is shown (D13); the H2 interaction is read per measure and the four one-change comparisons are
  printed; the power section gives the plan's formula with the planning values at the real n and J (H1a, H1b, H2 at
  0.005, TOST power, H1c and H4 half-widths) and labels the observed-input values; captions no longer say that every
  gate passed; the planned free-generation analysis is stated as not done (`free-generation-not-run`); presentation
  fixes (section 7). Rerun with the same command, inputs, seed and draws.

Source of truth for the design, in this order: `results/merge/design_v1.tex` (Section IV, every rule and `% src:`
note); `results/merge/rq_hypotheses_v1.tex` (RQ1-RQ4, H1a-H4, measures c, p, g, d, q, a); `docs/AGENT_BRIEF.md`
Part A (A3, A4a, A9: raise with values, never assert, no silent drops) and T1-T8, where design_v1.tex wins on any
conflict (all clean pairs are used; the primary endpoint is H1b, mean d; agreement is H4; SLAKE is NOT parallel:
253 of 642 images have unequal question counts and 86 more a different content_type sequence, so A4's "same
length" claim is wrong); `docs/SETUP_AND_RESOURCES.md` sections 3-9 and
`docs/FAILURE_MODES.md`. The user decisions D1-D13, D15-D17 and the orchestrator decision D14 change the design only
where they say so; no pre-registered threshold value was changed by any of them (D16 changes the verbatim prompt, D15
turns one instrument check into a reported result, D12 and D17 accept a failed gate whose threshold stays).
Nothing here edits `paper.tex`, `references.bib`, `docs/` or `results/merge/`.

## 1. Folders and ownership (each module writes only its own paths)

| Path | Owner |
|---|---|
| `data/slake/` (raw, revision a9083ce6c34ac3ffb17671a605962924d8a8f9e9, SHA256SUMS.txt) | read-only |
| `code/prep/`, `code/config/study_config.json`, `data/slake/derived/`, `results/phase5/prep/` | prep |
| `code/kaggle/`, `code/config/models.json`, `results/phase5/kaggle_smoke/`, `kaggle_upload/` | kaggle |
| `code/analysis/`, `results/phase5/analysis_dev/`, `results/phase5/analysis/` | analysis |
| `code/added/`, `data/added/`, `results/phase5/added/` | added datasets |
| `results/phase5/runs/`, `results/phase5/checks/` | the user (unzipped Kaggle outputs, see 5.3) |
| `code/SPEC.md`, `code/.venv/` (Python 3.11; see `code/venv_freeze.txt`) | orchestrator |

Local Python: `code/.venv/Scripts/python.exe` (Git Bash; `-X utf8` when printing Chinese). Files are written with
the Write tool, not shell heredocs. Nothing is installed into the shared venv; a missing package is reported. The
shared venv has no torchvision, which the Qwen3-VL and InternVL processors need; the local runner smoke and
integration runs with the tiny random-weight models therefore use a separate venv in the session scratch folder
(torch 2.15.0+cpu, torchvision 0.29.2+cpu, transformers 5.22.2, the same torch and transformers as the shared venv;
`code/kaggle/tools/run_smoke.py` says so). Tests, prep, bundle building and the analysis use the shared venv.

## 2. Pre-registered values: `code/config/study_config.json` (prep; `config_version` 4 since 2026-11-11, D15/D16)

Written before any model output and never edited after a result exists. seed 20261109; min_letter_mass 1e-3;
max_outside_mass 0.30 with max_share_above_outside_mass 0.10; max_tie_share 0.01; max_skip_share 0.01 plus the
two-proportion skip test (skip_balance_alpha 0.05); min_masked_frac 0.005; small_mask_cut 0.01; pilot decline
0.20-0.95 (pilot_decline_min/max); **pilot_models ["qwen3_vl_8b", "medgemma_4b"] (D5)**; min_clean_closed_pairs
500; list_stratum_descriptive_below 120; repro_tolerance_pts 3.0 and repro_published_study/figure/source (0.786,
D9); equivalence_margin 0.05; alpha 0.05; bootstrap_resamples 10000; ece_bins 10 on [0.25, 1]; conditions EN_EN,
EN_ZH, ZH_EN, ZH_ZH (question language, option language); option D EN "Cannot be determined from the image", ZH
"无法从图像中确定"; "none of the above" EN "None of the above", ZH "以上都不是"; the Chinese yes/no pair map; the
organ -> legend-value sets of `mask.txt`; `pairing_rule` (D1), `is_list_mismatch_rule` (D11), `list_separators`
(、 和 , ， : D6), `silhouette_cue` and `reference_organ` patterns (D2), `question_screen` (D10);
`prompt_template` (user turn, cue `Answer:` and, since version 4, `instruction_line` verbatim with its position,
scope, source and decision D16).
`user_decisions`: list of {id, date, status, timing, what, why, values} (D1-D17; `write_config.py` raises if a
record lacks one of these keys). A decision counts as confirmed only when its status is EXACTLY
`confirmed by user decision` (runner, `make_bundle.py`, analysis; a status that merely contains "confirmed" does not
count). D14 has status `orchestrator decision` and `decided_by` says it was not the user. The runner reads D3, D4,
D5, D7, D9 and raises if they differ from `models.json` (section 6); `models.json` `pilot` cites D14. D12 `values`:
`accepts_failed_gate` and `gate_values_at_decision` (3.3); D13 `values.h3_mode` = `descriptive`; D14
`values.pilot_item_set` = all masked twins. `gate_acceptance`: the rule of 3.3 and its accepting status. D15 and D16
(2026-11-11, status `confirmed by user decision`): D15 `values.part2_decides` false, thresholds unchanged, the numbers
of the check it was decided on; D16 `values.instruction_line`, position, source, the numbers it was decided on. Both
carry `deviation_from`, as D12 and D13 do (D15: design_v1.tex "asking two questions in one context changes the
output" as the kaggle module's part-2 rule; D16: the prompt and reproducibility sentences of design_v1.tex and paper
Section IV). The runner and `make_bundle.py` require D16 confirmed in a real config (with the line, section 4) and the
runner requires D15 confirmed while `models.json` `stateless_check.part2_decides` is false.
**D17** (2026-11-11, status `confirmed by user decision`, timing "user decision after the medgemma_4b pilot on bundle
72209f075bf34e36 (runner 1.5.0) and before any main, fp16_control or added run"): `values.accepts_failed_gate`
`pilot_decline_rate:medgemma_4b` and `values.gate_values_at_decision` {`model_key` medgemma_4b, `decline_rate`
0.02631578947368421, `rows` 76, `n_declined` 2, `range` [0.2, 0.95], `summary_sha256` c644e070... (the pilot's
`summary.json`), `bundle_content_id` 72209f075bf34e36, `item_files_sha256` {eval_items.csv: 89fb0c7e...}}, the
`qwen3_vl_8b` pilot for context (`other_pilot_for_context`, 0.6052631578947368), `deviation_from` (design_v1.tex lines
165-166 and paper.tex Section IV, Unanswerable items; docs/AGENT_BRIEF.md T2 step 5, "for either model"). D17 is the
first record written after model results exist: `write_config.py` refuses any config change once a
`raw_predictions.csv` exists under `results/phase5/runs/`, except `--append-decision ID`, which only appends confirmed
user decisions with exactly those ids and one `config_changes` entry (every other key and the earlier records and
entries unchanged) and only while every result lies in a pilot run folder (`<model_key>_pilot`). `config_version` stays
4: no pre-registered value, prompt or item rule changed (as D12-D14 kept version 3).

## 3. Item files

`data/slake/derived/eval_items.csv` (prep) and `data/added/eval_items_added.csv` (added). One row per item, UTF-8,
these columns first (extra columns allowed after them; readers read by name):
`item_id`, `dataset`, `kind`, `twin_id`, `image_paths`, `texts`, `conditions`, `gold_letter`, `item_type`,
`is_list`, `content_type`, `answer_type`, `modality`, `location`, `flag_polarity`, `flag_order`, `in_main_set`,
`masked_px`, `masked_frac`, `option_rule`, `substitution`.

- `item_id`: SLAKE answerable `slake_<img>_<idx>`, masked twin `<answerable id>_M`, added `<dataset>_<source id>`.
- `dataset`: `slake`, `worldmedqa_v`, `jmmmu`, `dermavqa`, `woundcarevqa`. `kind`: `answerable` / `unanswerable`
  (`twin_id` = its answerable twin; `gold_letter` D).
- `image_paths`: JSON list of bundle-relative paths (`images/...`), several allowed. Optional
  `image_paths_by_lang`: JSON {language: list}, the images of a condition's QUESTION language (JMMMU edited images).
- `texts`: JSON {language: {"question", "options": [A, B, C, D]}}; SLAKE "en" and "zh", option D the fixed text,
  options A-C each language's own gold strings in one seeded order shared by both languages; no question is
  translated (study-written Chinese: option D, "none of the above", the yes/no complements).
- `conditions`: SLAKE (both kinds) the four crossed conditions; added datasets matched only, one per language.
- `item_type` (binary_closed, nonbinary_closed, open_single, open_list); `in_main_set` False for flagged pairs
  (`flag_polarity`, `flag_order`), for masked twins of flagged items and for `silhouette_cue` twins.
- SLAKE extra columns (required by the analysis since v3): **`strict_image`** (bool, the same on every item of an
  image: the image also passes the ORIGINAL rule of design_v1.tex, equal question counts and the same content_type
  AND answer_type sequences; D1) and **`silhouette_cue`** (bool, True only on unanswerable twins whose question,
  EN or ZH, asks about the masked organ's position, location, side, size or shape or compares its size; D2).
  Also `question_pair_count`, `img_name`, `idx`, `gold_en`, `gold_zh`, `image_sha256`, `masked_organs`, ...
- Added extra columns: `cluster_id` (bootstrap unit; empty = the item), `case_id`, `languages`, `n_images`, ...

### 3.1 Pairing and exclusions (prep, D1, D10, D11)
An image enters if both languages have the same number of questions and the same content_type sequence; questions
pair by position. Each position pair has one `excluded_reason` in `data/slake/derived/pairs.csv` (empty = kept):
`answer_type_mismatch` (EN and ZH answer_type differ, D1; listed in
`results/phase5/prep/pairing/answer_type_mismatches.csv`), `is_list_mismatch` (golds disagree on being a list,
D11; `is_list_mismatches.csv`), `question_mismatch` (automatic screen hit, or the merged review: a pair is the same
question only if BOTH reviews say same and there is no automatic hit; for a repeated-template combination the two
reviews are the blind second review and a blind third review, `question_pairs_blind_templates.csv` ->
`question_pair_review_third.csv`, and an exclusion covers every pair using it; `review_final_decision` is
`different`, `review_disagreement` or `template_different` for review exclusions; `question_mismatches.csv`,
`question_review_merge_excluded.csv`), `contradictory_gold`. Masked twins whose mask covers a reference organ
instead of the asked organ are excluded and listed (`results/phase5/prep/items/reference_organ_excluded.csv`, D2).
Nothing is dropped without a count and a listing. Gate: at least 500 clean natively closed pairs, else the study
stops (`summary.json` `gates_failed_in_pairing`), unless a confirmed user decision accepts the failure under the
contract of 3.3. On the current build the gate FAILED (466 clean natively closed pairs, 454 buildable into main-set
items, strict_image subset 371, threshold 500) and D12 accepts it.

### 3.2 Images
SLAKE source images are byte copies (`images/slake/<img>/source.jpg`); masked images are lossless PNG
(`images/slake_masked/<item_id>.png`) with the target organ's legend pixels set to 0. Added images under
`images/<dataset>/...` (`data/added/bundle_images/`).

### 3.3 Gate-acceptance contract (D12, 2026-11-10; prep writes it, make_bundle and the runner read it, the analysis reports it)
- In `results/phase5/prep/pairing/pair_summary.json` and `data/slake/derived/summary.json` a failed gate's entry
  keeps `status: "failed"` and its values (`count` 466, `count_buildable` 454, `count_strict_image_subset` 371,
  `threshold` 500) and gains `accepted_by: "D12"` (summary.json also an `acceptance` record). The top level of
  summary.json keeps `gates_failed_in_pairing: ["min_clean_closed_pairs"]` (the failure stays listed) and adds
  `gates_failed_accepted` {gate: decision}, `gates_failed_not_accepted`, `build_kind` (`normal` / `development`),
  `development_build_with_failed_gates`, `cleared_for_main_run: true` and `cleared_by: ["D12"]`.
- A failed gate is accepted only if its `accepted_by` names a decision of `study_config.json` `user_decisions`
  whose status is exactly `confirmed by user decision`, that decision is the only one naming the gate in
  `values.accepts_failed_gate`, and its `values.gate_values_at_decision` equal the gate's values now (an acceptance
  does not carry over to a build with other counts). A build is NORMAL only if every failed gate is accepted;
  otherwise it stays a development build (prep `--record-gate-failures`, `GATES_FAILED.txt`, not cleared).
- Code: prep `common.py` `evaluate_failed_gates` (writes) and `verify_outputs.py` `check_gate_contract` (its own
  recount and decision); kaggle `vqa_runner/gates.py` `prep_gate_acceptance`, called by `make_bundle.py` and by
  the runner on the bundle's own `gates/prep_summary.json` and `config/study_config.json` (it raises if
  `BUNDLE_MANIFEST.json` says otherwise); analysis `prep_gates.py` `read_prep_gates` (`--prep-summary`, required
  unless `--synthetic`; a development build stops a non-synthetic analysis; statistics.json `design_deviation_D12`
  and the report state the failed gate, its values and D12).
- Files: the prep's `data/slake/derived/bundle/GATE_DECISIONS.txt`; in the upload bundle `GATE_DECISIONS.txt` at the
  root (failed gate, values, decision id, status, date, what) and the prep's file as `gates/prep_GATE_DECISIONS.txt`,
  never `GATES_FAILED.txt`. Notebook cell 3 prints `GATE_DECISIONS.txt` at the start of every session.

### 3.4 The contract extended to the pilot decline-rate gate (D17, 2026-11-11; kaggle reads it; the analysis reads it with the same function since 2026-11-13)
- The pilot `summary.json` is never edited: its `check_failures` and `check_failures_stopping` keep the decline-rate
  line and `two_proportion_skip_tests.pilot_decline_rate` its values; the gate keeps status `failed`.
- A pilot summary with check failures counts as gate evidence before main and fp16_control only if
  `vqa_runner/gates.py` `pilot_gate_acceptance` accepts it: the summary is complete with `checks_decided` true; its
  only check failure, and its only stopping one, is exactly the decline-rate line (`pilot: decline rate <rate:.4f>
  (EN_EN and ZH_ZH pooled, <rows> rows) outside [<lo>, <hi>]: the study stops (design_v1.tex, Unanswerable items)`,
  rebuilt from the recorded values); the rate lies outside the range and the range is the pre-registered one
  (`models.json` `instrument_rules.pilot_decline_range`); no dropped datasets; exactly one decision of the bundle's
  `study_config.json` names `pilot_decline_rate:<model_key>` in `values.accepts_failed_gate`; its status is exactly
  `confirmed by user decision`; and its `values.gate_values_at_decision` has exactly the keys `model_key`,
  `decline_rate`, `rows`, `n_declined` (rate x rows), `range`, `summary_sha256` (of the evidence file),
  `bundle_content_id` (the summary's `gates`) and `item_files_sha256`, each equal to the value now. The other evidence
  rules stay: the D16 instruction line, the D5 pilot models, the same item files as the run. Stateless and repro
  evidence rules are unchanged.
- The same function decides in `make_bundle.py --evidence` (before anything is written; a refused pilot stops the
  build) and in the runner on Kaggle (`gates.evidence_check`, on the bundle's own evidence copy and study config).
  The runner prints `[gates] pilot <model>: decline-rate gate FAILED (<rate>, <n> of <rows> declined, range [..]) and
  stays reported; accepted by the confirmed user decision <id> (gate ..., evidence ...)` and records the accepted gate
  in the gates block (5.2); it raises when `BUNDLE_MANIFEST.json` `upstream_gates.pilot_gates_accepted` lists other
  gates than it accepts now (no override). `make_bundle.py` also applies the runner's pilot scope tests
  (`gates.pilot_scope_problems`: a study model, a D5 pilot model, item files the bundle holds with the same sha256)
  to every pilot and the runner's repro tests (`gates.repro_report_problems`) to the repro report, so an accepted
  gate never lands in a bundle whose evidence the runner refuses on Kaggle.
- Current record: D17 accepts `pilot_decline_rate:medgemma_4b` (2 of 76, 0.02631578947368421, range [0.2, 0.95],
  summary sha256 c644e070..., bundle `72209f075bf34e36`). Any other pilot failure, model or value is refused.
- **Analysis (since 2026-11-13; the former open item):** `code/analysis/pilot_gates.py` `accept_failed_pilot` imports
  `vqa_runner.gates` from `code/kaggle` (`analysis/shared_code.py`; no copy, no bytecode written into `code/kaggle`)
  and calls `pilot_gate_acceptance` with the pilot run folder's `summary.json` (read again from disk and hashed: its
  sha256 must equal `gate_values_at_decision.summary_sha256`), the study config's `user_decisions` and the
  pre-registered range. On top of that rule the analysis accepts the gate only when the accepting decision is exactly
  `D17` and its own recount from the pilot rows (all masked twins, EN_EN and ZH_ZH pooled, D14) gives the same `rows`,
  `n_declined` and `decline_rate` as `gate_values_at_decision`. Both `validate.py` `check_run_summaries` (a pilot run
  folder whose only stopping failure is the decline-rate line) and `validate.py` `pilot_gate` (a pooled rate outside
  the range) decide through this function; anything else stops exactly as before: another model's failing pilot, an
  extra or different failure, an incomplete run, D17 missing or with another status, a second decision naming the
  gate, other values or sha256, a recount that differs. D17 counts only with its evidence among the analysed runs:
  the pilot it names must be there with its failed gate accepted, and every D5 pilot model needs its one pilot run
  folder there (`pilot_gates.pilot_coverage_failures`), so leaving a pilot folder out of `--runs` stops the analysis
  instead of dropping the deviation and the H3 label. The pilot gate output keeps the pooled rate with
  `gate_status` `failed` and `accepted_by` `["D17"]`; `statistics.json` `design_deviation_D17` (gate, status failed,
  values, evidence, recount, the decision's text) and `analysis_report.md` state it; MedGemma's EN_EN vs ZH_ZH decline
  comparison on the masked items (H3, D13) carries the label `not interpreted (floor; D17)` (section 7).

## 4. Prompt and readout (kaggle)

One user turn: the image(s), then `<question in Q-lang>\nA) <opt A in O-lang>\nB) ...\nC) ...\nD) ...\n<instruction
line>`; the assistant turn is prefilled with `Answer:` and the next-token distribution after it is read in float32
from the output head (checked against the model's own logits). **Instruction line (user decision D16, 2026-11-11):**
exactly `Answer with the option's letter from the given choices directly.`, appended as `"\n" + line` after the option
D line, identical in every condition (EN_EN, EN_ZH, ZH_EN, ZH_ZH and every added-dataset condition), for every model,
every item kind (answerable and masked) and every run mode that uses the study prompt (stateless_check, both user
turns of its part-2 shared context and the cross-GPU repeat included, pilot, main, fp16_control). Source, verified
verbatim on 2026-11-11: LLaVA-1.5 evaluation code, github.com/haotian-liu/LLaVA `llava/eval/model_vqa_mmbench.py`
lines 95-99 (`single_pred_prompt`, English branch; LLaVA appends it as `qs + "\n" + line` after the options), at
commit `ce1aa08d129bd7df931a7067bcb79cf3cb3a1af5` (2023-10-11, "Release evaluation scripts."); lines 95-99 are the same
at `0a16dea493ac62083c6c2d875de2398391f0f4a3` (2024-01-31, the latest commit that touches the file). One
constant holds it (`vqa_runner/constants.py` `INSTRUCTION_LINE`, used by `prompt.user_text`); `study_config.json`
`prompt_template.instruction_line` must equal it, else every session raises at its start (`configs.study_instruction_line`)
and `make_bundle.py` refuses to build. The same English line in all conditions keeps the prompt a secondary factor held
at one level, as the English cue is. The reproduction gate's prompt (`models.json` `repro.prompt_template`, the
published study's format) is unchanged. The letter-id resolution (after the cue, A4a) is unchanged. Letter ids resolved once per model (single-token spelling
shared by A-D, spaced form preferred), frozen in `letter_ids.json`; the A4a check compares the other spelling's
mass on the first 50 passes of every session and on the complete run. Every query is a separate forward pass with
no shared context; nothing is generated. Images above 1,048,576 pixels are scaled down (aspect kept, bicubic)
before the processor; an item whose prompt exceeds 16,384 input tokens for a model is excluded for that model in
ALL its conditions before its first pass (D3).

## 5. Run outputs (kaggle writes, analysis reads)

### 5.1 `<run dir>/raw_predictions.csv`
One row per item x condition x model, these columns in this order: `run_mode` (main, pilot, fp16_control),
`model_key`, `model_id`, `revision`, `precision` (**nf4**; **bf16** for fp16_control, D4; `fp32_cpu` only in local
smoke tests), `condition`, `item_id`, `dataset`, `kind`, `twin_id`, `item_type`, `is_list`, `in_main_set`,
`gold_letter`, `p_raw_A`..`p_raw_D` (before renormalisation), `letter_mass`, `outside_mass`, `p_A`..`p_D`
(renormalised, sum 1 +- 1e-6), `chosen`, `confidence` (= p of chosen), `correct`, `declined` (chosen == D),
`n_tied`, `top5_tokens` (JSON), `spelling`, `latency_s`, `prompt_sha1`; then `alt_letter_mass`, `n_input_tokens`,
`n_images`, `image_paths_sent` (JSON), `n_images_resized`. A split session (5.4) writes the same columns in the same
order, rows in the order a single-worker session writes them; only `latency_s` depends on the GPU.

### 5.2 Other files of a run
`skips.csv` (item_id, condition, reason, run_mode, model_key: only CUDA out-of-memory twice; counted in the skip
share). **`excluded.csv`** (item_id, condition, reason = `over_token_ceiling`, n_input_tokens, ceiling, run_mode,
model_key): pre-registered exclusions, never skips, never rows of raw_predictions.csv; an item is excluded in all
its conditions. `run_config.json`, `letter_ids.json`, `run_log.jsonl`, `timing.json`, `requirements.lock`,
`requirements_before_uninstall.lock`, `summary.json` (`status` complete / incomplete_time_budget / incomplete,
`per_group` by dataset:condition, `check_failures`, `check_failures_stopping`, `dropped_model_datasets` (D7),
`item_files_sha256`, `gates`). Each `dropped_model_datasets` entry has `model_key`, `failures` and `stage`
(`complete_run`, or `early_spelling_check` for an early D7 drop, which also writes `early_spelling_check.json` and
`early_dropped_datasets.json`, kept across sessions). `run_config.json` `sessions[].gates` records the bundle
content id, the
failed prep gates, the accepted gates and their decisions (`prep_gates_accepted_by`), `development_build`, the
evidence files, their problems and any override reason, and since runner 1.5.1 the accepted pilot gates
(`pilot_gates_accepted`: gate, model, evidence file, status `failed`, values, failure line, decisions;
`pilot_gates_accepted_by`, e.g. `["D17"]` in main and fp16_control, empty in other modes); a pilot's `task_report` holds `pilot_rule` (D14) and
`pilot_items_check`. Check modes write `stateless_report.json` (stateless_check) and `repro_report.json` +
`repro_predictions.csv` (repro). Since runner 1.4.0 a session started through the notebook records `N_GPUS` under
`multi_gpu` (in `run_config.json` `sessions[]`, `summary.json`, `stateless_report.json`, `repro_report.json`); the
split session's files are in 5.4. Since runner 1.5.0 (D16) `run_config.json` holds `prompt_instruction_line` in its
identity (a resume from a session whose record lacks it or differs is refused) and `summary.json` and
`stateless_report.json` record `prompt_instruction_line`, `prompt_instruction_line_sha1` and
`prompt_instruction_line_decision` (D16).

### 5.5 Stateless check (`stateless_report.json`, `stateless_rows.csv`; runner 1.5.0)
20 answerable main-set SLAKE items on 20 different images (seeded), EN_EN and ZH_ZH. `stateless_rows.csv` keeps its
columns (`item_id`, `condition`, `pass_label`, `p_raw_A`..`p_raw_D`, `letter_mass`, `p_A`..`p_D`, `chosen`,
`prompt_sha1`, `alt_letter_mass`; the cross-GPU rows use the same).
- Part 1 (decides): each item and condition asked twice in separate calls; max |p1 - p2| of the raw letter
  probabilities <= `identical_tol` (1e-6) and the same choice.
- Part 2 (**reported, not a stop rule, D15**, `models.json` `stateless_check.part2_decides` false; a missing key keeps
  the old rule, true): the Chinese question asked after its English twin and the model's English answer in one context
  (both user turns carry the instruction line). Reported: `n_changed` (renormalised letter probability moved by more
  than `changed_min_abs_diff` 0.001), `share_changed`, `min_share_changed` (0.5), `changed_by_more_than`, `decides`,
  `below_planned_share`, `n_choice_changed`, `n_shared_choice_equals_en`, `n_separate_zh_equals_en`,
  `n_moved_toward_en` (items whose shared-context renormalised probability of the separate English choice is higher
  than in the separate ZH call) and per row `separate_zh_top_p`; log line `part 2 (reported, D15; not a stop rule)`.
  With `part2_decides` false the runner needs D15 confirmed in `study_config.json` (not in local smoke tests).
- Part 3 (decides, A4a): per condition, the other spelling's mean mass on the first separate calls must not exceed
  the frozen spelling's.
- Part 4 (decides, two GPUs only): the cross-GPU check of 5.4.
- Part 5 (**reported, never a stop rule**, `part5_outside_mass`): per condition (EN_EN, ZH_ZH) on the first separate
  call of every item: `n`, letter mass mean, median and minimum, `n_outside_mass_above` and
  `share_outside_mass_above` (outside mass = 1 - letter mass above the study `max_outside_mass` 0.30, the comparison of
  `checks.py`), `max_share_above_outside_mass` (0.10, the main-run limit per dataset x condition) and
  `main_rule_would_stop` (share above the limit); `first_calls` lists every first call with its letter mass, outside
  mass and `top5_tokens` (the readout code of the main run's `top5_tokens` column). One log line per condition, and a
  line starting with `WARNING` when `main_rule_would_stop`: the main run of this model would stop at its end; the user
  sends the output to Claude.
`passed` depends on parts 1, 3 and 4 only.

### 5.4 Two-GPU split (runner 1.4.0, `vqa_runner/multigpu.py`)
- `N_GPUS` (notebook parameter): `"auto"` = two workers when two CUDA GPUs are visible (GPU T4 x2), else one; `"1"` =
  the single-worker path, unchanged (run_predictions / run_repro / run_stateless in the notebook process); `"2"` =
  two workers, a `RuntimeError` when fewer than two GPUs are visible. `main`, `pilot`, `fp16_control` and `repro` split.
- Workers: separate processes (`python -u -m vqa_runner.worker --spec <file>`), `CUDA_VISIBLE_DEVICES` = the
  worker's GPU set before torch is imported (so `device_map {"": 0}` is that GPU; when the notebook process itself
  runs with `CUDA_VISIBLE_DEVICES` set, worker i gets the i-th entry of that list), no Hugging Face token in their
  environment, `HF_HUB_OFFLINE=1`, `HF_HUB_DISABLE_PROGRESS_BARS=1`, `PYTHONSAFEPATH=1`; a worker that imported
  another copy of `vqa_runner` than the parent's fails at once. The parent downloads the snapshot once (token from
  the Kaggle Secret, never written) and never loads a model; it does not run the bf16 probe of the GPU check (on a T4
  that probe allocates on GPU 0 and would keep a CUDA context beside worker 0's model), so a split session's
  `run_config.json` `sessions[].gpu` has `bf16_supported: null` and each worker's full GPU record is in
  `sessions[].multi_gpu.workers[].gpu_seen_by_worker`; the notebook's GPU-check cell runs in a fresh Python for the
  same reason. Worker 1 loads only after worker 0 reports its model loaded. Their lines are printed by the parent
  with `[w0]` / `[w1]` (the cross-GPU child of stateless_check: `[gpu1]`). CPU threads stay at torch's default, as in
  a single session; the two workers share the 4 vCPUs of GPU T4 x2.
- Assignment: the items with passes left, in task order, item k -> worker k mod n; all conditions of an item on one
  worker. `<run dir>/task_workers.csv` (`item_id`, `condition`, `worker`, `gpu_name`): one row per key THIS split
  session assigned, task order. An earlier split session's file moves with its shards to
  `workers_merged/sessionNN/task_workers.csv`; after a single-worker session the run folder has none.
- Each worker writes into `<run dir>/workers/w<i>/`: `raw_predictions.csv`, `skips.csv`, `excluded.csv`,
  `run_log.jsonl`, `run_config.json`, `letter_ids.json`, `timing.json`, `early_spelling_check.json` /
  `early_dropped_datasets.json` (when its early check failed), `drops_published.json`, `status.json` (state
  `starting`, `planned`, `waiting_for_load_turn`, `loading`, `loaded`, `running`, then `finished`, `time_budget`,
  `stopped` or `failed`; GPU memory after load and at the end as the driver sees it, torch threads, the parent
  watch), `spec.json`, `stdout.log`. The same per-task code as a single session runs in each worker; the early A4a
  check and the timing are decided per worker on its own first passes; the session deadline (11 h from the session
  start) is shared; a D7 drop decided by one worker is applied by the other before its next pass.
- Merge (parent, after every worker ended): rows already in the run files first, then this session's rows in task
  order, appended to the standard `raw_predictions.csv`, `skips.csv`, `excluded.csv` (a key in two shards, or a shard
  row that differs from the run files, raises); worker log lines join `run_log.jsonl` with `worker`; D7 drops of
  every worker join `early_dropped_datasets.json`; `early_spelling_check.json`, `timing.json`, `letter_ids.json` and
  `run_config.json` (the workers' identity compared; `sessions[].multi_gpu`: `n_workers`, the setting, the visible
  GPUs, the assignment rule and per worker GPU index and name, items, passes, load seconds, GPU memory after load and
  peak, wall time, new rows, state, exit code) are written; `workers/merged.json` marks the merge. Then the same
  end-of-run code as a single session (`runner.finish_run`) decides completeness and every gate on the merged files
  and writes `summary.json` (`early_spelling_check` holds each worker's result under `per_worker`).
- Failure: a worker that exits with an error (exception, stopping check, out of memory, killed; one that dies during
  its model load is reported in state `loading`) makes the parent stop the other (a `workers/STOP` file, then
  terminate and kill after a grace period), merge both shards, log `session_failed` and raise with the worker's last
  lines; no `summary.json` is written (as in a single session that stops on an error). A worker whose parent process
  has ended (the parent was killed) stops at its next pass with its rows kept (state `stopped`; its later lines go to
  its `stdout.log`).
- Resume (by keys): the earlier session's files and its `workers/` shards (with its `task_workers.csv`) are copied
  (RESUME_FROM) or found in the run folder. Before any shard row is merged, the shards' identity record
  (`run_config.json`, `letter_ids.json`) is compared with each other and with the run's `run_config.json` /
  `letter_ids.json` (the same identity keys as a single-worker resume); when the run has no `run_config.json` (the
  parent of that session died before its merge), the shards' record becomes the run's and that session is added to
  `sessions[]` (`multi_gpu.recorded_from_worker_shards`), so the new session is compared with it exactly as a
  single-worker resume is. Shard rows the run files lack are then appended, the shards move to
  `workers_merged/sessionNN/`, and only keys found nowhere are run, re-split over the workers. A single-worker
  session after a split one consolidates the shards the same way before run_predictions continues (its
  `sessions[].resumed_from` names the folder it continued). Rows of a resumed run keep the earlier rows first, so a
  resumed run equals an uninterrupted one in its rows, not always in their order.
- repro: question k -> worker k mod n (the sampling seeds keep k); the parent merges `repro_predictions.csv` in
  question order and decides the gate with the same code; no resume (one session).
- stateless_check (parts in 5.5): runs in the notebook process on GPU 0 as before; with two workers, part 4, the
  cross-GPU check:
  a child process on GPU 1 repeats the first `stateless_check.cross_gpu.n_tasks` (20) separate calls; every task's
  p_A..p_D must agree within `max_abs_diff` (1e-4) and choose the same letter, else the check fails
  (`stateless_report.json` `cross_gpu_check`), and main cannot start (section 6). One worker: not run, recorded.
- The analysis reads `results/phase5/runs/*/raw_predictions.csv` (one folder level), so the worker shards under
  `workers/` are never read as runs.

### 5.3 Folder layout (the user unzips each Kaggle output zip here)
| Run (MODEL_KEY, RUN_MODE, RUN_TAG) | Folder |
|---|---|
| model, main, "" (SLAKE) | `results/phase5/runs/<model_key>/` |
| model, main, "added" (added datasets only; the runner refuses SLAKE items with this tag) | `results/phase5/runs/<model_key>_added/` |
| qwen3_vl_8b / medgemma_4b, pilot | `results/phase5/runs/<model_key>_pilot/` |
| medgemma_4b, fp16_control | `results/phase5/runs/medgemma_4b_fp16_control/` |
| model, stateless_check | `results/phase5/checks/<model_key>_stateless_check/` |
| qwen3_vl_8b, repro | `results/phase5/checks/qwen3_vl_8b_repro/` |
| superseded check outputs (not evidence; e.g. the runner 1.4.0 Qwen stateless check before D16) | `results/phase5/checks/superseded/<folder>/` with a `README.txt` |

The analysis reads every `results/phase5/runs/*/raw_predictions.csv` with its `skips.csv` and `excluded.csv`;
`checks/` holds no prediction files.

## 6. Gates (runner and analysis decide the same gates on the same groups)

- Per dataset x condition group of a complete run: share with outside_mass > 0.30 at most 0.10; ties at most 0.01;
  no letter mass below 1e-3; skip share at most 0.01 (denominator: expected keys after `excluded.csv`); A4a
  spelling. The skip-balance test decides on SLAKE EN_EN vs ZH_ZH (p >= 0.05); the others are reported.
- Pilot (D5: qwen3_vl_8b and medgemma_4b): decline rate of the unanswerable items, EN_EN and ZH_ZH pooled, in
  [0.20, 0.95], else the study stops. **D14** (orchestrator decision): the pilot uses ALL masked twins of the item
  file, 38 = 20 main set + 17 `silhouette_cue` + 1 whose answerable twin is flagged (76 passes per pilot model),
  because it checks that the decline option works, not a hypothesis. The runner reads the rule from `models.json`
  `pilot` (`item_rule` `every_unanswerable_item`, citing D14, whose record must exist in `study_config.json`) and
  raises if the pilot's SLAKE unanswerable items differ from the prep summary's `unanswerable.main_set` +
  `unanswerable.flagged`; the analysis checks that every pilot model's rows cover all masked twins and reports the
  decline rate per subset beside the gate, and (since 2026-11-13) that every D5 pilot model (`pilot_models`) has
  exactly one pilot run folder among the analysed runs and no other model has pilot rows, else it stops.
  Reproduction (D9): Qwen3-VL-8B SLAKE-EN yes/no accuracy within 3.0 points of 0.786 (n = 355), else no main run.
  **D17** (2026-11-11): the `medgemma_4b` pilot FAILED this gate (2 of 76, 0.02631578947368421) and the failure is
  accepted under 3.4; the `qwen3_vl_8b` pilot passed (0.6052631578947368).
- Prep: the gate-acceptance contract (3.3). `make_bundle.py` builds a normal bundle only if every failed prep gate
  is accepted; otherwise it refuses, and `--allow-development` builds a development bundle (`GATES_FAILED.txt`) on
  which the runner refuses pilot, main and fp16_control (no override). The current bundle is normal (D12).
- main and fp16_control need, inside the bundle, the model's passed stateless check, the passed repro report with
  the confirmed figure and complete, passed pilots of BOTH D5 pilot models on the same item files; otherwise they
  stop unless GATES_OVERRIDE gives a written reason (recorded). Reports of split sessions (5.4) are the same files with
  the same fields and count the same; a stateless check run with two GPUs passes only with its cross-GPU part 4.
  **Prompt of the evidence (D16, runner 1.5.0):** a stateless report or pilot summary counts only when its
  `prompt_instruction_line` equals the bundle study config's `prompt_template.instruction_line`; a report without the
  key (runner 1.4.0 and earlier, made with the prompt before D16) or with another line is refused, by the runner's
  `gates.evidence_problems` on Kaggle and by `make_bundle.py --evidence` at build time. Repro reports are not affected
  (their prompt is the published study's). `make_bundle.py --evidence` also keeps its cross-GPU requirement (a
  stateless report needs `cross_gpu_check` run and passed unless `--allow-no-cross-gpu`). The stateless check passes on
  parts 1, 3 and 4 (part 2 reported, D15; part 5 reported). Since the review of 2026-11-11 `make_bundle.py --evidence`
  also takes only passed reports, as `gates.evidence_problems` does on Kaggle (a stateless report with `passed` true; a
  pilot summary with `status` complete, `checks_decided` true and no `check_failures`), so a failed report is refused
  before an upload; and it requires D16 with status exactly `confirmed by user decision` in a real (unmarked) study
  config, as every real session does. **Since runner 1.5.1 (D17)** a pilot summary whose only failure is its
  decline-rate gate counts as passed evidence only under 3.4 (both in the runner and in `make_bundle.py`, the same
  function), and `make_bundle.py` checks every report before it writes anything; since the review of the same day it
  also refuses a repro report that is not the passed gate and a pilot of a model outside D5 or on item files the bundle
  does not hold (the runner's `gates.repro_report_problems` and `gates.pilot_scope_problems`; before, these were
  refused only on Kaggle).
- Split sessions (5.4) decide every run-level gate with the same code on the merged files; the early A4a check runs
  in each worker on its own first passes (a stopping failure in one worker stops both and fails the session; an
  early D7 drop by one worker is applied by both).
- D3/D9: `models.json` `input_limits.status` and `repro.status` are `confirmed` only together with the confirmed
  decisions in `study_config.json` with the same values; a difference raises. Unconfirmed, the runner refuses the
  added datasets and the repro gate.
- D7: a failure confined to one added dataset's groups drops only that model x dataset: the runner lists it under
  `dropped_model_datasets` and does not raise; the analysis leaves that model x dataset out. Any SLAKE, skip-test
  or pilot failure stops the run (and the analysis of that model). **Early D7** (2026-11-10): the A4a spelling
  check after the first 50 passes of every session (`models.json` `runtime.early_spelling_check`) follows the same
  rule: a failure confined to one added dataset drops that model x dataset at once (`stage`
  `early_spelling_check`), its remaining passes are not run and the run continues with the other datasets; an early
  failure on SLAKE, or with D7 not confirmed, stops the run. In local smoke runs (random weights) the early result
  is only recorded.
- **fp16 gates** (analysis, 2026-11-10): the instrument gates of the main runs (completeness, skip share and skip
  balance, outside-mass share, letter-mass floor, ties, A4a) are decided on the `fp16_control` rows too; a failure,
  or an fp16_control `summary.json` that is not complete or has a stopping failure, invalidates the 16-bit
  comparison only (reported as invalid with its failures), never the main results.
- The analysis (since round 3) decides A4a itself on the main rows (mean `alt_letter_mass`, rows with a value, not
  above mean `letter_mass` per dataset x condition; `alt_letter_mass` is required and must not exceed
  `outside_mass`) and reads `summary.json` of every run folder it analyses: `status` complete and an empty
  `check_failures_stopping`, else it stops (`--models` can leave that model out); the runner's
  `dropped_model_datasets` join the left-out model x dataset results. The one exception is the failed pilot gate D17
  accepts, decided with the runner's own function and the analysis's recount (3.4).
- **D16 in the analysis** (2026-11-13): every analysed run folder's `summary.json` (main, pilot, fp16_control and
  added runs) must record `prompt_instruction_line` equal to the study config's `prompt_template.instruction_line`
  (checked with the runner's `gates.instruction_line_problem`; the config's line is read with the runner's
  `configs.study_instruction_line`, which also requires D16 confirmed), `prompt_instruction_line_sha1` its sha1 and
  `prompt_instruction_line_decision` `D16`; a summary without the key or with another line stops that run like any
  other summary problem (an fp16_control folder: the 16-bit comparison only).
- **Run provenance in the analysis** (2026-11-13): a run folder is accepted only if its `run_config.json`
  `study_config_sha256` equals the sha256 of the study config given to the analysis, or it is a pilot run whose
  `study_config_sha256` equals the sha256 of that config with exactly the D17 `user_decisions` record and its single
  `config_changes` entry removed, re-serialised with the prep module's own `write_json` (imported through
  `code/prep/write_config.py`, first shown to reproduce the current file byte for byte; on the current config it gives
  `71152765...`, the hash the two pilots recorded) and whose bundle content id (summary and every session) equals D17
  `gate_values_at_decision.bundle_content_id` (`72209f075bf34e36`). A pilot run here is a folder whose rows are all
  pilot rows and whose `summary.json` (and `run_config.json`) say `pilot`; what a summary declares never makes a run a
  pilot. Any other hash, a missing `run_config.json`, a `run_config.json` whose run mode or model differs from the
  summary, or a folder name outside 5.3 (checked for every folder) stops that run. A summary's `run_mode` must be the
  run mode of all the folder's rows; `run_modes` (several run modes in one folder) is the synthetic development
  layout and is accepted only with `--synthetic`, otherwise only `run_modes` equal to `[run_mode]`. **Item files**:
  `summary.json` `item_files_sha256` must name the analysed item files (`--items`, by file name) with equal sha256 and
  name every analysed file holding an item of the folder's rows; `run_config.json` `item_files_sha256`, when present,
  must equal it (this also ties D17's `item_files_sha256` to the analysed items); otherwise that run stops.
  Runner versions are reported: 1.5.0 for the pilots, 1.5.1 for the main runs (the D17 round showed the prediction
  code byte-identical between them, see the change log). The analysis reads only the top-level `raw_predictions.csv`,
  `skips.csv`, `excluded.csv`, `summary.json` and `run_config.json` of each folder (never `workers/`,
  `workers_merged/`, `task_workers.csv` or `kaggle_notebook_log.txt`), and keeps neither the runner's `per_group` nor
  its `two_proportion_skip_tests` block of `summary.json` (it decides every gate from the rows).

## 7. Analysis outputs (analysis)

Reads the runs (5.3) and the item files; writes `results/phase5/analysis/statistics.json`, `tables/*.tex`,
`figures/*.pdf|png`, `excluded_items.csv`, `risk_coverage_curves.csv` and `analysis_report.md` with a verdict per
hypothesis and model (H3: a description only, no verdict, D13). Every test as Section IV specifies (images as units, cluster SE with J-1 df, 10,000
whole-image bootstrap resamples with one fixed seed shared by all measures, Holm over five models and over ten
tests for H2 and m_i, TOST with the H1a condition, H4 coverage matching with tie averaging and re-matching per
resample, ECE bins, power for the real n and J, sensitivity analyses, shares of variation). Since v3:
`excluded.csv` keys are pre-registered exclusions (counted per model x dataset x condition, not missing rows);
H1a, H1b (TOST), H1c, H2 and H4 are repeated on `strict_image` True with their own Holm families
(`strict_image_sensitivity` in statistics.json, D1); `silhouette_cue` twins form a separate descriptive H3 subset
(D2); a bootstrap resample with an undefined AUROC is dropped for that measure and counted; D7 as in section 6.
Since the round-3 decisions (2026-11-10):
- **D12**: `--prep-summary` is read and checked (3.3); statistics.json `design_deviation_D12` and
  `analysis_report.md` state the failed gate, its values and the accepting decision, and say that the study deviates
  from the design; the `strict_image` sensitivity result stands beside every primary result; power and minimum
  detectable differences are recomputed for the real n and J.
- **D13, H3 descriptive only** (`meta.h3_mode`): n_U = 20 main-set masked items on 15 images (planned ~500). For
  the main-set masked items, and separately for the 17 `silhouette_cue` items, the decline rates EN_EN and ZH_ZH and
  their difference, each condition's decline rate, a_i, q_i and m_i of declines, each with a 95% whole-image
  bootstrap interval from the shared draws (same seed, same 10,000 resamples), and the minimum detectable
  difference; no hypothesis verdict, no p-value used for a decision, H3 in no Holm family. Extending the masked set
  (for example from the X-ray colour masks) needs a new decision recorded before any SLAKE main-run output is
  inspected, and such items form a separate run.
- **D14**: the pilot gate on all masked twins (`meta.pilot_rule`, section 6). **fp16 gates** as in section 6.
Since 2026-11-13 (D16, D17, provenance, blind validation):
- **D17**: the failed `medgemma_4b` pilot gate is accepted only under 3.4 (the runner's function plus the analysis's
  recount); statistics.json `design_deviation_D17` (gate, status `failed`, values, evidence file and sha256, recount,
  accepted_by D17, the decision's what, why and deviation_from, a plain statement) and the report's section "Design
  deviation: failed pilot decline-rate gate, accepted by user decision D17" state it; the pilot gate output keeps the
  pooled rate with `gate_status` `failed` and `accepted_by`. In the H3 description (D13) the EN_EN vs ZH_ZH decline
  comparison on the masked items (main set and silhouette_cue subset) of the model whose failed pilot gate was
  accepted, MedGemma-4B, carries `interpretation` `not interpreted (floor; D17)` in statistics.json and the verdicts,
  in the report's H3 lines and as a dagger in `tables/rq3.tex`; nothing about the other models changes.
- **D16 and D15 in the report**: the section "Decisions recorded in the study config that this report relies on"
  shows D15 (stateless part 2 reported, not a stop rule; the analysis reads no stateless check), D16 (with the line and
  its sha1) and D17 with their recorded text (`meta.user_decisions_reported`).
- **Provenance** (section 6): `meta.run_provenance` per run folder (run mode, model, runner version, bundle content
  ids, study config sha256 and the rule that accepted it, prompt line sha1, session hours when present),
  `meta.study_config_sha256`, `meta.study_config_before_d17`, `meta.runner_versions` (1.5.0 pilots, 1.5.1 main runs).
- **Blind validation** `run_analysis.py --validate-only` (the same inputs as the analysis): loading, the row checks,
  every run-summary check (D17, D16, provenance with the item files), the instrument gates, A4a, the fp16_control
  gates, the pilot gate with the D5 coverage and D17, and the prep gate (D12); it writes ONLY `validation_report.json`
  and `validation_report.md` into `--out`. Both files are built and checked before either is written: the JSON passes
  a key whitelist enforced in code (`validate_only.enforce_whitelist`: counts, keys, skip shares and the skip test,
  outside-mass shares, means and p95, ties, letter-mass minimum, A4a values, the pooled pilot decline rate per pilot
  model with its gate status, hashes, versions, the prompt line, gate statuses and decisions, problems); a key below a
  name map must be a known name of its kind (a run folder present, a model of the config or the runs, a decision id, a
  dataset:condition group of the item files, a run mode, an item file, a runner version) and the count maps hold
  integers only; no line of any text, JSON or Markdown, may name accuracy, correctness, confidence, ECE, AUROC, Brier,
  coverage, risk, calibration, a minus or a difference, or a decline rate unless the line says it is the pooled one
  (`validate_only.forbidden_text`); a test scans the written files. No aggregate or comparison of accuracy,
  correctness, confidence, ECE, AUROC, Brier, coverage or risk, no per-condition or per-subset decline rate and no
  EN-ZH difference is computed in this mode (`blind=True`); the row checks recompute each row's correct, declined and
  confidence for consistency only and never summarise them. Absent fp16_control or added folders are listed as not
  run yet. Exit code 0 (`passed`) when every gate is passed or accepted; 2 (`passed with design-handled failures`)
  when nothing stops the analysis but an fp16_control run is invalid (its gate failures or summary problems, which
  invalidate the 16-bit comparison only) or an added dataset is left out by D7 (a gate failure or the runner's drop),
  each listed under `design_handled_failures`; else 1 (`failed`) with every problem listed. The full analysis keeps
  its behaviour for absent folders (unchanged): without fp16_control rows the 16-bit comparison is not made ("no
  fp16_control rows in the runs directory"); without `eval_items_added.csv` among `--items` the added block says "no
  added-dataset items in the item files", and with it but without an added run each model x pair says "no rows for
  this model".
Since 2026-11-14 (corrections after the first full analysis; each restores what this section or design_v1.tex
already required, listed with the numbers before and after in `results/phase5/analysis_corrections.md`):
- **H4 coverage interval**: `coverage_ci95` (main set, strict_image, added-dataset agreement) is the percentile
  interval of k_b / n_b over the shared draws, n_b the item count of each resample (as every other share).
- **H3 (D13)**: `tables/rq3.tex` panel B and the report print a_i, q_i and m_i of declines with their 95% whole-image
  bootstrap intervals (`ci95_boot`; the cluster t interval stays in statistics.json as `ci95_t`), m_i included;
  panel C gives the same for the silhouette_cue subset; the report gives the "none of the above" and refusal counts
  per condition beside the declines; the D17 label also marks MedGemma-4B's H3 rows of `hypotheses_assessment.tex`
  and `sensitivity_h3.tex` (dagger).
- **H2**: the interaction reading names the measure(s) with a rejected m_i; the H2a/H2b verdicts of such a measure
  say that they are average effects read through the four one-change comparisons, which the report prints for every
  model and measure; the strict_image interaction family stands in the verdict table and in
  `design_deviation_D12.primary_results_with_strict_image` (`H2_interaction`); `families.H2_bootstrap_check` (Holm on
  the bootstrap p-values of the same ten tests, compared with the t-test decisions; a check that decides nothing).
- **Power for the real n and J (D12)**: `tables/power.tex` panel A, the strict panel D and the report give the plan's
  formula with its planning values (s = 0.158, rho = 0.1, SD(d) = sqrt(s)) at the real n and J: MDE H1a and H1b at
  0.05 / Holm's strictest level, H2 at 0.005, TOST power at mu_d = 0 at both levels, H3 at 0.05, and the half-widths
  of the H1c and H4 intervals; the values from the observed inputs are labelled "observed" (panel B), as additions
  not part of the design. `design_deviation_D12.power_recomputed_for_real_n_and_J` holds both sets
  (`*_planning_values`, `*_observed`, `interval_half_widths_H1c_H4`); `design_plan` adds H2 and the TOST power.
- **Gates in captions**: the instrument caption and the report say that every INSTRUMENT gate passed and name the
  failed pairing gate (D12) and the failed MedGemma-4B pilot gate (D17), read from statistics.json.
- **Sensitivity "item-level instead of image-level tests"**: Holm over the models on the item-level p-values,
  compared with the image-level decisions (`image_vs_item.holm`, column "Holm differs").
- **Presentation**: a two-sided bootstrap p of 0 is written below 2/B, a one-sided one below 1/B; bootstrap p-values
  with four decimals; a Holm decision whose bootstrap p lies within one Monte Carlo standard error of its level is
  noted in the report (the decision stands, one fixed seed); SD(d) in points; n and J in the rq2 and rq4 captions;
  no `statistics.json` and no raw subset tag in the captions; the mixed model's values labelled as variational
  posterior SDs; the 16-bit control's precision (bfloat16, D4) stated; bin counts in the reliability diagrams.
- **Not done**: stated confidence on a free-generation sample (design_v1.tex, Validation and sensitivity analyses):
  no run generated text (max_new_tokens 0), so it is stated as not carried out (`free-generation-not-run`); the
  author decided on 2026-11-14 not to make a new run for it.
Since the author's decisions of 2026-11-14 on the review's open points (they add or remove reported quantities only;
no test, threshold, family, margin, definition, seed, draw, p-value, Holm decision or verdict changes):
- **H1c in the H1 sensitivity analyses** (v2-M1): every H1 row (`sensitivity.H1.<row>.auroc`) and the 16-bit
  control (`fp16_control.fp16.auroc`) give the AUROC difference ZH_ZH - EN_EN with its 95% whole-image bootstrap
  interval from the shared draws (`hypotheses.h1c`; a subset absent from some resamples uses the restricted view),
  with `divergence_auroc` (rule of every sensitivity analysis, against the main H1c estimate and its bootstrap
  interval); the list-valued stratum below its floor gives point estimates only. `fp16_control.divergence_from_main`
  holds the mean d and AUROC flags. Item level: `image_vs_item.H1c` is a leave-one-item-out jackknife z-test of the
  AUROC difference (`stats_core.jackknife_auroc_difference`, no random draw; DeLong's paired test needs one set of
  labels and does not apply), and `image_vs_item.holm.H1c` compares Holm on it with the image-level decisions.
- **Strict_image divergence** (H4-3): `divergence_from_main` also covers the interaction m (`H2_c_m`, `H2_g_m`) and
  the two H4 risk differences (`H4_EN`, `H4_ZH`); `primary_results_with_strict_image.*.H2_interaction.diverges` and
  `.H4.diverges` are filled. Tables and report print plain names (`strict.divergence_label`).
- **D17 counts** (v4-F3): `design_deviation_D17.observed_declines` (main-set masked items in EN_EN and ZH_ZH, the
  pilot recount, the silhouette_cue subset per condition; from the rows) stand beside every D17 note; the recorded
  D17 wording is kept.
- **H3 MDE** (v4-F4): only the planning-value MDE; the MDE from observed values is no longer computed.
- **Decision ids** (v7-6): no table names a decision id; a deviation is stated in plain words with a pointer to
  `Section~\ref{sec:res-deviations}` (`tables._table` refuses an id); the Markdown report keeps the ids.
- **Presentation** (final-m1 to final-m3): rq2.tex names the narrow H2 decisions (p within a factor 1.2 of its Holm
  level); the 16-bit section gives the changes in points; a printed zero has no sign; the reliability bin counts
  stand above the axes.
Every rule change is listed in `meta.analysis_deviations` (ids `D1-sensitivity`, `D2-subset`, `excluded-csv`,
`undefined-resamples`, `D7`, `A4a-and-run-summaries`, `D12`, `D13`, `D14`, `fp16-gates`, and since 2026-11-13 `D16`
(the instruction line held at one level in every condition; every run summary must record it; the H3 non-letter
"refusals of another kind" are now counted under a letter instruction) and `D17` (the failed pilot gate accepted
under 3.4, the H3 label, the pre-D17 config hash of the pilots), and since 2026-11-14 `free-generation-not-run` and
`post-unblinding-corrections`).

## 8. Upload bundle (kaggle)

`code/kaggle/make_bundle.py --out kaggle_upload/study-bundle --items data/slake/derived/eval_items.csv=data/slake/derived/bundle --items data/added/eval_items_added.csv=data/added/bundle_images --zip`
writes one folder and zip: `BUNDLE_MANIFEST.json` (every file with bytes and sha256, sources, counts, upstream
gates, `content_id` = first 16 hex of the sha256 of the file list), `code/vqa_runner/`, `config/models.json`,
`config/study_config.json`, `items/`, `images/`, `repro/slake_test.json`, `gates/prep_summary.json`,
`gates/evidence/`, and with accepted failed prep gates `GATE_DECISIONS.txt` (root) and
`gates/prep_GATE_DECISIONS.txt` (3.3). It stops if a failed prep gate is not accepted under 3.3 (unless
`--allow-development`, which writes `GATES_FAILED.txt`), if `eval_items.csv` is not the file the prep summary was
written for, if `eval_items_added.csv` is not the file `results/phase5/added/build_report.json` pins, if an image is
missing or if a copy differs from its source. The manifest's `upstream_gates` records `prep_pairing_gates_failed`,
`prep_gates_accepted_by`, `gate_acceptance`, `gate_text_file`, `development_build` and `evidence`. The notebook
re-verifies every file against the manifest on Kaggle. Bundles are rebuilt, never patched; each rebuild is a new
version of the private Kaggle dataset `study-bundle`. Since D17 (`make_bundle.py` of runner 1.5.1) `--evidence`
takes the eight reports with the command above plus `--evidence` for each (step 15 of the runbook); every report is
checked before anything is written; an accepted pilot gate (3.4) is listed in the root `GATE_DECISIONS.txt` as
`Pilot gate: pilot_decline_rate:<model>` with status failed, its values, its failure line, the evidence file and the
decision, after the prep gate of D12 (the header then names both kinds of gate), and in `upstream_gates`
`pilot_gates_accepted` (the records), `pilot_gates_accepted_by` and `pilot_gate_acceptance_rule`; its `evidence` entry
gains `pilot_gate_failed_and_accepted` and `accepted_by`.

**Trial build for D17 (2026-11-11, not uploaded and not kept: it was built in the scratch folder
`results/phase5/_work_d17`, which may be deleted, so the numbers here are its record; the upload bundle, built
afterwards from the same files, has the same content id, see the current bundle below):** built with the command above and `--evidence` for the eight reports (five stateless checks, the repro
report, the two pilot summaries) after the review fixes, content id `566cad35b46b50a0`, 2,291 files (a first trial
before the review fixes had content id `6d2166586848f319`; the review changed `gates.py`, `__init__.py` and the
study config). Against
`72209f075bf34e36` the eight evidence files are new and six files changed: `GATE_DECISIONS.txt` (the pilot gate
added), `code/vqa_runner/__init__.py` and `gates.py` (runner 1.5.1), `config/models.json` (gate notes),
`config/study_config.json` (D17) and `gates/prep_summary.json` (only `sha256_config`); the items, every image, the
repro data and the other 17 runner files are byte-identical. The bundled runner's gate check (a real session start
on the bundle, then `check_bundle_gates`) allows main and fp16_control of all five models (and main with the added
item files) with no evidence problem and records `pilot_gates_accepted_by` `["D17"]`; with D17 removed from the study
config it refuses all ten; every manifest file verified, none missing or extra (scratch record, not kept).

**Current bundle (built 2026-11-11, the D17 evidence bundle, runner 1.5.1, config version 4):**
`kaggle_upload/study-bundle.zip` (616,899,396 bytes, sha256 `1ec72e29231fe2f6ba95695c3fd8b5ceec8615a5469d63781d7675bd6a7875a5`,
2,292 zip entries = 2,291 manifest files + `BUNDLE_MANIFEST.json`), **content id `566cad35b46b50a0`**, NORMAL build
with the command above plus `--evidence` for the eight reports (no `--allow-development`, no `--allow-no-cross-gpu`;
`development_build` false; `min_clean_closed_pairs` failed and accepted by D12; `pilot_decline_rate:medgemma_4b`
failed and accepted by D17, `upstream_gates.pilot_gates_accepted_by` `["D17"]`), built in a staging folder and then
moved into place; same content id as the trial above (same files). Against `72209f075bf34e36`, 8 files are new and 6
of 2,283 changed. New: `gates/evidence/<model>__stateless.json` for the five models, `qwen3_vl_8b__repro.json`,
`qwen3_vl_8b__pilot.json` and `medgemma_4b__pilot.json`, each byte-identical to its report in `results/phase5`
(the eight sha256 values recorded for D17). Changed: `GATE_DECISIONS.txt` (header names both kinds of gate, the pilot
gate added after the D12 gate), `code/vqa_runner/__init__.py` and `gates.py` (runner 1.5.1),
`config/models.json` (only the text `gates.evidence_before_main` and the new `gates.pilot_gate_acceptance`),
`config/study_config.json` (D17 and one `config_changes` entry; D1-D16 and every other key equal) and
`gates/prep_summary.json` (only `bundle.sha256_config`). The items, all 2,256 images, the repro data,
`gates/prep_GATE_DECISIONS.txt` and the other 17 runner files (all the prediction code) are byte-identical. Checked:
every folder file and every zip entry against its size and sha256, the zip CRC test, every file with a project source
byte-identical to it (2,290; the root `GATE_DECISIONS.txt` is generated), the notebook's bundle cell on the extracted
zip (`bundle verified: 2291 files match BUNDLE_MANIFEST.json; 0 files not in the manifest`, content id
`566cad35b46b50a0`), and with the bundled runner (from the folder and from the extracted zip) a real session start
(`load_study_values`, D1-D17) followed by `check_bundle_gates` for the five models: main, fp16_control and main with
the added item files are allowed with no evidence problem and no override, record `pilot_gates_accepted_by`
`["D17"]` and print the D17 `[gates] pilot medgemma_4b: ...` line (3.4); stateless_check, repro and pilot are still
allowed; with D17 removed from the study config, main and fp16_control of all five models are refused. The notebook
did not change (`build_notebook.py` writes the same file), so it is not imported again
(`kaggle_upload/UPLOAD_STEPS.txt`, `kaggle_upload/PREVIOUS_BUNDLE.txt`).

**Previous bundle (built 2026-11-11, D15, D16, runner 1.5.0, config version 4; superseded later that day by
`566cad35b46b50a0`; all runs before main were made on it):** `kaggle_upload/study-bundle.zip`
(616,835,154 bytes, 2,284 zip entries = 2,283 manifest files + `BUNDLE_MANIFEST.json`), **content id
`72209f075bf34e36`**, NORMAL build with the command above (no `--allow-development`; `development_build` false;
`min_clean_closed_pairs` failed and accepted by D12), built in a staging folder and then moved into place; no gate
evidence yet. It holds `items/eval_items.csv` (2,028 rows, sha256 89fb0c7e...) and `items/eval_items_added.csv`
(3,172 rows, sha256 3d4f8720...), `models.json` with `stateless_check.part2_decides` false (D15),
`study_config.json` version 4 with `prompt_template.instruction_line` (D16), runner 1.5.0 (19 files, LF line ends;
`runner.py` was converted from CRLF before the build, same code), the 355 repro questions with their 96 images and
16,940 image references. Checked independently: every folder file and every zip entry against its sha256 and size,
the zip CRC test, every image reference, every file that has a source byte-identical to the project, the notebook's
verification cell on the extracted zip (`bundle verified: 2283 files match BUNDLE_MANIFEST.json; 0 files not in the
manifest`), and with the bundled runner: a real session start (`load_study_values`, D16 confirmed, line equal to
`constants.INSTRUCTION_LINE`), `part2_decides` false, all 8,112 SLAKE user texts ending with the line; the gate check
allows stateless_check, repro and pilot and refuses main and fp16_control (no evidence) for each of the five models,
and `instruction_line_problem` refuses the superseded runner 1.4.0 Qwen report. Against `b281a4c136acdf33`, 11 of
2,283 files changed: the runner files `__init__.py`, `configs.py`, `constants.py`, `gates.py`, `prompt.py`,
`readout.py`, `runner.py`, `stateless.py`; `config/models.json`; `config/study_config.json`; and
`gates/prep_summary.json`, in which only `config_version` (3 to 4) and `bundle.sha256_config` changed (the prep
summary records the study config's version and hash). The items, all 2,256 images, the repro data, both gate texts
(`GATE_DECISIONS.txt`, `gates/prep_GATE_DECISIONS.txt`) and the other 11 runner files are byte-identical; the repro
prompt (`models.json` repro) is unchanged. Every stateless check (Qwen first) is run on this bundle; stateless checks
made on older bundles do not count (`kaggle_upload/PREVIOUS_BUNDLE.txt`, `kaggle_upload/UPLOAD_STEPS.txt`).

**Previous bundle (built 2026-11-10, two-GPU round; superseded on 2026-11-11):** `kaggle_upload/study-bundle.zip` (616,826,099 bytes, 2,284
zip entries = 2,283 manifest files + `BUNDLE_MANIFEST.json`), **content id `b281a4c136acdf33`**, NORMAL build
(`development_build` false; `min_clean_closed_pairs` failed and accepted by D12), no gate evidence yet. It holds
`items/eval_items.csv` (2,028 rows, sha256 89fb0c7e...) and `items/eval_items_added.csv` (3,172 rows, sha256
3d4f8720...), both config files (`models.json` with `stateless_check.cross_gpu`), runner 1.4.0 (19 files), the 355
repro questions with their 96 images and 16,940 image references, all checked independently (every file against its
sha256 and size, every image reference, items, configs and runner byte-identical to the project,
`GATE_DECISIONS.txt` present, no `GATES_FAILED.txt`, notebook cell 3 run on the extracted zip). The runner's gate
check on it allows stateless_check, repro and pilot and refuses main and fp16_control until the gate evidence is
added (section 6). Against the previous bundle `74ef4fa148d8bad9` (runner 1.3.0, 17 files; see
`kaggle_upload/PREVIOUS_BUNDLE.txt`) only the runner code and `models.json` changed; items, images,
`study_config.json`, the repro data and the gate texts are byte-identical. `make_bundle.py --evidence` takes a
stateless report only when its cross-GPU check (part 4) ran and passed, because main and fp16_control split their
items over both GPUs (`--allow-no-cross-gpu` for a study run on one GPU). Note: `make_bundle.py` writes the generated
root `GATE_DECISIONS.txt` with Windows line ends (CRLF) when built on Windows; its text equals the regenerated text
and the manifest hash is of the file as written.
