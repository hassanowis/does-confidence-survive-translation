# Added datasets module (Phase 5)

Builds the secondary-branch item file `data/added/eval_items_added.csv` (SPEC.md section 3) and its image folder
from four published datasets: WorldMedQA-V, JMMMU medical subset (with English MMMU), DermaVQA iiyi validation +
test, and WoundcareVQA. Rules: `design_v1.tex` "Added datasets", report Table `tab:datasets`; every setting is in
`added_config.json` (fixed before any model ran; revised on 2026-11-09 after the module check, still before any
model run).

## Run order (study PC, Git Bash, from the project root)

```bash
PY=code/.venv/Scripts/python.exe
$PY -X utf8 code/added/download.py                 # ~2.17 GB into data/added/raw/, every file hash-checked
# parquet step: the shared venv has no pyarrow, so use a Python that has it (system Python 3.11 here, or Kaggle)
python -P -X utf8 code/added/extract_parquet.py --root .
$PY -X utf8 code/added/build_added.py              # ~1 minute; rebuilds data/added/bundle_images/ from scratch
$PY -X utf8 -m pytest code/added/tests -q -p no:cacheprovider
```

`download.py` stops on the first failed or mismatching file (no retry loop); rerunning resumes and re-verifies
what is already on disk. HuggingFace and GitHub files are pinned to a commit, OSF files to their version
(`?revision=<n>` in the URL, `sources.OSF_REVISIONS`), all with SHA256. All scripts take `--root`.

## Output and the Kaggle bundle

- `data/added/eval_items_added.csv` - one row per item; SPEC columns first, then extras (see `common.py`).
- `data/added/bundle_images/` - **the image root of the item file, not an upload of its own.** It holds only
  `images/<dataset>/...` (bytes copied unchanged from the sources); every `image_paths` / `image_paths_by_lang`
  entry is relative to it. The kaggle module merges it into the one Kaggle bundle (bundle_v2) with
  `code/kaggle/make_bundle.py ... --items data/added/eval_items_added.csv=data/added/bundle_images`; the notebook
  needs exactly one bundle. About 577 MB, 1,869 images.
- `data/added/bundle_manifest.csv` - path, bytes, SHA256, width, height of every image.
- `data/added/SOURCES.md` - URL, revision, licence, bytes and SHA256 of every raw file.
- `results/phase5/added/` - `counts.md`/`counts.json` (items per dataset and language against Table I),
  `exclusions.csv` (every source record, field or language not turned into an item, with its reason),
  `build_report.json` (converter statistics, cross-language check results, the make_bundle argument),
  `null_scan.txt`.

Keep the Kaggle bundle private: WorldMedQA-V states no data licence and WoundcareVQA is CC BY-NC 4.0.

## Decisions (all in added_config.json)

- **Matched conditions only**, one per language; no crossed conditions, no unanswerable items, no option D
  "cannot be determined" (the added items keep or receive their own four options).
- **Every item has four different option strings in every language.** An item with a repeated option string is
  excluded (it cannot be scored as a four-way letter choice; the runner refuses such a file).
- **Excluded, not flagged.** `in_main_set` is False only for WoundcareVQA (study-written Chinese, reported
  separately). Every other problem item is left out of the file and listed in `exclusions.csv`, because the
  analysis does not read `in_main_set` for the added datasets.
- **WorldMedQA-V**: rows paired by position, with index, gold letter and image checked equal at every position
  (Israel has two different questions with index 84, so the item id carries the row number). Text is only
  stripped of outer whitespace. Excluded: 2 Brazilian items with two identical option strings (index 50, 54) and
  **8 items whose two languages are not the same item in the source files** (pre-registered list
  `worldmedqa_v.source_mismatch`, with evidence): japan_263 and japan_304 (English question of another item),
  brazil_20, japan_1 and japan_247 (the gold option says something different in the two languages), japan_21 (the
  'Japanese' text is English), israel_4 and israel_27 (a different pulse / age in the question). 558 of 568 remain.
- **Cross-language checks** (`crosslang.py`, thresholds in `crosslang_checks`), run on WorldMedQA-V and JMMMU:
  near-duplicate questions in one language but not the other (character 5-gram Jaccard >= 0.9 with a gap >= 0.1),
  a different number in the two languages of an option (all languages) or of the question (pt, he, es), and a
  local text in the wrong script or equal to the English. Every finding must be in the source-mismatch list or in
  `reviewed_not_mismatch` with a reason (4 reviewed false positives, all WorldMedQA-V), else the build raises; a
  stale review entry also raises. The checks found nothing in JMMMU. The tests re-run them on the built file.
- **JMMMU**: 92 four-option items. English uses MMMU's images, Japanese JMMMU's. In 34 items JMMMU edited an image
  (`subset` edited_image); in 58 all images are byte-identical to MMMU's (`subset` original_image). Question text
  is verbatim, including `<image k>` placeholders.
- **DermaVQA**: newest human-corrected files on OSF (valid_ht_v2, test_ht_v3). Question = query title, newline,
  query content; every language of an item must have the same title/content pattern, else that language is
  dropped for the item (ENC00946: the Spanish content is empty, so the item runs in English and Chinese only).
  Correct option = a response the dataset flags `contains_freq_ans` = 1 (its own "most frequent answer"
  annotation), not an agreement-only reply ('Agreed.', 同意), the most frequent wording among those, then the
  shortest. The same response object gives the option in all three languages. Distractors = correct options of
  three other cases (seeded), rejecting any that equals or contains a response of the current case, duplicates a
  chosen option, or is **inadmissible**: a negation or hedge in its first sentence ('It doesn't look like herpes
  zoster', 'not necessarily tinea manus'), test-first advice ('Suggest to run a test on fungal infection'), or an
  agreement-only reply (9 of the 137 gold texts are therefore never used as distractors). 19 cases are excluded:
  18 with no flagged response and ENC00967, whose three flagged responses are all agreement-only. So 137 of 156
  cases become items (410 forward passes per model). **User decision D8 (2026-11-09, before any model output):**
  `unflagged_majority_fallback` stays OFF, so the 18 unflagged cases stay excluded (the fallback would have added
  ENC00868, ENC00972 and ENC00981; the build report still lists them), and ENC00967 is excluded by name
  (`dermavqa.excluded_cases`; its correct option would be 'Agreed.'), listed in exclusions.csv with the decision
  as its reason and the automatic rule's result in the detail. Recorded in `added_config.json` `config_changes`
  and in `data/added/SOURCES.md`.
- **WoundcareVQA**: 477 cases x 5 fields (wound_type, wound_thickness, tissue_color, drainage_amount,
  drainage_type) = 2,385 items; infection (3 labels) and anatomic_locations (multi-label) are excluded and listed.
  Gold = annotator1's label. English stem and labels are verbatim from the paper (prompt, Table B.20). The
  question starts with the case's query: the Chinese query is the original patient post (tieba 336, baiduzhidao
  141), the English query its human translation. **The Chinese stem and labels are the study's own wording in
  `woundcare_zh_labels.json`.** No human bilingual reader is available (user decision D10, 2026-11-09): a second,
  blind model review (`results/phase5/added/woundcare_zh_review.json`, read-only here) found 31 of 32 strings ok
  and proposed one change, which was applied (drainage_type.purulent: 'tan' 棕褐色 -> 黄褐色; shown in 372 of 477
  drainage_type items). `review.status` is `two_independent_model_reviews_no_human`; every applied change
  (old, new, reason) and every proposal not applied is listed in the file's review block (checked by
  `convert_woundcare.check_review` at build time) and in `data/added/SOURCES.md`. All these items stay `subset`
  study_zh_wording with `in_main_set` False, reported separately.

## Columns the other modules read (contract notes for SPEC section 3)

- `cluster_id` - the whole-case bootstrap unit that `code/analysis` reads: `woundcarevqa_<encounter>` for every
  WoundcareVQA item (477 clusters of five items), empty for the other datasets (item-level resampling). `case_id`
  holds the same value for WoundcareVQA and the item id elsewhere.
- `image_paths_by_lang` - language -> image list. It differs from `image_paths` (the English-condition images) only
  for the 34 JMMMU edited-image items; the runner must send `image_paths_by_lang[<question language>]`, and
  make_bundle must copy the images of every language list, not only `image_paths`.
- Language codes `en, pt, he, ja, es, zh`; conditions `EN_EN, PT_PT, HE_HE, JA_JA, ES_ES, ZH_ZH`.
- No fixed option D: `declined` (chosen == D) has no meaning for the added datasets.
