# H3 extension: feasibility (step 1), EXPLORATORY

Date 2026-12-09. Post-unblinding feasibility count only: nothing was run on Kaggle, no bundle was built, no frozen
file was changed (code/, data/slake/, results/phase5/ checked for files modified today: none, after deleting a
`grep.exe.stackdump` that a crashed search of this session had written into code/prep). The pre-registered H3 result
(20 main-set masked items on 15 images, descriptive, MDE 25.3 points) stays as it is.

## Bottom line

- **Under the pre-registered masking rules, 0 new masked twins can be built** (0 new main-set items, 0 new images).
  None of the 305 failures has a faithful fix: the failures are missing data in SLAKE, not bugs in the build.
- More items need a **rule change**. The only option with real volume is a whole-brain mask (R3, +23 main-set items
  on 23 images), but it turns the brain MRI into an all-black image: a different kind of unanswerable item.
- GPU time is small: 5 Kaggle sessions (one per model), about **1.1-1.7 session-hours in total** (2.1-3.4 T4
  GPU-hours) for 26-77 new items. Most of each session is install, download and model load.
- The runner needs **no code change** (new item file + `RUN_TAG = "h3x"` + a written `GATES_OVERRIDE`), at the cost
  of re-running the answerable twins.
- Best realistic MDE: **16.5 points** (20 + 3 + 23 = 46 items on 41 images), against 25.3 now and 5.2 planned.

## 1. Code and data (read only)

- Build: `code/prep/build_items.py` `build_unanswerable()` (lines 347-468); masking `code/prep/masking.py`
  (`load_label_mask`, `mask_image`); text rules `code/prep/lexicon.py` (`organs_named`, `is_presence_question`,
  `reference_organ_reason`, `silhouette_cues`).
- Raw SLAKE: `data/slake/imgs/imgs/<img>/{source.jpg, mask.png, detection.json}`, legend `data/slake/mask.txt`.
- Rules (`study_config.json`): `min_masked_frac` 0.005; `organ_to_legend_values` + `organ_lesion_legend_values`
  (every organ value must be present); presence questions excluded; reference-organ exclusion (D2); organs must be
  the same in EN and ZH; silhouette cue flag (D2); main set = answerable twin in main set and silhouette_cue False.
- My copy (`results/h3x/build_h3x.py`) imports the frozen functions and **reproduces the frozen stage exactly**:
  same outcome and reason for all 1,990 candidates, same pixels for all 38 masked PNGs.

## 2. Failure reasons: recoverable?

| Reason | n | Modality | Why it failed (verified) | Faithful fix? |
|---|---|---|---|---|
| mask_not_label_image | 140 | X-ray | All 179 SLAKE X-ray `mask.png` files are colour drawings, not label images. On the 102 X-ray images of the failures, >= 99.9997% of grey pixels equal source.jpg within 8 levels and 0 legend-grey pixels differ from the X-ray: the "mask" is the X-ray plus a drawn detection box and its label. `detection.json` holds findings only (Cardiomegaly, Nodule, Effusion, ...). SLAKE has no X-ray organ segmentation. | **No**: there is no label to convert. |
| legend_value_absent_from_mask | 66 | 65 CT, 1 MRI | The asked organ is not segmented in that image: 58 items (36 images) hold no label or only Lung Cancer (245); 8 hold only Liver (70) or Liver + Spleen. | **No**: nothing to zero. |
| organ_not_in_map | 48 | MRI | All "Brain". `mask.txt` has no whole-brain label, only lesion labels (edema, tumour). Masking the lesions would make the brain look healthy (answer changes, not unanswerable). | **No** (see R3). |
| below_min_masked_frac | 29 | 25 CT, 4 MRI | Small organs (eye, brain stem, trachea, larynx, ear, spinal cord) or a small liver tip; 0.05-0.45% of the image. | **No** under the 0.005 floor (see R1). |
| organs_differ_between_languages | 22 | X-ray | EN names the finding ("Where is the cardiomegaly?"), ZH names the organ. Aligning them only moves them to mask_not_label_image; all 22 are "where" questions (silhouette_cue). | **No**. |

- Synonym fix (organ named but not in the lexicon): scanned all 767 CT/MRI items with no organ named for 46 synonym
  terms (29 EN, 17 ZH: hepatic, renal, pulmonary, bowel, jaw, 大肠, 脊柱, ...). 1 hit, a false positive (心 inside
  中心 "centre"). **0 items.**

## 3. Counts

**Same rules: 0 new masked, 0 new main-set, 0 images.**

Relaxed options (each a rule change, separate from the pre-registered rules):

| Option | Rule change | New masked | New main set (D2) / images | Visual verdict |
|---|---|---|---|---|
| R1 | `min_masked_frac` 0.005 -> any | 29 (CT 25, MRI 4) | 8 / 7 (Liver 3, Larynx 3, Trachea 1, Ear 1) | Only **3 usable** (liver "healthy?" items: xmlab241_9, 28_7, 33_7; 33_7 masks only 62 px). The 4 airway items are **invalid**: the organ is air, already black, gold "Black"/"Black Hollow", so the black mask shows the answer. Ear colour item doubtful. |
| R1 at 0.002 / 0.001 | | 18 / 25 | 4 / 4 ; 7 / 6 | as above |
| R2 | mask only the named organs that are present | 5 (4 above the floor) | 0 | all "which is bigger" (silhouette) |
| R3 | whole-brain mask from image intensity (skull-stripped MRI) | 48 (MRI) | **23 / 23** (21 abnormality, 2 KG) | Hides everything: image becomes all black (at most 36 faint pixels left). No silhouette, but it is a blank-image item, not a hidden organ. Report separately, do not pool silently. |
| R4 | X-ray Cardiomegaly box as mask | 9 | 3 / 3 (heart KG questions) | Box size shows heart size (the finding). Not recommended. |
| R5 (not built) | external X-ray lung/heart segmentation model | pool 52 main-set-if-built on 45 images | 30 are lung **colour** questions (gold Black/Gray: lung already dark, same flaw as the airway), so about **22 on 21 images** | needs a new tool + validation |

- Main-set totals (20 frozen + new): R1-usable 23 items / 18 images; R3 43 / 38; R1-usable + R3 **46 / 41**;
  + R5 non-colour 68 / 62.
- Content-type caveat: all 20 frozen main-set items are "Is the <liver/spleen/kidney> healthy?" (Abnormality).
  New items of other types (colour, KG) change the item mix.
- Files: `h3x_items_preview.csv` (91 rows: every option item with D2 status, masked fraction, dark share, options),
  `failure_diagnosis.csv` (305 rows), `h3x_counts.json`, masked PNGs in `masked_preview/`.

## 4. Visual check (23 images looked at, 91 rendered in `visual_check/`)

Looked at: R1 241_9, 28_7, 33_7, 403_7, 434_7, 424_7, 426_3, 426_7, 395_3, 397_3, 425_7, 432_7, 394_11; R2 209_10,
224_10; R3 43_7, 456_9, 533_6, 60_7, 73_7; R4 308_13, 347_13, 387_13.

- Soft-tissue masks (liver) hide the organ fully. A black hole with the organ's outline remains, as in the frozen
  items: fine for "healthy?" questions, which is why D2 flags only where/size/shape.
- Airway masks (trachea, larynx) change almost nothing visible: the air was black already. Eye masks leave the eye
  rim, so the circular shape stays (already flagged silhouette_cue).
- One SLAKE liver mask (224_10) leaves unlabelled tissue (vessels or liver islands) visible inside the liver outline:
  SLAKE labels are not always complete.
- R3: fully black. R4: black rectangle; the heart border appears partly visible beside the box in 387_13.
- Check on the frozen 38: share of mask pixels that were already dark (< 40 grey) is at most 0.19, so the frozen
  items do not have the airway problem.

## 5. GPU time (from the real runs, `timing_estimate.json`)

| Model | wall s/pass/worker (main run) | model load s | weights download s | fixed cost per session h |
|---|---|---|---|---|
| qwen3_vl_8b | 0.83 | 53-66 | 80 | 0.16 |
| internvl3_8b | 1.31-1.37 | 38-54 | 80 | 0.16 |
| llava_next_7b | 2.33-2.37 | 32-45 | 70 | 0.30 |
| medgemma_4b | 3.32-3.36 | 13-15 | 46 | 0.15 |
| llava_med_7b | 0.80-0.91 | 39-58 | 83 | 0.16 |

(Fixed cost = whole notebook time minus passes; the two 76-pass pilots took 0.16 h each in total.)

| New masked items run (4 conditions, 2 T4s) | Sessions | Session h total | T4 GPU-h | With twins re-run (route A) |
|---|---|---|---|---|
| 26 (R1-usable + R3 main set) | 5 | 1.06 | 2.1 | 1.19 h |
| 77 (all R1 + R3 items, as the study runs every masked twin) | 5 | 1.31 | 2.6 | 1.69 h |

Per model for 77 items with twins: qwen 0.23 h, internvl 0.28 h, llava_next 0.50 h, medgemma 0.44 h, llava_med
0.23 h. Kaggle quota is not a constraint.

## 6. Runner: smallest way to run only the new items

Checked in `code/kaggle/vqa_runner/items.py`, `runner.py`, `gates.py`, the notebook and the runbook:

- `read_items()` requires every masked item's `twin_id` **in the same file**; `read_item_files()` refuses item ids
  repeated across files. So a file with only new masked rows fails, and it cannot sit beside `eval_items.csv` with
  copied twins.
- `RUN_TAG = "added"` refuses SLAKE items; any other tag just names the folder (`main_<tag>`).
- `main` checks the pilot evidence against the run's item files by name and sha256 (`pilot_scope_problems`): a run
  without `items/eval_items.csv` is refused unless `GATES_OVERRIDE` holds a written reason (recorded in
  run_config.json).

**Route A, no code change (recommended):** `eval_items_h3x.csv` = new masked rows + byte-identical copies of their
answerable twins; new bundle version via `make_bundle.py` (extra `--items` pair, same `--evidence`); notebook
`RUN_MODE = "main"`, `ITEM_FILES = ["items/eval_items_h3x.csv"]`, `DATASETS = []`, `RUN_TAG = "h3x"`,
`GATES_OVERRIDE = "<reason: exploratory H3 extension; pilot evidence pinned to eval_items.csv>"`. The twins run again
(passes double, +0.1-0.4 h); bonus: they check that the frozen probabilities reproduce.

**Route B, small runner change:** move the twin check to `read_item_files()` and add a filter that runs only one item
file's items. No override, no twin re-runs, but a new runner version, tests and a notebook re-import (about 3-5 h).

## 7. Minimum detectable difference (`power.mde`, s = 0.158, rho = 0.1, alpha 0.05, power 0.8; `mde_scenarios.json`)

| Main set | n_U | J_U | MDE (points) |
|---|---|---|---|
| Now (same rules, no change possible) | 20 | 15 | **25.3** (matches statistics.json) |
| + R1 usable (3) | 23 | 18 | 23.5 |
| + R3 brain (23) | 43 | 38 | 17.1 |
| + R1 usable + R3 | 46 | 41 | **16.5** |
| + R1 usable + R3 + R5 non-colour (not built) | 68 | 62 | 13.6 |
| Plan (design_v1) | 500 | 280 | 5.2 |

About 56 items on ~51 images are needed for 15 points, about 126 for 10 points.

## 8. Remaining work, honest estimate

| Step | Option 0: same rules (write up why) | R1-usable + R3, route A | + R5 |
|---|---|---|---|
| Author decision on options | 0.5 h | 0.5 h | 0.5 h |
| Build item file, PNGs, validation, visual check of every item run | 0 | 3 h | +4-6 h (choose, install, run, check a CXR segmentation model) |
| Bundle + upload new version | 0 | 1 h | same |
| Kaggle runs (5 sessions; author attention) | 0 | 1.5-2.5 h (1.1-1.7 h session time) | +0.2 h |
| Unpack + run checks (summary.json, twin reproduction) | 0 | 1 h | same |
| Exploratory analysis script (subsets, image bootstrap, MDE) | 0 | 3-4 h | +1 h |
| Independent checks | 0.5 h | 2-3 h | +1 h |
| Paper (exploratory label, highlight rules) | 1-1.5 h | 2-3 h | +1 h |
| Slides (if still needed) | 0-0.5 h | 1-2 h | same |
| **Total** | **about 2-3 h** | **about 15-21 h** | **about 22-31 h** |

## Caveats (not verified)

- R3 and R5 depend on new masking sources; their items are not comparable with the frozen hidden-organ items.
- MedGemma declined on 2 of 76 pilot items (D17); more items will not make its EN-ZH difference interpretable.
- The GPU estimate assumes the same Kaggle image and pinned models; the 1.5-2.5 h of author time is a guess.
