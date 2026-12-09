# Does Confidence Survive Translation?

**Cross-Lingual Calibration and Abstention in Medical Vision-Language Models**

Code, study data and results. Hassan Mohamed, King Fahd University of Petroleum and Minerals.

The study asks five open-weight vision-language models (Qwen3-VL-8B, InternVL3-8B, LLaVA-NeXT-7B, MedGemma-4B and
LLaVA-Med) the same 1,866 paired English and Chinese multiple-choice questions on 302 SLAKE images, in four
combinations of question language and option language, and compares their confidence with their accuracy. Four
published datasets in six language pairs extend the measurements. All hypotheses, tests and stop rules were fixed in
`code/config/study_config.json` before any model output was seen.

## What is here

| Folder | Content |
|---|---|
| `code/prep/` | Builds the SLAKE items: pairs the English and Chinese questions, builds the answer options and the masked (unanswerable) items, checks the outputs |
| `code/kaggle/` | The model runner (`vqa_runner`), the Kaggle notebook and its run book (`KAGGLE_RUNBOOK.md`) |
| `code/analysis/` | The analysis: calibration and abstention measures, hypothesis tests, power, sensitivity checks, tables, figures |
| `code/added/` | Downloads and converts the four added datasets |
| `code/config/` | `study_config.json` (the fixed study plan, with every decision D1 to D17) and `models.json` |
| `code/*/tests/` | Tests of each part |
| `data/slake/derived/` | The SLAKE items built by the study (`eval_items.csv`), the question pairs, the option sets and a summary of the build |
| `data/added/items/` | The items of the added datasets (see below) |
| `data/added/SOURCES.md` | Source, revision, licence and checksum of every file of the added datasets |
| `results/phase5/runs/` | Output of every model run: letter probabilities, choice, confidence and correctness for each item and condition (`raw_predictions.csv`), with the run settings and summary |
| `results/phase5/analysis/` | Final results: `statistics.json`, `analysis_report.md`, tables and figures |
| `results/phase5/added/` | Item counts and exclusions of the added datasets |
| `results/h3x/` | The re-check of the masking step for H3 (no new run) |

## Datasets

| Dataset | Languages | Items | Licence | In this repository |
|---|---|---|---|---|
| SLAKE | English, Chinese | 1,866 paired items (main set) | CC BY 4.0 | `data/slake/derived/eval_items.csv` (items, options, pairs) |
| WoundcareVQA | English, Chinese | 2,385 | CC BY-NC 4.0 (non-commercial) | `data/added/items/woundcarevqa.csv` |
| DermaVQA | English, Spanish, Chinese | 137 | CC BY 4.0 | `data/added/items/dermavqa.csv` |
| JMMMU | English, Japanese | 92 | MIT (MMMU part: Apache-2.0) | `data/added/items/jmmmu.csv` |
| WorldMedQA-V | English with Portuguese, Hebrew, Japanese, Spanish | 558 | no data licence stated | item ids only: `data/added/items/worldmedqa_v_ids.csv` |

The question text of WorldMedQA-V is not included, because its authors state no licence for the data. The images of
all datasets are not included; `code/added/` downloads every file from its source at the revision
listed in `data/added/SOURCES.md`.

## Main settings

- Random seed 20261109; 10,000 whole-image bootstrap resamples.
- Study plan `code/config/study_config.json`, sha256 beginning `8b5d2253b961`.
- Models in 4-bit (NF4) on Kaggle T4 GPUs; a 16-bit control for MedGemma-4B.

## How to reproduce

1. **Environment.** Python 3.11 with the packages in `code/venv_freeze.txt` (the analysis needs only numpy, pandas,
   scipy, statsmodels and matplotlib).
2. **SLAKE.** Download SLAKE from https://huggingface.co/datasets/BoKelvin/SLAKE into `data/slake/` (`train.json`,
   `validation.json`, `test.json` and the images; `data/slake/SHA256SUMS.txt` gives the checksums). The scripts in
   `code/prep/` rebuild `data/slake/derived/` (`pair_slake.py`, then `build_items.py`; `code/SPEC.md` gives the full
   order and the checks, and `verify_outputs.py` checks the result).
3. **Added datasets.** See `code/added/README.md`. The build writes `data/added/eval_items_added.csv`, the file the
   runs used (sha256 `3d4f872088198ff0488d233649c68ce6c874408fbd01a2dea04ad6645caf4c9b`).
4. **Model runs.** `code/kaggle/KAGGLE_RUNBOOK.md` describes the runs on Kaggle. Their outputs are already in
   `results/phase5/runs/`, so this step can be skipped.
5. **Analysis** (CPU only), from the repository root:

   ```
   python code/analysis/run_analysis.py \
       --runs results/phase5/runs \
       --items data/slake/derived/eval_items.csv data/added/eval_items_added.csv \
       --config code/config/study_config.json \
       --prep-summary data/slake/derived/summary.json \
       --out results/phase5/analysis
   ```

## Notes

- `code/config/study_config.json` is kept byte for byte, because every run records its sha256 and the analysis
  accepts a run only when the two agree. It therefore names the runner package by an earlier name, and so do the
  lines of `code/prep/write_config.py` that wrote it.
- The runner package was renamed after the runs. Its files differ from the files that ran on Kaggle only by the
  package name (checked file by file), and `code/kaggle/tests/test_d17.py` holds the sha256 of the renamed files.
- In the `run_config.json` files of `results/phase5/runs/`, the Kaggle account and dataset names in the input paths
  were replaced, and the result files name the runner package by its current name. The sha256 of each
  `run_config.json` therefore differs from the value recorded in `statistics.json`. No number was changed.

## Data credit

- SLAKE: B. Liu, L.-M. Zhan, L. Xu, L. Ma, Y. Yang and X.-M. Wu, "SLAKE: A semantically-labeled knowledge-enhanced
  dataset for medical visual question answering," in *Proc. IEEE ISBI*, 2021, pp. 1650-1654.
- WoundcareVQA: W. Yim et al., "WoundcareVQA: A multilingual visual question answering benchmark dataset for wound
  care," *Journal of Biomedical Informatics*, vol. 170, 104888, 2025.
- DermaVQA: W. Yim et al., "DermaVQA: A multilingual visual question answering dataset for dermatology," in *MICCAI
  2024*, LNCS vol. 15005, pp. 209-219.
- JMMMU: S. Onohara et al., "JMMMU: A Japanese massive multi-discipline multimodal understanding benchmark for
  culture-aware evaluation," in *Proc. NAACL 2025*, pp. 932-950.
- WorldMedQA-V: J. Matos et al., "WorldMedQA-V: a multilingual, multimodal medical examination dataset for multimodal
  language models evaluation," in *Findings of NAACL 2025*.

The item files are built from these datasets by this study: the question pairs, the answer options (including the
option "Cannot be determined from the image"), the masked SLAKE items and the Chinese option labels of WoundcareVQA
are the study's own. Each dataset keeps its own licence.
