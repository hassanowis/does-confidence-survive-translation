# Kaggle runbook (Phase 5 model runs)

Plain steps, in this order. Each step says what you click or type.
If a cell stops with a red `RuntimeError` (or `ValueError`, `FloatingPointError`), do not change the code. Copy the
message and send it to Claude.

Words used here:
- **bundle** = one zip with the code, the items, the images and the two config files. You upload it to Kaggle once
  as a private dataset named `study-bundle`. When Claude rebuilds it, you upload the new zip as a **new version** of
  the same dataset (never a second dataset).
- **model key** = the short name of a model: `qwen3_vl_8b`, `internvl3_8b`, `llava_next_7b`, `medgemma_4b`,
  `llava_med_7b`.
- **run mode** = what the notebook does: `stateless_check`, `repro`, `pilot`, `main`, `fp16_control` (the 16-bit
  control of MedGemma; it runs in bfloat16).
- **gate evidence** = the passed reports of the checks (five stateless checks, the reproduction, the two pilots).
  Claude puts them into the bundle; `main` and `fp16_control` refuse to run without them.

## 0. Status on 2026-11-11 (after the pilots): all runs before main are done, decision D17, runner 1.5.1

On the bundle `72209f075bf34e36` (runner 1.5.0) rows 1-6 of part C are done and their outputs are in the project:
the five stateless checks passed, the reproduction gate passed, the `qwen3_vl_8b` pilot passed (decline rate 0.605,
46 of 76), and the `medgemma_4b` pilot finished complete but its decline rate was 0.0263 (2 of 76), outside
0.20-0.95. Under the plan that pilot stops the study.

On 2026-11-11 you decided (**user decision D17**, option A): the failed pilot gate of `medgemma_4b` is **accepted as
a reported deviation**, as D12 accepted the failed pairing gate. The gate stays `failed` with its numbers everywhere
(the pilot's `summary.json` is not changed); the study continues with all main runs, the 16-bit control and the added
runs. MedGemma's near-zero decline rate is reported as a finding. The acceptance is narrow: only this gate, only
`medgemma_4b`, only that exact pilot summary (its sha256 is recorded in D17). Any other failing pilot is still
refused.

What this means for you:
- The runner is now **1.5.1**. Only the gate check (`gates.py`) and the version number changed; the code that makes
  the predictions is byte for byte the code of 1.5.0, so every check and pilot you ran stays valid and is **not** run
  again.
- **Row 7 (Claude) is done**: the evidence bundle (step 15) with all eight reports is
  `kaggle_upload/study-bundle.zip` (617 MB, 616,899,396 bytes, runner 1.5.1, built on 2026-11-11), **content id
  `566cad35b46b50a0`**. The short steps are in `kaggle_upload/UPLOAD_STEPS.txt`, the list of changed files in
  `kaggle_upload/PREVIOUS_BUNDLE.txt`. Upload it as a **new version** of `study-bundle` (dataset page > **New
  Version**, remove the old files, drag the new zip; never a second dataset) and update the notebook's input to the
  newest version (step 9; only one `study-bundle` in the input). The log must print `content id 566cad35b46b50a0`.
  The notebook did **not** change: you do not need to import it again.
- **Next runs: rows 8-14 of part C, starting with row 8, `qwen3_vl_8b` `main`.** Keep `GATES_OVERRIDE = ""`.
- At the start of every `main` and `fp16_control` session (also the added runs of row 14) the log shows these two
  lines:
  ```
  [gates] prep gate(s) ['min_clean_closed_pairs'] FAILED and stay reported; accepted by the confirmed user decision(s) ['D12'] (gate-acceptance contract): a normal bundle
  [gates] pilot medgemma_4b: decline-rate gate FAILED (0.0263, 2 of 76 declined, range [0.2, 0.95]) and stays reported; accepted by the confirmed user decision D17 (gate pilot_decline_rate:medgemma_4b, evidence gates/evidence/medgemma_4b__pilot.json)
  ```
  These are not errors. The `GATE_DECISIONS.txt` the notebook prints at the start lists both gates, each as failed
  and accepted (D12, D17).
- **Analysis (not for Kaggle), done on 2026-11-13:** the analysis code now reads D17. It accepts the failed
  `medgemma_4b` pilot gate with the runner's own acceptance function (the same code as on Kaggle) and only when its
  own count from the pilot rows gives the same numbers; the gate stays reported as failed. It also checks the D16
  instruction line and the study config of every run folder. Your Kaggle runs do not depend on it.

## 0a. Status on 2026-11-11 (before the pilots): decisions D15 and D16, runner 1.5.0, a new bundle

Your first real run (`qwen3_vl_8b`, `stateless_check`, runner 1.4.0) showed two things. In English the model put much
of its probability on words instead of the letters A-D (14 of 20 items had more than 0.30 outside the letters; the
main run stops when more than 10% do). And part 2 (the shared chat) changed 9 of 20 items, fewer than the planned 10,
although all 20 moved toward the English answer. On 2026-11-11 you decided:
- **D16**: every prompt now ends with one fixed English line after option D: `Answer with the option's letter from
  the given choices directly.` (the line LLaVA-1.5 uses), the same in every language condition and for every model.
  The reproduction prompt does not change. Source: `llava/eval/model_vqa_mmbench.py` of github.com/haotian-liu/LLaVA,
  lines 95-99, at commit `ce1aa08` (2023-10-11, "Release evaluation scripts."); the same lines at `0a16dea`
  (2024-01-31, the latest commit that touches the file).
- **D15**: part 2 of the stateless check is now a reported number, not a stop rule. Parts 1, 3 and 4 still decide.

What this means for you:
- The bundle `b281a4c136acdf33` (runner 1.4.0) is **superseded**. The new bundle was `kaggle_upload/study-bundle.zip`
  (617 MB, runner 1.5.0, built on 2026-11-11; itself superseded later that day by the evidence bundle
  `566cad35b46b50a0`, section 0), **content id `72209f075bf34e36`**. The short steps were in
  `kaggle_upload/UPLOAD_STEPS.txt`, the list of changed files in `kaggle_upload/PREVIOUS_BUNDLE.txt`. Upload it as a
  **new version** of `study-bundle` (dataset page > **New Version**, remove the old files, drag the new zip; never a
  second dataset), update the notebook's input to the newest version (step 9; only one `study-bundle` in the input)
  and import the notebook `code/kaggle/run_models_kaggle.ipynb` again (step 5). The log must print `content id
  72209f075bf34e36`. A session on a bundle whose study config has another line stops at its start.
- **Every stateless check is run (again) on the new bundle, `qwen3_vl_8b` first** (row 2 of part C), then the other
  four. The first Qwen check is kept in `results/phase5/checks/superseded/` and does not count as evidence; the bundle
  builder and the runner refuse it.
- In the stateless check log, look at these lines and send them to Claude after the Qwen check:
  - `part 2 (reported, D15; not a stop rule): ...` the shared-chat result (not an error).
  - `part 5 (reported, not a stop rule) EN_EN: ...` and the same for `ZH_ZH`: the letter mass of each language.
  - a line starting with **`WARNING`**: in that language too many items put their probability outside the letters,
    so the main run of this model would stop at its end. The check itself does not stop; send the output to Claude
    before any pilot or main run of this model.

## 0b. Status on 2026-11-10 (superseded on 2026-11-11, see sections 0 and 0a)

The file to upload was `kaggle_upload/study-bundle.zip` (617 MB, runner 1.4.0). Its **content id is
`b281a4c136acdf33`**. The first bundle (runner 1.3.0) had the content id `74ef4fa148d8bad9`
(`kaggle_upload/PREVIOUS_BUNDLE.txt`). The short steps are in `kaggle_upload/UPLOAD_STEPS.txt`.

The SLAKE pairing gate of the design failed: 466 clean natively closed pairs, the design needs 500
(`data/slake/derived/summary.json`; the threshold stays 500). On 2026-11-10 you decided to continue anyway (**user
decision D12**). The failure stays reported everywhere: the prep summary keeps the gate as `failed` with its numbers
and adds `accepted_by: "D12"`. The bundle builder makes a normal bundle only when every failed gate is accepted by a
decision whose status is exactly `confirmed by user decision`; so this bundle is a **normal** bundle and carries
`GATE_DECISIONS.txt` (the failed gate, its numbers, D12 and its date) instead of `GATES_FAILED.txt`. The notebook
prints it at the start of every session. The bundle was built with:
```
code/.venv/Scripts/python.exe code/kaggle/make_bundle.py --out kaggle_upload/study-bundle \
    --items data/slake/derived/eval_items.csv=data/slake/derived/bundle \
    --items data/added/eval_items_added.csv=data/added/bundle_images --zip
```
It holds no gate evidence yet, so `stateless_check`, `repro` and `pilot` run on it, and `main` and `fp16_control`
stop until Claude adds the evidence (row 7 of part C). Without an accepting decision a bundle is a **development**
bundle, on which only `stateless_check` and `repro` run.

**Update of 2026-11-10: both GPUs (runner 1.4.0).** The notebook now has the parameter `N_GPUS = "auto"`: on
**GPU T4 x2** a run uses both T4s at the same time (two worker processes, one per GPU), which roughly halves the
hours of the long runs (part C). The bundle above (`b281a4c136acdf33`) is the rebuilt bundle with runner 1.4.0 and
the `models.json` with `stateless_check.cross_gpu`; its items, images, study config and prep gate files are byte for
byte the ones of the first bundle. If you already uploaded the first bundle (`74ef4fa148d8bad9`): upload the new zip
as a **new version** of the same dataset `study-bundle` (dataset page > **New Version**; never a second dataset),
update the notebook's input to the newest version (step 9), import the notebook `code/kaggle/run_models_kaggle.ipynb`
again (step 5), because its cells changed, and run the stateless checks on the new bundle; a stateless check already
run on the first bundle is run again, because the cross-GPU check is new and only runner 1.4.0 makes it. `N_GPUS =
"1"` runs on GPU 0 only, as before.

## A. One-time setup (about 20 minutes)

1. **Accept the MedGemma licence.** Open https://huggingface.co/google/medgemma-4b-it and log in to Hugging Face.
   Click **"Agree and access repository"**. Access is given at once.
2. **Create a Hugging Face read token.** Open https://huggingface.co/settings/tokens > **Create new token** > type
   **Read**, name `kaggle` > **Create**, and copy the token. Keep it secret: never paste it into the notebook, a
   file or a message.
3. **Verify your phone on Kaggle.** kaggle.com > your profile picture > **Settings** > **Phone verification**.
   Without it Kaggle gives no GPU and no internet.
4. **Upload the bundle (once).** kaggle.com > **Datasets** > **New Dataset**. Drag the zip from `kaggle_upload/`
   (`study-bundle.zip`) into the window. Title: `study-bundle`. Visibility: **Private**. Click **Create** and wait
   until the dataset page shows `BUNDLE_MANIFEST.json`, `GATE_DECISIONS.txt`, `code`, `config`, `gates`, `images`,
   `items`, `repro`.
5. **Create the notebook.** kaggle.com > **Code** > **New Notebook** > **File** > **Import Notebook** > upload
   `code/kaggle/run_models_kaggle.ipynb`. When Claude changes the notebook, import it again the same way.
6. **Notebook settings** (right-hand panel):
   - **Accelerator**: **GPU T4 x2** (Kaggle's T4 setting; with `N_GPUS = "auto"` the code uses both T4s, one worker
     process each). Never P100.
   - **Internet**: **On**.
   - **Environment**: **Pin to original environment** (the same Kaggle image for every session).
   - **Add Input** > **Your Datasets** > `study-bundle`.
7. **Add the token as a Kaggle Secret.** In the notebook: **Add-ons** > **Secrets** > **Add a new secret**. Label:
   `HF_TOKEN`. Value: the token from step 2. Save, then tick the box next to `HF_TOKEN`. Only MedGemma reads it.

## B. How to run one session

8. Open the notebook. Change **only the first code cell** (the parameter cell). For most runs only `MODEL_KEY` and
   `RUN_MODE` change; part C gives the exact values. Keep `BUNDLE = "auto"`, `RESUME_FROM = "auto"`,
   `GATES_OVERRIDE = ""` and `N_GPUS = "auto"` (both GPUs; `"1"` = GPU 0 only; `"2"` = both, and the run stops if
   Kaggle gave only one GPU).
9. **Check the input version** (right-hand panel > **Input**): the bundle must be its **newest version**. After a new
   bundle version, open the input's menu (three dots) > **Update version**. The first lines the notebook prints show
   the bundle's `content id`; it must equal the one Claude gave you.
10. Click **Save Version** > **Save & Run All (Commit)** > **Save**. The run continues in the background (up to 12
    hours); you can close the browser.
11. To watch it: notebook page > **Versions** > the running version > **Logs**. After the first 50 answers a
    prediction run prints lines starting with `[spelling]`, `[timing]` and `[preview]`; send them to Claude after
    your first `main` run. With two GPUs the two workers' lines start with `[w0]` and `[w1]`: each worker prints its
    own `[spelling]`, `[timing]` and `[preview]` lines for its own first 50 answers (its `[timing]` hours are for its
    half of the run), and lines starting with `[multi-gpu]` come from the notebook itself (which worker got which
    items, the merge at the end). Worker 1 starts loading the model only after worker 0 has loaded it. In a
    `stateless_check` with two GPUs, the lines of the repeat on GPU 1 start with `[gpu1]`.
12. When the version is finished: open it > **Output** > download the zip `<model key>__<run name>.zip` (for example
    `qwen3_vl_8b__main.zip`, `qwen3_vl_8b__main_added.zip`).
13. If the version shows **Error**: open **Logs**, scroll to the end, copy the error message and send it to Claude.
    The last cell (the one that makes the zip) does **not** run after an error, so there is no
    `<model key>__<run name>.zip`. The files written before the error are still in **Output**, in the folder
    `outputs/<model key>/<run name>/` (for example `outputs/qwen3_vl_8b/main/` or `outputs/qwen3_vl_8b/main_added/`).
    To download them: open the version > **Output**, open `outputs` > `<model key>` > `<run name>`, and click the
    download icon next to each file; or use the download button at the top of the Output section, which downloads
    the whole output as one zip (take the folder `outputs/<model key>/<run name>/` from it). Send the files, at
    least `run_log.jsonl`, `run_config.json` and, if present, `summary.json` and `early_spelling_check.json`, with
    the error message. With two GPUs the error says which worker failed (`worker 0` or `worker 1`) and shows its last
    lines (`while loading the model` means it died during the load, most often out of memory); the other worker was
    stopped, every finished answer of both is already in the files above, and each worker's own files are in
    `workers/w0/` and `workers/w1/` (download those folders too).

## C. The order of the runs

Parameter values (only the ones that change from the defaults):

| # | MODEL_KEY | RUN_MODE | Other parameters | Checks | Time of the answers, two GPUs (one GPU) |
|---|---|---|---|---|---|
| 1 | `medgemma_4b` | `stateless_check` | | same question twice gives the same probabilities (part 1); the letter spelling carries the mass (part 3); with two GPUs also: GPU 1 gives the same probabilities as GPU 0 (part 4). Reported only: how much a shared context changes them (part 2, D15) and the letter mass of each language (part 5, `WARNING` line) | 15-30 min |
| 2 | `qwen3_vl_8b` | `stateless_check` | | as row 1; **run this one first** on the new bundle (2026-11-11) and send its log to Claude | 10-20 min |
| 3 | `internvl3_8b`, `llava_next_7b`, `llava_med_7b` | `stateless_check` | one session each | as row 1 | 10-25 min each |
| 4 | `qwen3_vl_8b` | `repro` | | accuracy on 355 SLAKE-EN yes/no test questions within 3 points of 0.786 (Byun et al. 2026, Table 12) | 20-40 min (one GPU; two GPUs not estimated) |
| 5 | `qwen3_vl_8b` | `pilot` | | all 38 masked items (20 main set, 17 silhouette cue, 1 other flagged; decision D14), EN-EN and ZH-ZH (76 answers): decline rate (both together) between 0.20 and 0.95 | 15-30 min |
| 6 | `medgemma_4b` | `pilot` | | as row 5 | 15-30 min |
| 7 | (Claude) | | | builds the **evidence bundle** (step 15); upload it as a new version and update the input (step 9) | |
| 8 | `qwen3_vl_8b` | `main` | | all SLAKE items, four conditions (8,112 answers) | 0.5-1.2 h (1.1-2.3 h) |
| 9 | `internvl3_8b` | `main` | | | 0.9-2.0 h (1.9-4.0 h) |
| 10 | `llava_next_7b` | `main` | | longest SLAKE run (many image tokens) | 1.8-3.9 h (3.7-7.7 h) |
| 11 | `medgemma_4b` | `main` | | | 1.3-3.1 h (2.6-6.1 h) |
| 12 | `llava_med_7b` | `main` | | | 0.5-1.2 h (1.1-2.3 h) |
| 13 | `medgemma_4b` | `fp16_control` | | 16-bit weights (bfloat16), answerable SLAKE items, EN-EN and ZH-ZH (3,980 answers) | 0.6-1.5 h (1.3-3.0 h) |
| 14 | each of the five models | `main` | `ITEM_FILES = ["items/eval_items.csv", "items/eval_items_added.csv"]`, `DATASETS = ["worldmedqa_v", "jmmmu", "dermavqa", "woundcarevqa"]`, `RUN_TAG = "added"` | the four added datasets (6,480 answers per model, fewer after the token ceiling) | qwen3 0.7-1.5 h, internvl3 2.6-5.5 h, llava_next 2.3-4.9 h, medgemma 1.7-3.9 h, llava_med 0.7-1.5 h (one GPU: 1.4-2.9, 5.2-10.9, 4.6-9.7, 3.3-7.7, 1.4-3.0 h) |

Rows 1-6 may run in any order among themselves, except that since 2026-11-11 row 2 (Qwen) runs first on the new
bundle and Claude reads its part 5 lines before the others; rows 8-14 need row 7 first. Every row keeps
`N_GPUS = "auto"`. **Since 2026-11-11 rows 1-6 are done** (row 6 failed its decline-rate gate and is accepted by your
decision D17, section 0), and row 7 (Claude) is done: the evidence bundle, content id `566cad35b46b50a0`. Next is
row 8, after you upload it as a new version.

**GPU-hour estimate** (`code/kaggle/tools/estimate_compute.py` on the config-version-3 item files: 2,028 SLAKE items,
8,112 answers per model; 3,172 added items; counted input tokens and image patches of the real processors). One GPU
(`results/phase5/kaggle_smoke/compute_estimate.json`, 2026-11-09, unchanged on 2026-11-10): the answers take
27.5-59.9 hours (main runs 10.3-22.5, added runs 15.9-34.3, 16-bit control 1.3-3.0, pilots under 0.1). **Two GPUs**
(`--n-gpus 2`, `results/phase5/kaggle_smoke/compute_estimate_2gpu.json`, 2026-11-10; the items split as the runner
splits them, a run takes the slower worker's time, at most 1.6 % above half): **13.8-29.9 hours** (main runs
5.2-11.2, added runs 8.0-17.2, 16-bit control 0.6-1.5). Each of the about 19 sessions also spends 20-40 minutes on
the install and the weights download (6-13 hours together), with two GPUs a second model load of an assumed 3-9
minutes (1-3 hours together), and the five stateless checks and the reproduction under 1 hour. **Total about 21-47
hours with two GPUs (34-74 with one): plan 1-2 weeks of the 30-hour weekly quota.** This assumes that a GPU T4 x2
session uses the quota by its session time, whether one or both GPUs work (check the quota on the Kaggle page after
the first session). These are estimates, not measurements; the `[timing]` lines of each session replace them (with
two GPUs, each worker's own `[timing]` line: the two workers also share the 4 CPUs of GPU T4 x2 for image
preprocessing and Python work, which the estimate does not model, so the real gain may be somewhat less than half). A run
longer than 11 hours continues in a second session (part D); with two GPUs no run is expected to need one. For the
short runs (pilots, the reproduction) both GPUs save little, because the second model load costs about as much as
it saves.

Token ceiling (user decision D3, confirmed): images above 1,048,576 pixels are scaled down, and an item whose prompt
exceeds 16,384 input tokens for a model is left out for that model in all its languages before its first answer and
listed in `excluded.csv` (not an error). Counted on the current added items: 1 item for `qwen3_vl_8b` (DermaVQA),
19 for `internvl3_8b` (9 DermaVQA, 10 WoundcareVQA), 9 for `llava_next_7b` (4 DermaVQA, 5 WoundcareVQA), none for
the other two models; no SLAKE item comes near it (longest SLAKE prompt 3,037 tokens). These counts were measured on
2026-11-09 with the prompt before D16 (without the instruction line); every pass is now a few text tokens longer, so
an item just under the ceiling may now cross it. The runner decides the ceiling from its own encoding at run time,
so the runs are correct and `excluded.csv` holds the real list; only the counts written here may be slightly low.

**Which stops are the design's stops, and which are instrument failures:**
- The design stops the study when a pilot finishes **complete** with a decline rate outside 0.20-0.95 (`pilot:
  decline rate ... the study stops`), when the reproduction gate fails (`reproduction gate FAILED`), or when the
  bundle is a development build (`development build`: a failed prep gate that no confirmed user decision accepts).
  The `medgemma_4b` pilot of 2026-11-11 is such a stop; your decision D17 accepts it as a reported deviation, so
  only that pilot counts as gate evidence despite its failure.
- A line starting with `[D7]` is **not an error**: a check failed on one added dataset only; that model x dataset is
  left out of the analysis and the model's other datasets stay (user decision D7). This can happen at the end of the
  run or already in the spelling check after the first 50 answers; in the second case the runner stops answering
  that dataset at once and goes on with the others. The run ends normally; send the line to Claude with the outputs.
  A spelling failure on SLAKE still stops the run.
- Every other error is an **instrument failure**, not a study result (for example `FloatingPointError`, `float32 head
  logits disagree`, `A4a spelling check failed`, an install error). Send the message to Claude.

14. **The reproduction gate (row 4)** uses the figure you confirmed on 2026-11-09 (D9: Qwen3-VL-8B, 0.786, 355
    questions, tolerance 3.0 points). If it fails, do not start any `main` run; send the message to Claude.
15. **Row 7, the evidence bundle.** Download the outputs of rows 1-6 and unzip them as in part E. Claude then builds
    the bundle again with the passed reports (`make_bundle.py ... --evidence <each report>`) into `kaggle_upload/`
    and gives you the new content id. A stateless check counts only if its cross-GPU check ran and passed (log line
    `cross-GPU check ... passed`), so run every stateless check on GPU T4 x2 with the new bundle. Since 2026-11-11
    (D16) a stateless check or pilot counts only if it was made with the instruction line of the bundle (runner
    1.5.0); reports made before (runner 1.4.0) are refused. The bundle builder also refuses, before any upload, a
    stateless report that did not pass (parts 1, 3 and 4 decide) and a pilot that is not complete or has check
    failures, as the runner would; since 2026-11-11 (D17 review) also a reproduction report that did not pass and a
    pilot of a model other than the two pilot models or on item files the bundle does not hold. Upload the new zip as a **new version** of `study-bundle` (dataset page >
    **New Version**) and update the notebook's input (step 9). `main` and `fp16_control` of a model run only when
    the bundle holds that model's passed stateless check, the passed reproduction gate and complete, passed pilots
    of **both** pilot models `qwen3_vl_8b` and `medgemma_4b` (user decision D5) on the same SLAKE item file;
    otherwise they stop and list what is missing. `GATES_OVERRIDE` (a written reason) lets them run anyway and is
    recorded; use it only after a decision with Claude.
    **D17 (2026-11-11, runner 1.5.1):** the `medgemma_4b` pilot failed its decline-rate gate (0.0263, 2 of 76) and
    you accepted it. It counts as the second pilot only because the bundle's `config/study_config.json` records D17
    with the status `confirmed by user decision` and exactly that pilot's numbers and file hash; the bundle builder
    (before any upload) and the runner (on Kaggle) both check this with the same code. The pilot's `summary.json` is
    copied unchanged; `GATE_DECISIONS.txt` lists the gate as failed and accepted by D17 with its numbers, next to the
    pairing gate accepted by D12. Any other failing pilot, or this one with other numbers, is still refused.
    **Done on 2026-11-11:** the evidence bundle with the eight reports has the **content id `566cad35b46b50a0`**
    (`kaggle_upload/study-bundle.zip`, 616,899,396 bytes, 2,291 files, runner 1.5.1; section 0). Upload it as a
    **new version** of `study-bundle` and update the notebook's input (step 9).

## D. When a session ends before the run is complete

16. The runner stops by itself after 11 hours and writes `summary.json` with `"status": "incomplete_time_budget"`.
    Nothing is lost: every finished answer is already saved.
17. To continue: open the notebook editor (**Edit**) > **Add Input** > **Notebooks** > this notebook, its **newest
    version** (the one that just stopped). If an older version of this notebook is already an input, remove it or
    **Update version** to the newest. Keep the same parameters and set `RESUME_FROM = "require"`. **Save Version** >
    **Save & Run All (Commit)**. The log says `[resume] continuing the earlier session found in ...` and runs only the
    missing answers.
18. A third session: repeat step 17 with the newest version again.
19. If the log says `several previous sessions found`, set `RESUME_FROM` to the folder it prints for the newest
    session, for example `RESUME_FROM = "/kaggle/input/study-kaggle/outputs/llava_next_7b/main_added"`.
20. If the log says `resume: this session differs from the earlier one in [...]` (or, after a two-GPU session,
    `resume: the worker shards ... differ`), the environment changed between sessions. Do not continue; send the
    message to Claude.
21. After a run is complete, set `RESUME_FROM` back to `"auto"`.
22. With two GPUs nothing changes in these steps: the next session finds the earlier one the same way, takes every
    answer either worker had finished (also from `workers/w0/` and `workers/w1/` when a session stopped before its
    merge), and splits only the answers still missing. `N_GPUS` may differ between sessions (for example `"1"` when
    Kaggle gave one GPU); the log then says `[resume] worker files of an earlier split session consolidated`. The
    workers' files are checked like a one-GPU resume (step 20 applies to them too).
23. After a session that stopped with a worker error: first send the error to Claude as in step 13. When Claude says
    to continue, resume the same way (step 17); fix nothing by hand.

## E. Bringing the results home

24. Unzip each downloaded zip into the project folder:

| Run | Zip | Unzip into |
|---|---|---|
| `main` of a model (SLAKE) | `<model key>__main.zip` | `results/phase5/runs/<model key>/` |
| `main` with `RUN_TAG = "added"` | `<model key>__main_added.zip` | `results/phase5/runs/<model key>_added/` |
| `pilot` | `<model key>__pilot.zip` | `results/phase5/runs/<model key>_pilot/` |
| `fp16_control` | `medgemma_4b__fp16_control.zip` | `results/phase5/runs/medgemma_4b_fp16_control/` |
| `stateless_check` | `<model key>__stateless_check.zip` | `results/phase5/checks/<model key>_stateless_check/` |
| `repro` | `qwen3_vl_8b__repro.zip` | `results/phase5/checks/qwen3_vl_8b_repro/` |

    Each `runs` folder then holds `raw_predictions.csv`, `skips.csv`, `excluded.csv`, `run_config.json`,
    `letter_ids.json`, `run_log.jsonl`, `summary.json`, `timing.json` and two `requirements*.lock` files (after an
    early `[D7]` drop also `early_spelling_check.json` and `early_dropped_datasets.json`). Keep the `checks` folders
    out of `runs`. A run that stopped with an error has no zip: take the files from `outputs/<model key>/<run name>/`
    as in step 13 and send them to Claude instead of unzipping them here. A run made with two GPUs also holds
    `task_workers.csv` (which worker and GPU answered which item in the last two-GPU session) and the folders
    `workers/` (`w0`, `w1`: each worker's own files) and, after a resumed session, `workers_merged/` (the earlier
    sessions' worker files and `task_workers.csv`); unzip them as they are. The analysis reads
    only the files at the top of each folder, which have the same columns and order as a one-GPU run.
25. Tell Claude which folders are new. Claude checks each `summary.json` (`"status": "complete"`, no stopping
    failures, any `dropped_model_datasets`) before the analysis. The `medgemma_4b` pilot keeps its failed
    decline-rate gate (accepted by D17); the analysis code reads D17 since 2026-11-13 (section 0), and its blind
    check (`run_analysis.py --validate-only`, gate values only) lists the folders not run yet.

## F. What the runner checks by itself (so you know why it may stop)

- the install: the pinned versions of `config/models.json`; `torchaudio` and `torchcodec` removed; a fresh Python
  imports torch, torchvision, transformers and bitsandbytes before any weight is downloaded;
- the GPU is a T4 (with two GPUs: both, and each worker checks its own); enough disk for the model files; the model
  files are the pinned commit (with two GPUs downloaded once, by the notebook; the workers read the local copy and
  never get the token);
- two GPUs (`N_GPUS`): `"2"` stops when fewer than two GPUs are visible; every answer of an item is given by the same
  worker; the two workers' files are merged in the order a one-GPU run writes them and every check below is decided
  on the merged files; if one worker fails (an error, a failed check, out of memory), the other is stopped and the
  run stops with that worker's error and last lines; a worker whose notebook process has ended stops by itself
  and keeps its answers for the next session; the stateless check also repeats its first 20 separate calls
  (10 questions, each in EN-EN and ZH-ZH) on GPU 1 and fails if a letter probability differs from GPU 0 by more than
  0.0001 or another letter is chosen;
- the prompt (D16, since 2026-11-11): every session stops at its start if the bundle's `config/study_config.json`
  has no instruction line or another one than the runner; a resume across the change is refused (step 20);
- the stateless check passes on part 1 (the same question twice gives the same probabilities), part 3 (spelling) and
  part 4 (two GPUs agree); part 2 (shared chat, D15) and part 5 (letter mass per language, `WARNING` line) are only
  reported;
- the bundle: every file matches its manifest; a failed prep gate counts as accepted only through a decision with
  the status `confirmed by user decision` (D12 for the 466 < 500 pairs), otherwise the bundle is a development
  bundle, which refuses `pilot`, `main`, `fp16_control`; `main` and `fp16_control` need the gate evidence (step 15);
  `RUN_TAG = "added"` refuses SLAKE items (set `DATASETS` as in row 14);
- the confirmed decisions: `config/models.json` and `config/study_config.json` must agree on the input limits (D3),
  MedGemma's number formats (D4), the pilot models (D5) and the reproduction figure (D9); a decision counts only
  when its status is exactly `confirmed by user decision`;
- the pilot uses every masked item the prep built (D14), and stops if the count differs from the prep summary;
- number formats: the 4-bit models compute in float16, MedGemma in float32 (Gemma models overflow float16 on a T4);
  its 16-bit control uses bfloat16; letter probabilities always come from float32 logits;
- the letters A-D are single tokens, the same in every condition and session; after the first 50 answers of every
  session (with two GPUs: of each worker) the letter spelling read must carry more probability than the other
  spelling (on an added dataset a failure drops only that dataset, the `[D7]` case, and the other worker drops it
  too; on SLAKE it stops the run);
- per answer: no NaN or infinite value, letter mass at least 0.001, probabilities sum to 1;
- at the end of a complete run, per dataset and condition: at most 10% of answers with more than 0.30 of the
  probability outside the letters, at most 1% ties, at most 1% skipped, SLAKE EN-EN and ZH-ZH skip rates not
  different (p >= 0.05); for the pilot, the decline rate between 0.20 and 0.95. A failure only on an added dataset
  is the `[D7]` case above. A pilot that failed its decline rate does not count as gate evidence for `main` and
  `fp16_control`, unless a decision with the status `confirmed by user decision` accepts exactly that pilot (D17 for
  the `medgemma_4b` pilot of 2026-11-11; the log then prints the `[gates] pilot medgemma_4b: ...` line of section 0);
- only the GPU running out of memory twice on the same answer is skipped instead of stopping; it is written to
  `skips.csv` and counted.
