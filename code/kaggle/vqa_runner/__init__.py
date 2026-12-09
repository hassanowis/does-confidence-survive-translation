"""Inference runner (Kaggle T4).

One forward pass per item x condition, no generation, confidence read from the next-token probabilities of the four
option letters after the prefilled assistant cue "Answer:" (design_v1.tex, Prompt and readout; SPEC.md sections 4-5).

Rules followed everywhere (AGENT_BRIEF A9, FAILURE_MODES): checks raise RuntimeError/ValueError with the actual
values, never `assert`; the only caught exception is torch.cuda.OutOfMemoryError, which is logged to disk and
counted in skips.csv; nothing is dropped without being counted (items over the pre-registered token ceiling are
excluded before their first pass, in all their conditions, and listed in excluded.csv).

1.1.0 (review round 1, before any model run): torchaudio/torchcodec removed; MedGemma NF4 in float32, its 16-bit
control in bfloat16; float32 head logits; early A4a spelling check; image_paths_by_lang; upstream gates enforced;
pixel cap and token ceiling; checks grouped by dataset x condition; resume messages and RESUME_FROM = "require".

1.2.0 (round 2, 2026-11-09, before any model output; SPEC contract v3): the user decisions D3, D4, D5, D7 and D9 of
study_config.json are read and cross-checked against models.json (input limits and the reproduction figure are
confirmed, so the added datasets and the repro gate run); the gate evidence counts only passed pilots of the
confirmed pilot models (D5); a failed check confined to one added dataset drops only that model x dataset (D7,
summary.json dropped_model_datasets) instead of stopping the run; RUN_TAG 'added' refuses SLAKE items.

1.3.0 (round 3, 2026-11-10, after the pairing counts and before any model output; decisions D12-D14): the
gate-acceptance contract (gates.prep_gate_acceptance, shared with make_bundle.py): a failed prep gate stays
reported, and the bundle is normal only if every failed gate is accepted by a decision whose status is exactly
'confirmed by user decision' (D12 accepts min_clean_closed_pairs); a decision counts as confirmed only on that exact
status; D7 applies to the early A4a check (an early failure on one added dataset drops that model x dataset and the
run continues); the pilot's item rule is read from models.json pilot (D14: every masked twin, main set,
silhouette_cue and flagged) and checked against the prep summary's count.

1.4.0 (2026-11-10, before any model output; the two-GPU split, multigpu.py): notebook parameter N_GPUS ("auto": two
worker processes when two CUDA GPUs are visible, one per GPU; "1": the single-worker path, unchanged; "2": two, else
an error). Items are assigned round-robin (item k -> worker k mod n, all conditions of an item on one worker,
task_workers.csv); each worker runs the same per-task code into <run dir>/workers/w<i>/; the parent merges the files
in the order a single-worker session writes them and decides the same end-of-run checks and gates on the merged
files. stateless_check adds the cross-GPU check with two GPUs (models.json stateless_check.cross_gpu). run_predictions,
run_repro and run_stateless were cut into stages that run the same statements in the same order. Review fixes of the
same day (no model output existed): the resume checks a split session's worker shards against the run's identity
record and records a session whose parent died before its merge; task_workers.csv holds the current split session's
assignment only; a single-worker session after a split one records resumed_from; the parent of a split session skips
the bf16 probe that allocates on GPU 0; worker state 'loading'; workers stop when their parent dies, refuse another
copy of the runner, map CUDA_VISIBLE_DEVICES through the parent's, and print no progress bars.

1.5.0 (2026-11-11, user decisions D15 and D16, after the first Qwen3-VL-8B stateless check of runner 1.4.0 and before
any pilot or main run; decided from letter masses only, no correctness or confidence-versus-correctness quantity was
computed): D16: the user turn ends with one fixed English instruction line after the option D line,
"Answer with the option's letter from the given choices directly." (constants.INSTRUCTION_LINE; LLaVA-1.5
model_vqa_mmbench.py), in every condition, model, item kind and run mode that uses the study prompt (the repro prompt
is unchanged); every session raises when the bundle's study_config.json prompt_template.instruction_line is missing or
differs; run_config.json identity, stateless reports and pilot/main summaries record prompt_instruction_line, a resume
across the change is refused, and the evidence gate (here and in make_bundle.py) refuses stateless and pilot reports
made with another prompt. D15: part 2 of the stateless check (shared context) is reported, not a stop rule
(models.json stateless_check.part2_decides false), with n_moved_toward_en and separate_zh_top_p; parts 1, 3 and 4
decide. New part 5 of the stateless check (reported only): the outside-mass preview of the first separate calls with
their top-5 tokens and a WARNING line when the main run of the model would stop. Two-GPU split, merge, resume and every
other gate unchanged. Review fixes of the same day (no behaviour of the runner changed): constants.INSTRUCTION_LINE_SOURCE
names the LLaVA commit (ce1aa08, lines 95-99 the same at 0a16dea), as study_config.json does; make_bundle.py (outside
the package) now checks D16's confirmed status in a real study config and takes only passed stateless and pilot
reports, as gates.evidence_problems does here.

1.5.1 (2026-11-11, user decision D17, after the pilots of qwen3_vl_8b and medgemma_4b on bundle 72209f075bf34e36 and
before any main, fp16_control or added run): the gate-acceptance contract of D12 extended to the pilot decline-rate
gate (gates.pilot_gate_acceptance, shared with make_bundle.py). The evidence gate before main and fp16_control
(gates.evidence_check) counts a pilot summary whose only check failure is its decline-rate gate only when exactly one
decision of the bundle's study config names that gate of that model in values.accepts_failed_gate
('pilot_decline_rate:<model_key>'), with status exactly 'confirmed by user decision' and
values.gate_values_at_decision equal to the summary's values and the evidence file's sha256 (D17: medgemma_4b, 2 of 76
declined, 0.02631578947368421, outside [0.2, 0.95]); the gate stays failed and is printed and recorded in the gates
block (pilot_gates_accepted, pilot_gates_accepted_by). Every other pilot failure is refused as before. Only gates.py
and this file changed; the prediction code (prompt, readout, model loading, the two-GPU split, items, letters,
checks) is byte-identical to runner 1.5.0, so the stateless, repro and pilot reports made with 1.5.0 stay valid.
Review fixes of the same day (still 1.5.1, no behaviour of the runner changed): the repro tests and the pilot scope
tests of gates.evidence_check (study model, D5 pilot model, item files) are factored out into
gates.repro_report_problems and gates.pilot_scope_problems, which make_bundle.py --evidence now calls too.
"""

__version__ = "1.5.1"
