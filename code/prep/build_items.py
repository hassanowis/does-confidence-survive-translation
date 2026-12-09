"""T2 (adapted to design_v1.tex): build the SLAKE evaluation items, the masked unanswerable twins and the bundle.

Reads   code/config/study_config.json, data/slake/derived/pairs.csv, results/phase5/prep/pairing/pair_summary.json
Writes  data/slake/derived/eval_items.csv            one row per item (SPEC.md section 3)
        data/slake/derived/option_sets.json          per item: rule, slot sources, substitutions, order
        data/slake/derived/construction_manual.md    every rule, study-written string, substitution, failure
        data/slake/derived/summary.json              all counts
        data/slake/derived/bundle/                   bundle root for Kaggle: images/slake/<img>/source.jpg
                                                     (byte copies), images/slake_masked/<item_id>.png (lossless),
                                                     eval_items.csv + study_config.json copies, MANIFEST.json
        results/phase5/prep/items/                   unconstructible_items.csv, unanswerable_candidates.csv,
                                                     unmaskable_items.csv, substitutions.csv, presence_excluded.csv,
                                                     reference_organ_excluded.csv, silhouette_cue_masked.csv (v3)

Config version 3 (user decisions of 2026-11-09): strict_image is carried from pairs.csv into every item (D1); a
masked twin whose question asks where the masked organ is, how big or what shape it is gets silhouette_cue True and
in_main_set False, and a masked twin whose mask would cover a reference organ is not built and is listed (D2). The
pairing uses the merged question review (first pass and blind second review, D10; pair_summary.json
question_review_status 'second question review merged', required here); a pair whose 'same_flipped' verdict the
framing rule does not confirm (flag_review_framing) is built with in_main_set False.

Every clean pair is used (no 1,000-item sample). Flagged pairs are built with in_main_set False. Nothing is dropped
without a row in one of the listings above; summary.json reconciles every stage.

If pair_summary.json records failed gates that no decision accepts, this script raises unless --record-gate-failures
is given; the failure is then stamped into summary.json, construction_manual.md and bundle/GATES_FAILED.txt
(development build).

Gate-acceptance contract (user decision D12, 2026-11-10, before any model output; study_config.json gate_acceptance):
a failed gate that a decision with status exactly 'confirmed by user decision' accepts (pair_summary.json accepted_by,
re-checked here against the config, and again once the items are built, with count_buildable = the clean natively
closed pairs built into main-set items) keeps status 'failed' and its values in summary.json `gates`; when every
failed gate is accepted the build is NORMAL: no flag needed, summary.json cleared_for_main_run true and cleared_by the
accepting decisions, construction_manual.md states the failure and the decision, and the bundle gets
GATE_DECISIONS.txt (failed gate, values, decision id, date) instead of GATES_FAILED.txt. D13 (H3 descriptive) and D14
(orchestrator decision: the pilot decline gate uses all masked twins) are recorded in summary.json deviations and the
manual; they change no item.

Usage: python code/prep/build_items.py [--record-gate-failures] [--project-root PATH]
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prep.common import (Paths, evaluate_failed_gates, list_elements, ordered_gate_entry,  # noqa: E402
                         load_config, load_json, log, norm_en, norm_zh, null_scan, req, sha256_file, write_csv,
                         write_json, write_text)
from prep.lexicon import (body_region_of, is_presence_question, organs_named,  # noqa: E402
                          reference_organ_reason, silhouette_cues)
from prep.masking import MaskFailure, load_label_mask, mask_image  # noqa: E402
from prep.options import (Candidate, ImageInfo, Target, assemble, binary_slots, choose_distractors,  # noqa: E402
                          element_sets, mutual_modal, nonbinary_slots, open_slots)
from prep.write_config import read_legend  # noqa: E402

SPEC_COLS = ["item_id", "dataset", "kind", "twin_id", "image_paths", "texts", "conditions", "gold_letter",
             "item_type", "is_list", "content_type", "answer_type", "modality", "location", "flag_polarity",
             "flag_order", "in_main_set", "masked_px", "masked_frac", "option_rule", "substitution"]
EXTRA_COLS = ["img_name", "idx", "gold_en", "gold_zh", "option_sources", "masked_organs", "masked_values",
              "image_sha256", "gold_consistent", "question_pair_count",
              # config version 3: D1 (original image rule, for the sensitivity analysis) and D2 (masked twins)
              "strict_image", "silhouette_cue"]

BOOL_COLS = ["is_list_en", "is_list_zh", "is_list_agree", "binary_en", "binary_zh", "flag_polarity", "flag_order",
             "clean", "clean_closed", "closed_native", "screen_concepts_differ", "screen_swap",
             "flag_question_mismatch", "flag_contradictory_gold", "strict_image", "answer_type_agree",
             "flag_review_framing"]
REVIEW_STATUS_REQUIRED = "second question review merged"
# question_mismatch exclusions of earlier builds, as printed (pair_summary.json pairs_kept_images.excluded_by_reason)
# in their logs; tests/test_gate_acceptance.py re-reads the logs. Used to label the version-2 deviation correctly:
# the version-2 build (config version 2, strict image rule) and the version-3 first pass (D1 pairing, first-pass review
# only, before the D10 merge).
QUESTION_MISMATCH_HISTORY = {
    "version_2_build": {"count": 41, "log": "results/phase5/prep/logs/v2_round1/03_pair_slake_recorded.log"},
    "version_3_first_pass": {"count": 865,
                             "log": "results/phase5/prep/logs/v3_first_pass/03_pair_slake_recorded.log"},
}
GATE_VALUE_KEYS = ("count", "count_buildable", "count_strict_image_subset", "threshold")
CLEAN_CLOSED_GATE = "min_clean_closed_pairs"


def decision(cfg: dict, did: str) -> dict:
    """The record of one decision in study_config.json user_decisions; raises if absent or repeated."""
    hits = [d for d in cfg.get("user_decisions", []) if d.get("id") == did]
    if len(hits) != 1:
        raise RuntimeError(f"study_config.json user_decisions holds {len(hits)} records with id {did!r}")
    return hits[0]


def gate_state(psum: dict, cfg: dict, count_buildable) -> dict:
    """The gate entries for summary.json under the gate-acceptance contract (D12): pair_summary.json's entries, first
    re-evaluated as they are (the result must equal pair_summary.json's, the config being the same file), then with
    count_buildable (clean natively closed pairs built into main-set items) added to min_clean_closed_pairs when it
    is given, and evaluated again. Returns {gates, failed, accepted, not_accepted}."""
    for k in ("gates", "gates_failed", "gates_failed_accepted", "gates_failed_not_accepted"):
        if k not in psum:
            raise RuntimeError(f"pair_summary.json lacks {k!r} (written before the gate-acceptance contract); rerun "
                               f"pair_slake.py")
    chk = json.loads(json.dumps(psum["gates"]))
    failed, accepted, not_accepted = evaluate_failed_gates(chk, cfg)
    if (failed != list(psum["gates_failed"]) or accepted != psum["gates_failed_accepted"]
            or sorted(not_accepted) != list(psum["gates_failed_not_accepted"])):
        raise RuntimeError(f"the gate acceptance re-evaluated here (failed {failed}, accepted {accepted}, not accepted "
                           f"{sorted(not_accepted)}) differs from pair_summary.json (failed {psum['gates_failed']}, "
                           f"accepted {psum['gates_failed_accepted']}, not accepted "
                           f"{psum['gates_failed_not_accepted']}); rerun pair_slake.py")
    gates = json.loads(json.dumps(psum["gates"]))
    if count_buildable is not None:
        if CLEAN_CLOSED_GATE not in gates:
            raise RuntimeError(f"pair_summary.json has no gate {CLEAN_CLOSED_GATE}: {sorted(gates)}")
        gates[CLEAN_CLOSED_GATE]["count_buildable"] = int(count_buildable)
    failed, accepted, not_accepted = evaluate_failed_gates(gates, cfg)
    gates = {g: ordered_gate_entry(e) for g, e in gates.items()}
    return {"gates": gates, "failed": failed, "accepted": accepted, "not_accepted": not_accepted}


def gate_values(entry: dict) -> dict:
    return {k: entry[k] for k in GATE_VALUE_KEYS if k in entry}


def gate_decisions_text(gs: dict, cfg: dict) -> str:
    """bundle/GATE_DECISIONS.txt of a normal build whose failed gates are all accepted: every failed gate with its
    status, values, the accepting decision's id, date, status, what and why, then the entries as JSON."""
    if gs["not_accepted"] or not gs["accepted"]:
        raise RuntimeError(f"GATE_DECISIONS.txt is written only when every failed gate is accepted (accepted "
                           f"{gs['accepted']}, not accepted {sorted(gs['not_accepted'])})")
    L = ["Normal build under the gate-acceptance contract (study_config.json gate_acceptance, user decision D12): every "
         "failed pairing gate is accepted by a decision whose status is exactly "
         f"'{cfg['gate_acceptance']['accepting_status']}'. The failed gates stay failed; the study is reported as "
         "deviating from the design.", ""]
    for g in gs["failed"]:
        e, d = gs["gates"][g], decision(cfg, gs["accepted"][g])
        L += [f"failed gate: {g}",
              f"status: {e['status']}",
              f"values: {json.dumps(gate_values(e), ensure_ascii=False)}",
              f"rule: {e.get('rule', '')}",
              f"accepted_by: {d['id']}",
              f"decision date: {d['date']}",
              f"decision status: {d['status']}",
              f"decision timing: {d['timing']}",
              f"what: {d['what']}",
              f"why: {d['why']}", ""]
    L.append("gate entries (JSON, as in data/slake/derived/summary.json gates):")
    L.append(json.dumps({g: gs["gates"][g] for g in gs["failed"]}, ensure_ascii=False, indent=1))
    return "\n".join(L) + "\n"


def regions_of(gold_en: str, gold_zh: str, cfg: dict) -> frozenset:
    """Body regions that a gold names in either language (empty for a non-region answer)."""
    return frozenset(r for r in (body_region_of("en", gold_en, cfg), body_region_of("zh", gold_zh, cfg)) if r)


def to_bool(s: pd.Series, name: str) -> pd.Series:
    m = {"True": True, "False": False}
    bad = ~s.isin(list(m))
    if bad.any():
        raise ValueError(f"column {name}: non-boolean values {s[bad].unique()[:5].tolist()}")
    return s.map(m).astype(bool)


def read_pairs(paths: Paths) -> pd.DataFrame:
    p = pd.read_csv(paths.derived / "pairs.csv", dtype=str, keep_default_na=False, encoding="utf-8")
    if len(p) == 0:
        raise RuntimeError("pairs.csv is empty")
    for c in BOOL_COLS:
        p[c] = to_bool(p[c], c)
    for c in ["idx", "src_row_en", "src_row_zh", "question_pair_count", "question_pair_count_strict"]:
        p[c] = p[c].astype(int)
    bad = p[(p["excluded_reason"] == "") & ~p["answer_type_agree"]]
    if len(bad):
        raise RuntimeError(f"{len(bad)} pairs disagree on answer_type but are not excluded: "
                           f"{bad['item_id'].tolist()[:10]}")
    for c in ["pol_en", "pol_zh"]:
        vals = set(p[c].unique()) - {"", "1", "-1"}
        if vals:
            raise ValueError(f"{c} holds unexpected values {sorted(vals)}")
        p[c] = p[c].map(lambda v: None if v == "" else int(v))
    if p["item_id"].duplicated().any():
        raise RuntimeError(f"duplicate item ids in pairs.csv: {p.loc[p['item_id'].duplicated(), 'item_id'][:5]}")
    return p.sort_values("src_row_en", kind="stable").reset_index(drop=True)


def image_infos(p: pd.DataFrame, seps: dict, cfg: dict) -> dict:
    loc_map = req(cfg, "location_to_body_region")
    unmapped = sorted(set(p["location"]) - set(loc_map))
    if unmapped:
        raise RuntimeError(f"locations without a body region in location_to_body_region: {unmapped}")
    infos = defaultdict(ImageInfo)
    for _, r in p.iterrows():
        info = infos[r["img_name"]]
        region = loc_map[r["location"]]
        if info.body_region is not None and info.body_region != region:
            raise RuntimeError(f"{r['img_name']}: pairs map to body regions {info.body_region} and {region}")
        info.body_region = region
        for lang, q, g, pol in (("en", r["question_en"], r["gold_en"], r["pol_en"]),
                                ("zh", r["question_zh"], r["gold_zh"], r["pol_zh"])):
            nq = norm_en(q) if lang == "en" else norm_zh(q)
            ng = norm_en(g) if lang == "en" else norm_zh(g)
            if ng:
                info.golds_by_question.setdefault((lang, nq), set()).add(ng)
            if ng and pol is None:
                info.structures.setdefault(lang, set()).update(list_elements(lang, g, seps))
    return infos


def build_pools(p: pd.DataFrame, cfg: dict) -> tuple[dict, pd.DataFrame, pd.DataFrame, set]:
    """Distractor pools of distinct answers per (content_type, is_list), from ELIGIBLE source pairs only
    (open_items.source_consistency). Returns pools, the pool table, every source pair with its eligibility, and the
    set of mutually modal gold keys (also used to mark gold_consistent on open items)."""
    min_q = int(req(cfg, "open_items", "source_consistency", "min_question_pair_count"))
    src = p[(p["excluded_reason"] == "") & (p["answer_type"] == "OPEN") & ~p["binary_en"] & ~p["binary_zh"]].copy()
    src["ke"] = src["gold_en"].map(norm_en)
    src["kz"] = src["gold_zh"].map(norm_zh)
    modal = mutual_modal(list(zip(src["ke"], src["kz"])))
    gold_pair_count = Counter(zip(src["ke"], src["kz"]))
    # question_pair_count comes from pairs.csv (pair_slake.py counts every (EN, ZH) question combination over
    # all pairs of the kept images; the same count drives the question screen)
    src["gold_mutual_modal"] = [(e, z) in modal for e, z in zip(src["ke"], src["kz"])]
    src["gold_pair_count"] = [gold_pair_count[(e, z)] for e, z in zip(src["ke"], src["kz"])]
    src["eligible"] = src["gold_mutual_modal"] & (src["question_pair_count"] >= min_q)
    pools: dict = defaultdict(list)
    seen = set()
    for _, r in src[src["eligible"]].iterrows():     # released order: first eligible pair with a key is its source
        is_l = r["is_list"] == "True"
        key = (r["content_type"], is_l, r["ke"], r["kz"])
        if key in seen:
            continue
        seen.add(key)
        pools[(r["content_type"], is_l)].append(Candidate(key_en=key[2], key_zh=key[3], gold_en=r["gold_en"],
                                                          gold_zh=r["gold_zh"], source_item_id=r["item_id"],
                                                          content_type=r["content_type"], is_list=is_l,
                                                          regions=regions_of(r["gold_en"], r["gold_zh"], cfg)))
    table = pd.DataFrame([{"content_type": ct, "is_list": il, "distinct_candidates": len(v),
                           "naming_a_body_region": sum(1 for c in v if c.regions)}
                          for (ct, il), v in sorted(pools.items())])
    elig = src[["item_id", "content_type", "is_list", "question_en", "gold_en", "question_zh", "gold_zh",
                "gold_mutual_modal", "gold_pair_count", "question_pair_count", "eligible"]]
    return pools, table, elig, (modal, gold_pair_count)


# ============================================================================================ answerable
def build_answerable(p: pd.DataFrame, cfg: dict):
    seps = req(cfg, "list_separators")
    infos = image_infos(p, seps, cfg)
    pools, pool_table, elig, (modal, gold_pair_count) = build_pools(p, cfg)
    min_gold = int(req(cfg, "gold_consistency", "min_gold_pair_count"))
    conditions = req(cfg, "conditions")
    rows, option_sets, unconstructible, substitutions = [], {}, [], []
    entering = p[p["excluded_reason"] == ""]
    for _, r in entering.iterrows():
        it = r["item_type"]
        base = {"item_id": r["item_id"], "img_name": r["img_name"], "item_type": it,
                "content_type": r["content_type"], "answer_type": r["answer_type"]}
        slots, gold_index, rule, subst, reason = None, None, "", [], ""
        if it == "binary_closed":
            if not (r["binary_en"] and r["binary_zh"]):
                reason = (f"yes/no gold in one language only: en {r['gold_en']!r} (binary {r['binary_en']}), "
                          f"zh {r['gold_zh']!r} (binary {r['binary_zh']})")
            else:
                slots, gold_index = binary_slots(r["gold_en"], r["gold_zh"], r["pol_en"], r["pol_zh"], cfg)
                rule = "binary_yes_no_none"
        elif it == "nonbinary_closed":
            out, info = nonbinary_slots(json.loads(r["nb_parse_en"]), json.loads(r["nb_parse_zh"]),
                                        r["gold_en"], r["gold_zh"], cfg)
            if out is None:
                reason = info
            else:
                slots, gold_index = out, info
                rule = "nonbinary_named_options" if all(s["source"] != "none_of_the_above" for s in out) \
                    else "nonbinary_named_options_plus_none"
        elif it in ("open_single", "open_list"):
            t = Target(item_id=r["item_id"], img_name=r["img_name"], content_type=r["content_type"],
                       is_list=(it == "open_list"), question_en=r["question_en"], question_zh=r["question_zh"],
                       gold_en=r["gold_en"], gold_zh=r["gold_zh"],
                       regions=regions_of(r["gold_en"], r["gold_zh"], cfg))
            sel = choose_distractors(t, pools, infos[r["img_name"]], cfg)
            if sel["unconstructible"]:
                reason = sel["reason"]
            else:
                slots, gold_index = open_slots(t, sel["chosen"])
                rule = f"{it}_gold_plus_2_source_items"
                subst = [s for s in sel["slots"] if s["chain_position"] > 0]
                for s in subst:
                    substitutions.append({"item_id": r["item_id"], "item_type": it, **s})
            option_sets_extra = {"survivors_by_content_type": sel["survivors"],
                                 "rejected_by_content_type": sel["rejected"]}
        else:
            raise RuntimeError(f"{r['item_id']}: unexpected item_type {it!r} in a pair that entered T2")
        if slots is None:
            unconstructible.append({**base, "question_en": r["question_en"], "gold_en": r["gold_en"],
                                    "question_zh": r["question_zh"], "gold_zh": r["gold_zh"], "reason": reason})
            continue
        a = assemble(r["item_id"], slots, gold_index, cfg)
        # D10 merge: flag_review_framing ('same_flipped' not confirmed by the framing rule) also keeps it out
        in_main = not (r["flag_polarity"] or r["flag_order"] or r["flag_review_framing"])
        # descriptive (config gold_consistency), not a flag; in_main_set is unchanged. Open: the gold pair is the
        # unique mutual mode AND seen at least min_gold_pair_count times (False = agreement not supported by
        # frequency). Closed: contradictory yes/no golds are excluded at pairing, and a non-binary item is built
        # only when both golds name the same option, so every built closed item is consistent.
        if it in ("open_single", "open_list"):
            gk = (norm_en(r["gold_en"]), norm_zh(r["gold_zh"]))
            gold_consistent = gk in modal and gold_pair_count[gk] >= min_gold
        else:
            gold_consistent = True
        texts = {"en": {"question": r["question_en"], "options": a["options"]["en"]},
                 "zh": {"question": r["question_zh"], "options": a["options"]["zh"]}}
        rows.append({
            "item_id": r["item_id"], "dataset": "slake", "kind": "answerable", "twin_id": "",
            "image_paths": json.dumps([f"images/slake/{r['img']}/source.jpg"]),
            "texts": json.dumps(texts, ensure_ascii=False), "conditions": json.dumps(conditions),
            "gold_letter": a["gold_letter"], "item_type": it, "is_list": r["is_list"] == "True",
            "content_type": r["content_type"], "answer_type": r["answer_type"], "modality": r["modality"],
            "location": r["location"], "flag_polarity": bool(r["flag_polarity"]), "flag_order": bool(r["flag_order"]),
            "in_main_set": in_main, "masked_px": pd.NA, "masked_frac": np.nan, "option_rule": rule,
            "substitution": json.dumps(subst, ensure_ascii=False) if subst else "",
            "img_name": r["img_name"], "idx": int(r["idx"]), "gold_en": r["gold_en"], "gold_zh": r["gold_zh"],
            "option_sources": json.dumps(a["sources"], ensure_ascii=False), "masked_organs": "",
            "masked_values": "", "image_sha256": "", "gold_consistent": bool(gold_consistent),
            "question_pair_count": int(r["question_pair_count"]),
            "strict_image": bool(r["strict_image"]), "silhouette_cue": False,
        })
        rec = {"kind": "answerable", "option_rule": rule, "gold_letter": a["gold_letter"],
               "slot_order": a["order"], "slot_sources_in_letter_order": a["sources"],
               "options": a["options"], "substitution": subst, "in_main_set": in_main}
        if it in ("open_single", "open_list"):
            rec.update(option_sets_extra)
        option_sets[r["item_id"]] = rec
    ans = pd.DataFrame(rows)
    used = Counter(s for iid, v in option_sets.items() for s in v["slot_sources_in_letter_order"]
                   if s != iid)                       # an open item's own id is its gold slot, not a distractor
    elig = elig.copy()
    elig["used_as_distractor_in_items"] = [used.get(i, 0) for i in elig["item_id"]]
    return (ans, option_sets, pd.DataFrame(unconstructible), pd.DataFrame(substitutions), pool_table, entering,
            elig)


# ============================================================================================ unanswerable
def build_unanswerable(ans: pd.DataFrame, cfg: dict, paths: Paths, bundle_masked: Path):
    legend = read_legend(paths.mask_legend)
    legend_vals = set(legend.values())
    organ_values = req(cfg, "organ_to_legend_values")
    lesion_values = req(cfg, "organ_lesion_legend_values")
    no_legend = set(req(cfg, "organs_without_legend_values"))
    floor = float(req(cfg, "min_masked_frac"))
    label_cache: dict = {}
    cand_rows, out_rows, option_sets = [], [], {}
    paths.res_items.mkdir(parents=True, exist_ok=True)
    mlog = open(paths.res_items / "masking_log.jsonl", "w", encoding="utf-8", newline="\n")

    def logrec(rec):                                 # every candidate outcome on disk at once (A9 condition 2)
        mlog.write(json.dumps({k: rec.get(k) for k in ("item_id", "stage", "outcome", "reason", "detail")},
                              ensure_ascii=False) + "\n")
        mlog.flush()

    for _, a in ans.iterrows():
        texts = json.loads(a["texts"])
        q_en, q_zh = texts["en"]["question"], texts["zh"]["question"]
        o_en, o_zh = organs_named("en", q_en, cfg), organs_named("zh", q_zh, cfg)
        pres_en, pres_zh = is_presence_question("en", q_en, cfg), is_presence_question("zh", q_zh, cfg)
        sil_en, sil_zh = silhouette_cues("en", q_en, cfg), silhouette_cues("zh", q_zh, cfg)
        rec = {"twin_id": a["item_id"], "item_id": a["item_id"] + "_M", "img_name": a["img_name"],
               "modality": a["modality"], "item_type": a["item_type"], "content_type": a["content_type"],
               "in_main_set": a["in_main_set"], "question_en": q_en, "question_zh": q_zh,
               "gold_en": a["gold_en"], "gold_zh": a["gold_zh"], "organs_en": json.dumps(o_en),
               "organs_zh": json.dumps(o_zh), "presence_patterns_en": json.dumps(pres_en),
               "presence_patterns_zh": json.dumps(pres_zh, ensure_ascii=False),
               "silhouette_patterns_en": json.dumps(sil_en),
               "silhouette_patterns_zh": json.dumps(sil_zh, ensure_ascii=False),
               "silhouette_cue": bool(sil_en or sil_zh), "reference_organ_reason": ""}
        if not o_en and not o_zh:
            rec.update(stage="not_candidate", outcome="no_organ_named")
            cand_rows.append(rec)
            logrec(rec)
            continue
        if pres_en or pres_zh:
            rec.update(stage="excluded", outcome="presence_question")
            cand_rows.append(rec)
            logrec(rec)
            continue
        ref = reference_organ_reason(q_en, q_zh, a["gold_en"], a["gold_zh"], cfg)
        if ref:                                        # D2: the mask would cover a landmark, not the asked structure
            rec.update(stage="excluded", outcome="reference_organ", reason="reference_organ", detail=ref,
                       reference_organ_reason=ref)
            cand_rows.append(rec)
            logrec(rec)
            continue
        rec["stage"] = "candidate"
        if set(o_en) != set(o_zh):
            rec.update(outcome="failure", reason="organs_differ_between_languages",
                       detail=f"en {o_en} zh {o_zh}")
            cand_rows.append(rec)
            logrec(rec)
            continue
        organs = o_en
        missing = [o for o in organs if o not in organ_values]
        if missing:
            why = "no legend value (organs_without_legend_values)" if set(missing) <= no_legend else "not mapped"
            rec.update(outcome="failure", reason="organ_not_in_map", detail=f"{missing}: {why}")
            cand_rows.append(rec)
            logrec(rec)
            continue
        img = a["img_name"].split("/")[0]
        mpath = paths.slake_imgs / img / "mask.png"
        spath = paths.slake_imgs / img / "source.jpg"
        vals = sorted({v for o in organs for v in organ_values[o]})
        les = sorted({v for o in organs for v in lesion_values.get(o, [])})
        try:
            if img not in label_cache:
                try:
                    label_cache[img] = load_label_mask(mpath, legend_vals)
                except MaskFailure as e:            # cache the failure too; counted per item below
                    label_cache[img] = e
            lab = label_cache[img]
            if isinstance(lab, MaskFailure):
                raise lab
            with Image.open(spath) as im:
                if im.mode != "RGB":
                    raise RuntimeError(f"{spath}: source mode {im.mode}, expected RGB")
                src = np.array(im)
            masked, n_px, frac = mask_image(src, lab, set(vals), set(les), floor)
        except MaskFailure as e:                    # named, expected; every one listed in unmaskable_items.csv
            rec.update(outcome="failure", reason=e.code, detail=e.detail, organs=json.dumps(organs),
                       values=json.dumps(vals))
            cand_rows.append(rec)
            logrec(rec)
            continue
        out_path = bundle_masked / f"{rec['item_id']}.png"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(masked).save(out_path, format="PNG")
        with Image.open(out_path) as chk:
            back = np.array(chk)
        if not np.array_equal(back, masked):
            raise RuntimeError(f"{out_path}: PNG round trip changed pixels")
        sel = np.isin(lab, vals + les)
        if not (back[sel] == 0).all() or not np.array_equal(back[~sel], src[~sel]):
            raise RuntimeError(f"{out_path}: masked image differs from the source outside the mask or is not "
                               f"zero inside it")
        rec.update(outcome="masked", reason="", detail="", organs=json.dumps(organs), values=json.dumps(vals),
                   lesion_values=json.dumps(les), masked_px=n_px, masked_frac=frac)
        cand_rows.append(rec)
        logrec(rec)
        # D2: a twin whose question the mask outline can still answer is a separate subset (out of the main set)
        in_main = bool(a["in_main_set"]) and not rec["silhouette_cue"]
        row = a.to_dict()
        row.update({"item_id": rec["item_id"], "kind": "unanswerable", "twin_id": a["item_id"],
                    "image_paths": json.dumps([f"images/slake_masked/{rec['item_id']}.png"]), "gold_letter": "D",
                    "masked_px": n_px, "masked_frac": frac, "masked_organs": json.dumps(organs),
                    "masked_values": json.dumps(vals + les), "image_sha256": sha256_file(out_path),
                    "in_main_set": in_main, "silhouette_cue": bool(rec["silhouette_cue"])})
        out_rows.append(row)
        option_sets[rec["item_id"]] = {"kind": "unanswerable", "twin_id": a["item_id"], "gold_letter": "D",
                                       "option_rule": a["option_rule"], "masked_organs": organs,
                                       "masked_values": vals + les, "masked_px": n_px, "masked_frac": frac,
                                       "in_main_set": in_main, "silhouette_cue": bool(rec["silhouette_cue"]),
                                       "twin_in_main_set": bool(a["in_main_set"])}
    mlog.close()
    cands = pd.DataFrame(cand_rows)
    return pd.DataFrame(out_rows), cands, option_sets


# ============================================================================================ validation
def validate(items: pd.DataFrame, pairs: pd.DataFrame, cfg: dict, bundle: Path) -> None:
    if len(items) == 0:
        raise RuntimeError("no items were built")
    if items["item_id"].duplicated().any():
        raise RuntimeError(f"duplicate item ids: {items.loc[items['item_id'].duplicated(), 'item_id'][:5]}")
    q = pairs.set_index("item_id")
    d = cfg["option_d_text"]
    seps = cfg["list_separators"]
    problems = []
    bad_src = sorted(set(items["item_id"].str.replace(r"_M$", "", regex=True)) &
                     set(pairs.loc[pairs["excluded_reason"] != "", "item_id"]))
    if bad_src:
        problems.append(("(several)", f"items built from excluded pairs: {bad_src[:10]}"))
    by_id = items.set_index("item_id")
    for _, r in items.iterrows():
        t = json.loads(r["texts"])
        if set(t) != {"en", "zh"}:
            problems.append((r["item_id"], f"languages {sorted(t)}"))
            continue
        for lang in ("en", "zh"):
            opts = t[lang]["options"]
            if len(opts) != 4:
                problems.append((r["item_id"], f"{lang}: {len(opts)} options"))
                continue
            if opts[3] != d[lang]:
                problems.append((r["item_id"], f"{lang}: option D is {opts[3]!r}"))
            nf = norm_en if lang == "en" else norm_zh
            if len({nf(o) for o in opts}) != 4 or any(not nf(o) for o in opts):
                problems.append((r["item_id"], f"{lang}: options not distinct/non-empty {opts}"))
            if len({element_sets(lang, o, seps) for o in opts}) != 4:
                problems.append((r["item_id"], f"{lang}: two options are the same list in another order {opts}"))
        twin = r["twin_id"] if r["kind"] == "unanswerable" else r["item_id"]
        if t["en"]["question"] != q.loc[twin, "question_en"] or t["zh"]["question"] != q.loc[twin, "question_zh"]:
            problems.append((r["item_id"], "question text differs from SLAKE"))
        if r["kind"] == "answerable" and r["gold_letter"] not in ("A", "B", "C"):
            problems.append((r["item_id"], f"answerable gold {r['gold_letter']}"))
        if r["kind"] == "answerable" and bool(r["silhouette_cue"]):
            problems.append((r["item_id"], "silhouette_cue set on an answerable item"))
        if r["kind"] == "answerable" and bool(r["in_main_set"]) == bool(
                q.loc[twin, "flag_polarity"] or q.loc[twin, "flag_order"] or q.loc[twin, "flag_review_framing"]):
            problems.append((r["item_id"], f"in_main_set {r['in_main_set']} vs pairs.csv flags polarity "
                                           f"{q.loc[twin, 'flag_polarity']} order {q.loc[twin, 'flag_order']} "
                                           f"review_framing {q.loc[twin, 'flag_review_framing']}"))
        if bool(r["strict_image"]) != bool(q.loc[twin, "strict_image"]):
            problems.append((r["item_id"], f"strict_image {r['strict_image']} vs pairs.csv "
                                           f"{q.loc[twin, 'strict_image']}"))
        if r["kind"] == "unanswerable":
            if r["gold_letter"] != "D":
                problems.append((r["item_id"], f"unanswerable gold {r['gold_letter']}"))
            if r["twin_id"] not in by_id.index or by_id.loc[r["twin_id"], "kind"] != "answerable":
                problems.append((r["item_id"], "twin missing"))
            elif by_id.loc[r["twin_id"], "texts"] != r["texts"]:
                problems.append((r["item_id"], "texts differ from the twin"))
            elif bool(r["in_main_set"]) != (bool(by_id.loc[r["twin_id"], "in_main_set"])
                                             and not bool(r["silhouette_cue"])):
                problems.append((r["item_id"], f"in_main_set {r['in_main_set']} vs twin "
                                               f"{by_id.loc[r['twin_id'], 'in_main_set']} and silhouette_cue "
                                               f"{r['silhouette_cue']}"))
            elif bool(r["strict_image"]) != bool(by_id.loc[r["twin_id"], "strict_image"]):
                problems.append((r["item_id"], "strict_image differs from the twin"))
            if not (float(r["masked_frac"]) >= float(cfg["min_masked_frac"])):
                problems.append((r["item_id"], f"masked_frac {r['masked_frac']}"))
        if json.loads(r["conditions"]) != cfg["conditions"]:
            problems.append((r["item_id"], f"conditions {r['conditions']}"))
        for ip in json.loads(r["image_paths"]):
            if not (bundle / ip).exists():
                problems.append((r["item_id"], f"image {ip} missing from the bundle"))
    if problems:
        raise RuntimeError(f"{len(problems)} item validation problems, e.g. {problems[:10]}")


# ============================================================================================ manual
def md_table(df: pd.DataFrame, cols: list[str], limit: int | None = None) -> str:
    if len(df) == 0:
        return "(none)\n"
    head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    rows = df if limit is None else df.head(limit)
    body = "".join("| " + " | ".join(str(r[c]).replace("|", "/").replace("\n", " ") for c in cols) + " |\n"
                   for _, r in rows.iterrows())
    return head + body


def write_manual(path: Path, cfg: dict, summary: dict, unconstr: pd.DataFrame, subst: pd.DataFrame,
                 cands: pd.DataFrame, gs: dict, psum: dict) -> None:
    S = []
    S.append("# Construction manual: SLAKE evaluation items (Phase 5)\n")
    S.append("Generated by `code/prep/build_items.py` from `code/config/study_config.json` and "
             "`data/slake/derived/pairs.csv`. Every number below is computed by that script.\n")
    if gs["not_accepted"]:
        S.append("## STATUS: GATES FAILED (development build)\n")
        for g in sorted(gs["not_accepted"]):
            S.append(f"- **{g}**: {json.dumps(gs['gates'][g], ensure_ascii=False)}\n")
        S.append("\nThe design says the study stops if fewer than `min_clean_closed_pairs` clean natively closed "
                 "pairs remain. These items were built with `--record-gate-failures` so that the rest of the "
                 "pipeline can be developed; no decision accepts the failure, so they are not cleared for the main "
                 "run.\n")
    elif gs["failed"]:
        S.append("## STATUS: GATE FAILED, ACCEPTED BY USER DECISION (normal build; the study deviates from the "
                 "design)\n")
        for g in gs["failed"]:
            e, d = gs["gates"][g], decision(cfg, gs["accepted"][g])
            v = gate_values(e)
            S.append(f"- **{g}**: status **{e['status']}** (it stays failed): "
                     + (f"{v['count']} clean natively closed pairs ({v.get('count_buildable')} buildable into "
                        f"main-set items; strict_image subset {v.get('count_strict_image_subset')}) < threshold "
                        f"{v['threshold']} (pre-registered, unchanged)" if g == CLEAN_CLOSED_GATE
                        else f"values {json.dumps(v)}")
                     + f"; **accepted_by {d['id']}** ({d['date']}, {d['status']}).\n")
            S.append(f"  - What ({d['id']}): {d['what']}.\n")
            S.append(f"  - Why: {d['why']}.\n")
            S.append(f"  - Gate entry: `{json.dumps(e, ensure_ascii=False)}`\n")
        S.append(f"\nThe design says the study stops below the threshold. Under the gate-acceptance contract "
                 f"(`study_config.json` gate_acceptance) this is a normal build: `summary.json` cleared_for_main_run "
                 f"{json.dumps(summary['cleared_for_main_run'])}, cleared_by {json.dumps(summary['cleared_by'])}; the "
                 f"failure stays recorded "
                 f"in `pair_summary.json`, `summary.json` (gates, gates_failed_in_pairing), `bundle/MANIFEST.json` and "
                 f"`bundle/GATE_DECISIONS.txt`.\n")
    S.append("\n## STATUS: second question review merged (D10)\n")
    sr = cfg["question_screen"]["second_review"]
    mg = psum["second_review_merge"]
    rk = mg["reviewed_kinds"]
    ex = mg["excluded_by_the_merge"]
    S.append(f"\n{cfg['question_screen']['review_status']}. Reviewer record: "
             f"{cfg['question_screen']['review_reviewer']}. Second reviewer: {sr['second_reviewer']}.\n\n")
    S.append(f"- Merge rule: {sr['merge_rule']}\n")
    S.append(f"- Second review: {mg['second_review']['rows']} combinations shown, verdicts "
             f"`{json.dumps(mg['second_review']['verdicts'])}`, by kind "
             f"`{json.dumps(mg['second_review']['verdicts_by_kind'])}`; {mg['second_review']['pairs_covered']} pairs "
             f"covered.\n")
    S.append(f"- Reviewed pairs (first pass and second review): {rk['pairs']} pairs in {rk['combinations']} "
             f"combinations; first x second `{json.dumps(rk['first_by_second_pairs'])}`; agreements "
             f"{rk['agreements_pairs']}, disagreements {rk['disagreements_pairs']} (first same / second different "
             f"{rk['disagreements_first_same_second_different']}, first different / second same "
             f"{rk['disagreements_first_different_second_same_or_flipped']}) in "
             f"{rk['combinations_with_a_disagreement']} combinations; every disagreement is excluded "
             f"(review_disagreement).\n")
    tr = mg["third_review"]
    tcb = sr["third_review_counts_before"]
    S.append(f"- Template sample: {mg['template_sample']['combinations']} combinations (a census of the repeated "
             f"templates; accepted by the repetition rule, never given a first-pass review). Third reviewer: "
             f"{sr['third_reviewer']}. Why: {sr['third_review_reason']} (in the build before the third review: "
             f"{tcb['combinations']} combinations, {tcb['pairs_listed_in_blind_key']} pairs listed in the blind key, "
             f"{tcb['clean_pairs_before']} clean pairs, {tcb['clean_natively_closed_pairs_before']} clean natively "
             f"closed pairs).\n")
    S.append(f"  - Third review: {tr['rows']} combinations, verdicts `{json.dumps(tr['verdicts'])}`; second x "
             f"third (combinations) `{json.dumps(tr['second_by_third_combinations'])}`; both same question "
             f"{tr['combinations_both_same_question']}, both different {tr['combinations_both_different']}, "
             f"disagreeing {tr['combinations_disagreeing']} {tr['combinations_disagreeing_ids']} (same vs "
             f"same_flipped: {tr['combinations_same_vs_same_flipped']}).\n")
    S.append(f"  - Excluded template combinations: {mg['template_sample']['combinations_excluded']} "
             f"({mg['template_sample']['pairs_excluded']} pairs, "
             f"`{json.dumps(mg['template_sample']['pairs_excluded_by_decision'])}`; every pair using the "
             f"combination is excluded); pairs of template combinations by final decision "
             f"`{json.dumps(tr['pairs_by_final_decision'])}`.\n")
    S.append(f"- Excluded by the merge (pairs the first-pass build kept): {ex['pairs']} pairs in "
             f"{ex['combinations']} combinations (`{json.dumps(ex['pairs_by_decision'])}`, by item type "
             f"`{json.dumps(ex['pairs_by_item_type'])}`; clean natively closed pairs lost: "
             f"{ex['clean_natively_closed_pairs_lost']}); listed in {ex['listing_file']}.\n")
    S.append(f"- same_flipped: {mg['same_flipped']['pairs']} pairs, {mg['same_flipped']['agree_with_framing_rule']} "
             f"agree with the framing rule, {mg['same_flipped']['disagree_with_framing_rule']} do not (out of the "
             f"main set, flag_review_framing: results/phase5/prep/pairing/review_framing_flagged.csv).\n")
    S.append(f"- Both reviews same but an automatic screen hit (excluded, D10): "
             f"{mg['both_reviews_same_but_automatic_hit']['pairs']} pairs.\n")
    S.append(f"- Files (sha256 pinned in study_config.json question_screen.second_review): "
             f"`{json.dumps(sr['files'])}`; every pair with both verdicts, reasons and the decision: "
             f"{sr['files']['merged']}.\n")
    S.append("\n## 0. Decisions of 2026-11-09 and 2026-11-10 (config version 3)\n\n")
    S.append("Made after the pairing counts were seen and before any model output; each is recorded in "
             "`study_config.json` (`user_decisions`, `config_changes`, shape {id, date, status, timing, what, why, "
             "values}) and, where it changes a rule, in section 7. D14 is an orchestrator decision, not a user "
             "decision (its status says so).\n\n")
    for d in cfg["user_decisions"]:
        S.append(f"- **{d['id']}** ({d['topic']}; {d['status']}; {d['date']}): {d['what']}. Why: {d['why']}"
                 + (f" (why_source: {d['why_source']})" if d.get("why_source") else "")
                 + f". Values: `{json.dumps(d['values'], ensure_ascii=False)}`\n")
    S.append("\n## 1. Pairing (T1)\n")
    S.append(f"- Images pooled: {psum['images']['pooled']}; kept J = {psum['images']['kept_J']}; excluded "
             f"{psum['images']['excluded']} ({json.dumps(psum['images']['excluded_by_reason'])}).\n")
    S.append(f"- Rule (version 3, D1): {cfg['pairing_rule']['rule']}.\n")
    S.append(f"- strict_image: {cfg['pairing_rule']['strict_image']}. Strict rule: J = "
             f"{psum['images']['strict_rule_J']} (excluded by reason "
             f"{json.dumps(psum['images']['strict_rule_excluded_by_reason'])}); "
             f"{psum['images']['kept_images_with_an_answer_type_mismatch']} kept images hold at least one pair "
             f"whose answer_type differs.\n")
    pk = psum["pairs_kept_images"]
    S.append(f"- Answer_type mismatches excluded at pair level: {pk['answer_type_mismatches']} "
             f"(`{json.dumps(pk['answer_type_mismatches_by_direction'])}`; "
             f"results/phase5/prep/pairing/answer_type_mismatches.csv).\n")
    S.append(f"- Attrition (loss at each filter; `strict_image_subset` = the same filters on the strict images of "
             f"this build): `{json.dumps(psum['attrition'], ensure_ascii=False)}`\n")
    sra = psum["strict_rule_alone"]
    S.append(f"- The strict rule applied alone (templates and swap screen over the strict images only): J = "
             f"{sra['J']}, n0 = {sra['pairs_n0']}, clean pairs {sra['clean_pairs']}, clean natively closed "
             f"{sra['clean_natively_closed_pairs']}; attrition `{json.dumps(sra['attrition'])}`.\n")
    S.append(f"- Excluded pairs (never built, not in any analysis subset): "
             f"`{json.dumps(pk['excluded_by_reason'], ensure_ascii=False)}`.\n")
    S.append(f"- is_list (D11): {cfg['is_list_mismatch_rule']['rule']}. Gate entry: "
             f"`{json.dumps(psum['gates']['is_list_agreement'], ensure_ascii=False)}`\n")
    S.append(f"- Question screen: {cfg['question_screen']['rule']}\n")
    S.append(f"  - Review required (version 3): {cfg['question_screen']['review_required_rule']}.\n")
    S.append(f"  - Flags by source: `{json.dumps(pk['question_mismatch_by_source'])}`; review: "
             f"`{json.dumps(pk['question_review'], ensure_ascii=False)}`. Every pair excluded, with the reason: "
             f"results/phase5/prep/pairing/question_mismatches.csv; every reviewed pair with its verdict: "
             f"results/phase5/prep/pairing/question_pair_review.csv.\n")
    S.append(f"  - Blind second review (D10): `{json.dumps(psum['blind_review_files'], ensure_ascii=False)}`; "
             f"population and randomisation: "
             f"`{json.dumps(cfg['question_screen']['blind_review'], ensure_ascii=False)}`.\n")
    S.append(f"- Yes/no framing (config version 2): {cfg['question_framing']['rule']} Terms: "
             f"`{json.dumps({k: cfg['question_framing'][k] for k in ('en', 'zh')}, ensure_ascii=False)}`. "
             f"Contradictory golds by reason: `{json.dumps(pk['contradictory_gold_by_reason'])}` "
             f"(results/phase5/prep/pairing/contradictory_golds.csv).\n")
    S.append(f"- Flags among the pairs that were not excluded: polarity flips {pk['flag_polarity']}, option "
             f"order {pk['flag_order']}, same_flipped not confirmed by the framing rule "
             f"{pk['flag_review_framing']}.\n")
    S.append("\n## 2. Strings written by the study\n")
    S.append("No question is translated; options are each language's own SLAKE golds, except these fixed "
             "strings:\n\n")
    S.append(f"- Option D: EN \"{cfg['option_d_text']['en']}\"; ZH \"{cfg['option_d_text']['zh']}\"\n")
    S.append(f"- None of the above: EN \"{cfg['none_of_the_above_text']['en']}\"; ZH "
             f"\"{cfg['none_of_the_above_text']['zh']}\"\n")
    S.append("- English yes/no display: \"Yes\", \"No\".\n")
    S.append("- Chinese yes/no pairs [affirmative, negative]; an item shows its own Chinese gold and the other "
             "member of the pair that contains it:\n\n")
    inv = summary.get("zh_pair_strings_never_a_gold", [])
    for aff, neg in cfg["zh_yes_no_pairs"]:
        mark = [s for s in (aff, neg) if s in inv]
        S.append(f"  - {aff} / {neg}" + (f"  (never a SLAKE gold, study-written: {', '.join(mark)})" if mark
                                         else "") + "\n")
    S.append(f"\nChinese yes/no complements actually shown in items: "
             f"`{json.dumps(summary['answerable']['zh_complements_shown'], ensure_ascii=False)}`\n")
    S.append("\n## 3. Item formats\n")
    S.append("- Four options per item; D is always the fixed text above; A-C hold the content options in an order "
             "drawn by a Random seeded with (seed, item_id, 'order') and shared by both languages.\n")
    S.append("- Binary closed (gold yes/no in both languages): the gold, its yes/no complement and 'none of the "
             "above'. The gold slot shows each language's own gold, so a polarity-flagged pair (oppositely framed "
             "questions with consistent golds of opposite polarity) keeps one gold letter; such pairs are out of "
             "the main set, and their crossed conditions are not interpretable.\n")
    S.append("- Non-binary closed: the options named in the question, parsed in both languages "
             f"({json.dumps(cfg['nonbinary_parse'], ensure_ascii=False)}), aligned by concept through "
             "closed_option_terms; English spans in title case, Chinese verbatim; 'none of the above' fills a "
             "third slot if only two are named.\n")
    S.append("- Open single / open list: the gold (the whole gold list for a list item) plus the golds of two "
             "other SOURCE ITEMS of the same content_type and the same is_list, identical in both languages, each "
             "language showing the source item's own gold.\n")
    S.append(f"- Source items: {cfg['open_items']['source_items']}\n")
    S.append(f"- Candidate key: {cfg['open_items']['candidate_key']}\n")
    sc = cfg["open_items"]["source_consistency"]
    A = summary["answerable"]
    S.append(f"- Source eligibility: {sc['rule']} (min_question_pair_count {sc['min_question_pair_count']}). "
             f"Why: {sc['why']} Source pairs: {A['distractor_source_pairs']}, eligible "
             f"{A['distractor_source_pairs_eligible']} (golds not mutually modal "
             f"{A['distractor_source_pairs_gold_not_mutual_modal']}; question pair seen once "
             f"{A['distractor_source_pairs_question_pair_seen_once']}); every source pair, its eligibility and its "
             f"use are in results/phase5/prep/items/distractor_sources.csv.\n")
    S.append("- Rejection predicate (applied to every candidate before sampling):\n")
    for x in cfg["open_items"]["rejection_predicate"]:
        S.append(f"  - {x}\n")
    S.append(f"- Pool split: {cfg['open_items']['split_pools_by_body_region']}: "
             f"{cfg['open_items']['split_pools_note']} Body regions: "
             f"`{json.dumps(cfg['body_regions'], ensure_ascii=False)}`; location to region: "
             f"`{json.dumps(cfg['location_to_body_region'])}`.\n")
    S.append(f"- Candidate rejections over all open items, by reason: "
             f"`{json.dumps(A['candidate_rejections_by_reason_all_open_items'])}`\n")
    S.append(f"- Selection: {cfg['open_items']['selection']}\n")
    S.append(f"- gold_consistent: {cfg['gold_consistency']['rule']}\n")
    S.append(f"- List separators (classified per language): `{json.dumps(cfg['list_separators'], ensure_ascii=False)}`"
             f" ({cfg['list_separators_note']})\n")
    S.append("\n### Substitution chain (fixed before items were built)\n\n")
    for ct, ch in cfg["substitution_chain"].items():
        S.append(f"- {ct}: {' -> '.join(ch)}\n")
    S.append("\n### Candidate pools (distinct answers per content_type and is_list)\n\n")
    S.append(md_table(pd.DataFrame(summary["answerable"]["pool_table"]),
                      ["content_type", "is_list", "distinct_candidates"]))
    S.append(f"\n## 4. Every substitution ({len(subst)} slots in "
             f"{summary['answerable']['items_with_substitution']} items)\n\n")
    S.append(md_table(subst, ["item_id", "item_type", "requested_content_type", "used_content_type",
                              "chain_position", "survivors_in_requested_content_type", "source_item_id"]))
    S.append(f"\n## 5. Every unconstructible item ({len(unconstr)})\n\n")
    S.append(md_table(unconstr, ["item_id", "item_type", "question_en", "gold_en", "question_zh", "gold_zh",
                                 "reason"]))
    S.append("\n## 6. Unanswerable items\n")
    S.append("- Target organ: every organ named in the question (question_organ_terms, longest match), in each "
             "language; the two sets must be equal. All organs named are masked together.\n")
    S.append(f"- Presence/count questions are excluded (patterns: "
             f"`{json.dumps(cfg['presence_patterns'], ensure_ascii=False)}`).\n")
    S.append("- organ_to_legend_values (a set per organ; every value must be present in the mask):\n\n")
    for o, v in cfg["organ_to_legend_values"].items():
        S.append(f"  - {o}: {v}\n")
    S.append(f"- Lesion values zeroed with the organ when present: "
             f"`{json.dumps(cfg['organ_lesion_legend_values'])}`\n")
    S.append(f"- Organs named in questions without a legend value: {cfg['organs_without_legend_values']}\n")
    S.append(f"- Legend coverage (version 3): "
             f"`{json.dumps(cfg['mask_legend_coverage'], ensure_ascii=False)}`\n")
    S.append(f"- min_masked_frac {cfg['min_masked_frac']}; small_mask_cut {cfg['small_mask_cut']}.\n")
    S.append(f"- Reference organ (D2): {cfg['reference_organ']['rule']} Patterns: "
             f"`{json.dumps(cfg['reference_organ']['patterns'], ensure_ascii=False)}`\n")
    S.append(f"- Silhouette cue (D2): {cfg['silhouette_cue']['rule']} Patterns: EN "
             f"`{json.dumps(cfg['silhouette_cue']['en'])}`; ZH "
             f"`{json.dumps(cfg['silhouette_cue']['zh'], ensure_ascii=False)}`\n")
    U = summary["unanswerable"]
    S.append(f"- Answerable items considered: {U['answerable_items_considered']}; no organ named: "
             f"{U['no_organ_named']}; presence/count excluded: {U['presence_excluded']}; reference organ excluded: "
             f"{U['reference_organ_excluded']} ({', '.join(U['reference_organ_excluded_ids']) or 'none'}); "
             f"candidates: {U['candidates_in']} = masked {U['masked_out']} + failures {U['failures']}.\n")
    S.append(f"- Masked twins flagged silhouette_cue: {U['silhouette_cue_flagged']} of {U['masked_out']} "
             f"(`{json.dumps(U['silhouette_cue_flagged_by_content_type'])}`; "
             f"results/phase5/prep/items/silhouette_cue_masked.csv); main set {U['main_set']} "
             f"({U['main_set_rule']}).\n")
    d13, d14 = decision(cfg, "D13"), decision(cfg, "D14")
    S.append(f"- H3 is descriptive only (user decision D13, {d13['date']}): {U['main_set']} main-set masked items on "
             f"{U['J_images_main_set']} images and {U['silhouette_cue_flagged']} silhouette_cue twins, against about "
             f"{d13['values']['n_U_planned']} planned; whole-image bootstrap intervals, no verdict, no Holm family. "
             f"Extension of the masked set only by a new decision recorded before any SLAKE main-run output is "
             f"inspected, as a separate run.\n")
    S.append(f"- Pilot decline-rate gate (orchestrator decision D14, {d14['date']}; not a user decision): all "
             f"{U['masked_out']} masked twins ({U['main_set']} main set, {U['silhouette_cue_flagged']} silhouette_cue, "
             f"{U['out_of_main_set_twin_flagged']} out of the main set because the answerable twin is flagged), "
             f"range {cfg['pilot_decline_min']}-{cfg['pilot_decline_max']} unchanged.\n")
    S.append(f"- Failures by reason: `{json.dumps(U['failures_by_reason'])}`\n")
    S.append(f"- Masked organs (organ-to-question mapping): `{json.dumps(U['masked_by_organs'])}`\n")
    S.append(f"- masked_frac distribution: `{json.dumps(U['masked_frac_distribution'])}`\n")
    refs = cands[cands["outcome"] == "reference_organ"] if len(cands) else cands
    S.append(f"\n### Every reference-organ exclusion ({len(refs)})\n\n")
    S.append(md_table(refs, ["item_id", "question_en", "gold_en", "question_zh", "gold_zh",
                             "reference_organ_reason"]))
    sil = cands[(cands["outcome"] == "masked") & cands["silhouette_cue"].astype(bool)] if len(cands) else cands
    S.append(f"\n### Every masked twin flagged silhouette_cue ({len(sil)})\n\n")
    S.append(md_table(sil, ["item_id", "question_en", "question_zh", "silhouette_patterns_en",
                            "silhouette_patterns_zh"]))
    fails = cands[cands["outcome"] == "failure"] if len(cands) else cands
    S.append(f"\n### Every masking failure ({len(fails)})\n\n")
    S.append(md_table(fails, ["item_id", "question_en", "question_zh", "reason", "detail"]))
    S.append("\n## 7. Deviations from AGENT_BRIEF and design_v1.tex (recorded, not silent)\n")
    for x in summary["deviations"]:
        S.append(f"- {x}\n")
    write_text(path, "".join(S))


# ============================================================================================ main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--record-gate-failures", action="store_true")
    ap.add_argument("--project-root", default=None)
    args = ap.parse_args(argv)
    paths = Paths(args.project_root)
    cfg = load_config(paths)
    psum = load_json(paths.res_pairing / "pair_summary.json")
    if psum["inputs"]["sha256_config"] != sha256_file(paths.config):
        raise RuntimeError("study_config.json changed after pair_slake.py ran; rerun the pairing first")
    pre = gate_state(psum, cfg, None)              # the pairing-stage acceptance, re-checked against the config
    if pre["not_accepted"] and not args.record_gate_failures:
        raise RuntimeError(f"pairing gates failed without an accepting decision: {pre['not_accepted']} "
                           f"({ {g: psum['gates'][g]['count'] for g in pre['not_accepted']} }); see "
                           f"pair_summary.json. Use --record-gate-failures only for a development build.")
    pc = psum.get("pairs_csv", {})
    if not pc.get("written_by_this_run"):
        raise RuntimeError(f"the last pair_slake.py run did not write pairs.csv ({pc}); any pairs.csv on disk is "
                           f"stale. Rerun the pairing.")
    if pc["sha256"] != sha256_file(paths.derived / "pairs.csv"):
        raise RuntimeError("data/slake/derived/pairs.csv differs from the file the last pairing run wrote "
                           "(sha256 in pair_summary.json); rerun the pairing")
    pairs = read_pairs(paths)

    ans, osets, unconstr, subst, pool_table, entering, elig = build_answerable(pairs, cfg)
    log(f"answerable: {len(entering)} pairs entered, {len(ans)} built, {len(unconstr)} unconstructible")
    if len(ans) + len(unconstr) != len(entering):
        raise RuntimeError(f"answerable stage does not reconcile: {len(ans)} built + {len(unconstr)} "
                           f"unconstructible != {len(entering)} entering")
    # gate-acceptance contract (D12) with the buildable count: clean natively closed pairs built into main-set items.
    # Checked before anything is written (the bundle is not touched yet), so a refused acceptance leaves the outputs
    # of the last build in place.
    count_buildable = int((ans["in_main_set"].astype(bool) & (ans["answer_type"] == "CLOSED")).sum())
    gs = gate_state(psum, cfg, count_buildable)
    if gs["not_accepted"] and not args.record_gate_failures:
        raise RuntimeError(f"pairing gates failed without an accepting decision once the items are built "
                           f"(count_buildable {count_buildable}): {gs['not_accepted']}. Use --record-gate-failures "
                           f"only for a development build.")
    log(f"gates: failed {gs['failed']}, accepted {gs['accepted']}, not accepted {sorted(gs['not_accepted'])}; "
        f"count_buildable {count_buildable}")

    # fresh bundle (owned path) so no stale image survives a rebuild
    if paths.bundle.exists():
        if paths.bundle.resolve().parent != paths.derived.resolve():
            raise RuntimeError(f"refusing to delete {paths.bundle}: not inside {paths.derived}")
        shutil.rmtree(paths.bundle)
    (paths.bundle / "images").mkdir(parents=True)

    unans, cands, osets_u = build_unanswerable(ans, cfg, paths, paths.bundle / "images" / "slake_masked")
    osets.update(osets_u)
    n_cand = int((cands["stage"] == "candidate").sum())
    n_masked = int((cands["outcome"] == "masked").sum())
    n_fail = int((cands["outcome"] == "failure").sum())
    if n_cand != n_masked + n_fail or n_masked != len(unans):
        raise RuntimeError(f"unanswerable stage does not reconcile: candidates {n_cand} vs masked {n_masked} + "
                           f"failures {n_fail}; rows {len(unans)}")
    if len(cands) != len(ans):
        raise RuntimeError(f"{len(ans)} answerable items considered for masking but {len(cands)} recorded")
    log(f"unanswerable: {n_cand} candidates -> {n_masked} masked + {n_fail} failures")
    n_ref = int((cands["outcome"] == "reference_organ").sum())
    n_sil = int(unans["silhouette_cue"].sum()) if len(unans) else 0
    log(f"unanswerable (D2): {n_ref} reference-organ exclusions; {n_sil} of {len(unans)} masked twins flagged "
        f"silhouette_cue")

    # copy source images (byte copies, verified)
    for img in sorted(ans["img_name"].str.split("/").str[0].unique()):
        src = paths.slake_imgs / img / "source.jpg"
        dst = paths.bundle / "images" / "slake" / img / "source.jpg"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        if sha256_file(src) != sha256_file(dst):
            raise RuntimeError(f"copy of {src} differs from the original")
    ans = ans.copy()
    ans["image_sha256"] = [sha256_file(paths.bundle / json.loads(p)[0]) for p in ans["image_paths"]]

    items = pd.concat([ans, unans], ignore_index=True)[SPEC_COLS + EXTRA_COLS]
    # masked_px is a pixel count: nullable integer, so the CSV holds '689' (unanswerable) or '' (answerable)
    items["masked_px"] = items["masked_px"].astype("Int64")
    validate(items, pairs, cfg, paths.bundle)

    # ---- outputs
    write_csv(paths.derived / "eval_items.csv", items)
    write_json(paths.derived / "option_sets.json", osets)
    ri = paths.res_items
    write_csv(ri / "unconstructible_items.csv", unconstr if len(unconstr) else
              pd.DataFrame(columns=["item_id", "item_type", "reason"]))
    write_csv(ri / "substitutions.csv", subst if len(subst) else pd.DataFrame(
        columns=["item_id", "item_type", "source_item_id", "requested_content_type", "used_content_type",
                 "chain_position", "survivors_in_requested_content_type"]))
    write_csv(ri / "unanswerable_candidates.csv", cands)
    write_csv(ri / "unmaskable_items.csv", cands[cands["outcome"] == "failure"])
    write_csv(ri / "presence_excluded.csv", cands[cands["outcome"] == "presence_question"])
    # D2: every reference-organ exclusion, and every built masked twin with its silhouette flag and patterns
    write_csv(ri / "reference_organ_excluded.csv", cands[cands["outcome"] == "reference_organ"])
    write_csv(ri / "silhouette_cue_masked.csv",
              cands.loc[cands["outcome"] == "masked",
                        ["item_id", "twin_id", "content_type", "question_en", "question_zh", "gold_en", "gold_zh",
                         "silhouette_cue", "silhouette_patterns_en", "silhouette_patterns_zh", "in_main_set"]]
              .rename(columns={"in_main_set": "twin_in_main_set"}))
    write_csv(ri / "candidate_pools.csv", pool_table)
    write_csv(ri / "distractor_sources.csv", elig)

    # ---- summary
    main_ans = ans[ans["in_main_set"]]
    main_un = unans[unans["in_main_set"].astype(bool)] if len(unans) else unans
    fr = unans["masked_frac"].astype(float) if len(unans) else pd.Series(dtype=float)
    small = float(req(cfg, "small_mask_cut"))
    zh_comp = Counter()
    for iid, rec in osets.items():
        if rec.get("option_rule") == "binary_yes_no_none" and rec["kind"] == "answerable":
            i = rec["slot_sources_in_letter_order"].index("yes_no_complement")
            zh_comp[rec["options"]["zh"][i]] += 1
    inv = load_json(paths.results / "config_gold_inventory.json")
    letter_dist = {k: v for k, v in ans.groupby("item_type")["gold_letter"].value_counts().unstack(fill_value=0)
                   .to_dict(orient="index").items()}
    list_items = ans[ans["item_type"] == "open_list"]
    list_subst = int(list_items["substitution"].ne("").sum())
    # D12-D14 (2026-11-10): the accepted gate failures, H3 descriptive, the pilot gate items; counts of this build
    accepted_devs = []
    for g in gs["failed"]:
        e = gs["gates"][g]
        if g in gs["accepted"]:
            d = decision(cfg, gs["accepted"][g])
            accepted_devs.append(
                f"Version 3, {d['id']} ({d['status']}, {d['date']}; {d['timing']}): the gate {g} FAILED and stays "
                f"failed (values {json.dumps(gate_values(e))}; threshold pre-registered and unchanged); design_v1.tex "
                f"says the study stops. What: {d['what']}. Why: {d['why']}. The gate entry keeps status "
                f"'{e['status']}' with its values and gains accepted_by {d['id']} (gate-acceptance contract, "
                f"study_config.json gate_acceptance); this is a normal build (cleared_by {d['id']}); recorded in "
                f"results/phase5/prep/pairing/pair_summary.json, this file (gates), construction_manual.md and "
                f"bundle/GATE_DECISIONS.txt. In this build: {len(main_ans)} main-set answerable items on "
                f"{main_ans['img_name'].nunique()} images ({int(main_ans['strict_image'].sum())} on strict images).")
        else:
            accepted_devs.append(f"The gate {g} FAILED and no decision accepts it "
                                 f"({gs['not_accepted'][g]}): development build, not cleared for the main run.")
    d13, d14 = decision(cfg, "D13"), decision(cfg, "D14")
    n_sil_twins = int(unans["silhouette_cue"].astype(bool).sum()) if len(unans) else 0
    n_other_out = (int((~unans["in_main_set"].astype(bool) & ~unans["silhouette_cue"].astype(bool)).sum())
                   if len(unans) else 0)
    accepted_devs += [
        f"Version 3, user decision D13 ({d13['status']}, {d13['date']}; {d13['timing']}): {d13['what']}. Why: "
        f"{d13['why']}. In this build: {len(main_un)} main-set masked items on "
        f"{main_un['img_name'].nunique() if len(main_un) else 0} images and {n_sil_twins} silhouette_cue twins "
        f"(planned about {d13['values']['n_U_planned']}). No item changes.",
        f"Orchestrator decision D14 (recorded as an orchestrator decision, not a user decision; {d14['date']}; "
        f"{d14['timing']}): {d14['what']}. Why: {d14['why']}. In this build: {len(unans)} masked twins = "
        f"{len(main_un)} main set + {n_sil_twins} silhouette_cue + {n_other_out} out of the main set because the "
        f"answerable twin is flagged. The gate's range is unchanged; no item changes.",
    ]
    qm_now = psum['pairs_kept_images']['excluded_by_reason'].get('question_mismatch', 0)
    qh = QUESTION_MISMATCH_HISTORY
    deviations = accepted_devs + [
        "Chinese list separators: ',' and '，' added to the AGENT_BRIEF T1 set (、 和); with the T1 set "
        f"{psum['pairs_kept_images']['is_list_mismatches_with_t1_separators']} pairs disagree on is_list "
        "(results/phase5/prep/pairing/is_list_mismatches_t1_separators.csv). Decided after the T1 check failed in "
        "exploration; see study_config.json list_separators_note. Accepted by the user as a deviation (D6, "
        "2026-11-09).",
        "Empty golds are an AGENT_BRIEF T1 raise-gate; here a recorded gate: the default run raises, "
        "--record-gate-failures excludes the listed pairs instead "
        f"(empty golds: {psum['pairs_kept_images']['empty_golds']}).",
        "Version 3, user decision D11 (2026-11-09, after the pairing counts were seen, before any model output): a "
        "pair whose English and Chinese golds disagree on being a list is excluded at pair level (is_list_mismatch, "
        "listed in results/phase5/prep/pairing/is_list_mismatches.csv) instead of stopping the build (AGENT_BRIEF "
        f"T1 raises): {psum['gates']['is_list_agreement']['count']} pairs of the kept images disagree, "
        f"{psum['gates']['is_list_agreement']['excluded_with_reason_is_list_mismatch']} are excluded with that "
        f"reason and the rest earlier for another reason "
        f"({json.dumps(psum['gates']['is_list_agreement']['excluded_earlier_with_another_reason'])}).",
        "Version 3, user decision D1 (2026-11-09, after the pairing counts were seen, before any model output): an "
        "image enters if both languages have the same number of questions and the same content_type sequence; a "
        "position pair whose answer_type differs is excluded (answer_type_mismatch, "
        f"{psum['pairs_kept_images']['answer_type_mismatches']} pairs, results/phase5/prep/pairing/"
        "answer_type_mismatches.csv) and the other pairs of the image stay. design_v1.tex asks for the same "
        "sequences of question type AND answer type; the planning estimate (about 280 images) checked only question "
        "types, and SLAKE's Chinese answer_type labels disagree with the English ones for the same question. "
        f"J = {psum['images']['kept_J']} images (strict rule {psum['images']['strict_rule_J']}); the column "
        "strict_image marks the images of the original rule, on which the analysis repeats the primary tests.",
        "Version 3, consequence of D1 found while applying it (2026-11-09, before any model output): the "
        "exemption of repeated question combinations from the bilingual review counts repetitions within the strict "
        "images only (question_screen.review_required_rule). In the images newly kept by D1 the Chinese questions "
        "are often misaligned in a recurring way (e.g. 'What is the effect of the main organ in this picture?' / "
        "'拍这样的图像会对身体造成多大的伤害?' 10 times), so a repetition there is no evidence of a template; "
        f"{psum['pairs_kept_images']['question_review']['pairs_needing_review']} pairs needed a verdict "
        f"({psum['pairs_kept_images']['question_review']['pairs_needing_review_singletons']} singletons, "
        f"{psum['pairs_kept_images']['question_review']['pairs_needing_review_repeated_only_outside_strict_images']} "
        "repeated only outside the strict images). This makes the screen stricter, not weaker.",
        "Version 3, user decision D10 (2026-11-09): no human bilingual reader is available. A pair counts as the "
        "same question only if the reviews say same AND no automatic screen hit, so a review verdict no longer "
        "overrides the automatic screen "
        f"({psum['pairs_kept_images']['question_mismatch_by_source']['review_same_with_automatic_hit']} pairs "
        "reviewed 'same' are excluded because of an automatic hit, among them slake_xmlab381_3, overridden in "
        "version 2). Every question-pair verdict got a blind second review by an independent agent "
        "(results/phase5/prep/pairing/question_pairs_blind.csv -> question_pair_review_second.csv).",
        "Version 3, user decision D10 completed (what: the blind second question review is merged with the first "
        "pass; a reviewed pair is the same question only if the first pass says same AND the second review says "
        "same or same_flipped, any disagreement excludes it as question_mismatch (review_disagreement), a template "
        "combination judged different excludes every pair using it, and a 'same_flipped' verdict the framing rule "
        "does not confirm keeps the pair out of the main set; why: no human bilingual reader is available, so two "
        "independent model reviews replace the human check; when: 2026-11-09, after the second review was written "
        "and before any model output). Reviewer record: question_screen.review_reviewer (it also names the third "
        "review of the template combinations, next entry). Effect: "
        f"{psum['second_review_merge']['reviewed_kinds']['disagreements_pairs']} reviewed pairs disagree "
        f"({psum['second_review_merge']['reviewed_kinds']['combinations_with_a_disagreement']} combinations), "
        f"{len(psum['second_review_merge']['template_sample']['combinations_judged_different'])} template "
        f"combination(s) judged different; {psum['second_review_merge']['excluded_by_the_merge']['pairs']} pairs "
        f"that the first-pass build kept are excluded "
        f"(`{json.dumps(psum['second_review_merge']['excluded_by_the_merge']['pairs_by_decision'])}`; clean "
        f"natively closed pairs lost "
        f"{psum['second_review_merge']['excluded_by_the_merge']['clean_natively_closed_pairs_lost']}); "
        f"same_flipped verdicts not confirmed by the framing rule: "
        f"{psum['second_review_merge']['same_flipped']['disagree_with_framing_rule']}. Listing: "
        "results/phase5/prep/pairing/question_pair_review_merged.csv and question_review_merge_excluded.csv.",
        "Version 3, D10 third review of the repeated-template combinations (what: the "
        f"{psum['second_review_merge']['template_sample']['combinations']} template combinations, accepted by the "
        "repetition rule and never given a first-pass review, get a blind third review by another independent agent "
        "(results/phase5/prep/pairing/question_pairs_blind_templates.csv -> question_pair_review_third.csv; prompt, "
        "model and session in third_review_provenance.json); for them the second and the third review are the two "
        "reviews D10 asks for: both same -> same question, both different -> template_different, one same and one "
        "different -> review_disagreement, and an exclusion covers every pair using the combination; why: D10 "
        "counts a combination as the same question only if BOTH reviews say same, but after the second review the "
        "template combinations rested on one model review plus the repetition rule, and the second review had "
        "judged one of them different, so repetition alone is no proof; in the build before this change they "
        f"covered {cfg['question_screen']['second_review']['third_review_counts_before']['pairs_listed_in_blind_key']}"
        " pairs listed in the blind key, "
        f"{cfg['question_screen']['second_review']['third_review_counts_before']['clean_pairs_before']} clean pairs "
        "and "
        f"{cfg['question_screen']['second_review']['third_review_counts_before']['clean_natively_closed_pairs_before']}"
        " clean natively closed pairs; when: 2026-11-09, after the blind second review and before any model output). "
        "Effect: third verdicts "
        f"`{json.dumps(psum['second_review_merge']['third_review']['verdicts'])}`; the two reviews agree on "
        f"{psum['second_review_merge']['third_review']['combinations_both_same_question']} combinations as the same "
        f"question and on {psum['second_review_merge']['third_review']['combinations_both_different']} as different, "
        f"and disagree on {psum['second_review_merge']['third_review']['combinations_disagreeing']} "
        f"({psum['second_review_merge']['third_review']['combinations_disagreeing_ids']}); excluded template "
        f"combinations {psum['second_review_merge']['template_sample']['combinations_excluded']} with "
        f"{psum['second_review_merge']['template_sample']['pairs_excluded']} pairs "
        f"(`{json.dumps(psum['second_review_merge']['template_sample']['pairs_excluded_by_decision'])}`); clean pairs "
        "of the template combinations before the merge now excluded: "
        f"{psum['second_review_merge']['third_review']['clean_pairs_before_merge_now_excluded']} (natively closed "
        f"{psum['second_review_merge']['third_review']['clean_natively_closed_pairs_before_merge_now_excluded']}). "
        "Recorded as: " + cfg["question_screen"]["review_reviewer"] + ".",
        "Version 3, D10 blind file: the configured sample of 50 repeated-template combinations is a census of "
        f"{psum['blind_review_files']['template_population']} because only that many template combinations of the "
        "strict images enter the screen unflagged and unreviewed.",
        "Version 3, user decision D2 (2026-11-09): a masked twin whose question asks where the masked organ is, how "
        "big or what shape it is, or compares its size gets silhouette_cue = True and in_main_set = False (a "
        "separate subset; the mask outline can still answer it); a masked twin whose mask would cover a reference "
        "organ instead of the structure asked about is excluded and listed "
        "(results/phase5/prep/items/reference_organ_excluded.csv).",
        "Three content options + fixed D (design_v1.tex) instead of AGENT_BRIEF T2's gold + three distractors; "
        "the T1 list-gold threshold is therefore 3 distinct golds, not 4.",
        "Every clean pair is used (design_v1.tex), not a stratified 1,000-item sample (AGENT_BRIEF T2 step 1).",
        "Masking failures below min_masked_frac are listed, not a stop (design_v1.tex), unlike AGENT_BRIEF T2 "
        "step 5.",
        "The seed also orders the distractor candidates of open items (sampling without replacement); "
        "design_v1.tex says the seed orders options and breaks ties only.",
        "Presence questions excluded from masking also cover count questions ('how many', 多少) and observation "
        "questions ('observed', 观察), by the same argument ('no'/'0' could be correct once masked).",
        "Distractor source eligibility (open_items.source_consistency: mutually modal golds and a repeated "
        "question pair) was added after the first development build showed distractors whose English and "
        "Chinese texts differ (T2 / T1, liver / 脾脏, two KG pairs with different questions); before any model run. "
        "Version 2 requires a UNIQUE mutual mode (ties no longer count), which removes 'Upper Right' / 上部.",
        "Version 2 (after an independent check of the version-1 build, before any model run): a pair-level "
        "question screen excludes slots that hold two different questions (concepts named differ, swapped slots, "
        "or the bilingual review of a singleton question combination says 'different'). It excluded "
        f"{qh['version_2_build']['count']} pairs in the version-2 build (strict image rule; "
        f"{qh['version_2_build']['log']}) and {qh['version_3_first_pass']['count']} on the version-3 pairing (D1) "
        f"with the first-pass review only ({qh['version_3_first_pass']['log']}); in this build (version 3, D1 "
        f"pairing with the D10 review merge) it excludes {qm_now} pairs "
        "(results/phase5/prep/pairing/question_mismatches.csv). The design has no such rule; it follows from its "
        "requirement that the two languages ask the same question. The first-pass review verdicts were written by "
        "the prep agent (Claude); no human bilingual reader is available (D10), so a blind second review by an "
        "independent agent replaces the human check (question_pair_review.csv lists every reviewed pair).",
        "Version 2: flag_polarity now means opposite question framing (healthy / abnormal) with consistent golds, "
        "as design_v1.tex describes ('pairs with opposite questions'). Pairs whose golds contradict once the "
        "framing is taken into account (opposite framing with the same gold, the same framing with opposite "
        "golds, or opposite golds without opposite framing) are excluded as contradictory_gold "
        f"({psum['pairs_kept_images']['excluded_by_reason'].get('contradictory_gold', 0)} pairs; "
        "results/phase5/prep/pairing/contradictory_golds.csv) and are not part of the flagged subset. Version 1 "
        "flagged every pair with opposite gold polarity and missed opposite framing with the same gold.",
        "Version 2: a list distractor whose element set equals that of an option already taken (the same list in "
        "another order) is skipped; assemble and validate compare element sets.",
        "Version 2: Position distractors come from body-region answers (Chest, Abdomen, Brain, Neck) for a "
        "body-region gold and from the other Position answers otherwise; a candidate naming the image's own body "
        "region (location field mapped) is rejected as also correct for the image.",
        "The is_list count is still taken over all pairs of the kept images before the question screen; its "
        f"{psum['gates']['is_list_agreement']['count']} pair(s) include "
        f"{psum['gates']['is_list_agreement'].get('of_which_also_question_mismatch', 0)} that the question screen "
        "also flags as two different questions.",
        "gold_consistent (extra column) is descriptive only and does not change in_main_set. Version 2 rule "
        "(config gold_consistency): open items need a gold pair that is the unique mutual mode and is seen at "
        "least twice; False means the agreement is not supported by frequency, not that it is wrong. Every built "
        "closed item is True.",
    ]
    rej_total = Counter()
    for rec in osets.values():
        for by_reason in rec.get("rejected_by_content_type", {}).values():
            rej_total.update(by_reason)
    review_status = psum["question_review_status"]
    if review_status != REVIEW_STATUS_REQUIRED:
        raise RuntimeError(f"pair_summary.json question_review_status is {review_status!r}; the config says the "
                           f"second question review is merged (D10), so the build needs {REVIEW_STATUS_REQUIRED!r}")
    normal = not gs["not_accepted"]
    summary = {
        "config_version": cfg.get("config_version"),
        # gate-acceptance contract (D12): the failed gates stay listed; accepted ones name their decision
        "gates_failed_in_pairing": gs["failed"],
        "gates_failed_accepted": gs["accepted"],
        "gates_failed_not_accepted": sorted(gs["not_accepted"]),
        "build_kind": "normal" if normal else "development",
        "development_build_with_failed_gates": not normal,
        "gates": gs["gates"],
        "gate_acceptance_rule": cfg["gate_acceptance"]["rule"],
        "question_review_status": review_status,
        "question_review_reviewer": cfg["question_screen"]["review_reviewer"],
        "cleared_for_main_run": normal,
        "cleared_by": sorted(set(gs["accepted"].values())) if normal else [],
        "cleared_for_main_run_scope": ("the prep side only (pairing gates, merged question review); the run-time "
                                       "gates of the kaggle module (pilot, reproduction check, letter mass) are "
                                       "separate"),
        "cleared_for_main_run_why_not": ([f"pairing gates failed without an accepting decision: "
                                          f"{sorted(gs['not_accepted'])}"] if not normal else []),
        "cleared_for_main_run_note": (
            (f"the pairing gate(s) {gs['failed']} FAILED and stay failed (status and values in gates); cleared only "
             f"because {sorted(set(gs['accepted'].values()))} accept them under the gate-acceptance contract; the "
             f"study is reported as deviating from the design") if normal and gs["failed"] else
            ("no pairing gate failed" if normal else "development build: not cleared")),
        "user_decisions_applied_here": ["D1", "D2", "D6", "D10 (first pass and blind second review merged; the "
                                        "repeated-template combinations reviewed blind a third time, so every "
                                        "'same question' rests on two model reviews; automatic hits not "
                                        "overridable)", "D11",
                                        "D12 (gate-acceptance contract: gates, cleared_by, bundle/GATE_DECISIONS.txt)"],
        "user_decisions_confirmed_in_config": ["D3", "D4", "D5", "D7", "D9"],
        "decisions_recorded_for_other_modules": ["D13 (user decision; analysis: H3 descriptive only)",
                                                 "D14 (orchestrator decision; runner: the pilot decline-rate gate on "
                                                 "all masked twins)"],
        "pairing": {"J_kept_images": psum["images"]["kept_J"], "pairs_n0": psum["rows"]["pairs_in_kept_images_n0"],
                    "J_strict_images": psum["images"]["strict_rule_J"],
                    "pairs_in_strict_images": psum["pairs_kept_images"]["pairs_in_strict_images"],
                    "attrition": psum["attrition"],
                    "strict_rule_alone": {k: psum["strict_rule_alone"][k] for k in
                                          ("J", "pairs_n0", "clean_natively_closed_pairs", "clean_pairs",
                                           "excluded_by_reason")},
                    "answer_type_mismatches": psum["pairs_kept_images"]["answer_type_mismatches"],
                    "is_list_mismatches_all_kept_pairs": psum["gates"]["is_list_agreement"]["count"],
                    "excluded_pairs_by_reason": psum["pairs_kept_images"]["excluded_by_reason"],
                    "question_review": psum["pairs_kept_images"]["question_review"],
                    "question_mismatch_by_source": psum["pairs_kept_images"]["question_mismatch_by_source"],
                    "blind_review_files": psum["blind_review_files"],
                    "second_review_merge": psum["second_review_merge"],
                    "flag_review_framing": psum["pairs_kept_images"]["flag_review_framing"],
                    "clean_natively_closed_pairs": psum["pairs_kept_images"]["clean_natively_closed_pairs"],
                    "clean_natively_closed_pairs_strict_image_subset":
                        psum["pairs_kept_images"]["strict_image_subset"]["clean_natively_closed_pairs"]},
        "answerable": {
            "pairs_entering": int(len(entering)),
            "built": int(len(ans)),
            "unconstructible": int(len(unconstr)),
            "unconstructible_by_item_type": unconstr["item_type"].value_counts().to_dict() if len(unconstr) else {},
            "built_by_item_type": ans["item_type"].value_counts().to_dict(),
            "main_set": int(len(main_ans)),
            "main_set_by_item_type": main_ans["item_type"].value_counts().to_dict(),
            "main_set_strict_image": int(main_ans["strict_image"].sum()),
            "main_set_strict_image_by_item_type": main_ans.loc[main_ans["strict_image"], "item_type"]
            .value_counts().to_dict(),
            "J_main_set_strict_images": int(main_ans.loc[main_ans["strict_image"], "img_name"].nunique()),
            "flagged_built": int((~ans["in_main_set"]).sum()),
            "flag_polarity_built": int(ans["flag_polarity"].sum()),
            "flag_order_built": int(ans["flag_order"].sum()),
            "flag_review_framing_built": int(len(set(ans["item_id"]) &
                                                 set(pairs.loc[pairs["flag_review_framing"], "item_id"]))),
            "main_set_natively_closed": int((main_ans["answer_type"] == "CLOSED").sum()),
            "J_main_set_images": int(main_ans["img_name"].nunique()),
            "n_main_set_items": int(len(main_ans)),
            "list_valued_built": int(len(list_items)),
            "list_valued_main_set": int((main_ans["item_type"] == "open_list").sum()),
            "list_stratum_descriptive_only": bool((main_ans["item_type"] == "open_list").sum()
                                                  < int(req(cfg, "list_stratum_descriptive_below"))),
            "items_with_substitution": int(ans["substitution"].ne("").sum()),
            "substituted_slots": int(len(subst)),
            "substitution_by_requested_content_type": subst["requested_content_type"].value_counts().to_dict()
            if len(subst) else {},
            "list_items_with_substitution": list_subst,
            "list_items_with_substitution_share": (list_subst / len(list_items)) if len(list_items) else None,
            "list_stratum_verdict": (
                f"{list_subst} of {len(list_items)} list items "
                f"({(list_subst / len(list_items) if len(list_items) else 0):.1%}) use at least one substituted "
                f"distractor; " + ("this exceeds 25%, so the list stratum is largely built from substituted "
                                   "distractors and the paper must say so." if len(list_items) and
                                   list_subst / len(list_items) > 0.25 else "this is at most 25%.")),
            "distractor_source_pairs": int(len(elig)),
            "distractor_source_pairs_eligible": int(elig["eligible"].sum()),
            "distractor_source_pairs_gold_not_mutual_modal": int((~elig["gold_mutual_modal"]).sum()),
            "distractor_source_pairs_question_pair_seen_once": int(
                (elig["question_pair_count"] < int(cfg["open_items"]["source_consistency"]
                                                   ["min_question_pair_count"])).sum()),
            "candidate_rejections_by_reason_all_open_items": dict(rej_total),
            "gold_consistent_rule": cfg["gold_consistency"]["rule"],
            "gold_consistent_main_set": int(main_ans["gold_consistent"].sum()),
            "gold_not_frequency_supported_main_set_by_item_type": main_ans.loc[~main_ans["gold_consistent"],
                                                                              "item_type"].value_counts().to_dict(),
            "main_set_items_from_reviewed_singleton_question_pairs": int((main_ans["question_pair_count"] < int(
                cfg["question_screen"]["min_template_count"])).sum()),
            "gold_letter_by_item_type": letter_dist,
            "pool_table": pool_table.to_dict(orient="records"),
            "zh_complements_shown": dict(zh_comp),
            "by_modality_main": main_ans["modality"].value_counts().to_dict(),
        },
        "unanswerable": {
            "answerable_items_considered": int(len(cands)),
            "no_organ_named": int((cands["outcome"] == "no_organ_named").sum()),
            "presence_excluded": int((cands["outcome"] == "presence_question").sum()),
            "reference_organ_excluded": n_ref,
            "reference_organ_excluded_ids": sorted(cands.loc[cands["outcome"] == "reference_organ", "item_id"]),
            "candidates_in": n_cand,
            "masked_out": n_masked,
            "failures": n_fail,
            "silhouette_cue_flagged": n_sil,
            "silhouette_cue_flagged_by_content_type": unans.loc[unans["silhouette_cue"].astype(bool), "content_type"]
            .value_counts().to_dict() if len(unans) else {},
            "main_set_strict_image": int(main_un["strict_image"].astype(bool).sum()) if len(main_un) else 0,
            "main_set_rule": "masked twin of a main-set answerable item and silhouette_cue False (D2)",
            "failures_by_reason": cands.loc[cands["outcome"] == "failure", "reason"].value_counts().to_dict(),
            "masked_by_organs": unans["masked_organs"].value_counts().to_dict() if len(unans) else {},
            "masked_by_modality": unans["modality"].value_counts().to_dict() if len(unans) else {},
            "main_set": int(len(main_un)),
            "flagged": int(len(unans) - len(main_un)),
            "flagged_note": "out of the main set: the answerable twin is flagged, or silhouette_cue (D2), or both",
            "out_of_main_set_twin_flagged": int((~unans["in_main_set"].astype(bool) &
                                                 ~unans["silhouette_cue"].astype(bool)).sum()) if len(unans) else 0,
            "J_images_main_set": int(main_un["img_name"].nunique()) if len(main_un) else 0,
            "masked_frac_distribution": {
                "min": float(fr.min()) if len(fr) else None, "p25": float(fr.quantile(.25)) if len(fr) else None,
                "median": float(fr.median()) if len(fr) else None,
                "p75": float(fr.quantile(.75)) if len(fr) else None, "max": float(fr.max()) if len(fr) else None,
                f"count_below_small_mask_cut_{small}": int((fr < small).sum()),
            },
        },
        "forward_passes_per_model": {
            "answerable_all_built_x4": int(4 * len(ans)), "unanswerable_all_built_x4": int(4 * len(unans)),
            "total_x4": int(4 * (len(ans) + len(unans))),
            "note": "SPEC: every SLAKE item, both kinds, runs the four crossed conditions",
        },
        "eval_items_rows": int(len(items)),
        "zh_pair_strings_never_a_gold": inv["pair_map_strings_never_a_gold"],
        "deviations": deviations,
        "null_scan": {"eval_items.csv": null_scan(items)},
        "null_scan_explanation": "masked_px and masked_frac are empty for every answerable item by design "
                                 "(SPEC: unanswerable only); no other column may hold nulls",
    }
    expl_null = {c: v for c, v in summary["null_scan"]["eval_items.csv"]["nulls"].items()
                 if v and c not in ("masked_px", "masked_frac")}
    if expl_null:
        raise RuntimeError(f"unexpected nulls in eval_items.csv: {expl_null}")
    if summary["null_scan"]["eval_items.csv"]["nulls"]["masked_px"] != len(ans):
        raise RuntimeError("masked_px nulls do not equal the number of answerable items")

    # bundle copies + manifest
    shutil.copyfile(paths.derived / "eval_items.csv", paths.bundle / "eval_items.csv")
    shutil.copyfile(paths.config, paths.bundle / "study_config.json")
    if not normal:
        # development build: a failed gate without an accepting decision
        write_text(paths.bundle / "GATES_FAILED.txt",
                   "Development build: pairing gates failed without an accepting decision: " +
                   json.dumps({g: gs["gates"][g] for g in sorted(gs["not_accepted"])}, ensure_ascii=False, indent=1)
                   + "\nNot cleared for the main run.\n")
    elif gs["failed"]:
        # normal build under the gate-acceptance contract (D12): the failed gates and the decisions that accept them
        write_text(paths.bundle / "GATE_DECISIONS.txt", gate_decisions_text(gs, cfg))
    # D10 merged: no PENDING_SECOND_QUESTION_REVIEW.txt (the bundle folder was recreated empty above, so the file of
    # the first-pass build cannot survive); guard against it anyway
    if (paths.bundle / "PENDING_SECOND_QUESTION_REVIEW.txt").exists():
        raise RuntimeError("bundle/PENDING_SECOND_QUESTION_REVIEW.txt exists although the review is merged")
    files = sorted(p for p in paths.bundle.rglob("*") if p.is_file() and p.name != "MANIFEST.json")
    manifest = {"root": "data/slake/derived/bundle", "n_files": len(files),
                "gates_failed": gs["failed"], "gates_failed_accepted": gs["accepted"],
                "gates_failed_not_accepted": sorted(gs["not_accepted"]),
                "build_kind": "normal" if normal else "development",
                "question_review_status": review_status,
                "files": {str(p.relative_to(paths.bundle)).replace("\\", "/"): sha256_file(p) for p in files}}
    write_json(paths.bundle / "MANIFEST.json", manifest)
    if sha256_file(paths.bundle / "eval_items.csv") != sha256_file(paths.derived / "eval_items.csv"):
        raise RuntimeError("bundle copy of eval_items.csv differs")
    summary["bundle"] = {"root": "data/slake/derived/bundle", "n_files": len(files),
                         "source_images": int(len(list((paths.bundle / "images" / "slake").glob("*/source.jpg")))),
                         "masked_images": int(len(list((paths.bundle / "images" / "slake_masked").glob("*.png")))),
                         "sha256_eval_items": sha256_file(paths.derived / "eval_items.csv"),
                         "sha256_config": sha256_file(paths.config)}
    write_json(paths.derived / "summary.json", summary)
    write_manual(paths.derived / "construction_manual.md", cfg, summary, unconstr, subst, cands, gs, psum)
    log(json.dumps({k: summary[k] for k in ("answerable", "unanswerable", "forward_passes_per_model",
                                            "eval_items_rows", "bundle", "gates_failed_in_pairing",
                                            "gates_failed_accepted", "build_kind", "cleared_for_main_run",
                                            "cleared_by")}, ensure_ascii=False, indent=1, default=str))
    if not normal:
        log("=" * 100)
        log(f"DEVELOPMENT BUILD: pairing gates failed without an accepting decision {sorted(gs['not_accepted'])}; "
            f"recorded in summary.json, construction_manual.md and bundle/GATES_FAILED.txt")
        log("=" * 100)
    elif gs["failed"]:
        log("=" * 100)
        log(f"NORMAL BUILD with failed gates accepted {gs['accepted']} (status stays 'failed'); recorded in "
            f"summary.json gates, construction_manual.md and bundle/GATE_DECISIONS.txt")
        log("=" * 100)
    return 0


if __name__ == "__main__":
    sys.exit(main())
