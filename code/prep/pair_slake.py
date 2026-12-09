"""T1 (adapted to design_v1.tex): pair SLAKE's English and Chinese questions and census the pairs.

Pairing rule, config version 3 (user decision D1, option A, 2026-11-09, after the pairing counts were seen and
before any model output): the three splits are pooled; an image enters if both languages have the same number of
questions AND the same content_type sequence; its questions then pair by position in the released order. The
answer_type is checked PER POSITION PAIR: a pair whose English and Chinese answer_type differ is excluded
(excluded_reason answer_type_mismatch, listed in answer_type_mismatches.csv) and the other pairs of that image stay.
This deviates from design_v1.tex ("the same sequences of question type and answer type"); the column strict_image
marks the images that pass that ORIGINAL image-level rule (equal counts, same content_type AND answer_type
sequences), on which the analysis repeats the primary tests as a sensitivity analysis. Image-level exclusions are
expected (SLAKE is not parallel for 253 images) and are counted and listed, not raised. Everything else that could
make a pair wrong raises with the actual values.

Outputs
  data/slake/derived/pairs.csv                         every pair of the kept images, classified
  results/phase5/prep/pairing/pair_summary.json        all counts, attrition (this rule and the strict rule), gates
  results/phase5/prep/pairing/images.csv               one row per image with its inclusion decision (both rules)
  results/phase5/prep/pairing/excluded_images.csv      excluded images and why
  results/phase5/prep/pairing/unmatched_rows.csv       rows with no partner at the same position
  results/phase5/prep/pairing/answer_type_mismatches.csv, empty_golds.csv, is_list_mismatches.csv,
  is_list_mismatches_t1_separators.csv, binary_one_language.csv, nonbinary_parse.csv, question_json_text_diffs.csv,
  flagged_examples.md, question_mismatches.csv, contradictory_golds.csv, question_pair_review.csv

Pair-level exclusions (counted and listed, never built), in precedence order: answer_type_mismatch (version 3, D1),
empty_gold, is_list_mismatch (version 3, D11: excluded at pair level instead of stopping the build),
question_mismatch (the slot holds two different questions: concept screen, swap screen, bilingual review of
singleton question combinations) and contradictory_gold (yes/no golds that contradict once the framing of the two
questions is taken into account). flag_polarity marks oppositely framed yes/no questions with consistent golds;
flag_order reordered named options.

Second question review (D10, merged 2026-11-09 before any model output): when study_config.json
question_screen.second_review.merged is true, this script reads results/phase5/prep/pairing/
question_pair_review_merged.csv (written by merge_question_review.py; its sha256 and those of the blind file, key and
second verdicts, and of the third review's blind file and verdicts, are pinned in the config and checked here). A
reviewed pair is the same question only if both reviews say same; a disagreement or two 'different' verdicts exclude
it as question_mismatch. A template combination (accepted by the repetition rule, no first-pass verdict) has the
second review and a third, blind review by another agent: unless both say same, every pair using it is excluded
(template_different or review_disagreement). A 'same_flipped' verdict that the framing rule does not confirm keeps the
pair out of the main set (flag_review_framing). The script raises if a reviewed combination has no merged decision.
The blind file and key are then recomputed and compared with the reviewed files instead of being rewritten.

Gates (collect, write, then raise at the end): empty golds in kept pairs (AGENT_BRIEF T1); fewer than
min_clean_closed_pairs clean natively closed pairs (design_v1.tex). The is_list entry reports its count and the
pairs it excluded (D11) but no longer stops the build. A failed gate stops WITHOUT writing pairs.csv. With
--record-gate-failures the failed gates are recorded in pair_summary.json instead of raising; failing pairs are then
excluded (counted, listed), pairs.csv is written, and build_items.py refuses to run unless it is given the same flag.
Gate statuses are 'passed' / 'failed' (lower case since 2026-11-10, the gate-acceptance contract's wording).

Gate-acceptance contract (user decision D12, 2026-11-10, before any model output; study_config.json gate_acceptance,
code/prep/common.py evaluate_failed_gates): a failed gate keeps status 'failed' and its values and gains accepted_by
when a decision with status exactly 'confirmed by user decision' accepts exactly these values. When EVERY failed gate
is accepted the run does not raise, pairs.csv is written without --record-gate-failures and pair_summary.json says
build_kind 'normal'; a failed gate without such a decision behaves as before (development build).

Usage: python code/prep/pair_slake.py [--record-gate-failures] [--project-root PATH]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prep.common import (GATE_FAILED, GATE_PASSED, Paths, SPLITS, evaluate_failed_gates, is_list,  # noqa: E402
                         item_rng, ordered_gate_entry, load_config, load_json, log, norm_en, norm_zh, null_scan, req, sha256_file,
                         write_csv, write_json, write_text)
from prep.lexicon import (parse_named_options, polarity, question_concepts, question_framing,  # noqa: E402
                          screen_terms)
from prep.review_merge import (DECISIONS, EXCLUDE_DECISIONS, KEEP_DECISIONS, framing_str,  # noqa: E402
                               read_merged, third_blind_frame)

MERGED_STATUS = "second question review merged"
PENDING_STATUS = "pending second question review"

EXPECTED_ROWS = 14028
KEYS = ["img_name", "q_lang", "question", "answer", "content_type", "answer_type", "modality", "location"]


# ============================================================================================ loading / checks
def load_pooled(paths: Paths) -> pd.DataFrame:
    """Pool train, validation, test in that order; src_row is captured before anything else touches the order."""
    frames = []
    for s in SPLITS:
        recs = load_json(paths.split_json(s))
        if not isinstance(recs, list) or not recs:
            raise RuntimeError(f"{paths.split_json(s)} is not a non-empty list of records")
        frames.append(pd.DataFrame(recs).assign(split=s))
    df = pd.concat(frames, ignore_index=True)
    df["src_row"] = range(len(df))
    return df


def check_total(df: pd.DataFrame, expected: int = EXPECTED_ROWS) -> None:
    if len(df) != expected:
        per = df.groupby("split").size().to_dict() if "split" in df else {}
        raise RuntimeError(f"pooled {len(df)} rows, expected {expected}; per split {per}")


def check_null_keys(df: pd.DataFrame, keys=KEYS) -> pd.DataFrame:
    """Rows with a null or empty-string key. Returned (caller writes and raises): a null key is dropped by
    groupby and matched NaN==NaN by merge, fabricating pairs."""
    missing_cols = [k for k in keys if k not in df.columns]
    if missing_cols:
        raise RuntimeError(f"columns missing from the pooled frame: {missing_cols}; have {list(df.columns)}")
    bad = df[keys].isna().any(axis=1)
    # img_name, q_lang, content_type, answer_type must also be non-empty strings; empty answers are a separate
    # (gated) check, so answer/question emptiness is not tested here.
    for k in ["img_name", "q_lang", "content_type", "answer_type", "modality", "location"]:
        bad = bad | pd.Series([bool(pd.isna(v)) or str(v).strip() == "" for v in df[k]], index=df.index)
    return df[bad]


def add_positions(df: pd.DataFrame) -> pd.DataFrame:
    """idx = position of the question within (img_name, q_lang) in the released order; verified, not assumed."""
    if len(df) == 0:
        raise RuntimeError("frame is empty before pairing")
    if not df["src_row"].is_monotonic_increasing or df["src_row"].duplicated().any():
        raise RuntimeError("src_row is not strictly increasing in the frame - the frame was re-sorted before "
                           "positions were numbered")
    langs = df["q_lang"].value_counts().to_dict()
    if set(langs) - {"en", "zh"}:
        raise RuntimeError(f"q_lang has values other than en/zh: {langs}")
    out = df.copy()
    out["idx"] = out.groupby(["img_name", "q_lang"], sort=False).cumcount()
    g = out.groupby(["img_name", "q_lang"], sort=False)
    bad_src = g["src_row"].apply(lambda s: s.is_monotonic_increasing)
    if not bad_src.all():
        raise RuntimeError(f"row order broken within {(~bad_src).sum()} (img_name, q_lang) groups, e.g. "
                           f"{list(bad_src[~bad_src].index[:5])} - idx is no longer positional")
    if "qid" in out.columns:
        bad_qid = g["qid"].apply(lambda s: s.is_monotonic_increasing)
        if not bad_qid.all():
            raise RuntimeError(f"qid not increasing within {(~bad_qid).sum()} groups, e.g. "
                               f"{list(bad_qid[~bad_qid].index[:5])}")
    n_split = g["split"].nunique()
    if (n_split > 1).any():
        raise RuntimeError(f"{int((n_split > 1).sum())} (img_name, q_lang) groups span several splits, so the "
                           f"position depends on the pooling order: {list(n_split[n_split > 1].index[:5])}")
    return out


def check_img_names(df: pd.DataFrame) -> None:
    ok = df["img_name"].str.fullmatch(r"xmlab\d+/source\.jpg")
    if not ok.all():
        raise RuntimeError(f"{int((~ok).sum())} img_name values do not look like xmlabN/source.jpg: "
                           f"{df.loc[~ok, 'img_name'].unique()[:5].tolist()}")
    if "img_id" in df.columns:
        num = df["img_name"].str.extract(r"xmlab(\d+)/")[0].astype(int)
        bad = num != df["img_id"].astype(int)
        if bad.any():
            raise RuntimeError(f"{int(bad.sum())} rows have img_id different from the number in img_name, e.g. "
                               f"{df.loc[bad, ['img_name', 'img_id']].head(5).to_dict('records')}")


def check_question_json(df: pd.DataFrame, paths: Paths) -> pd.DataFrame:
    """Independent order check against imgs/xmlabN/question.json (shipped with the images): same number of
    questions and the same answer at every position, per language. Question-text differences (typo fixes in the
    released JSON) are returned for the record, not raised."""
    diffs = []
    bad = []
    for img, g_img in df.groupby("img_name", sort=False):
        qpath = paths.slake_imgs / img.split("/")[0] / "question.json"
        if not qpath.exists():
            bad.append((img, "question.json missing"))
            continue
        qq = load_json(qpath)
        for lang in ("en", "zh"):
            a = [r for r in qq if r.get("q_lang") == lang]
            b = g_img[g_img["q_lang"] == lang]
            if len(a) != len(b):
                bad.append((img, f"{lang}: {len(a)} in question.json vs {len(b)} released"))
                continue
            for pos, (ra, (_, rb)) in enumerate(zip(a, b.iterrows())):
                if str(ra["answer"]) != str(rb["answer"]):
                    bad.append((img, f"{lang} position {pos}: answer {ra['answer']!r} vs {rb['answer']!r}"))
                if str(ra["question"]) != str(rb["question"]):
                    diffs.append({"img_name": img, "q_lang": lang, "idx": pos,
                                  "question_json": ra["question"], "released": rb["question"]})
    if bad:
        raise RuntimeError(f"{len(bad)} order/length disagreements with question.json, e.g. {bad[:5]}")
    return pd.DataFrame(diffs, columns=["img_name", "q_lang", "idx", "question_json", "released"])


# ============================================================================================ pairing
def image_table(df: pd.DataFrame) -> pd.DataFrame:
    """One row per image: counts per language, type-sequence agreement, decision and reason under the version-3
    rule (kept: equal counts and the same content_type sequence, D1) and under the original design rule
    (strict_image: equal counts and the same content_type AND answer_type sequences)."""
    rows = []
    for img, g in df.groupby("img_name", sort=False):
        en = g[g["q_lang"] == "en"]
        zh = g[g["q_lang"] == "zh"]
        n_en, n_zh = len(en), len(zh)
        ct_match = at_match = None
        n_at_diff = None
        if n_en == n_zh:
            ct_match = list(en["content_type"]) == list(zh["content_type"])
            at_match = list(en["answer_type"]) == list(zh["answer_type"])
            n_at_diff = int(sum(a != b for a, b in zip(en["answer_type"], zh["answer_type"])))
        if n_en == 0 or n_zh == 0:
            reason = "one_language_only"
        elif n_en != n_zh:
            reason = "unequal_counts"
        elif not ct_match:
            reason = "content_type_sequence_mismatch"
        else:
            reason = ""
        if reason:
            strict_reason = reason if reason != "content_type_sequence_mismatch" or at_match else \
                "content_and_answer_type_sequence_mismatch"
        else:
            strict_reason = "" if at_match else "answer_type_sequence_mismatch"
        rows.append({"img_name": img, "img": img.split("/")[0], "n_en": n_en, "n_zh": n_zh,
                     "ct_seq_match": ct_match, "at_seq_match": at_match,
                     "answer_type_differs_at_positions": n_at_diff, "kept": reason == "",
                     "exclusion_reason": reason, "strict_image": strict_reason == "",
                     "strict_rule_exclusion_reason": strict_reason,
                     "modality": "|".join(sorted(g["modality"].unique())),
                     "location": "|".join(sorted(g["location"].unique()))})
    out = pd.DataFrame(rows)
    bad = out[out["strict_image"] & ~out["kept"]]
    if len(bad):
        raise RuntimeError(f"{len(bad)} images pass the strict rule but not the version-3 rule (impossible: the "
                           f"strict rule is the narrower one): {bad['img'].tolist()[:10]}")
    return out


def outer_join(df: pd.DataFrame) -> pd.DataFrame:
    en = df[df["q_lang"] == "en"]
    zh = df[df["q_lang"] == "zh"]
    if len(en) + len(zh) != len(df):
        raise RuntimeError(f"q_lang split lost rows: en {len(en)} + zh {len(zh)} != {len(df)}")
    merged = en.merge(zh, on=["img_name", "idx"], how="outer", suffixes=("_en", "_zh"), indicator=True,
                      validate="one_to_one")
    if len(merged) == 0:
        raise RuntimeError("merge produced zero rows - the pairing key is wrong, not the data")
    return merged


def classify_pairs(pairs: pd.DataFrame, cfg: dict, merged: dict | None = None) -> pd.DataFrame:
    """Per-pair classification (each language independently, then compared). merged: the merged question review
    (review_merge.read_merged) or None for the first-pass verdicts only."""
    if len(pairs) == 0:
        raise RuntimeError("no pairs to classify - zero images passed the pairing rule")
    for c in ("strict_image", "answer_type_en", "answer_type_zh"):
        if c not in pairs.columns:
            raise RuntimeError(f"pairs to classify lack the column {c!r} (pair_frames adds strict_image from the "
                               f"image table); columns: {list(pairs.columns)}")
    seps = req(cfg, "list_separators")
    seps_t1 = req(cfg, "list_separators_agent_brief_t1")
    p = pairs.copy()
    if p["strict_image"].isna().any():
        raise RuntimeError(f"{int(p['strict_image'].isna().sum())} pairs have no strict_image value")
    p["strict_image"] = p["strict_image"].astype(bool)
    # D1 (version 3): answer_type is checked per position pair
    p["answer_type_agree"] = p["answer_type_en"] == p["answer_type_zh"]
    bad_strict = p[p["strict_image"] & ~p["answer_type_agree"]]
    if len(bad_strict):
        raise RuntimeError(f"{len(bad_strict)} pairs of strict images disagree on answer_type: "
                           f"{bad_strict.index.tolist()[:10]}")
    # the outer join made these float (NaN on unmatched rows); a kept pair has both rows, so they must be whole
    for c in ["idx", "src_row_en", "src_row_zh", "qid_en", "qid_zh"]:
        if c not in p.columns:
            continue
        if p[c].isna().any():
            raise RuntimeError(f"{int(p[c].isna().sum())} kept pairs have no {c} - a kept pair lacks a row")
        p[c] = p[c].astype("int64")
    p["img"] = p["img_name"].str.split("/").str[0]
    p["item_id"] = "slake_" + p["img"] + "_" + p["idx"].astype(int).astype(str)
    p["gold_en"] = p["answer_en"].astype(str).str.strip()
    p["gold_zh"] = p["answer_zh"].astype(str).str.strip()
    p["gold_empty_en"] = p["gold_en"] == ""
    p["gold_empty_zh"] = p["gold_zh"] == ""
    p["gold_empty"] = p["gold_empty_en"] | p["gold_empty_zh"]
    p["is_list_en"] = [is_list("en", g, seps) for g in p["gold_en"]]
    p["is_list_zh"] = [is_list("zh", g, seps) for g in p["gold_zh"]]
    p["is_list_en_t1"] = [is_list("en", g, seps_t1) for g in p["gold_en"]]
    p["is_list_zh_t1"] = [is_list("zh", g, seps_t1) for g in p["gold_zh"]]
    p["is_list_agree"] = p["is_list_en"] == p["is_list_zh"]
    pol_en = [polarity("en", g, cfg) for g in p["gold_en"]]
    pol_zh = [polarity("zh", g, cfg) for g in p["gold_zh"]]
    p["pol_en"] = pd.array(pol_en, dtype="Int64")
    p["pol_zh"] = pd.array(pol_zh, dtype="Int64")
    p["binary_en"] = [x is not None for x in pol_en]
    p["binary_zh"] = [x is not None for x in pol_zh]
    p["binary_any"] = p["binary_en"] | p["binary_zh"]
    p["binary_both"] = p["binary_en"] & p["binary_zh"]
    p["closed_native"] = p["answer_type_en"] == "CLOSED"

    nb_en, nb_zh, nb_status, flag_order = [], [], [], []
    for _, r in p.iterrows():
        if r["closed_native"] and not r["binary_any"]:
            a = parse_named_options("en", r["question_en"], cfg)
            b = parse_named_options("zh", r["question_zh"], cfg)
            nb_en.append(json.dumps(a, ensure_ascii=False))
            nb_zh.append(json.dumps(b, ensure_ascii=False))
            if not a["ok"] or not b["ok"]:
                nb_status.append("parse_failed: " + "; ".join(x["reason"] for x in (a, b) if not x["ok"]))
                flag_order.append(False)
            elif set(a["concepts"]) != set(b["concepts"]):
                nb_status.append(f"named_options_differ: en {a['concepts']} zh {b['concepts']}")
                flag_order.append(False)
            else:
                nb_status.append("ok")
                flag_order.append(a["concepts"] != b["concepts"])
        else:
            nb_en.append("")
            nb_zh.append("")
            nb_status.append("")
            flag_order.append(False)
    p["nb_parse_en"] = nb_en
    p["nb_parse_zh"] = nb_zh
    p["nb_status"] = nb_status
    p["flag_order"] = flag_order

    def item_type(r):
        if r["binary_any"]:
            return "binary_closed"
        if r["closed_native"]:
            return "nonbinary_closed"
        if not r["is_list_agree"]:
            return "undetermined_is_list_mismatch"
        return "open_list" if r["is_list_en"] else "open_single"

    p["item_type"] = p.apply(item_type, axis=1)
    # is_list is undefined (NA) only where the two languages disagree; those pairs are excluded (is_list_mismatch)
    p["is_list"] = pd.array([bool(a) if ag else None for a, ag in zip(p["is_list_en"], p["is_list_agree"])],
                            dtype="boolean")
    p = framing_classes(p, cfg)
    p = question_screen(p, cfg, merged)
    # exclusion precedence (later assignments win), the order of the attrition stages: contradictory_gold <
    # question_mismatch < is_list (D11) < empty gold < answer_type_mismatch (D1)
    p["excluded_reason"] = ""
    p.loc[p["flag_contradictory_gold"], "excluded_reason"] = "contradictory_gold"
    p.loc[p["flag_question_mismatch"], "excluded_reason"] = "question_mismatch"
    p.loc[~p["is_list_agree"], "excluded_reason"] = "is_list_mismatch"
    p.loc[p["gold_empty"], "excluded_reason"] = "empty_gold"
    p.loc[~p["answer_type_agree"], "excluded_reason"] = "answer_type_mismatch"
    # flag_review_framing (D10 merge): the second review says 'same_flipped' but the framing rule finds no opposite
    # framing in a yes/no pair; kept as the same question, out of the main set, reported
    p["flagged"] = p["flag_polarity"] | p["flag_order"] | p["flag_review_framing"]
    p["clean"] = (p["excluded_reason"] == "") & ~p["flagged"]
    p["clean_closed"] = p["clean"] & p["closed_native"]
    return p


def framing_classes(p: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Yes/no pairs: polarity flip (opposite framing, opposite golds: consistent) vs contradictory golds (framing
    and gold polarity disagree, or opposite golds without opposite framing). design_v1.tex flags 'pairs with
    opposite questions'; a pair whose golds contradict each other cannot be scored in one of the languages."""
    req(cfg, "question_framing")
    out = p.copy()
    fe = [question_framing("en", q, cfg) for q in out["question_en"]]
    fz = [question_framing("zh", q, cfg) for q in out["question_zh"]]
    out["framing_en"] = pd.array(fe, dtype="Int64")
    out["framing_zh"] = pd.array(fz, dtype="Int64")
    flip, contra, why = [], [], []
    for both, pe, pz, a, b in zip(out["binary_both"], out["pol_en"], out["pol_zh"], fe, fz):
        if not both:
            flip.append(False)
            contra.append(False)
            why.append("")
            continue
        gold_differs = int(pe) != int(pz)
        if a is not None and b is not None:
            framing_differs = a != b
            flip.append(framing_differs and gold_differs)
            c = framing_differs != gold_differs
            contra.append(c)
            why.append("" if not c else ("opposite framing, same gold polarity" if framing_differs
                                         else "same framing, opposite gold polarity"))
        else:
            flip.append(False)
            contra.append(gold_differs)
            why.append(f"opposite gold polarity without opposite framing (framing en {a}, zh {b})"
                       if gold_differs else "")
    out["flag_polarity"] = flip
    out["flag_contradictory_gold"] = contra
    out["contradictory_reason"] = why
    return out


def question_screen(p: pd.DataFrame, cfg: dict, merged: dict | None = None) -> pd.DataFrame:
    """Pair-level screen for slots that hold two different questions (config question_screen): (a) the concepts
    the two questions name differ; (b) a swap: this slot's combination is not a repeated template, but its English
    question forms a repeated template with the Chinese question of another slot of the same image, or the other
    way round; (c) the bilingual review of a singleton combination says 'different'. Config version 3 (user
    decision D10): review_can_override_automatic_screen is false, so a pair with an automatic hit is excluded
    whatever the review says ("same question" needs the reviews AND no automatic hit); override_auto is then recorded
    but not honoured. With the switch true (version 2), a review verdict 'same' overrides (a) or (b) only with
    override_auto true, and otherwise the conflict raises.

    With merged (the D10 merge of the blind second review, review_merge.read_merged), (c) uses the merged decision
    instead of the first-pass verdict: different, review_disagreement and template_different exclude; a reviewed
    pair (first-pass verdict, or a pair of a template combination that the second and third reviews do not both call
    the same question) without a merged row raises;
    same_flipped_framing_disagrees sets flag_review_framing (out of the main set, not excluded)."""
    qs = req(cfg, "question_screen")
    min_t = int(req(cfg, "question_screen", "min_template_count"))
    overridable = req(cfg, "question_screen", "review_can_override_automatic_screen")
    if not isinstance(overridable, bool):
        raise ValueError(f"question_screen.review_can_override_automatic_screen must be true or false, got "
                         f"{overridable!r}")
    review = qs["review"]
    terms = screen_terms(cfg)
    out = p.copy()
    qe = [norm_en(q) for q in out["question_en"]]
    qz = [norm_zh(q) for q in out["question_zh"]]
    cnt = Counter(zip(qe, qz))
    out["question_pair_count"] = [cnt[k] for k in zip(qe, qz)]
    # version 3: the same count over the pairs of the strict images only (review_required_rule)
    cnt_s = Counter(k for k, s in zip(zip(qe, qz), out["strict_image"]) if s)
    out["question_pair_count_strict"] = [cnt_s[k] for k in zip(qe, qz)]
    frequent = {k for k, v in cnt.items() if v >= min_t}
    ce = [question_concepts("en", q, cfg, terms) for q in out["question_en"]]
    cz = [question_concepts("zh", q, cfg, terms) for q in out["question_zh"]]
    out["concepts_en"] = [json.dumps(x, ensure_ascii=False) for x in ce]
    out["concepts_zh"] = [json.dumps(x, ensure_ascii=False) for x in cz]
    out["screen_concepts_differ"] = [set(a) != set(b) for a, b in zip(ce, cz)]
    swap: dict = {}
    pos = {lbl: i for i, lbl in enumerate(out.index)}
    for _, g in out.groupby("img_name", sort=False):
        rows = [(lbl, int(ix), qe[pos[lbl]], qz[pos[lbl]]) for lbl, ix in zip(g.index, g["idx"])]
        for lbl, _, e, z in rows:
            if (e, z) in frequent:
                continue
            hits = [ix2 for lbl2, ix2, e2, z2 in rows
                    if lbl2 != lbl and ((e, z2) in frequent or (e2, z) in frequent)]
            if hits:
                swap[lbl] = hits
    out["screen_swap"] = [lbl in swap for lbl in out.index]
    out["screen_swap_with"] = [json.dumps(swap.get(lbl, [])) for lbl in out.index]
    verdict = [review.get(i, {}).get("verdict", "") for i in out["item_id"]]
    out["review_verdict"] = verdict
    out["review_note"] = [review.get(i, {}).get("note", "") for i in out["item_id"]]
    by_item = merged["by_item"] if merged is not None else {}
    tdiff = merged["template_excluded"] if merged is not None else set()
    out["review_second_verdict"] = [by_item.get(i, {}).get("second_verdict", "") for i in out["item_id"]]
    out["review_final_decision"] = [by_item.get(i, {}).get("final_decision", "") for i in out["item_id"]]
    if merged is not None:
        if overridable:
            raise ValueError("the merged second review (D10) needs review_can_override_automatic_screen false, got "
                             "true")
        bad = []
        for iid, v, fe, fz, k in zip(out["item_id"], verdict, out["framing_en"], out["framing_zh"], zip(qe, qz)):
            md = by_item.get(iid)
            if md is None:
                if v:
                    bad.append((iid, f"first-pass verdict {v!r} but no merged decision"))
                if k in tdiff:
                    bad.append((iid, "uses a template combination excluded by the reviews but has no merged row"))
                continue
            if md["first_verdict"] != v:
                bad.append((iid, f"merged first_verdict {md['first_verdict']!r} vs config review {v!r}"))
            if (md["framing_en"], md["framing_zh"]) != (framing_str(fe), framing_str(fz)):
                bad.append((iid, f"merged framing {(md['framing_en'], md['framing_zh'])} vs "
                                 f"{(framing_str(fe), framing_str(fz))}"))
            if (md["combination_en"], md["combination_zh"]) != k:
                bad.append((iid, f"merged combination {(md['combination_en'], md['combination_zh'])} vs {k}"))
            if md["final_decision"] not in DECISIONS:
                bad.append((iid, f"unknown merged decision {md['final_decision']!r}"))
        if bad:
            raise RuntimeError(f"{len(bad)} pairs disagree with the merged question review (or a reviewed "
                               f"combination has no merged decision): {bad[:10]}")
    conflicts = []
    flag, why, rframe = [], [], []
    for iid, v, cd, sw, a, b, sw_with in zip(out["item_id"], verdict, out["screen_concepts_differ"],
                                             out["screen_swap"], ce, cz, out["screen_swap_with"]):
        auto = []
        if cd:
            auto.append(f"concepts differ: en {a} zh {b}")
        if sw:
            auto.append(f"swap with slot(s) {sw_with}")
        if merged is not None:
            d = by_item.get(iid, {}).get("final_decision", "")
            if auto:
                flag.append(True)
                why.append("; ".join(auto) + (" (both reviews say same; a review does not override an automatic "
                                              "hit: D10)" if d in KEEP_DECISIONS else
                                              f" (merged review: {d})" if d else ""))
                rframe.append(False)
            elif d in EXCLUDE_DECISIONS:
                flag.append(True)
                why.append(by_item[iid]["final_reason"])
                rframe.append(False)
            else:
                flag.append(False)
                why.append("")
                rframe.append(d == "same_flipped_framing_disagrees")
            continue
        rframe.append(False)
        if v == "same" and auto and not overridable:
            flag.append(True)
            why.append("; ".join(auto) + " (review 'same' does not override an automatic hit: D10)")
        elif v == "same":
            if auto and not review[iid]["override_auto"]:
                conflicts.append((iid, auto))
            flag.append(False)
            why.append("")
        elif v == "different":
            flag.append(True)
            why.append("review: " + review[iid]["note"] + (f" (automatic: {'; '.join(auto)})" if auto else ""))
        else:
            flag.append(bool(auto))
            why.append("; ".join(auto))
    if conflicts:
        raise RuntimeError(f"{len(conflicts)} pairs reviewed 'same' are flagged by the automatic screen without "
                           f"override_auto: {conflicts[:5]}")
    out["flag_question_mismatch"] = flag
    out["question_mismatch_reason"] = why
    out["flag_review_framing"] = rframe
    return out


def check_review(pairs: pd.DataFrame, cfg: dict, merged: dict | None = None) -> dict:
    """Completeness of the bilingual review (run on the real pairs, not on synthetic test frames): every entry names
    an existing pair with the same two question texts, and every pair that is not already excluded (answer_type
    mismatch, empty gold, is_list) and whose question combination is not a repeated template WITHIN THE STRICT
    IMAGES (question_screen.review_required_rule) has an entry. With the second review merged
    (question_screen.second_review.merged true, D10) every such pair and every pair with an entry also has a merged
    decision, no merged row names a pair outside the kept images, and a template combination that the reviews exclude
    (template_different or review_disagreement) covers exactly the pairs that use it. Raises with the lists."""
    review = req(cfg, "question_screen", "review")
    min_t = int(req(cfg, "question_screen", "min_template_count"))
    merged_on = req(cfg, "question_screen", "second_review", "merged")
    if not isinstance(merged_on, bool):
        raise ValueError(f"question_screen.second_review.merged must be true or false, got {merged_on!r}")
    if merged_on and merged is None:
        raise RuntimeError("study_config.json says the second question review is merged, but no merged table was "
                           "given to the check")
    if not merged_on and merged is not None:
        raise RuntimeError("a merged question review was given, but study_config.json says it is not merged")
    by_id = pairs.set_index("item_id")
    stale = sorted(set(review) - set(by_id.index))
    if stale:
        raise RuntimeError(f"{len(stale)} review entries name no pair of the kept images: {stale[:10]}")
    changed = [i for i, e in review.items() if (e["question_en"], e["question_zh"]) !=
               (by_id.loc[i, "question_en"], by_id.loc[i, "question_zh"])]
    if changed:
        raise RuntimeError(f"{len(changed)} review entries no longer match the pair's question texts: "
                           f"{changed[:10]}")
    need = pairs_needing_review(pairs, min_t)
    missing = sorted(set(need["item_id"]) - set(review))
    if missing:
        raise RuntimeError(f"{len(missing)} pairs whose question combination is not a template of the strict images "
                           f"have no review entry in code/prep/question_pair_review.json: {missing[:20]}")
    second = None
    if merged is not None:
        by_m = merged["by_item"]
        reviewed = set(need["item_id"]) | (set(review) & set(by_id.index))
        no_dec = sorted(reviewed - set(by_m))
        if no_dec:
            raise RuntimeError(f"{len(no_dec)} reviewed pairs have no merged decision in "
                               f"question_pair_review_merged.csv (their combinations were not merged): {no_dec[:20]}")
        stale_m = sorted(set(by_m) - set(by_id.index))
        if stale_m:
            raise RuntimeError(f"{len(stale_m)} merged rows name no pair of the kept images: {stale_m[:10]}")
        keys = pd.Series(list(zip(pairs["question_en"].map(norm_en), pairs["question_zh"].map(norm_zh))),
                         index=pairs["item_id"])
        for combo in sorted(merged["template_excluded"]):
            using = set(keys.index[[k == combo for k in keys]])
            listed = {i for i, r in by_m.items() if (r["combination_en"], r["combination_zh"]) == combo}
            if using != listed:
                raise RuntimeError(f"template combination {combo} excluded by the reviews: pairs using it "
                                   f"{sorted(using)} vs merged rows {sorted(listed)}")
        dec = pairs["review_final_decision"]
        auto = pairs["screen_concepts_differ"] | pairs["screen_swap"]
        screened = pairs["answer_type_agree"] & ~pairs["gold_empty"] & pairs["is_list_agree"]
        excl_dec = dec.isin(EXCLUDE_DECISIONS)
        first_only_same = (pairs["review_verdict"] == "same") & ~auto & screened
        second = {
            "merged_rows": int(len(by_m)),
            "pairs_by_final_decision": {d: int((dec == d).sum()) for d in DECISIONS},
            "pairs_excluded_by_merged_decision_without_automatic_hit_entering_screen": {
                d: int(((dec == d) & ~auto & screened).sum()) for d in EXCLUDE_DECISIONS},
            "pairs_first_pass_same_now_excluded_by_merge": int((first_only_same & excl_dec).sum()),
            "pairs_first_pass_same_now_excluded_by_merge_ids": sorted(pairs.loc[first_only_same & excl_dec,
                                                                                "item_id"]),
            "pairs_template_different_entering_screen_without_automatic_hit": int(
                ((dec == "template_different") & ~auto & screened).sum()),
            "flag_review_framing": int(pairs["flag_review_framing"].sum()),
            "flag_review_framing_ids": sorted(pairs.loc[pairs["flag_review_framing"], "item_id"]),
            "both_reviews_same_but_automatic_hit": int((dec.isin(KEEP_DECISIONS) & auto).sum()),
            "template_combinations_judged_different": [list(c) for c in sorted(merged["template_different"])],
            "template_combinations_excluded_by_the_reviews": [list(c) for c in sorted(merged["template_excluded"])],
            "pairs_template_review_disagreement": int(sum(
                1 for r in by_m.values() if r["kind"] == "template_sample"
                and r["final_decision"] == "review_disagreement")),
        }
    sing = pairs[pairs["question_pair_count"] < min_t]
    added = req(cfg, "question_screen", "review_added_in_version")
    by_version = Counter(str(added.get(i, "")) for i in review)
    combos = need.groupby([need["question_en"].map(norm_en), need["question_zh"].map(norm_zh)]).size()
    return {"second_review_merged": second,
            "singleton_pairs_all_kept_images": int(len(sing)),
            "pairs_needing_review": int(len(need)),
            "pairs_needing_review_singletons": int((need["question_pair_count"] < min_t).sum()),
            "pairs_needing_review_repeated_only_outside_strict_images": int(
                (need["question_pair_count"] >= min_t).sum()),
            "combinations_needing_review": int(len(combos)),
            "review_entries": len(review),
            "review_entries_by_config_version_added": dict(sorted(by_version.items())),
            "review_entries_naming_a_repeated_template_now": int(sum(
                int(by_id.loc[i, "question_pair_count"]) >= min_t for i in review)),
            "review_entries_on_excluded_pairs_before_the_screen": sorted(
                i for i in review if by_id.loc[i, "excluded_reason"] in ("answer_type_mismatch", "empty_gold",
                                                                         "is_list_mismatch")),
            "reviewed_same": int(sum(e["verdict"] == "same" for e in review.values())),
            "reviewed_different": int(sum(e["verdict"] == "different" for e in review.values())),
            "overrides_of_automatic_screen": sorted(i for i, e in review.items() if e["override_auto"]),
            "reviewer": req(cfg, "question_screen", "review_reviewer"),
            "status": req(cfg, "question_screen", "review_status")}


def pairs_needing_review(pairs: pd.DataFrame, min_t: int) -> pd.DataFrame:
    """Pairs that are not excluded before the question screen (answer_type mismatch, empty gold, is_list mismatch)
    and whose question combination is not a repeated template within the strict images
    (question_pair_count_strict < min_template_count): each needs a review verdict (review_required_rule)."""
    return pairs[(pairs["question_pair_count_strict"] < min_t) & ~pairs["gold_empty"] & pairs["is_list_agree"]
                 & pairs["answer_type_agree"]]


def csv_bytes(df: pd.DataFrame) -> bytes:
    """The bytes write_csv would write for df (UTF-8, no index, '\\n' line ends): to compare a recomputed frame with
    a file on disk by sha256."""
    return df.to_csv(index=False, lineterminator="\n").encode("utf-8")


def load_merged_review(paths: Paths, cfg: dict) -> dict | None:
    """The merged question review (D10) when question_screen.second_review.merged is true, else None. The sha256 of
    the blind file, its key, the second verdicts, the third review's blind file and verdicts (template-sample
    combinations) and the merged table must equal the values pinned in the config."""
    sr = req(cfg, "question_screen", "second_review")
    on = req(cfg, "question_screen", "second_review", "merged")
    if not isinstance(on, bool):
        raise ValueError(f"question_screen.second_review.merged must be true or false, got {on!r}")
    if not on:
        return None
    files = req(cfg, "question_screen", "second_review", "files")
    pinned = req(cfg, "question_screen", "second_review", "sha256")
    want_keys = {"blind", "key", "second", "third_blind", "third", "merged"}
    if set(files) != want_keys or set(pinned) != want_keys:
        raise RuntimeError(f"second_review.files {sorted(files)} / sha256 {sorted(pinned)} must name {sorted(want_keys)}")
    bad = []
    for k in sorted(want_keys):
        f = paths.root / files[k]
        if not f.exists():
            bad.append((files[k], "missing"))
            continue
        got = sha256_file(f)
        if got != pinned[k]:
            bad.append((files[k], f"sha256 {got} != pinned {pinned[k]}"))
    if bad:
        raise RuntimeError(f"the question-review files differ from the ones pinned in study_config.json "
                           f"(question_screen.second_review): {bad}; rerun merge_question_review.py, then "
                           f"write_config.py --overwrite")
    out = read_merged(paths.root / files["merged"])
    out["files"] = files
    out["sha256"] = pinned
    out["reviewer"] = sr.get("second_reviewer", "")
    out["third_reviewer"] = sr.get("third_reviewer", "")
    return out


def blind_review_files(pairs: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """The blind file for the second, independent review (user decision D10) and its key.

    One row per reviewed combination (every combination with a pair that needs a review or holds a review entry;
    a combination's verdict applies to all its pairs) plus a seeded random sample of template combinations (see
    question_screen.blind_review). The blind file holds no verdict, no screen result and nothing that tells the two
    kinds apart; rows are in a seeded random order. Returns (blind, key, facts)."""
    br = req(cfg, "question_screen", "blind_review")
    seed = int(req(cfg, "seed"))
    min_t = int(req(cfg, "question_screen", "min_template_count"))
    review = req(cfg, "question_screen", "review")
    n_sample = int(br["template_sample_size"])
    p = pairs.copy()
    p["ke"] = p["question_en"].map(norm_en)
    p["kz"] = p["question_zh"].map(norm_zh)
    need_ids = set(pairs_needing_review(p, min_t)["item_id"]) | (set(review) & set(p["item_id"]))
    reviewed_keys = sorted({(e, z) for e, z, i in zip(p["ke"], p["kz"], p["item_id"]) if i in need_ids})
    rk = set(reviewed_keys)
    live = p[p["answer_type_agree"] & ~p["gold_empty"] & p["is_list_agree"]]
    auto = live["screen_concepts_differ"] | live["screen_swap"]
    pop_keys = sorted({(e, z) for e, z, cs, a in zip(live["ke"], live["kz"], live["question_pair_count_strict"],
                                                       auto)
                       if cs >= min_t and not a and (e, z) not in rk})
    if not pop_keys:
        raise RuntimeError("no template combination for the blind sample - the population rule or the counts are "
                           "wrong")
    # a population smaller than the sample size is taken whole (a census), and recorded as such
    n_take = min(n_sample, len(pop_keys))
    sample = item_rng(seed, "question_pairs_blind", "template_sample").sample(pop_keys, n_take)
    units = [(k, "singleton" if int((p["ke"].eq(k[0]) & p["kz"].eq(k[1])).sum()) < min_t else
              "repeated_outside_strict_images") for k in reviewed_keys] + [(k, "template_sample") for k in sample]
    by_key = {k: g for k, g in p.groupby(["ke", "kz"], sort=False)}
    rows, keys = [], []
    for (k, kind) in units:
        g = by_key[k]
        if kind == "template_sample":
            g_use = g[g["answer_type_agree"] & ~g["gold_empty"] & g["is_list_agree"]
                      & ~(g["screen_concepts_differ"] | g["screen_swap"])]
        else:
            g_use = g[g["item_id"].isin(need_ids)]
        if len(g_use) == 0:
            raise RuntimeError(f"combination {k} ({kind}) has no pair to show")
        ids = sorted(g_use["item_id"], key=lambda i: (int(g_use.set_index("item_id").loc[i, "src_row_en"]), i))
        rep = ids[0] if len(ids) == 1 else item_rng(seed, "question_pairs_blind", "representative|" + "|".join(k)) \
            .choice(ids)
        r = g_use.set_index("item_id").loc[rep]
        rows.append({"image": r["img"], "slot": int(r["idx"]), "content_type": r["content_type_en"],
                     "en_question": r["question_en"], "zh_question": r["question_zh"], "en_gold": r["gold_en"],
                     "zh_gold": r["gold_zh"]})
        keys.append({"kind": kind, "item_id": rep, "combination_en": k[0], "combination_zh": k[1],
                     "item_ids": json.dumps(ids), "n_pairs": len(ids),
                     "question_pair_count": int(r["question_pair_count"]),
                     "question_pair_count_strict": int(r["question_pair_count_strict"])})
    order = list(range(len(rows)))
    item_rng(seed, "question_pairs_blind", "order").shuffle(order)
    blind = pd.DataFrame([{"review_id": f"Q{n + 1:04d}", **rows[i]} for n, i in enumerate(order)],
                         columns=["review_id", "image", "slot", "content_type", "en_question", "zh_question",
                                  "en_gold", "zh_gold"])
    key = pd.DataFrame([{"review_id": f"Q{n + 1:04d}", **keys[i]} for n, i in enumerate(order)])
    covered = {i for ids in key["item_ids"] for i in json.loads(ids)}
    missing = sorted(need_ids - covered)
    if missing:
        raise RuntimeError(f"{len(missing)} reviewed pairs are in no blind row: {missing[:10]}")
    facts = {"rows": int(len(blind)), "by_kind": key["kind"].value_counts().to_dict(),
             "pairs_covered": int(len(covered)), "template_population": int(len(pop_keys)),
             "template_sample_size_configured": n_sample, "template_sample_taken": n_take,
             "template_sample_is_census": n_take == len(pop_keys)}
    return blind, key, facts


def pair_frames(df: pd.DataFrame, cfg: dict, merged: dict | None = None) -> dict:
    """Core of T1 without IO: positions, image decisions, outer join, reconciliation, classification. merged: the
    merged question review (D10) or None (first-pass verdicts only)."""
    df = add_positions(df)
    images = image_table(df)
    joined = outer_join(df)
    unmatched = joined[joined["_merge"] != "both"].copy()
    both = joined[joined["_merge"] == "both"].copy()

    # Reconcile: rows = 2 x pairs + unmatched; unmatched only where counts differ, |n_en - n_zh| per image.
    if 2 * len(both) + len(unmatched) != len(df):
        raise RuntimeError(f"rows do not reconcile: 2 x {len(both)} pairs + {len(unmatched)} unmatched != "
                           f"{len(df)}")
    expected_unmatched = (images["n_en"] - images["n_zh"]).abs()
    per_img_unmatched = unmatched.groupby("img_name").size()
    exp = dict(zip(images["img_name"], expected_unmatched))
    bad = {i: (int(per_img_unmatched.get(i, 0)), int(e)) for i, e in exp.items()
           if int(per_img_unmatched.get(i, 0)) != int(e)}
    if bad:
        raise RuntimeError(f"unmatched rows per image differ from |n_en - n_zh| for {len(bad)} images, e.g. "
                           f"{list(bad.items())[:5]}")
    eq_imgs = set(images.loc[images["n_en"] == images["n_zh"], "img_name"])
    if unmatched["img_name"].isin(eq_imgs).any():
        raise RuntimeError("unmatched rows found in images with equal counts - positions are wrong")

    kept_imgs = set(images.loc[images["kept"], "img_name"])
    kept_pairs = both[both["img_name"].isin(kept_imgs)].copy()
    if len(kept_imgs) == 0 or len(kept_pairs) == 0:
        raise RuntimeError(f"zero images ({len(kept_imgs)}) or pairs ({len(kept_pairs)}) passed the pairing "
                           f"rule - the rule or the key is wrong")
    expected_pairs = int(images.loc[images["kept"], "n_en"].sum())
    if len(kept_pairs) != expected_pairs:
        raise RuntimeError(f"kept images hold {expected_pairs} questions per language but {len(kept_pairs)} "
                           f"pairs were formed")
    strict = dict(zip(images["img_name"], images["strict_image"]))
    kept_pairs["strict_image"] = kept_pairs["img_name"].map(strict)
    if kept_pairs["strict_image"].isna().any():
        raise RuntimeError("strict_image could not be mapped for some kept pairs - image table and pairs differ")
    exp_at = int(images.loc[images["kept"], "answer_type_differs_at_positions"].sum())
    got_at = int((kept_pairs["answer_type_en"] != kept_pairs["answer_type_zh"]).sum())
    if exp_at != got_at:
        raise RuntimeError(f"answer_type differs at {got_at} kept pairs but the image table counts {exp_at}")

    # Guards inside kept images: content types match by construction (answer types may differ per pair since
    # version 3; those pairs are excluded in classify_pairs); modality/location must agree.
    type_bad = kept_pairs[kept_pairs["content_type_en"] != kept_pairs["content_type_zh"]]
    ml_bad = kept_pairs[(kept_pairs["modality_en"] != kept_pairs["modality_zh"]) |
                        (kept_pairs["location_en"] != kept_pairs["location_zh"])]
    pairs = classify_pairs(kept_pairs, cfg, merged)
    return {"df": df, "images": images, "merged": joined, "unmatched": unmatched, "both": both,
            "pairs": pairs, "type_bad": type_bad, "ml_bad": ml_bad}


def strict_rule_alone(both: pd.DataFrame, images: pd.DataFrame, cfg: dict, merged: dict | None = None) -> dict:
    """The counts the ORIGINAL design rule would give if it were applied alone (images with equal counts and the
    same content_type and answer_type sequences; the question templates and the swap screen computed over those
    images only). Reported beside the version-3 counts; nothing here changes pairs.csv. merged: the merged question
    review (D10), applied by item id as in the main build."""
    s_imgs = set(images.loc[images["strict_image"], "img_name"])
    sp = both[both["img_name"].isin(s_imgs)].copy()
    sp["strict_image"] = True
    p = classify_pairs(sp, cfg, merged)
    min_t = int(req(cfg, "question_screen", "min_template_count"))
    review = req(cfg, "question_screen", "review")
    need = pairs_needing_review(p, min_t)
    no_review = sorted(set(need["item_id"]) - set(review))
    return {"J": int(len(s_imgs)), "pairs_n0": int(len(p)),
            "attrition": attrition_stages(p),
            "clean_natively_closed_pairs": int(p["clean_closed"].sum()),
            "clean_pairs": int(p["clean"].sum()),
            "excluded_by_reason": {k: int(v) for k, v in
                                   p.loc[p["excluded_reason"] != "", "excluded_reason"].value_counts().items()},
            "singletons_without_review_verdict_in_this_variant": no_review,
            "note": ("the original image-level rule of design_v1.tex applied alone; the question templates and the "
                     "swap screen use only these images, so a few screen decisions can differ from the "
                     "strict_image subset of the version-3 build")}


# ============================================================================================ reporting
def attrition_stages(pairs: pd.DataFrame) -> dict:
    """Pair-level stages, in the precedence order of excluded_reason. 'closed' counts pairs whose English row is
    CLOSED; from the answer_type stage on both languages are CLOSED by construction."""
    def st(f):
        return {"all": int(len(f)), "closed": int((f["answer_type_en"] == "CLOSED").sum())}

    at = pairs[pairs["answer_type_agree"]]
    ne = at[~at["gold_empty"]]
    il = ne[ne["is_list_agree"]]
    qs = il[~il["flag_question_mismatch"]]
    cg = qs[~qs["flag_contradictory_gold"]]
    un = cg[~cg["flagged"]]
    return {"pairs_of_kept_images": st(pairs), "same_answer_type": st(at), "non_empty_golds": st(ne),
            "is_list_agreeing": st(il), "same_question_in_both_languages": st(qs),
            "no_contradictory_yes_no_gold": st(cg), "unflagged_clean": st(un)}


def attrition(both: pd.DataFrame, images: pd.DataFrame, pairs: pd.DataFrame) -> dict:
    eq_imgs = set(images.loc[(images["n_en"] == images["n_zh"]) & (images["n_en"] > 0), "img_name"])
    kept_imgs = set(images.loc[images["kept"], "img_name"])

    def two(frame, closed_col):
        return {"all": int(len(frame)), "closed": int((frame[closed_col] == "CLOSED").sum())}

    s1 = two(both, "answer_type_en")
    s1_closed_both = int(((both["answer_type_en"] == "CLOSED") & (both["answer_type_zh"] == "CLOSED")).sum())
    s2 = two(both[both["img_name"].isin(eq_imgs)], "answer_type_en")
    s3 = two(both[both["img_name"].isin(kept_imgs)], "answer_type_en")
    st = attrition_stages(pairs)
    if st["pairs_of_kept_images"]["all"] != s3["all"]:
        raise RuntimeError(f"attrition: {st['pairs_of_kept_images']['all']} classified pairs vs {s3['all']} "
                           f"position pairs in kept images")
    strict = attrition_stages(pairs[pairs["strict_image"]])
    return {
        "note": ("pairs formed by position. 'closed' counts position pairs whose English row is CLOSED; from stage "
                 "4 on both languages are CLOSED by construction. Version 3 (D1): stage 3 keeps images with equal "
                 "counts and the same content_type sequence, stage 4 drops position pairs whose answer_type "
                 "differs. Stages 7-8 were added in config version 2 (question screen, contradictory yes/no "
                 "golds). 'strict_image_subset' repeats stages 3-9 on the pairs of images that pass the original "
                 "rule (same content_type AND answer_type sequences): the sensitivity subset of this build."),
        "1_position_pairs_all_images": {**s1, "closed_both_languages": s1_closed_both},
        "2_in_images_with_equal_counts": s2,
        "3_content_type_matching_images_kept": {**s3, "images": int(len(kept_imgs))},
        "4_same_answer_type_in_both_languages": st["same_answer_type"],
        "5_non_empty_golds": st["non_empty_golds"],
        "6_is_list_agreeing": st["is_list_agreeing"],
        "7_same_question_in_both_languages": st["same_question_in_both_languages"],
        "8_no_contradictory_yes_no_gold": st["no_contradictory_yes_no_gold"],
        "9_unflagged_clean": st["unflagged_clean"],
        "strict_image_subset": {
            "images": int(images["strict_image"].sum()),
            "3_type_matching_images_kept": strict["pairs_of_kept_images"],
            "4_same_answer_type_in_both_languages": strict["same_answer_type"],
            "5_non_empty_golds": strict["non_empty_golds"],
            "6_is_list_agreeing": strict["is_list_agreeing"],
            "7_same_question_in_both_languages": strict["same_question_in_both_languages"],
            "8_no_contradictory_yes_no_gold": strict["no_contradictory_yes_no_gold"],
            "9_unflagged_clean": strict["unflagged_clean"],
        },
    }


def list_golds_table(pairs: pd.DataFrame, cfg: dict) -> dict:
    """T1 step 4: distinct list-valued golds per content_type per language, among clean OPEN list pairs."""
    from prep.common import list_elements, norm
    need = int(req(cfg, "open_items", "min_distinct_golds"))
    seps = req(cfg, "list_separators")
    pool = pairs[pairs["clean"] & ~pairs["closed_native"] & (pairs["item_type"] == "open_list")]
    table = {}
    for ct, g in pool.groupby("content_type_en"):
        n_en = g["gold_en"].map(lambda s: norm("en", s)).nunique()
        n_zh = g["gold_zh"].map(lambda s: norm("zh", s)).nunique()
        s_en = g["gold_en"].map(lambda s: list_elements("en", s, seps)).nunique()
        s_zh = g["gold_zh"].map(lambda s: list_elements("zh", s, seps)).nunique()
        # the minimum is taken over order-insensitive element sets: a reordered list is the same answer and is
        # rejected by the predicate (equal_gold_set), so it cannot serve as a distractor of its own reordering
        table[ct] = {"items": int(len(g)), "distinct_strings_en": int(n_en), "distinct_strings_zh": int(n_zh),
                     "distinct_sets_en": int(s_en), "distinct_sets_zh": int(s_zh), "min": int(min(s_en, s_zh))}
    insufficient = sorted(ct for ct, v in table.items() if v["min"] < need)
    affected = int(sum(table[ct]["items"] for ct in insufficient))
    total = int(len(pool))
    share = affected / total if total else 0.0
    verdict = (f"{len(insufficient)} content type(s) hold fewer than {need} distinct list golds in one language "
               f"({', '.join(insufficient) or 'none'}): their {affected} of {total} list items "
               f"({share:.1%}) need the substitution chain at least in part. ")
    if share > 0.25:
        verdict += ("This exceeds 25% of the list items: the list stratum is then largely built from "
                    "substituted distractors, which the paper must state.")
    else:
        verdict += "This is at most 25% of the list items."
    verdict += (" This T1 count uses distinct answers only (before the rejection predicate and the source "
                "eligibility rule); the actual number of list items built with a substituted distractor is in "
                "data/slake/derived/summary.json (answerable.list_stratum_verdict).")
    return {"list_golds_by_content_type": table, "insufficient_list_golds": insufficient,
            "list_items_affected": affected, "list_items_total": total, "verdict": verdict,
            "threshold_distinct_golds": need}


def flagged_markdown(pairs: pd.DataFrame) -> str:
    cols = ["item_id", "question_en", "gold_en", "question_zh", "gold_zh"]
    out = ["# Flagged pairs: examples", "",
           "Written by code/prep/pair_slake.py. Flagged pairs are kept out of the main set (in_main_set False) "
           "and kept as a labelled subset for the sensitivity analysis.", ""]
    live = pairs[pairs["excluded_reason"] == ""]
    pol = live[live["flag_polarity"]]
    out += [f"## Polarity flips ({len(pol)} pairs)", "",
            "The two yes/no questions are framed oppositely (healthy / abnormal) and the two golds have opposite "
            "polarity, so the answers agree. Their crossed conditions mix opposite questions.", "",
            "| item_id | question EN | gold EN | question ZH | gold ZH |", "|---|---|---|---|---|"]
    for _, r in pol.head(5).iterrows():
        out.append("| " + " | ".join(str(r[c]).replace("|", "/") for c in cols) + " |")
    order = live[live["flag_order"]]
    out += ["", f"## Option-order differences ({len(order)} pairs)", "",
            "A non-binary closed pair names the same options in a different order in the two questions.", "",
            "| item_id | question EN | gold EN | question ZH | gold ZH |", "|---|---|---|---|---|"]
    for _, r in order.head(5).iterrows():
        out.append("| " + " | ".join(str(r[c]).replace("|", "/") for c in cols) + " |")
    rf = live[live["flag_review_framing"]]
    out += ["", f"## Flipped framing not confirmed by the framing rule ({len(rf)} pairs, all listed)", "",
            "Both reviews say the same question, the second says with the opposite framing (same_flipped), but the "
            "framing rule finds no opposite framing in a yes/no pair (D10 merge). Out of the main set.", "",
            "| item_id | question EN | gold EN | question ZH | gold ZH |", "|---|---|---|---|---|"]
    for _, r in rf.iterrows():
        out.append("| " + " | ".join(str(r[c]).replace("|", "/") for c in cols) + " |")
    out += ["", "# Excluded pairs (not built, not in any analysis subset)", ""]
    qm = pairs[pairs["excluded_reason"] == "question_mismatch"]
    out += [f"## Different questions in one slot ({len(qm)} pairs, all listed)", "",
            "| item_id | question EN | gold EN | question ZH | gold ZH | reason |", "|---|---|---|---|---|---|"]
    for _, r in qm.iterrows():
        out.append("| " + " | ".join(str(r[c]).replace("|", "/") for c in cols + ["question_mismatch_reason"])
                   + " |")
    cg = pairs[pairs["excluded_reason"] == "contradictory_gold"]
    out += ["", f"## Contradictory yes/no golds ({len(cg)} pairs, all listed)", "",
            "| item_id | question EN | gold EN | question ZH | gold ZH | reason |", "|---|---|---|---|---|---|"]
    for _, r in cg.iterrows():
        out.append("| " + " | ".join(str(r[c]).replace("|", "/") for c in cols + ["contradictory_reason"]) + " |")
    out.append("")
    return "\n".join(out)


def merge_record(paths: Paths, merged_review: dict | None) -> dict | None:
    """The merge step's counts (question_review_merge_summary.json) for pair_summary.json; the summary must describe
    the merged table pinned in the config (its recorded output sha256), else it is stale and this raises."""
    if merged_review is None:
        return None
    f = paths.res_pairing / "question_review_merge_summary.json"
    if not f.exists():
        raise RuntimeError(f"{f} missing: run merge_question_review.py")
    s = load_json(f)
    rel = merged_review["files"]["merged"]
    if s.get("outputs_sha256", {}).get(rel) != merged_review["sha256"]["merged"]:
        raise RuntimeError(f"{f} describes another merged table ({s.get('outputs_sha256', {}).get(rel)}) than the one "
                           f"pinned in study_config.json ({merged_review['sha256']['merged']}); rerun the merge")
    return {"files": merged_review["files"], "sha256": merged_review["sha256"],
            "second_reviewer": merged_review["reviewer"],
            "third_reviewer": merged_review.get("third_reviewer", ""),
            "summary_file": "results/phase5/prep/pairing/question_review_merge_summary.json",
            **{k: s[k] for k in ("second_review", "final_decision_pairs", "reviewed_kinds", "template_sample",
                                 "third_review", "excluded_by_the_merge", "same_flipped",
                                 "second_same_on_polarity_flagged_pairs", "both_reviews_same_but_automatic_hit")}}


PAIR_COLS = ["item_id", "img_name", "img", "idx", "question_en", "answer_en", "question_zh", "answer_zh",
             "gold_en", "gold_zh", "content_type", "answer_type", "modality", "location", "item_type", "is_list",
             "flag_polarity", "flag_order", "clean", "clean_closed", "closed_native", "excluded_reason",
             "is_list_en", "is_list_zh", "is_list_en_t1", "is_list_zh_t1", "is_list_agree", "binary_en",
             "binary_zh", "pol_en", "pol_zh", "nb_status", "nb_parse_en", "nb_parse_zh", "src_row_en",
             "src_row_zh", "qid_en", "qid_zh", "split_en", "split_zh",
             # config version 2: question screen and yes/no framing
             "question_pair_count", "concepts_en", "concepts_zh", "screen_concepts_differ", "screen_swap",
             "screen_swap_with", "review_verdict", "review_note", "flag_question_mismatch",
             "question_mismatch_reason", "framing_en", "framing_zh", "flag_contradictory_gold",
             "contradictory_reason",
             # config version 3: pair-level answer_type check (D1) and the original image rule as a column
             "strict_image", "answer_type_zh", "answer_type_agree", "question_pair_count_strict",
             # config version 3, D10 merge: second verdict, merged decision, same_flipped not confirmed by framing
             "review_second_verdict", "review_final_decision", "flag_review_framing"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--record-gate-failures", action="store_true",
                    help="record failed gates in pair_summary.json instead of raising (development builds)")
    ap.add_argument("--project-root", default=None)
    args = ap.parse_args(argv)
    paths = Paths(args.project_root)
    cfg = load_config(paths)
    out = paths.res_pairing

    df = load_pooled(paths)
    check_total(df)
    nulls = check_null_keys(df)
    if len(nulls):
        write_csv(out / "null_key_rows.csv", nulls)
        raise RuntimeError(f"{len(nulls)} rows have a null/empty key in {KEYS}; written to null_key_rows.csv")
    check_img_names(df)
    merged_review = load_merged_review(paths, cfg)          # None until the second review is merged (D10)
    res = pair_frames(df, cfg, merged_review)
    df, images, unmatched, both, pairs = res["df"], res["images"], res["unmatched"], res["both"], res["pairs"]
    review_stats = check_review(pairs, cfg, merged_review)
    qjson_diffs = check_question_json(df, paths)
    write_csv(out / "question_json_text_diffs.csv", qjson_diffs)
    if len(res["type_bad"]):
        write_csv(out / "type_mismatches_in_kept_images.csv", res["type_bad"])
        raise RuntimeError(f"{len(res['type_bad'])} pairs in kept images disagree on content_type - the image "
                           f"rule is broken; written to type_mismatches_in_kept_images.csv")
    if len(res["ml_bad"]):
        write_csv(out / "modality_location_mismatches.csv", res["ml_bad"])
        raise RuntimeError(f"{len(res['ml_bad'])} pairs in kept images disagree on modality/location; written "
                           f"to modality_location_mismatches.csv")

    # ---- write listings
    write_csv(out / "images.csv", images)
    write_csv(out / "excluded_images.csv", images[~images["kept"]])
    um = unmatched.copy()
    um["language_present"] = um["_merge"].map({"left_only": "en_only", "right_only": "zh_only"})
    write_csv(out / "unmatched_rows.csv", um.drop(columns="_merge"))
    show = ["item_id", "img_name", "idx", "content_type_en", "answer_type_en", "question_en", "answer_en",
            "question_zh", "answer_zh"]
    atm = pairs[~pairs["answer_type_agree"]]
    write_csv(out / "answer_type_mismatches.csv",
              atm[["item_id", "img_name", "idx", "content_type_en", "question_en", "answer_en", "answer_type_en",
                   "question_zh", "answer_zh", "answer_type_zh", "excluded_reason"]])
    empty = pairs[pairs["gold_empty"]]
    write_csv(out / "empty_golds.csv", empty[show + ["excluded_reason"]])
    ilm = pairs[~pairs["is_list_agree"]]
    write_csv(out / "is_list_mismatches.csv", ilm[show + ["is_list_en", "is_list_zh", "excluded_reason"]])
    ilm_t1 = pairs[pairs["is_list_en_t1"] != pairs["is_list_zh_t1"]]
    write_csv(out / "is_list_mismatches_t1_separators.csv", ilm_t1[show + ["is_list_en_t1", "is_list_zh_t1"]])
    one_bin = pairs[pairs["binary_any"] & ~pairs["binary_both"]]
    write_csv(out / "binary_one_language.csv", one_bin[show + ["binary_en", "binary_zh"]])
    nb = pairs[pairs["nb_status"] != ""]
    write_csv(out / "nonbinary_parse.csv", nb[show + ["nb_status", "flag_order", "nb_parse_en", "nb_parse_zh"]])
    qm = pairs[pairs["flag_question_mismatch"]]
    write_csv(out / "question_mismatches.csv",
              qm[show + ["excluded_reason", "question_pair_count", "concepts_en", "concepts_zh",
                         "screen_concepts_differ", "screen_swap", "screen_swap_with", "review_verdict",
                         "review_second_verdict", "review_final_decision", "question_mismatch_reason"]])
    # D10 merge: pairs kept as the same question whose 'same_flipped' verdict the framing rule does not confirm
    write_csv(out / "review_framing_flagged.csv",
              pairs.loc[pairs["flag_review_framing"], show + ["excluded_reason", "binary_en", "binary_zh",
                                                              "framing_en", "framing_zh", "review_verdict",
                                                              "review_second_verdict", "review_final_decision"]])
    cg = pairs[pairs["flag_contradictory_gold"]]
    write_csv(out / "contradictory_golds.csv",
              cg[show + ["excluded_reason", "pol_en", "pol_zh", "framing_en", "framing_zh",
                         "contradictory_reason"]])
    min_t = int(req(cfg, "question_screen", "min_template_count"))
    rv_ids = set(pairs_needing_review(pairs, min_t)["item_id"]) | set(req(cfg, "question_screen", "review"))
    rv = pairs[pairs["item_id"].isin(rv_ids)]
    write_csv(out / "question_pair_review.csv",
              rv[show + ["excluded_reason", "question_pair_count", "question_pair_count_strict", "concepts_en",
                         "concepts_zh", "screen_concepts_differ", "screen_swap", "review_verdict", "review_note",
                         "review_second_verdict", "review_final_decision"]])
    write_text(out / "flagged_examples.md", flagged_markdown(pairs))
    # D10: the blind file for the second review (no verdicts, no screen results) and its key. Before the merge they
    # are written for the reviewer; after it they are recomputed and must equal the reviewed files byte for byte
    # (sha256 pinned in the config), and are never rewritten.
    blind, blind_key, blind_facts = blind_review_files(pairs, cfg)
    if merged_review is None:
        write_csv(out / "question_pairs_blind.csv", blind)
        write_csv(out / "question_pairs_blind_key.csv", blind_key)
    else:
        for name, frame, k in (("question_pairs_blind.csv", blind, "blind"),
                               ("question_pairs_blind_key.csv", blind_key, "key")):
            got = hashlib.sha256(csv_bytes(frame)).hexdigest()
            if got != merged_review["sha256"][k]:
                raise RuntimeError(f"the recomputed {name} (sha256 {got}) differs from the reviewed file pinned in "
                                   f"study_config.json ({merged_review['sha256'][k]}): the pairing changed after the "
                                   f"second review, so its verdicts may refer to other combinations")
        # the third review's blind file: the template-sample rows of the blind file, recomputed the same way
        tb = third_blind_frame(blind_key.astype(str), blind.astype(str))
        got = hashlib.sha256(csv_bytes(tb)).hexdigest()
        if got != merged_review["sha256"]["third_blind"]:
            raise RuntimeError(f"the recomputed question_pairs_blind_templates.csv (sha256 {got}) differs from the "
                               f"reviewed file pinned in study_config.json ({merged_review['sha256']['third_blind']})")
        blind_facts["recomputed_equals_reviewed_files"] = True
        blind_facts["third_review_rows"] = int(len(tb))

    pairs_out = pairs.rename(columns={"content_type_en": "content_type", "answer_type_en": "answer_type",
                                      "modality_en": "modality", "location_en": "location"})

    # ---- counts
    excl = images[~images["kept"]]
    by_reason = excl["exclusion_reason"].value_counts().to_dict()
    clean_closed = int(pairs["clean_closed"].sum())
    min_cc = int(req(cfg, "min_clean_closed_pairs"))
    kept_pairs_frame = pairs
    il_rule = req(cfg, "is_list_mismatch_rule")
    gates = {
        "empty_golds_in_kept_pairs": {"count": int(len(empty)),
                                      "status": GATE_PASSED if len(empty) == 0 else GATE_FAILED,
                                      "file": "results/phase5/prep/pairing/empty_golds.csv",
                                      "rule": "AGENT_BRIEF T1: an empty gold is a data defect; list and raise",
                                      "note": "counted over every position pair of the kept images, including the "
                                              "pairs that the answer_type check excludes (version 3)"},
        "is_list_agreement": {"count": int(len(ilm)),
                              "status": (GATE_PASSED if len(ilm) == 0 else
                                         "recorded_pairs_excluded (user decision D11, not a stop)"),
                              "file": "results/phase5/prep/pairing/is_list_mismatches.csv",
                              "rule": il_rule["rule"],
                              "decision": il_rule["decision"],
                              "count_over_all_pairs_of_kept_images": int(len(ilm)),
                              "excluded_with_reason_is_list_mismatch": int(
                                  (pairs["excluded_reason"] == "is_list_mismatch").sum()),
                              "excluded_earlier_with_another_reason": pairs.loc[
                                  ~pairs["is_list_agree"] & (pairs["excluded_reason"] != "is_list_mismatch"),
                                  "excluded_reason"].value_counts().to_dict(),
                              "count_with_t1_separators": int(len(ilm_t1)),
                              "of_which_also_question_mismatch": int(ilm["flag_question_mismatch"].sum()),
                              "note": "counted over all pairs of the kept images before the question screen"},
        "min_clean_closed_pairs": {"count": clean_closed, "threshold": min_cc,
                                   "status": GATE_PASSED if clean_closed >= min_cc else GATE_FAILED,
                                   "rule": "design_v1.tex: the study stops if fewer than 500 clean natively "
                                           "closed pairs remain",
                                   "count_strict_image_subset": int(pairs.loc[pairs["strict_image"],
                                                                              "clean_closed"].sum()),
                                   "count_buildable_note": ("clean natively closed pairs built into main-set items "
                                                            "(answer_type CLOSED); counted by build_items.py after the "
                                                            "items are built and written into the gate entry of "
                                                            "data/slake/derived/summary.json"),
                                   "note": "counted on the version-3 pairing (D1); the strict_image subset count "
                                           "is reported beside it and is not a gate"},
    }
    # gate-acceptance contract (D12, code/prep/common.py): a failed gate keeps status 'failed' and its values, and
    # gains accepted_by if a confirmed user decision accepts exactly these values; the build is normal only if every
    # failed gate is accepted
    failed, accepted, not_accepted = evaluate_failed_gates(gates, cfg)
    if gates["min_clean_closed_pairs"].get("accepted_by"):
        at = gates["min_clean_closed_pairs"]["acceptance"]
        dec = [d for d in cfg["user_decisions"] if d["id"] == at["id"]][0]
        gates["min_clean_closed_pairs"]["count_buildable_at_decision"] = \
            dec["values"]["gate_values_at_decision"].get("count_buildable")
    gates = {g: ordered_gate_entry(e) for g, e in gates.items()}
    type_counts = pairs[pairs["excluded_reason"] == ""]["item_type"].value_counts().to_dict()
    summary = {
        "inputs": {"splits": {s: int((df["split"] == s).sum()) for s in SPLITS}, "rows_pooled": int(len(df)),
                   "rows_en": int((df["q_lang"] == "en").sum()), "rows_zh": int((df["q_lang"] == "zh").sum()),
                   "sha256_config": sha256_file(paths.config)},
        "images": {
            "pairing_rule": req(cfg, "pairing_rule", "rule"),
            "pooled": int(len(images)),
            "in_both_languages": int(((images["n_en"] > 0) & (images["n_zh"] > 0)).sum()),
            "one_language_only": images.loc[(images["n_en"] == 0) | (images["n_zh"] == 0), "img"].tolist(),
            "equal_counts": int((images["n_en"] == images["n_zh"]).sum()),
            "unequal_counts": int((images["n_en"] != images["n_zh"]).sum()),
            "kept_J": int(images["kept"].sum()),
            "excluded": int((~images["kept"]).sum()),
            "excluded_by_reason": {k: int(v) for k, v in by_reason.items()},
            "equal_count_images_content_type_match": int(images["ct_seq_match"].eq(True).sum()),
            "equal_count_images_answer_type_match": int(images["at_seq_match"].eq(True).sum()),
            "kept_by_modality": images[images["kept"]]["modality"].value_counts().to_dict(),
            "strict_rule_J": int(images["strict_image"].sum()),
            "strict_rule_excluded_by_reason": images.loc[~images["strict_image"], "strict_rule_exclusion_reason"]
            .value_counts().to_dict(),
            "kept_images_with_an_answer_type_mismatch": int((images["kept"] & ~images["strict_image"]).sum()),
            "strict_rule_kept_by_modality": images[images["strict_image"]]["modality"].value_counts().to_dict(),
        },
        "rows": {
            "position_pairs_all_images": int(len(both)),
            "unmatched_rows": int(len(unmatched)),
            "unmatched_en_only": int((unmatched["_merge"] == "left_only").sum()),
            "unmatched_zh_only": int((unmatched["_merge"] == "right_only").sum()),
            "reconciliation": f"2 x {len(both)} + {len(unmatched)} = {2 * len(both) + len(unmatched)} = "
                              f"{len(df)} rows",
            "pairs_in_excluded_images": int(len(both) - len(kept_pairs_frame)),
            "pairs_in_kept_images_n0": int(len(kept_pairs_frame)),
            "question_json_text_diffs_all_images": int(len(qjson_diffs)),
        },
        "attrition": attrition(both, images, pairs),
        "strict_rule_alone": strict_rule_alone(both, images, cfg, merged_review),
        "pairs_kept_images": {
            "answer_type_mismatches": int(len(atm)),
            "answer_type_mismatches_by_direction": atm.apply(
                lambda r: f"en {r['answer_type_en']} / zh {r['answer_type_zh']}", axis=1).value_counts().to_dict()
            if len(atm) else {},
            "answer_type_mismatches_by_content_type": atm["content_type_en"].value_counts().to_dict(),
            "pairs_in_strict_images": int(pairs["strict_image"].sum()),
            "empty_golds": int(len(empty)),
            "is_list_mismatches": int(len(ilm)),
            "is_list_mismatches_with_t1_separators": int(len(ilm_t1)),
            "excluded_pairs": int((pairs["excluded_reason"] != "").sum()),
            "by_item_type_after_exclusions": {k: int(v) for k, v in type_counts.items()},
            "list_valued_after_exclusions": int(((pairs["excluded_reason"] == "") & pairs["is_list_agree"]
                                                 & pairs["is_list_en"]).sum()),
            "excluded_by_reason": {k: int(v) for k, v in
                                   pairs.loc[pairs["excluded_reason"] != "", "excluded_reason"]
                                   .value_counts().to_dict().items()},
            "question_mismatch_flagged_all_pairs": int(pairs["flag_question_mismatch"].sum()),
            "question_mismatch_by_source": {
                "automatic_concepts_differ": int(pairs["screen_concepts_differ"].sum()),
                "automatic_swap": int(pairs["screen_swap"].sum()),
                "review_different": int((pairs["review_verdict"] == "different").sum()),
                "review_same_with_automatic_hit": int(((pairs["review_verdict"] == "same") &
                                                       (pairs["screen_concepts_differ"] | pairs["screen_swap"]))
                                                      .sum()),
                "review_same_with_automatic_hit_ids": sorted(pairs.loc[
                    (pairs["review_verdict"] == "same") & (pairs["screen_concepts_differ"] | pairs["screen_swap"]),
                    "item_id"]),
                "review_can_override_automatic_screen": req(cfg, "question_screen",
                                                            "review_can_override_automatic_screen"),
                "merged_review_used": merged_review is not None,
                "merged_decision_excluding_without_automatic_hit": {
                    d: int(((pairs["review_final_decision"] == d) &
                            ~(pairs["screen_concepts_differ"] | pairs["screen_swap"])).sum())
                    for d in EXCLUDE_DECISIONS},
                "note": ("review_different counts first-pass 'different' verdicts; with the merged review the "
                         "exclusion follows review_final_decision (merged_decision_excluding_without_automatic_hit)"),
            },
            "question_review": review_stats,
            "contradictory_gold_flagged_all_pairs": int(pairs["flag_contradictory_gold"].sum()),
            "contradictory_gold_by_reason": pairs.loc[pairs["flag_contradictory_gold"], "contradictory_reason"]
            .map(lambda s: s.split(" (")[0]).value_counts().to_dict(),
            "note_flags": ("flag counts below are over pairs that were not excluded (the analysis subsets); "
                           "excluded pairs are never built"),
            "flag_polarity": int((pairs["flag_polarity"] & (pairs["excluded_reason"] == "")).sum()),
            "flag_order": int((pairs["flag_order"] & (pairs["excluded_reason"] == "")).sum()),
            "flag_review_framing": int((pairs["flag_review_framing"] & (pairs["excluded_reason"] == "")).sum()),
            "flagged_total": int((pairs["flagged"] & (pairs["excluded_reason"] == "")).sum()),
            "binary_one_language_only": int(len(one_bin)),
            "binary_with_open_answer_type": int((pairs["binary_any"] & ~pairs["closed_native"]).sum()),
            "nonbinary_parse_status": pairs.loc[pairs["nb_status"] != "", "nb_status"].map(
                lambda s: s.split(":")[0]).value_counts().to_dict(),
            "clean_pairs": int(pairs["clean"].sum()),
            "clean_natively_closed_pairs": clean_closed,
            "clean_by_item_type": pairs[pairs["clean"]]["item_type"].value_counts().to_dict(),
            "J_images_with_a_clean_pair": int(pairs.loc[pairs["clean"], "img_name"].nunique()),
            "strict_image_subset": {
                "clean_pairs": int((pairs["clean"] & pairs["strict_image"]).sum()),
                "clean_natively_closed_pairs": int((pairs["clean_closed"] & pairs["strict_image"]).sum()),
                "J_images_with_a_clean_pair": int(pairs.loc[pairs["clean"] & pairs["strict_image"], "img_name"]
                                                  .nunique()),
                "excluded_by_reason": {k: int(v) for k, v in pairs.loc[
                    (pairs["excluded_reason"] != "") & pairs["strict_image"], "excluded_reason"]
                    .value_counts().items()},
            },
        },
        "t1_list_golds": list_golds_table(pairs, cfg),
        "gates": gates,
        "gates_failed": failed,
        "gates_failed_accepted": accepted,
        "gates_failed_not_accepted": sorted(not_accepted),
        "build_kind": "development" if not_accepted else "normal",
        "gate_acceptance_rule": req(cfg, "gate_acceptance", "rule"),
        "gate_failures_recorded_not_raised": bool(not_accepted) and args.record_gate_failures,
        "null_scan": {"pairs.csv": null_scan(pairs_out[PAIR_COLS])},
        "question_review_status": MERGED_STATUS if merged_review is not None else PENDING_STATUS,
        "question_review_status_note": req(cfg, "question_screen", "review_status"),
        "question_review_reviewer": req(cfg, "question_screen", "review_reviewer"),
        "blind_review_files": {"blind": "results/phase5/prep/pairing/question_pairs_blind.csv",
                               "key": "results/phase5/prep/pairing/question_pairs_blind_key.csv", **blind_facts},
        "second_review_merge": merge_record(paths, merged_review),
        "not_done_here": ["tokenizer check of AGENT_BRIEF T1 step 7 (per model; kaggle module)"] +
                         ([] if merged_review is not None else
                          ["merge of the blind second question review (D10; merge_question_review.py)"]),
    }
    # pairs.csv is written (temp file, then rename) only when every failed gate is accepted by a confirmed user decision
    # (gate-acceptance contract, D12) or failures are recorded on purpose (AGENT_BRIEF T1: a failed gate stops without
    # writing pairs.csv). pair_summary.json records whether this run wrote it and its sha256; build_items.py refuses a
    # pairs.csv that this record does not vouch for.
    target = paths.derived / "pairs.csv"
    tmp = paths.derived / "pairs.csv.tmp"
    write_ok = not not_accepted or args.record_gate_failures
    if write_ok:
        write_csv(tmp, pairs_out[PAIR_COLS])
        os.replace(tmp, target)
        summary["pairs_csv"] = {"written_by_this_run": True, "path": "data/slake/derived/pairs.csv",
                                "sha256": sha256_file(target)}
    else:
        if tmp.exists():
            tmp.unlink()
        summary["pairs_csv"] = {"written_by_this_run": False, "path": "data/slake/derived/pairs.csv",
                                "sha256": None,
                                "note": "gates failed without an accepting decision and --record-gate-failures was "
                                        "not given; any pairs.csv on disk is from an earlier run and build_items.py "
                                        "refuses it"}
    write_json(out / "pair_summary.json", summary)
    log(json.dumps({k: summary[k] for k in ("images", "rows", "attrition", "pairs_kept_images", "gates_failed",
                                            "gates_failed_accepted", "gates_failed_not_accepted", "build_kind")},
                   ensure_ascii=False, indent=1))

    def gate_msg(keys):
        return "; ".join(f"{k}: {gates[k]['count']}" + (f" < {gates[k]['threshold']}" if "threshold" in gates[k]
                                                         else "") for k in keys)
    if accepted:
        log("=" * 100)
        log(f"GATES FAILED and ACCEPTED (status stays 'failed', recorded in pair_summary.json): {gate_msg(accepted)}; "
            f"accepted_by {accepted} under the gate-acceptance contract")
        log("=" * 100)
    if not_accepted:
        msg = gate_msg(not_accepted)
        if not args.record_gate_failures:
            raise RuntimeError(f"GATES FAILED without an accepting decision ({msg}; {not_accepted}). Every listing is "
                               f"written under {out}; pairs.csv was NOT written. Rerun with --record-gate-failures "
                               f"only for a development build; the failure is then recorded in pair_summary.json and "
                               f"carried into every item output.")
        log("=" * 100)
        log(f"GATES FAILED, recorded (not raised) because --record-gate-failures was given: {msg}")
        log("=" * 100)
    return 0


if __name__ == "__main__":
    sys.exit(main())
