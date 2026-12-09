"""User decision D10 (2026-11-09, before any model output): merge the blind second question review with the
first-pass verdicts. Pure logic (no file paths, no import of pair_slake.py): merge_reviews() builds the merged table,
read_merged() checks and loads it for pair_slake.py.

Inputs
  key      results/phase5/prep/pairing/question_pairs_blind_key.csv  (review_id -> kind, combination, item_ids)
  blind    results/phase5/prep/pairing/question_pairs_blind.csv      (what the second reviewer saw)
  second   results/phase5/prep/pairing/question_pair_review_second.csv (review_id, verdict, reason)
  first    the first-pass entries (code/prep/question_pair_review.json; item_id -> verdict, note)
  third    results/phase5/prep/pairing/question_pair_review_third.csv  (review_id, verdict, reason: the template-sample
           combinations only, reviewed blind from question_pairs_blind_templates.csv = third_blind_frame())
  pairs    every pair of the kept images, classified WITHOUT the second review (pair_slake.pair_frames)

Rule (D10). A reviewed combination (kind singleton or repeated_outside_strict_images): a pair counts as the same
question only if its first-pass verdict is 'same' AND the second verdict of its combination is 'same' or
'same_flipped'; both 'different' -> different; one same and one different -> review_disagreement. A template-sample
combination (accepted by the repetition rule, never given a first-pass verdict) has two blind reviews of the
combination: the second review and a third, blind review by another independent agent (question_pairs_blind_
templates.csv -> question_pair_review_third.csv; added 2026-11-09 before any model output so that every 'same
question' rests on two model reviews, as D10 says). Both 'same' or 'same_flipped' -> same question; both
'different' -> template_different; one same and one different -> review_disagreement; in both exclusion cases EVERY
pair of the kept images using that combination is excluded (also pairs that were not shown in the blind file). A
'same_flipped' verdict (the same question asked with the opposite framing; for a template, from either review) must
agree with the framing rule: the pair is yes/no in both languages and the two questions carry opposite framing terms
(question_framing), so the framing rule sets flag_polarity or contradictory_gold; otherwise the pair is reported and
kept out of the main set (same_flipped_framing_disagrees -> pair_slake flag_review_framing). An automatic screen hit
still excludes a pair whatever the reviews say (pair_slake.question_screen)."""
from __future__ import annotations

import json
from collections import Counter

import pandas as pd

SECOND_VERDICTS = ("same", "same_flipped", "different")
SAME_VERDICTS = ("same", "same_flipped")
REVIEWED_KINDS = ("singleton", "repeated_outside_strict_images")
TEMPLATE_KIND = "template_sample"
KINDS = REVIEWED_KINDS + (TEMPLATE_KIND,)
# final decisions: kept as the same question / excluded as question_mismatch
KEEP_DECISIONS = ("same", "same_flipped", "same_flipped_framing_disagrees")
EXCLUDE_DECISIONS = ("different", "review_disagreement", "template_different")
DECISIONS = KEEP_DECISIONS + EXCLUDE_DECISIONS
MERGED_COLS = ["review_id", "kind", "combination_en", "combination_zh", "item_id", "listed_in_blind_key",
               "first_verdict", "first_note", "second_verdict", "second_reason", "third_verdict", "third_reason",
               "binary_both", "framing_en", "framing_zh", "flip_framing_check", "final_decision",
               "final_same_question", "excludes_pair", "final_reason"]
KEY_COLS = ["review_id", "kind", "item_id", "combination_en", "combination_zh", "item_ids", "n_pairs",
            "question_pair_count", "question_pair_count_strict"]
BLIND_COLS = ["review_id", "image", "slot", "content_type", "en_question", "zh_question", "en_gold", "zh_gold"]
SECOND_COLS = ["review_id", "verdict", "reason"]
PAIR_NEEDS = ["item_id", "img", "idx", "question_en", "question_zh", "gold_en", "gold_zh", "binary_both",
              "framing_en", "framing_zh", "flag_polarity", "flag_contradictory_gold", "screen_concepts_differ",
              "screen_swap", "excluded_reason", "item_type", "closed_native", "clean", "clean_closed", "strict_image"]


def framing_str(v) -> str:
    """framing value as written in the merged table: '1', '-1' or '' (no framing / mixed)."""
    if v is None or pd.isna(v):
        return ""
    i = int(v)
    if i not in (1, -1):
        raise ValueError(f"framing value {v!r} is not 1, -1 or empty")
    return str(i)


def flip_agrees(binary_both: bool, framing_en, framing_zh) -> bool:
    """'same_flipped' agrees with the framing rule when the pair is yes/no in both languages and the two questions
    carry opposite framing terms: the rule then flags the pair (flag_polarity, or contradictory_gold when the golds
    do not flip) and keeps it out of the main set."""
    fe, fz = framing_str(framing_en), framing_str(framing_zh)
    return bool(binary_both) and fe != "" and fz != "" and fe != fz


def decide(kind: str, first: str, second: str, flip_ok: bool, third: str = "") -> str:
    """Final decision for one pair (rule in the module docstring). Raises on a state the rule does not cover."""
    if kind not in KINDS:
        raise ValueError(f"unknown blind-key kind {kind!r}")
    if second not in SECOND_VERDICTS:
        raise ValueError(f"unknown second verdict {second!r}")
    if kind == TEMPLATE_KIND:
        if first:
            raise ValueError(f"a template-sample pair has a first-pass verdict {first!r}; template combinations "
                             f"were accepted without a first-pass review")
        if third not in SECOND_VERDICTS:
            raise ValueError(f"a template-sample pair needs the third (blind) verdict of its combination, got "
                             f"{third!r}")
        s2, s3 = second in SAME_VERDICTS, third in SAME_VERDICTS
        if not s2 and not s3:
            return "template_different"
        if s2 != s3:
            return "review_disagreement"
        if "same_flipped" in (second, third):
            return "same_flipped" if flip_ok else "same_flipped_framing_disagrees"
        return "same"
    if third:
        raise ValueError(f"a reviewed pair ({kind}) has a third verdict {third!r}; the third review covers the "
                         f"template-sample combinations only")
    if first not in ("same", "different"):
        raise ValueError(f"a reviewed pair ({kind}) has first-pass verdict {first!r}, not same/different")
    if first == "same" and second in ("same", "same_flipped"):
        if second == "same":
            return "same"
        return "same_flipped" if flip_ok else "same_flipped_framing_disagrees"
    if first == "different" and second == "different":
        return "different"
    return "review_disagreement"


def _reason(decision: str, first: str, first_note: str, second: str, second_reason: str, listed: bool,
            kind: str = "", third: str = "", third_reason: str = "") -> str:
    if kind == TEMPLATE_KIND:
        f = f"template combination, third blind review '{third}' ({third_reason})"
    else:
        f = f"first pass '{first}' ({first_note})" if first else "no first-pass verdict (template combination)"
    s = f"second review '{second}' ({second_reason})"
    not_shown = "" if listed else " (this pair was not shown in the blind file)"
    if decision == "template_different":
        return f"template_different: {s}; {f}; every pair using this combination is excluded{not_shown}"
    if decision == "review_disagreement" and kind == TEMPLATE_KIND:
        return f"review_disagreement: {s}; {f}; every pair using this combination is excluded{not_shown}"
    if decision == "same_flipped_framing_disagrees":
        return (f"same question per both reviews, but a review says the framing is flipped and the framing "
                f"rule finds no opposite framing in a yes/no pair: reported, out of the main set; {f}; {s}")
    return f"{decision}: {f}; {s}"


def third_blind_frame(key: pd.DataFrame, blind: pd.DataFrame) -> pd.DataFrame:
    """The blind file of the third review: the rows of question_pairs_blind.csv whose combination is a template
    sample (no first-pass review), in the same columns and order. It shows no verdict, no kind and no key."""
    if list(blind.columns) != BLIND_COLS or list(key["review_id"]) != list(blind["review_id"]):
        raise ValueError(f"blind file columns {list(blind.columns)} (want {BLIND_COLS}) or its review ids differ "
                         f"from the key")
    ids = set(key.loc[key["kind"] == TEMPLATE_KIND, "review_id"])
    if not ids:
        raise ValueError("the key has no template-sample combination")
    return blind[blind["review_id"].isin(ids)].reset_index(drop=True)[BLIND_COLS]


def check_third(key: pd.DataFrame, third: pd.DataFrame) -> None:
    """The third verdicts: columns, one row per template-sample combination of the key and nothing else, verdicts
    on the D10 scale, every row with a reason. Raises with the actual values."""
    if list(third.columns) != SECOND_COLS:
        raise ValueError(f"third review columns {list(third.columns)} != {SECOND_COLS}")
    if third["review_id"].duplicated().any():
        raise ValueError(f"third review repeats review ids: "
                         f"{third.loc[third['review_id'].duplicated(), 'review_id'].tolist()[:10]}")
    want = set(key.loc[key["kind"] == TEMPLATE_KIND, "review_id"])
    got = set(third["review_id"])
    if got != want:
        raise ValueError(f"third review ids differ from the template-sample combinations of the key: missing "
                         f"{sorted(want - got)[:10]}, not template samples {sorted(got - want)[:10]}")
    bad_v = third[~third["verdict"].isin(SECOND_VERDICTS)]
    if len(bad_v):
        raise ValueError(f"{len(bad_v)} third verdicts outside {SECOND_VERDICTS}: "
                         f"{bad_v[['review_id', 'verdict']].head(10).to_dict('records')}")
    no_reason = third[third["reason"].str.strip() == ""]
    if len(no_reason):
        raise ValueError(f"{len(no_reason)} third verdicts without a reason: {no_reason['review_id'].tolist()[:10]}")


def check_inputs(key: pd.DataFrame, blind: pd.DataFrame, second: pd.DataFrame) -> None:
    """Shapes and ids of the three blind-review files; raises with the actual values."""
    for name, df, cols in (("key", key, KEY_COLS), ("blind", blind, BLIND_COLS), ("second", second, SECOND_COLS)):
        if list(df.columns) != cols:
            raise ValueError(f"{name} file columns {list(df.columns)} != {cols}")
        if len(df) == 0:
            raise ValueError(f"{name} file is empty")
        if df["review_id"].duplicated().any():
            raise ValueError(f"{name} file repeats review ids: "
                             f"{df.loc[df['review_id'].duplicated(), 'review_id'].tolist()[:10]}")
    ids = {n: set(df["review_id"]) for n, df in (("key", key), ("blind", blind), ("second", second))}
    if not ids["key"] == ids["blind"] == ids["second"]:
        raise ValueError(f"review ids differ: key only {sorted(ids['key'] - ids['second'])[:10]}, second only "
                         f"{sorted(ids['second'] - ids['key'])[:10]}, blind vs key "
                         f"{sorted(ids['blind'] ^ ids['key'])[:10]}")
    if list(blind["review_id"]) != list(key["review_id"]):
        raise ValueError("blind file and key list the review ids in different orders")
    bad_v = second[~second["verdict"].isin(SECOND_VERDICTS)]
    if len(bad_v):
        raise ValueError(f"{len(bad_v)} second verdicts outside {SECOND_VERDICTS}: "
                         f"{bad_v[['review_id', 'verdict']].head(10).to_dict('records')}")
    no_reason = second[second["reason"].str.strip() == ""]
    if len(no_reason):
        raise ValueError(f"{len(no_reason)} second verdicts without a reason: {no_reason['review_id'].tolist()[:10]}")
    bad_k = key[~key["kind"].isin(KINDS)]
    if len(bad_k):
        raise ValueError(f"key kinds outside {KINDS}: {bad_k[['review_id', 'kind']].head(10).to_dict('records')}")


def merge_reviews(key: pd.DataFrame, blind: pd.DataFrame, second: pd.DataFrame, first: dict,
                  pairs: pd.DataFrame, norm_en, norm_zh, third: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """One row per pair whose question combination was in the blind file (plus every other pair using a template
    combination that the reviews exclude). third: the third, blind verdicts on the template-sample combinations.
    Returns (merged table in MERGED_COLS, facts). norm_en/norm_zh are the comparison forms pair_slake uses for
    combinations (prep.common)."""
    check_inputs(key, blind, second)
    check_third(key, third)
    thr = third.set_index("review_id")
    miss = [c for c in PAIR_NEEDS if c not in pairs.columns]
    if miss:
        raise ValueError(f"pairs frame lacks {miss}")
    if pairs["item_id"].duplicated().any():
        raise ValueError("pairs frame repeats item ids")
    P = pairs.set_index("item_id")
    ke = {i: norm_en(q) for i, q in zip(pairs["item_id"], pairs["question_en"])}
    kz = {i: norm_zh(q) for i, q in zip(pairs["item_id"], pairs["question_zh"])}
    by_combo: dict = {}
    for i in pairs["item_id"]:
        by_combo.setdefault((ke[i], kz[i]), []).append(i)
    sec = second.set_index("review_id")
    bl = blind.set_index("review_id")

    rows, problems, seen = [], [], {}
    for _, k in key.iterrows():
        rid, kind = k["review_id"], k["kind"]
        combo = (k["combination_en"], k["combination_zh"])
        ids = json.loads(k["item_ids"])
        if not ids or len(ids) != int(k["n_pairs"]) or len(set(ids)) != len(ids):
            problems.append((rid, f"item_ids {ids} vs n_pairs {k['n_pairs']}"))
            continue
        if k["item_id"] not in ids:
            problems.append((rid, f"representative {k['item_id']} not among item_ids"))
        b = bl.loc[rid]
        if k["item_id"] in P.index:
            r = P.loc[k["item_id"]]
            shown = (f"slake_{b['image']}_{b['slot']}", b["en_question"], b["zh_question"], b["en_gold"], b["zh_gold"])
            want = (k["item_id"], r["question_en"], r["question_zh"], r["gold_en"], r["gold_zh"])
            if shown != want:
                problems.append((rid, f"blind row shows {shown} but its key pair is {want}"))
        sv, sr = sec.loc[rid, "verdict"], sec.loc[rid, "reason"]
        tv, tr = (thr.loc[rid, "verdict"], thr.loc[rid, "reason"]) if kind == TEMPLATE_KIND else ("", "")
        ids_all = list(ids)
        # a template combination that the two reviews do not both call the same question: every pair using it
        if kind == TEMPLATE_KIND and not (sv in SAME_VERDICTS and tv in SAME_VERDICTS):
            ids_all += [i for i in sorted(by_combo.get(combo, [])) if i not in set(ids)]
        for i in ids_all:
            if i not in P.index:
                problems.append((rid, f"{i} is not a pair of the kept images"))
                continue
            if (ke[i], kz[i]) != combo:
                problems.append((rid, f"{i} has combination {(ke[i], kz[i])}, key says {combo}"))
                continue
            if i in seen:
                problems.append((rid, f"{i} appears under {seen[i]} and {rid}"))
                continue
            seen[i] = rid
            r = P.loc[i]
            e = first.get(i)
            fv, fn = (e["verdict"], e["note"]) if e else ("", "")
            ok = flip_agrees(r["binary_both"], r["framing_en"], r["framing_zh"])
            try:
                d = decide(kind, fv, sv, ok, tv)
            except ValueError as err:
                problems.append((rid, f"{i}: {err}"))
                continue
            listed = i in set(ids)
            flipped = "same_flipped" in (sv, tv)
            rows.append({"review_id": rid, "kind": kind, "combination_en": combo[0], "combination_zh": combo[1],
                         "item_id": i, "listed_in_blind_key": listed, "first_verdict": fv, "first_note": fn,
                         "second_verdict": sv, "second_reason": sr, "third_verdict": tv, "third_reason": tr,
                         "binary_both": bool(r["binary_both"]),
                         "framing_en": framing_str(r["framing_en"]), "framing_zh": framing_str(r["framing_zh"]),
                         "flip_framing_check": ("" if not flipped else "agrees" if ok else "disagrees"),
                         "final_decision": d, "final_same_question": d in KEEP_DECISIONS,
                         "excludes_pair": d in EXCLUDE_DECISIONS,
                         "final_reason": _reason(d, fv, fn, sv, sr, listed, kind, tv, tr)})
    # every first-pass verdict on a kept pair must be covered by a reviewed combination
    uncovered = sorted(i for i in first if i in P.index and i not in seen)
    if uncovered:
        problems.append(("(first pass)", f"{len(uncovered)} first-pass verdicts are in no blind row: {uncovered[:10]}"))
    stale = sorted(i for i in first if i not in P.index)
    if stale:
        problems.append(("(first pass)", f"{len(stale)} first-pass verdicts name no pair of the kept images: "
                                         f"{stale[:10]}"))
    if problems:
        raise RuntimeError(f"{len(problems)} problems while merging the reviews, e.g. {problems[:10]}")
    merged = pd.DataFrame(rows, columns=MERGED_COLS)
    return merged, merge_facts(key, second, merged, P, third)


def third_facts(key: pd.DataFrame, second: pd.DataFrame, third: pd.DataFrame, merged: pd.DataFrame,
                P: pd.DataFrame) -> dict:
    """Counts of the third review of the template-sample combinations: verdicts, agreement with the second review
    (combinations), combinations and pairs each final decision covers, clean pairs before the merge."""
    t = key[key["kind"] == TEMPLATE_KIND][["review_id"]].merge(second, on="review_id").merge(
        third, on="review_id", suffixes=("_second", "_third"))
    s_same, t_same = t["verdict_second"].isin(SAME_VERDICTS), t["verdict_third"].isin(SAME_VERDICTS)
    tm = merged[merged["kind"] == TEMPLATE_KIND]
    clean_before = tm["item_id"].map(lambda i: P.loc[i, "excluded_reason"] == "" and bool(P.loc[i, "clean"]))
    closed_before = tm["item_id"].map(lambda i: bool(P.loc[i, "clean_closed"]))
    return {
        "rows": int(len(third)),
        "verdicts": {v: int((third["verdict"] == v).sum()) for v in SECOND_VERDICTS},
        "second_by_third_combinations": {s: {v: int(((t["verdict_second"] == s) & (t["verdict_third"] == v)).sum())
                                             for v in SECOND_VERDICTS} for s in SECOND_VERDICTS},
        "combinations_both_same_question": int((s_same & t_same).sum()),
        "combinations_both_different": int((~s_same & ~t_same).sum()),
        "combinations_disagreeing": int((s_same != t_same).sum()),
        "combinations_disagreeing_ids": sorted(t.loc[s_same != t_same, "review_id"]),
        "combinations_same_vs_same_flipped": int((s_same & t_same & (t["verdict_second"] != t["verdict_third"])).sum()),
        "pairs_of_template_combinations_in_merged_table": int(len(tm)),
        "pairs_listed_in_blind_key": int(tm["listed_in_blind_key"].sum()),
        "pairs_by_final_decision": {d: int((tm["final_decision"] == d).sum()) for d in DECISIONS},
        "clean_pairs_before_merge": int(clean_before.sum()),
        "clean_natively_closed_pairs_before_merge": int(closed_before.sum()),
        "clean_pairs_before_merge_now_excluded": int((clean_before & tm["excludes_pair"]).sum()),
        "clean_natively_closed_pairs_before_merge_now_excluded": int((closed_before & tm["excludes_pair"]).sum()),
    }


def merge_facts(key: pd.DataFrame, second: pd.DataFrame, merged: pd.DataFrame, P: pd.DataFrame,
                third: pd.DataFrame) -> dict:
    """Counts for the report: the second review, agreement with the first pass, disagreements, combinations and
    pairs excluded by the merge, the same_flipped framing check. 'kept by the first pass' means the build without the
    second review did not exclude the pair (excluded_reason empty: clean or flagged)."""
    ks = key.merge(second, on="review_id")
    rev = merged[merged["kind"].isin(REVIEWED_KINDS)]
    cross = pd.crosstab(rev["first_verdict"], rev["second_verdict"])
    agree_pair = ((rev["first_verdict"] == "same") & rev["second_verdict"].isin(["same", "same_flipped"])) | \
                 ((rev["first_verdict"] == "different") & (rev["second_verdict"] == "different"))
    rev = rev.assign(agree=agree_pair.values)
    combo_agree = rev.groupby("review_id")["agree"].all()
    dis = rev[~rev["agree"]]
    first_reason = {i: P.loc[i, "excluded_reason"] for i in merged["item_id"]}
    m = merged.assign(first_pass_excluded_reason=merged["item_id"].map(first_reason))
    newly = m[m["excludes_pair"] & (m["first_pass_excluded_reason"] == "")]
    newly_rows = [{"item_id": r["item_id"], "review_id": r["review_id"], "kind": r["kind"],
                   "final_decision": r["final_decision"], "item_type": P.loc[r["item_id"], "item_type"],
                   "closed_native": bool(P.loc[r["item_id"], "closed_native"]),
                   "clean_natively_closed_before_merge": bool(P.loc[r["item_id"], "clean_closed"]),
                   "strict_image": bool(P.loc[r["item_id"], "strict_image"]),
                   "question_en": P.loc[r["item_id"], "question_en"], "question_zh": P.loc[r["item_id"], "question_zh"],
                   "second_reason": r["second_reason"], "third_reason": r["third_reason"]}
                  for _, r in newly.iterrows()]
    tdiff = merged[merged["final_decision"] == "template_different"]
    texcl = merged[(merged["kind"] == TEMPLATE_KIND) & merged["excludes_pair"]]
    fl = merged[merged["flip_framing_check"] != ""]   # a 'same_flipped' verdict (second, or third on a template)
    same_on_flip = merged[(merged["second_verdict"] == "same") &
                          merged["item_id"].map(lambda i: bool(P.loc[i, "flag_polarity"]))]
    auto = merged["item_id"].map(lambda i: bool(P.loc[i, "screen_concepts_differ"]) or bool(P.loc[i, "screen_swap"]))
    return {
        "second_review": {
            "rows": int(len(second)),
            "verdicts": {v: int((second["verdict"] == v).sum()) for v in SECOND_VERDICTS},
            "verdicts_by_kind": {k: {v: int(((ks["kind"] == k) & (ks["verdict"] == v)).sum()) for v in SECOND_VERDICTS}
                                 for k in KINDS},
            "pairs_covered": int(merged["listed_in_blind_key"].sum()),
        },
        "merged_rows": int(len(merged)),
        "merged_rows_not_shown_in_blind_file": int((~merged["listed_in_blind_key"]).sum()),
        "final_decision_pairs": {d: int((merged["final_decision"] == d).sum()) for d in DECISIONS},
        "reviewed_kinds": {
            "pairs": int(len(rev)),
            "combinations": int(rev["review_id"].nunique()),
            "first_by_second_pairs": {f: {s: int(cross.loc[f, s]) if (f in cross.index and s in cross.columns) else 0
                                          for s in SECOND_VERDICTS} for f in ("same", "different")},
            "agreements_pairs": int(rev["agree"].sum()),
            "disagreements_pairs": int((~rev["agree"]).sum()),
            "disagreements_first_same_second_different": int(((dis["first_verdict"] == "same") &
                                                               (dis["second_verdict"] == "different")).sum()),
            "disagreements_first_different_second_same_or_flipped": int(((dis["first_verdict"] == "different") &
                                                                          dis["second_verdict"].isin(
                                                                              ["same", "same_flipped"])).sum()),
            "combinations_all_pairs_agree": int(combo_agree.sum()),
            "combinations_with_a_disagreement": int((~combo_agree).sum()),
            "disagreement_item_ids": sorted(dis["item_id"]),
        },
        "template_sample": {
            "combinations": int((key["kind"] == TEMPLATE_KIND).sum()),
            "combinations_judged_different": sorted(tdiff["review_id"].unique().tolist()),
            "pairs_excluded_as_template_different": int(len(tdiff)),
            "pairs_excluded_as_template_different_not_shown": int((~tdiff["listed_in_blind_key"]).sum()),
            "template_different_item_ids": sorted(tdiff["item_id"]),
            "combinations_excluded": sorted(texcl["review_id"].unique().tolist()),
            "pairs_excluded": int(len(texcl)),
            "pairs_excluded_by_decision": {d: int((texcl["final_decision"] == d).sum()) for d in EXCLUDE_DECISIONS},
            "excluded_item_ids": sorted(texcl["item_id"]),
        },
        "third_review": third_facts(key, second, third, merged, P),
        "excluded_by_the_merge": {
            "note": ("pairs that the build without the second review kept (excluded_reason empty) and the merged "
                     "decision excludes; an automatic screen hit is applied in pair_slake.py on top of this"),
            "pairs": int(len(newly)),
            "combinations": int(newly["review_id"].nunique()),
            "combination_ids": sorted(newly["review_id"].unique().tolist()),
            "pairs_by_decision": {k: int(v) for k, v in newly["final_decision"].value_counts().items()},
            "pairs_by_item_type": {k: int(v) for k, v in Counter(r["item_type"] for r in newly_rows).items()},
            "clean_natively_closed_pairs_lost": int(sum(r["clean_natively_closed_before_merge"] for r in newly_rows)),
            "listing": newly_rows,
        },
        "same_flipped": {
            "pairs": int(len(fl)),
            "agree_with_framing_rule": int((fl["flip_framing_check"] == "agrees").sum()),
            "disagree_with_framing_rule": int((fl["flip_framing_check"] == "disagrees").sum()),
            "disagree_item_ids": sorted(fl.loc[fl["flip_framing_check"] == "disagrees", "item_id"]),
        },
        "second_same_on_polarity_flagged_pairs": {
            "pairs": int(len(same_on_flip)), "item_ids": sorted(same_on_flip["item_id"]),
            "note": ("the second review says 'same' (not flipped) where the framing rule found an opposite framing; "
                     "reported only, the pair is out of the main set by flag_polarity anyway"),
        },
        "both_reviews_same_but_automatic_hit": {
            "pairs": int((merged["final_same_question"] & auto).sum()),
            "item_ids": sorted(merged.loc[merged["final_same_question"] & auto, "item_id"]),
            "note": "excluded anyway: D10, a review never overrides an automatic screen hit",
        },
    }


def read_merged(path) -> dict:
    """Load and check the merged table for pair_slake.py: item_id -> decision record, and the template combinations
    judged different (whose every pair is excluded). Raises with the actual values."""
    m = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    if list(m.columns) != MERGED_COLS:
        raise ValueError(f"{path}: columns {list(m.columns)} != {MERGED_COLS}")
    if len(m) == 0:
        raise ValueError(f"{path} is empty")
    if m["item_id"].duplicated().any():
        raise ValueError(f"{path}: repeated item ids {m.loc[m['item_id'].duplicated(), 'item_id'].tolist()[:10]}")
    bad = m[~m["final_decision"].isin(DECISIONS)]
    if len(bad):
        raise ValueError(f"{path}: unknown decisions {bad[['item_id', 'final_decision']].head(10).to_dict('records')}")
    for c in ("listed_in_blind_key", "binary_both", "final_same_question", "excludes_pair"):
        if not m[c].isin(["True", "False"]).all():
            raise ValueError(f"{path}: column {c} is not boolean: {sorted(set(m[c]))[:5]}")
    incons = m[((m["final_same_question"] == "True") != m["final_decision"].isin(KEEP_DECISIONS)) |
               ((m["excludes_pair"] == "True") != m["final_decision"].isin(EXCLUDE_DECISIONS))]
    if len(incons):
        raise ValueError(f"{path}: final_same_question/excludes_pair disagree with final_decision for "
                         f"{incons['item_id'].tolist()[:10]}")
    redo = [i for i, k, f, s, t, fe, fz, b, d in zip(m["item_id"], m["kind"], m["first_verdict"],
                                                     m["second_verdict"], m["third_verdict"], m["framing_en"],
                                                     m["framing_zh"], m["binary_both"], m["final_decision"])
            if decide(k, f, s, flip_agrees(b == "True", fe or None, fz or None), t) != d]
    if redo:
        raise ValueError(f"{path}: final_decision does not follow the D10 rule for {redo[:10]}")
    # the reviews are per combination: every pair of one review id carries the same second and third verdict
    per_rid = m.groupby("review_id")[["second_verdict", "third_verdict", "kind"]].nunique()
    split = per_rid[(per_rid > 1).any(axis=1)]
    if len(split):
        raise ValueError(f"{path}: review ids whose pairs carry different verdicts or kinds: {split.index[:10].tolist()}")
    by_item = {r["item_id"]: r for r in m.to_dict("records")}
    tdiff = {(r["combination_en"], r["combination_zh"]) for r in by_item.values()
             if r["final_decision"] == "template_different"}
    # template combinations the reviews exclude (template_different or review_disagreement): every pair using them
    texcl = {(r["combination_en"], r["combination_zh"]) for r in by_item.values()
             if r["kind"] == TEMPLATE_KIND and r["final_decision"] in EXCLUDE_DECISIONS}
    return {"by_item": by_item, "template_different": tdiff, "template_excluded": texcl, "frame": m}
