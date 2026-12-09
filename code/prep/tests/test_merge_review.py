"""User decision D10, the merge of the blind second question review (review_merge.py, pair_slake.py): each rule is
shown to FIRE on the input it targets and to stay quiet on the input it must leave alone.

- a reviewed pair is the same question only if the first pass says same AND the second says same/same_flipped;
  a disagreement (either direction) excludes it as question_mismatch (review_disagreement)
- a template combination (no first-pass review) needs the second AND the third blind review to say same; both
  different -> template_different, a disagreement -> review_disagreement; either exclusion covers EVERY pair using
  the combination, also pairs not shown in the blind file
- the third review's blind file is the template-sample rows of the blind file; its verdicts must cover exactly them
- same_flipped agreeing with the framing rule -> flag_polarity as usual; not agreeing -> flag_review_framing
  (kept as the same question, out of the main set)
- an automatic screen hit still excludes when both reviews say same
- a reviewed pair without a merged decision raises; files that differ from the pinned sha256 raise
"""
import copy
import hashlib
import json

import pandas as pd
import pytest

from prep.common import Paths, norm_en, norm_zh, write_csv
from prep.pair_slake import blind_review_files, check_review, load_merged_review, pair_frames
from prep.review_merge import check_inputs, check_third, decide, merge_reviews, read_merged, third_blind_frame

Q = {   # (English question, gold, Chinese question, gold, content_type, answer_type)
    "T1": ("Where is the liver?", "Left", "肝脏在哪个位置?", "左侧", "Position", "OPEN"),
    "T2": ("What modality is used to take this image?", "CT", "这张图片的成像方式是什么?", "CT", "Modality", "OPEN"),
    "A": ("What is the shape of the kidney in the picture?", "Oval", "图中肾脏的形状是什么?", "椭圆形", "Shape", "OPEN"),
    "B": ("What color is the liver in the picture?", "Gray", "图中肝脏是什么颜色?", "灰色", "Color", "OPEN"),
    "C": ("Which organ is the largest in this image?", "Liver", "图中最大的器官是哪个?", "肝脏", "Organ", "OPEN"),
    "D": ("Is the liver healthy?", "Yes", "肝脏是否异常?", "不是", "Abnormality", "CLOSED"),
    "E": ("Does the liver look normal?", "Yes", "肝脏看起来正常吗?", "是的", "Abnormality", "CLOSED"),
    "F": ("Does the kidney look normal?", "Yes", "脾脏是正常的吗?", "是的", "Abnormality", "CLOSED"),
}


def row(img, lang, q, a, ct, at):
    return {"img_name": f"xmlab{img}/source.jpg", "img_id": img, "q_lang": lang, "question": q, "answer": a,
            "content_type": ct, "answer_type": at, "modality": "CT", "location": "Abdomen", "split": "train"}


def frame():
    """Images 1-3: templates T1, T2 (strict). Images 4-9: one singleton each (A-F). Image 10: T1 with the Chinese
    answer_type CLOSED (answer_type_mismatch; uses T1 but is not shown in the blind file)."""
    layout = {1: ["T1", "T2"], 2: ["T1", "T2"], 3: ["T1", "T2"], 4: ["A"], 5: ["B"], 6: ["C"], 7: ["D"], 8: ["E"],
              9: ["F"], 10: ["T1"]}
    rows = []
    for img, keys in layout.items():
        for lang in ("en", "zh"):
            for k in keys:
                qe, ge, qz, gz, ct, at = Q[k]
                at_l = "CLOSED" if (img == 10 and lang == "zh") else at
                rows.append(row(img, lang, qe if lang == "en" else qz, ge if lang == "en" else gz, ct, at_l))
    df = pd.DataFrame(rows)
    df["src_row"] = range(len(df))
    df["qid"] = range(len(df))
    return df


FIRST = {"slake_xmlab4_0": "same", "slake_xmlab5_0": "same", "slake_xmlab6_0": "different",
         "slake_xmlab7_0": "same", "slake_xmlab8_0": "same", "slake_xmlab9_0": "same"}
SECOND = {"slake_xmlab4_0": "same", "slake_xmlab5_0": "different", "slake_xmlab6_0": "same",
          "slake_xmlab7_0": "same_flipped", "slake_xmlab8_0": "same_flipped", "slake_xmlab9_0": "same",
          "T1": "different", "T2": "same"}
THIRD = {"T1": "different", "T2": "same"}   # the third, blind review of the template combinations


def first_entries(df):
    out = {}
    for iid, v in FIRST.items():
        img = int(iid.split("xmlab")[1].split("_")[0])
        en = df[(df["img_id"] == img) & (df["q_lang"] == "en")].iloc[0]
        zh = df[(df["img_id"] == img) & (df["q_lang"] == "zh")].iloc[0]
        out[iid] = {"question_en": en["question"], "question_zh": zh["question"], "verdict": v,
                    "override_auto": False, "note": f"test {v}"}
    return out


def cfg_first(cfg, entries):
    c = copy.deepcopy(cfg)
    c["question_screen"]["review"] = entries
    c["question_screen"]["review_can_override_automatic_screen"] = False
    c["question_screen"]["second_review"] = {**c["question_screen"]["second_review"], "merged": False}
    return c


def build(cfg, tmp_path, second=SECOND, drop=None, third=THIRD):
    """first-pass pairs -> blind file and key -> second (and third) verdicts -> merged table (CSV round trip) ->
    merged pairs"""
    df = frame()
    entries = first_entries(df)
    c1 = cfg_first(cfg, entries)
    p1 = pair_frames(df, c1)["pairs"]
    blind, key, _ = blind_review_files(p1, c1)
    t1 = (norm_en(Q["T1"][0]), norm_zh(Q["T1"][2]))
    verdicts, thirds = [], []
    for _, k in key.iterrows():
        tk = "T1" if (k["combination_en"], k["combination_zh"]) == t1 else "T2"
        v = second[tk] if k["kind"] == "template_sample" else second[k["item_id"]]
        verdicts.append({"review_id": k["review_id"], "verdict": v, "reason": f"test reason {v}"})
        if k["kind"] == "template_sample":
            thirds.append({"review_id": k["review_id"], "verdict": third[tk], "reason": f"third {third[tk]}"})
    sec = pd.DataFrame(verdicts, columns=["review_id", "verdict", "reason"])
    thr = pd.DataFrame(thirds, columns=["review_id", "verdict", "reason"])
    key_s, blind_s = key.astype(str), blind.astype(str)
    merged, facts = merge_reviews(key_s, blind_s, sec, entries, p1, norm_en, norm_zh, thr)
    if drop:
        merged = merged[merged["item_id"] != drop]
    write_csv(tmp_path / "merged.csv", merged)
    m = read_merged(tmp_path / "merged.csv")
    c2 = copy.deepcopy(c1)
    c2["question_screen"]["second_review"]["merged"] = True
    return df, c2, m, merged, facts, key


# ----------------------------------------------------------------------------------------------- rule table
@pytest.mark.parametrize("kind,first,second,flip,want", [
    ("singleton", "same", "same", False, "same"),
    ("singleton", "same", "same_flipped", True, "same_flipped"),
    ("singleton", "same", "same_flipped", False, "same_flipped_framing_disagrees"),
    ("singleton", "same", "different", False, "review_disagreement"),
    ("singleton", "different", "same", False, "review_disagreement"),
    ("singleton", "different", "same_flipped", True, "review_disagreement"),
    ("singleton", "different", "different", False, "different"),
    ("repeated_outside_strict_images", "same", "different", False, "review_disagreement"),
])
def test_decision_rule(kind, first, second, flip, want):
    got = decide(kind, first, second, flip)
    if got != want:
        raise AssertionError(f"{kind}, first {first!r}, second {second!r}, flip {flip}: {got} != {want}")


@pytest.mark.parametrize("second,third,flip,want", [
    ("different", "different", False, "template_different"),
    ("different", "same", False, "review_disagreement"),
    ("same", "different", False, "review_disagreement"),
    ("same_flipped", "different", True, "review_disagreement"),
    ("different", "same_flipped", True, "review_disagreement"),
    ("same", "same", False, "same"),
    ("same", "same", True, "same"),
    ("same_flipped", "same_flipped", True, "same_flipped"),
    ("same_flipped", "same_flipped", False, "same_flipped_framing_disagrees"),
    ("same", "same_flipped", True, "same_flipped"),
    ("same_flipped", "same", False, "same_flipped_framing_disagrees"),
])
def test_template_rule_needs_both_the_second_and_third_review(second, third, flip, want):
    got = decide("template_sample", "", second, flip, third)
    if got != want:
        raise AssertionError(f"template, second {second!r}, third {third!r}, flip {flip}: {got} != {want}")


@pytest.mark.parametrize("kind,first,second,third", [
    ("template_sample", "same", "same", "same"),        # a template has no first-pass verdict
    ("template_sample", "", "same", ""),                # a template without the third verdict
    ("template_sample", "", "same", "maybe"),
    ("singleton", "same", "same", "same"),              # the third review covers templates only
    ("singleton", "", "same", ""), ("singleton", "same", "maybe", ""), ("other", "same", "same", "")])
def test_decision_rule_raises_outside_its_cases(kind, first, second, third):
    with pytest.raises(ValueError):
        decide(kind, first, second, False, third)


# ----------------------------------------------------------------------------------------------- end to end
def test_merge_end_to_end(cfg, tmp_path):
    df, c2, m, merged, facts, key = build(cfg, tmp_path)
    p = pair_frames(df, c2, m)["pairs"].set_index("item_id")
    dec = dict(zip(merged["item_id"], merged["final_decision"]))
    want = {"slake_xmlab4_0": "same", "slake_xmlab5_0": "review_disagreement",
            "slake_xmlab6_0": "review_disagreement", "slake_xmlab7_0": "same_flipped",
            "slake_xmlab8_0": "same_flipped_framing_disagrees", "slake_xmlab9_0": "same",
            "slake_xmlab1_0": "template_different", "slake_xmlab2_0": "template_different",
            "slake_xmlab3_0": "template_different", "slake_xmlab10_0": "template_different",
            "slake_xmlab1_1": "same", "slake_xmlab2_1": "same", "slake_xmlab3_1": "same"}
    if dec != want:
        raise AssertionError(f"decisions {dec}")
    # agreement kept; disagreement in either direction excluded
    if p.loc["slake_xmlab4_0", "excluded_reason"] != "" or not p.loc["slake_xmlab4_0", "clean"]:
        raise AssertionError(p.loc["slake_xmlab4_0", ["excluded_reason", "clean"]].to_dict())
    for iid in ("slake_xmlab5_0", "slake_xmlab6_0"):
        if p.loc[iid, "excluded_reason"] != "question_mismatch" or \
                not p.loc[iid, "question_mismatch_reason"].startswith("review_disagreement"):
            raise AssertionError(p.loc[iid, ["excluded_reason", "question_mismatch_reason"]].to_dict())
    # template judged different: every pair using it, also the one never shown (answer_type precedence kept)
    for iid in ("slake_xmlab1_0", "slake_xmlab2_0", "slake_xmlab3_0"):
        if p.loc[iid, "excluded_reason"] != "question_mismatch" or "template_different" not in \
                p.loc[iid, "question_mismatch_reason"]:
            raise AssertionError(p.loc[iid, ["excluded_reason", "question_mismatch_reason"]].to_dict())
    if not p.loc["slake_xmlab10_0", "flag_question_mismatch"] or \
            p.loc["slake_xmlab10_0", "excluded_reason"] != "answer_type_mismatch":
        raise AssertionError(p.loc["slake_xmlab10_0", ["flag_question_mismatch", "excluded_reason"]].to_dict())
    shown = dict(zip(merged["item_id"], merged["listed_in_blind_key"]))
    if shown["slake_xmlab10_0"] or not shown["slake_xmlab1_0"]:
        raise AssertionError(shown)
    # template judged same stays
    if p.loc[["slake_xmlab1_1", "slake_xmlab2_1", "slake_xmlab3_1"], "flag_question_mismatch"].any():
        raise AssertionError("a template judged same was excluded")
    # same_flipped confirmed by the framing rule: the polarity flag applies, no review flag
    if not p.loc["slake_xmlab7_0", "flag_polarity"] or p.loc["slake_xmlab7_0", "flag_review_framing"] or \
            p.loc["slake_xmlab7_0", "excluded_reason"] != "":
        raise AssertionError(p.loc["slake_xmlab7_0", ["flag_polarity", "flag_review_framing"]].to_dict())
    # same_flipped NOT confirmed: kept as the same question, out of the main set
    r = p.loc["slake_xmlab8_0"]
    if not r["flag_review_framing"] or r["excluded_reason"] != "" or r["clean"] or r["flag_polarity"]:
        raise AssertionError(r[["flag_review_framing", "excluded_reason", "clean", "flag_polarity"]].to_dict())
    if facts["same_flipped"] != {"pairs": 2, "agree_with_framing_rule": 1, "disagree_with_framing_rule": 1,
                                 "disagree_item_ids": ["slake_xmlab8_0"]}:
        raise AssertionError(facts["same_flipped"])
    rk = facts["reviewed_kinds"]
    if (rk["agreements_pairs"], rk["disagreements_pairs"], rk["disagreements_first_same_second_different"],
            rk["disagreements_first_different_second_same_or_flipped"]) != (4, 2, 1, 1):
        raise AssertionError(rk)
    # the completeness check passes on a complete merge
    stats = check_review(p.reset_index(), c2, m)
    if stats["second_review_merged"]["flag_review_framing"] != 1:
        raise AssertionError(stats["second_review_merged"])


def test_template_disagreement_between_second_and_third_review_excludes_every_pair(cfg, tmp_path):
    """T1: second different, third same; T2: second same, third different. Both are review_disagreement and every
    pair of the combination is excluded, also slake_xmlab10_0 (T1, never shown in the blind file)."""
    df, c2, m, merged, facts, _ = build(cfg, tmp_path, third={"T1": "same", "T2": "different"})
    dec = dict(zip(merged["item_id"], merged["final_decision"]))
    t_ids = ["slake_xmlab1_0", "slake_xmlab2_0", "slake_xmlab3_0", "slake_xmlab10_0", "slake_xmlab1_1",
             "slake_xmlab2_1", "slake_xmlab3_1"]
    if any(dec.get(i) != "review_disagreement" for i in t_ids):
        raise AssertionError({i: dec.get(i) for i in t_ids})
    p = pair_frames(df, c2, m)["pairs"].set_index("item_id")
    for i in t_ids[:3] + t_ids[4:]:
        if p.loc[i, "excluded_reason"] != "question_mismatch" or \
                not p.loc[i, "question_mismatch_reason"].startswith("review_disagreement"):
            raise AssertionError((i, p.loc[i, ["excluded_reason", "question_mismatch_reason"]].to_dict()))
    if not p.loc["slake_xmlab10_0", "flag_question_mismatch"]:
        raise AssertionError("the unshown T1 pair is not flagged")
    tr = facts["third_review"]
    if (tr["combinations_disagreeing"], tr["combinations_both_same_question"], tr["combinations_both_different"]) \
            != (2, 0, 0) or facts["template_sample"]["pairs_excluded"] != 7:
        raise AssertionError((tr, facts["template_sample"]))
    stats = check_review(p.reset_index(), c2, m)
    if stats["second_review_merged"]["pairs_template_review_disagreement"] != 7:
        raise AssertionError(stats["second_review_merged"])


def test_template_kept_only_when_both_reviews_say_same(cfg, tmp_path):
    """T2 judged same by the second review but not checked by a third review cannot be merged; with the third
    review saying same it stays."""
    _, _, _, merged, facts, _ = build(cfg, tmp_path, third={"T1": "different", "T2": "same"})
    t2 = merged[merged["item_id"].isin(["slake_xmlab1_1", "slake_xmlab2_1", "slake_xmlab3_1"])]
    if list(t2["final_decision"].unique()) != ["same"] or list(t2["third_verdict"].unique()) != ["same"]:
        raise AssertionError(t2[["item_id", "second_verdict", "third_verdict", "final_decision"]].to_dict("records"))
    if facts["third_review"]["combinations_both_same_question"] != 1:
        raise AssertionError(facts["third_review"])


def test_third_review_files_are_checked():
    key = pd.DataFrame([{"review_id": "Q0001", "kind": "singleton"}, {"review_id": "Q0002", "kind": "template_sample"},
                        {"review_id": "Q0003", "kind": "template_sample"}])
    blind = pd.DataFrame([{"review_id": f"Q000{i}", "image": "x", "slot": "0", "content_type": "Organ",
                           "en_question": "a", "zh_question": "b", "en_gold": "c", "zh_gold": "d"} for i in (1, 2, 3)])
    tb = third_blind_frame(key, blind)
    if list(tb["review_id"]) != ["Q0002", "Q0003"] or list(tb.columns) != list(blind.columns):
        raise AssertionError(tb)
    ok = pd.DataFrame([{"review_id": "Q0002", "verdict": "same", "reason": "r"},
                       {"review_id": "Q0003", "verdict": "different", "reason": "r"}])
    check_third(key, ok)
    for bad, msg in ((ok.iloc[:1], "differ from the template-sample"),
                     (pd.concat([ok, pd.DataFrame([{"review_id": "Q0001", "verdict": "same", "reason": "r"}])]),
                      "differ from the template-sample"),
                     (ok.assign(verdict=["same", "similar"]), "outside"),
                     (ok.assign(reason=["r", " "]), "without a reason")):
        with pytest.raises(ValueError, match=msg):
            check_third(key, bad)
    with pytest.raises(ValueError, match="review ids differ"):
        third_blind_frame(key, blind.iloc[::-1].reset_index(drop=True))


def test_automatic_hit_excludes_although_both_reviews_say_same(cfg, tmp_path):
    df, c2, m, merged, _, _ = build(cfg, tmp_path)
    p = pair_frames(df, c2, m)["pairs"].set_index("item_id")
    if dict(zip(merged["item_id"], merged["final_decision"]))["slake_xmlab9_0"] != "same":
        raise AssertionError("both reviews said same for the kidney / spleen pair in this test")
    r = p.loc["slake_xmlab9_0"]
    if r["excluded_reason"] != "question_mismatch" or "D10" not in r["question_mismatch_reason"]:
        raise AssertionError(r[["excluded_reason", "question_mismatch_reason"]].to_dict())


def test_reviewed_pair_without_a_merged_decision_raises(cfg, tmp_path):
    df, c2, m, _, _, _ = build(cfg, tmp_path)
    p = pair_frames(df, c2, m)["pairs"]
    _, _, m_short, _, _, _ = build(cfg, tmp_path, drop="slake_xmlab4_0")
    with pytest.raises(RuntimeError, match="no merged decision"):
        pair_frames(df, c2, m_short)
    with pytest.raises(RuntimeError, match="no merged decision"):
        check_review(p, c2, m_short)
    with pytest.raises(RuntimeError, match="no merged table"):
        check_review(p, c2, None)


def test_read_merged_rejects_a_decision_that_breaks_the_rule(cfg, tmp_path):
    _, _, _, merged, _, _ = build(cfg, tmp_path)
    bad = merged.copy()
    i = bad.index[bad["item_id"] == "slake_xmlab5_0"][0]
    bad.loc[i, ["final_decision", "final_same_question", "excludes_pair"]] = ["same", True, False]
    write_csv(tmp_path / "bad.csv", bad)
    with pytest.raises(ValueError, match="does not follow the D10 rule"):
        read_merged(tmp_path / "bad.csv")


def test_input_checks_raise_with_values():
    key = pd.DataFrame([{"review_id": "Q0001", "kind": "singleton", "item_id": "x", "combination_en": "a",
                         "combination_zh": "b", "item_ids": '["x"]', "n_pairs": "1", "question_pair_count": "1",
                         "question_pair_count_strict": "1"}])
    blind = pd.DataFrame([{"review_id": "Q0001", "image": "xmlab1", "slot": "0", "content_type": "Organ",
                           "en_question": "a", "zh_question": "b", "en_gold": "c", "zh_gold": "d"}])
    ok = pd.DataFrame([{"review_id": "Q0001", "verdict": "same", "reason": "r"}])
    check_inputs(key, blind, ok)
    for bad, msg in ((ok.assign(verdict="similar"), "outside"), (ok.assign(reason=" "), "without a reason"),
                     (ok.assign(review_id="Q0002"), "review ids differ")):
        with pytest.raises(ValueError, match=msg):
            check_inputs(key, blind, bad)


def test_load_merged_review_refuses_files_that_differ_from_the_pinned_sha256(cfg, tmp_path):
    _, _, _, merged, _, _ = build(cfg, tmp_path)
    rels = {"blind": "r/blind.csv", "key": "r/key.csv", "second": "r/second.csv", "third_blind": "r/tb.csv",
            "third": "r/third.csv", "merged": "r/merged.csv"}
    (tmp_path / "r").mkdir()
    for k, rel in rels.items():
        if k == "merged":
            write_csv(tmp_path / rel, merged)
        else:
            (tmp_path / rel).write_text(f"{k}\n", encoding="utf-8")
    c = copy.deepcopy(cfg)
    c["question_screen"]["second_review"] = {
        "merged": True, "files": rels, "second_reviewer": "test",
        "sha256": {k: hashlib.sha256((tmp_path / rel).read_bytes()).hexdigest() for k, rel in rels.items()}}
    got = load_merged_review(Paths(tmp_path), c)
    if set(got["by_item"]) != set(merged["item_id"]):
        raise AssertionError("pinned files did not load")
    (tmp_path / rels["second"]).write_text("second, edited\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="pinned"):
        load_merged_review(Paths(tmp_path), c)
    (tmp_path / rels["second"]).write_text("second\n", encoding="utf-8")
    load_merged_review(Paths(tmp_path), c)
    (tmp_path / rels["third"]).write_text("third, edited\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="pinned"):
        load_merged_review(Paths(tmp_path), c)
    c_no3 = copy.deepcopy(c)
    for k in ("third", "third_blind"):
        c_no3["question_screen"]["second_review"]["files"].pop(k)
        c_no3["question_screen"]["second_review"]["sha256"].pop(k)
    with pytest.raises(RuntimeError, match="must name"):
        load_merged_review(Paths(tmp_path), c_no3)
    c["question_screen"]["second_review"]["merged"] = False
    if load_merged_review(Paths(tmp_path), c) is not None:
        raise AssertionError("an unmerged config returned a merged review")


def test_real_config_records_d10(cfg):
    qs = cfg["question_screen"]
    if qs["review_reviewer"] != ("two independent model reviews (first pass during the build, second blind), no "
                                 "human reader; for the repeated-template combinations, which had no first-pass "
                                 "review, the two reviews are the blind second review and a blind third review by "
                                 "another independent agent"):
        raise AssertionError(qs["review_reviewer"])
    sr = qs["second_review"]
    if sr["merged"] is not True or set(sr["sha256"]) != {"blind", "key", "second", "third_blind", "third", "merged"}:
        raise AssertionError(sr)
    if "neither the first-pass nor the second reviewer" not in sr["third_reviewer"] or \
            sr["third_review_counts_before"]["combinations"] != 44:
        raise AssertionError((sr["third_reviewer"], sr["third_review_counts_before"]))
    d10 = [d for d in cfg["user_decisions"] if d["id"] == "D10"]
    if len(d10) != 1 or "merge" not in d10[0]["applied_here"] or \
            set(d10[0]["third_review"]) < {"what", "why", "when"}:
        raise AssertionError(d10)
    if not any("D10 completed" in c for c in cfg["config_changes"]) or \
            not any("D10 third review" in c for c in cfg["config_changes"]):
        raise AssertionError("config_changes has no entry for the D10 merge or for the third review")
