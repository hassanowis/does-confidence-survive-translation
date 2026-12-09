"""Pairing logic (pair_slake.py) on synthetic frames: each check is shown to FIRE on the input it guards against."""
import copy
import json

import pandas as pd
import pytest

from prep.common import is_list
from prep.lexicon import question_framing
from prep.pair_slake import (add_positions, check_null_keys, check_review, check_total, classify_pairs,
                             outer_join, pair_frames)


def row(img, lang, q, a, ct="Organ", at="OPEN", mod="CT", loc="Lung", qid=None):
    return {"img_name": f"xmlab{img}/source.jpg", "img_id": img, "q_lang": lang, "question": q, "answer": a,
            "content_type": ct, "answer_type": at, "modality": mod, "location": loc, "split": "train",
            "qid": qid}


def frame(rows):
    df = pd.DataFrame(rows)
    df["src_row"] = range(len(df))
    if df["qid"].isna().any():
        df["qid"] = range(len(df))
    return df


def two_image_frame():
    """Image 1: parallel (kept). Image 2: 3 English vs 2 Chinese questions (unequal counts)."""
    rows = [
        row(1, "en", "What modality is used?", "CT", ct="Modality"),
        row(1, "en", "Does the picture contain liver?", "Yes", at="CLOSED"),
        row(1, "en", "What is the main organ in the image?", "Liver, Heart"),
        row(2, "en", "Q1", "Lung"), row(2, "en", "Q2", "Heart"), row(2, "en", "Q3", "Liver"),
        row(1, "zh", "这张图片的成像方式是什么?", "CT", ct="Modality"),
        row(1, "zh", "图片中包含肝脏吗?", "包含", at="CLOSED"),
        row(1, "zh", "图片主要器官是什么?", "肝脏,心脏"),
        row(2, "zh", "问1", "肺"), row(2, "zh", "问2", "心脏"),
    ]
    return frame(rows)


def test_check_total_fires_with_counts():
    df = two_image_frame()
    with pytest.raises(RuntimeError, match=r"pooled 11 rows, expected 14028; per split \{'train': 11\}"):
        check_total(df)
    check_total(df, expected=11)


def test_null_and_empty_keys_are_found():
    df = two_image_frame()
    df.loc[2, "question"] = None
    df.loc[4, "content_type"] = "  "
    bad = check_null_keys(df)
    assert_rows = sorted(bad.index.tolist())
    if assert_rows != [2, 4]:
        raise AssertionError(f"null scan found {assert_rows}, expected [2, 4]")


def test_resorted_frame_raises():
    df = two_image_frame().sort_values("question").reset_index(drop=True)   # a re-sort after src_row capture
    with pytest.raises(RuntimeError, match="re-sorted"):
        add_positions(df)


def test_order_broken_within_group_raises():
    df = two_image_frame()
    df.loc[[0, 1], "qid"] = [101, 100]                    # released ids out of order inside (xmlab1, en)
    with pytest.raises(RuntimeError, match="qid not increasing"):
        add_positions(df)


def test_unexpected_language_raises():
    df = two_image_frame()
    df.loc[0, "q_lang"] = "fr"
    with pytest.raises(RuntimeError, match="other than en/zh"):
        add_positions(df)


def test_unequal_counts_excluded_and_reconciled(cfg):
    res = pair_frames(two_image_frame(), cfg)
    im = res["images"].set_index("img")
    if bool(im.loc["xmlab2", "kept"]) or im.loc["xmlab2", "exclusion_reason"] != "unequal_counts":
        raise AssertionError(im.to_dict())
    if not bool(im.loc["xmlab1", "kept"]):
        raise AssertionError("parallel image was excluded")
    um = res["unmatched"]
    if len(um) != 1 or um["_merge"].iloc[0] != "left_only":
        raise AssertionError(f"expected one English-only unmatched row, got {um[['img_name', '_merge']]}")
    if len(res["pairs"]) != 3 or len(res["both"]) != 5:
        raise AssertionError(f"pairs {len(res['pairs'])}, both {len(res['both'])}")
    ids = res["pairs"]["item_id"].tolist()
    if ids != ["slake_xmlab1_0", "slake_xmlab1_1", "slake_xmlab1_2"]:
        raise AssertionError(ids)


@pytest.mark.parametrize("field,kept,reason,strict_reason", [
    # version 3 (D1): an answer_type difference keeps the image (the pair is excluded, see test_version3.py)
    ("answer_type", True, "", "answer_type_sequence_mismatch"),
    ("content_type", False, "content_type_sequence_mismatch", "content_type_sequence_mismatch")])
def test_type_sequence_mismatch(cfg, field, kept, reason, strict_reason):
    extra = [row(3, "en", "Where is the liver?", "Left", ct="Position"),
             row(3, "zh", "肝脏在哪个位置?", "左侧", ct="Position")]           # a third, parallel image stays kept
    df = frame(two_image_frame().drop(columns=["src_row"]).to_dict("records") + extra)
    i = df.index[(df["img_id"] == 1) & (df["q_lang"] == "zh")][0]
    df.loc[i, field] = "CLOSED" if field == "answer_type" else "Position"
    res = pair_frames(df, cfg)
    im = res["images"].set_index("img")
    if im.loc["xmlab1", "exclusion_reason"] != reason or bool(im.loc["xmlab1", "kept"]) != kept or \
            bool(im.loc["xmlab1", "strict_image"]) or im.loc["xmlab1", "strict_rule_exclusion_reason"] != \
            strict_reason:
        raise AssertionError(im.loc["xmlab1"].to_dict())


def test_zero_kept_images_raises(cfg):
    df = two_image_frame()
    df = df[df["img_id"] == 2].reset_index(drop=True)
    df["src_row"] = range(len(df))
    with pytest.raises(RuntimeError, match="zero images"):
        pair_frames(df, cfg)


def test_outer_join_keeps_unmatched():
    df = add_positions(two_image_frame())
    m = outer_join(df)
    if (m["_merge"] != "both").sum() != 1:
        raise AssertionError(m["_merge"].value_counts().to_dict())


@pytest.mark.parametrize("lang,gold,expected", [
    ("en", "Liver, Heart", True), ("en", "Liver and Heart", True), ("en", "Hand", False),
    ("en", "Left Lung", False), ("en", "Brain Edema,Brain Tumor", True),
    ("zh", "肝脏、心脏", True), ("zh", "肝脏和心脏", True), ("zh", "肺,心脏", True), ("zh", "脑瘤，脑水肿", True),
    ("zh", "肺", False), ("zh", "左肺", False),
])
def test_list_separators_per_language(cfg, lang, gold, expected):
    got = is_list(lang, gold, cfg["list_separators"])
    if got != expected:
        raise AssertionError(f"is_list({lang}, {gold!r}) = {got}, expected {expected}")


def test_t1_separator_set_misses_ascii_comma(cfg):
    """The literal AGENT_BRIEF T1 set classes '肺,心脏' single-valued: the reason for the recorded deviation."""
    if is_list("zh", "肺,心脏", cfg["list_separators_agent_brief_t1"]):
        raise AssertionError("T1 set unexpectedly treats the ASCII comma as a Chinese separator")


def _pair(cfg, q_en, a_en, q_zh, a_zh, at="CLOSED", ct="Organ"):
    df = frame([row(1, "en", q_en, a_en, at=at, ct=ct), row(1, "zh", q_zh, a_zh, at=at, ct=ct)])
    return pair_frames(df, cfg)["pairs"].iloc[0]


def test_is_list_mismatch_excluded(cfg):
    p = _pair(cfg, "What causes it?", "Bronchial obstruction", "症状?", "胸闷,气急", at="OPEN", ct="KG")
    if p["is_list_agree"] or p["excluded_reason"] != "is_list_mismatch" or p["clean"]:
        raise AssertionError(p[["is_list_en", "is_list_zh", "excluded_reason", "clean"]].to_dict())


def test_empty_gold_excluded(cfg):
    p = _pair(cfg, "Where?", " ", "哪里?", "左侧", at="OPEN", ct="Position")
    if p["excluded_reason"] != "empty_gold" or p["clean"]:
        raise AssertionError(p[["excluded_reason", "clean"]].to_dict())


def test_polarity_flip_flagged(cfg):
    p = _pair(cfg, "Is the lung healthy?", "Yes", "肺是异常的吗?", "不是", ct="Abnormality")
    if not p["flag_polarity"] or p["clean"] or p["item_type"] != "binary_closed":
        raise AssertionError(p[["flag_polarity", "clean", "item_type"]].to_dict())
    q = _pair(cfg, "Does the picture contain liver?", "Yes", "图片中包含肝脏吗?", "包含")
    if q["flag_polarity"] or not q["clean_closed"]:
        raise AssertionError(q[["flag_polarity", "clean_closed"]].to_dict())


def test_option_order_flagged(cfg):
    p = _pair(cfg, "Which is bigger in this image, heart or lung?", "Lung", "图中肺和心脏哪个更大?", "肺", ct="Size")
    if not p["flag_order"] or p["item_type"] != "nonbinary_closed" or p["nb_status"] != "ok":
        raise AssertionError(p[["flag_order", "item_type", "nb_status"]].to_dict())
    q = _pair(cfg, "Which is bigger in this image, lung or heart?", "Lung", "图中肺和心脏哪个更大?", "肺", ct="Size")
    if q["flag_order"]:
        raise AssertionError("same order flagged")


def test_classify_on_empty_raises(cfg):
    with pytest.raises(RuntimeError, match="no pairs"):
        classify_pairs(pd.DataFrame(), cfg)


# ----------------------------------------------------------------------------------------------- version 2
@pytest.mark.parametrize("lang,q,expected", [
    ("en", "Is the lung healthy?", 1), ("en", "Does this image look abnormal?", -1),
    ("en", "Are there abnormalities in this image?", -1), ("en", "Is the liver not healthy?", -1),
    ("en", "Does the liver look normal ?", 1), ("en", "Does the picture contain liver?", None),
    ("zh", "肺是异常的吗?", -1), ("zh", "这张图片看起来不正常吗?", -1), ("zh", "肝脏是不健康的吗?", -1),
    ("zh", "这张图片看起来正常吗?", 1), ("zh", "大脑是健康的吗?", 1), ("zh", "图片中包含肝脏吗?", None),
])
def test_question_framing(cfg, lang, q, expected):
    got = question_framing(lang, q, cfg)
    if got != expected:
        raise AssertionError(f"framing({lang}, {q!r}) = {got}, expected {expected}")


@pytest.mark.parametrize("q_en,a_en,q_zh,a_zh,reason", [
    ("Is the lung healthy?", "Yes", "肺是异常的吗?", "是的", "opposite framing, same gold polarity"),
    ("Does the brain look abnormal?", "No", "大脑是异常的吗?", "是的", "same framing, opposite gold polarity"),
    ("Is the lung healthy?", "No", "肺是健康的吗?", "是的", "same framing, opposite gold polarity"),
    ("Does the picture contain liver?", "Yes", "图片中包含肝脏吗?", "不包含",
     "opposite gold polarity without opposite framing"),
])
def test_contradictory_golds_excluded_not_flagged(cfg, q_en, a_en, q_zh, a_zh, reason):
    p = _pair(cfg, q_en, a_en, q_zh, a_zh, ct="Abnormality")
    if (p["excluded_reason"] != "contradictory_gold" or not p["flag_contradictory_gold"] or p["flag_polarity"]
            or p["clean"] or not p["contradictory_reason"].startswith(reason)):
        raise AssertionError(p[["excluded_reason", "flag_contradictory_gold", "flag_polarity", "clean",
                                "contradictory_reason"]].to_dict())


def test_consistent_opposite_framing_is_a_polarity_flip(cfg):
    p = _pair(cfg, "Is the lung healthy?", "No", "肺是异常的吗?", "是的", ct="Abnormality")
    if not p["flag_polarity"] or p["flag_contradictory_gold"] or p["excluded_reason"] != "" or p["clean"]:
        raise AssertionError(p[["flag_polarity", "flag_contradictory_gold", "excluded_reason", "clean"]].to_dict())


@pytest.mark.parametrize("q_en,q_zh", [
    ("Does the kidney look normal?", "脾脏是正常的吗?"),                         # different organ
    ("Is this an MRI?", "这张图片的拍摄是通过X光吗?"),                            # different modality
    ("Is this a transverse section?", "这是冠状面吗?"),                          # different plane
    ("Do the organs in the image exist in the abdomen?", "图像中的器官是否存在于胸腔?"),  # different region
    ("Which organs belong to the nervous system?", "图片中哪个器官属于呼吸系统?"),     # different system
    ("What color does the left lung show in the picture?", "图中右肺显示什么颜色?"),   # left vs right
])
def test_question_screen_flags_different_concepts(cfg, q_en, q_zh):
    p = _pair(cfg, q_en, "Yes", q_zh, "是的", ct="Organ")
    if not p["flag_question_mismatch"] or p["excluded_reason"] != "question_mismatch" or p["clean"]:
        raise AssertionError(p[["flag_question_mismatch", "excluded_reason", "concepts_en", "concepts_zh"]].to_dict())


@pytest.mark.parametrize("q_en,q_zh", [
    ("Where is the cardiomegaly in this image?", "心脏肥大位于图中哪个部位?"),
    ("Can atelectasis be observed on the lower left lung in this picture?", "在这张图片中,左下肺可以观察到肺不张吗?"),
    ("What is the mr weighting in this image?", "这张MRI图片用的什么加权方式?"),
    ("Does the picture contain brian?", "图片中包含脑吗?"),
])
def test_question_screen_no_false_alarm_on_same_question(cfg, q_en, q_zh):
    p = _pair(cfg, q_en, "Heart", q_zh, "心脏", at="OPEN", ct="Position")
    if p["flag_question_mismatch"] or p["screen_concepts_differ"]:
        raise AssertionError(p[["concepts_en", "concepts_zh", "question_mismatch_reason"]].to_dict())


def _swap_frame():
    a = ("What is the organ on the left side of this image?", "图片左侧的是什么器官?")
    b = ("What is the organ located in the lower right corner?", "位于图片右下角的是什么器官?")
    rows = []
    for img in (1, 2):                                     # two images establish both templates
        rows += [row(img, "en", a[0], "Liver"), row(img, "en", b[0], "Spleen")]
        rows += [row(img, "zh", a[1], "肝脏"), row(img, "zh", b[1], "脾脏")]
    rows += [row(3, "en", a[0], "Liver"), row(3, "en", b[0], "Spleen"),
             row(3, "zh", b[1], "脾脏"), row(3, "zh", a[1], "肝脏")]          # image 3: the two slots swapped
    return frame(rows)


def test_question_screen_detects_swapped_slots(cfg):
    p = pair_frames(_swap_frame(), cfg)["pairs"].set_index("item_id")
    for iid, other in (("slake_xmlab3_0", 1), ("slake_xmlab3_1", 0)):
        if not p.loc[iid, "screen_swap"] or p.loc[iid, "excluded_reason"] != "question_mismatch":
            raise AssertionError(p.loc[iid, ["screen_swap", "screen_swap_with", "excluded_reason"]].to_dict())
        if json.loads(p.loc[iid, "screen_swap_with"]) != [other]:
            raise AssertionError(p.loc[iid, "screen_swap_with"])
    ok = p.loc[["slake_xmlab1_0", "slake_xmlab1_1", "slake_xmlab2_0", "slake_xmlab2_1"]]
    if ok["flag_question_mismatch"].any():
        raise AssertionError(ok[["screen_swap", "excluded_reason"]].to_dict())


def _cfg_with_review(cfg, entries, overridable=None):
    """First-pass review state (the second review not merged): these tests exercise the first-pass checks; the
    merged state (D10) is tested in test_merge_review.py."""
    c = copy.deepcopy(cfg)
    c["question_screen"]["review"] = entries
    c["question_screen"]["second_review"] = {**c["question_screen"]["second_review"], "merged": False}
    if overridable is not None:
        c["question_screen"]["review_can_override_automatic_screen"] = overridable
    return c


def test_review_different_excludes_and_same_needs_override(cfg):
    """Version-2 behaviour, with the override switch on (version 3 switches it off, see test_version3.py)."""
    q = ("What is the effect of the organ on the top of this image?", "这张照片中的黑色空洞组织有什么功能?")
    base = {"question_en": q[0], "question_zh": q[1], "note": "test"}
    c = _cfg_with_review(cfg, {"slake_xmlab1_0": {**base, "verdict": "different", "override_auto": False}})
    p = _pair(c, q[0], "Gas delivery", q[1], "食物运送", at="OPEN", ct="KG")
    if p["excluded_reason"] != "question_mismatch" or not p["question_mismatch_reason"].startswith("review"):
        raise AssertionError(p[["excluded_reason", "question_mismatch_reason"]].to_dict())
    q2 = ("Does the kidney look normal?", "脾脏是正常的吗?")
    base2 = {"question_en": q2[0], "question_zh": q2[1], "note": "test"}
    c2 = _cfg_with_review(cfg, {"slake_xmlab1_0": {**base2, "verdict": "same", "override_auto": False}}, True)
    with pytest.raises(RuntimeError, match="without override_auto"):
        _pair(c2, q2[0], "Yes", q2[1], "是的")
    c3 = _cfg_with_review(cfg, {"slake_xmlab1_0": {**base2, "verdict": "same", "override_auto": True}}, True)
    p3 = _pair(c3, q2[0], "Yes", q2[1], "是的")
    if p3["flag_question_mismatch"]:
        raise AssertionError("override_auto 'same' still flagged")


def test_check_review_raises_on_missing_stale_and_changed(cfg):
    pairs = pair_frames(two_image_frame(), _cfg_with_review(cfg, {}))["pairs"]
    with pytest.raises(RuntimeError, match="no review entry"):
        check_review(pairs, _cfg_with_review(cfg, {}))
    full = {i: {"question_en": r["question_en"], "question_zh": r["question_zh"], "verdict": "same",
                "override_auto": False, "note": "t"} for i, r in pairs.set_index("item_id").iterrows()}
    check_review(pairs, _cfg_with_review(cfg, full))                       # complete review passes
    stale = {**full, "slake_xmlab999_0": {**full["slake_xmlab1_0"]}}
    with pytest.raises(RuntimeError, match="name no pair"):
        check_review(pairs, _cfg_with_review(cfg, stale))
    changed = {**full, "slake_xmlab1_0": {**full["slake_xmlab1_0"], "question_zh": "别的问题?"}}
    with pytest.raises(RuntimeError, match="no longer match"):
        check_review(pairs, _cfg_with_review(cfg, changed))
