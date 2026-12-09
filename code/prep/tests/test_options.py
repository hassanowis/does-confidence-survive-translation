"""Option builder (options.py, lexicon.py): four options always, D fixed, same source items in both languages,
the rejection predicate, the substitution chain, and determinism."""
import copy

import pytest

from prep.lexicon import body_region_of, is_presence_question, organs_named, parse_named_options
from prep.options import (Candidate, ImageInfo, Target, assemble, binary_slots, choose_distractors,
                          mutual_modal, nonbinary_slots, open_slots, reject_reason)


def cand(en, zh, sid, ct="Organ", is_list=False):
    from prep.common import norm_en, norm_zh
    return Candidate(key_en=norm_en(en), key_zh=norm_zh(zh), gold_en=en, gold_zh=zh, source_item_id=sid,
                     content_type=ct, is_list=is_list)


def target(gold_en="Liver", gold_zh="肝脏", ct="Organ", is_list=False, iid="slake_xmlab9_3"):
    return Target(item_id=iid, img_name="xmlab9/source.jpg", content_type=ct, is_list=is_list,
                  question_en="What is the largest organ in the picture?", question_zh="图中最大的器官是什么?",
                  gold_en=gold_en, gold_zh=gold_zh)


# ----------------------------------------------------------------------------------------------- assembly
def test_assemble_four_options_d_fixed_and_gold(cfg):
    slots = [{"en": "Liver", "zh": "肝脏", "source": "g"}, {"en": "Heart", "zh": "心脏", "source": "s1"},
             {"en": "Spleen", "zh": "脾脏", "source": "s2"}]
    a = assemble("slake_xmlab1_1", slots, 0, cfg)
    for lang in ("en", "zh"):
        if len(a["options"][lang]) != 4 or a["options"][lang][3] != cfg["option_d_text"][lang]:
            raise AssertionError(a["options"][lang])
    gi = "ABC".index(a["gold_letter"])
    if a["options"]["en"][gi] != "Liver" or a["options"]["zh"][gi] != "肝脏" or a["sources"][gi] != "g":
        raise AssertionError(a)
    # same slot order in both languages: the i-th English and Chinese option come from the same source
    for i in range(3):
        src = a["sources"][i]
        s = next(x for x in slots if x["source"] == src)
        if (a["options"]["en"][i], a["options"]["zh"][i]) != (s["en"], s["zh"]):
            raise AssertionError(f"slot {i} mixes sources: {a}")
    if assemble("slake_xmlab1_1", slots, 0, cfg) != a:
        raise AssertionError("assemble is not deterministic")


def test_assemble_order_varies_over_items(cfg):
    slots = [{"en": "A1", "zh": "甲", "source": "g"}, {"en": "B1", "zh": "乙", "source": "s1"},
             {"en": "C1", "zh": "丙", "source": "s2"}]
    letters = {assemble(f"slake_xmlab{i}_0", slots, 0, cfg)["gold_letter"] for i in range(40)}
    if letters != {"A", "B", "C"}:
        raise AssertionError(f"gold letters over 40 items: {letters}")


@pytest.mark.parametrize("slots,match", [
    ([{"en": "Liver", "zh": "肝脏", "source": "g"}, {"en": "liver", "zh": "心脏", "source": "s"},
      {"en": "Spleen", "zh": "脾脏", "source": "t"}], "en options not distinct"),
    ([{"en": "Liver", "zh": "肝脏", "source": "g"}, {"en": "Heart", "zh": "", "source": "s"},
      {"en": "Spleen", "zh": "脾脏", "source": "t"}], "empty zh option"),
    ([{"en": "Liver", "zh": "肝脏", "source": "g"}, {"en": "Heart", "zh": "心脏", "source": "s"}],
     "need exactly 3"),
])
def test_assemble_refuses_bad_slots(cfg, slots, match):
    with pytest.raises(ValueError, match=match):
        assemble("x", slots, 0, cfg)


# ----------------------------------------------------------------------------------------------- binary
def test_binary_slots_pair_map(cfg):
    slots, gi = binary_slots("Yes", "包含", 1, 1, cfg)
    got = [(s["en"], s["zh"]) for s in slots]
    if got != [("Yes", "包含"), ("No", "不包含"), ("None of the above", "以上都不是")] or gi != 0:
        raise AssertionError(got)
    slots, _ = binary_slots("no", "没有", -1, -1, cfg)
    if [(s["en"], s["zh"]) for s in slots][:2] != [("No", "没有"), ("Yes", "有")]:
        raise AssertionError(slots)


def test_binary_polarity_flip_keeps_one_gold_letter(cfg):
    slots, gi = binary_slots("Yes", "不是", 1, -1, cfg)
    if (slots[gi]["en"], slots[gi]["zh"]) != ("Yes", "不是") or (slots[1]["en"], slots[1]["zh"]) != ("No", "是的"):
        raise AssertionError(slots)


def test_binary_unknown_chinese_gold_raises(cfg):
    with pytest.raises(ValueError, match="in 0 yes/no pairs"):
        binary_slots("Yes", "肝脏", 1, 1, cfg)


# ----------------------------------------------------------------------------------------------- non-binary
def test_nonbinary_two_named_plus_none(cfg):
    pe = parse_named_options("en", "Which organ is abnormal, heart or lung?", cfg)
    pz = parse_named_options("zh", "肺或者心脏哪个是异常的?", cfg)
    slots, gi = nonbinary_slots(pe, pz, "Lung", "肺", cfg)
    got = [(s["en"], s["zh"]) for s in slots]
    if got != [("Heart", "心脏"), ("Lung", "肺"), ("None of the above", "以上都不是")] or gi != 1:
        raise AssertionError((got, gi))


def test_nonbinary_three_named(cfg):
    pe = parse_named_options("en", "Which is the biggest in this image,lung,liver or heart?", cfg)
    pz = parse_named_options("zh", "图中肺、心脏和肝脏哪个更大?", cfg)
    slots, gi = nonbinary_slots(pe, pz, "Liver", "肝脏", cfg)
    if [s["en"] for s in slots] != ["Lung", "Liver", "Heart"] or [s["zh"] for s in slots] != ["肺", "肝脏", "心脏"]:
        raise AssertionError(slots)
    if gi != 1:
        raise AssertionError(gi)


@pytest.mark.parametrize("q_zh,g_en,g_zh,match", [
    ("图中肾脏和脾脏哪个更大?", "Liver", "脾脏", "named options differ"),
    ("图中肝脏和脾脏哪个更大?", "Both", "都是", "gold not a named-option term"),
    ("图中肝脏和脾脏哪个更大?", "Liver", "脾脏", "golds name different options"),
])
def test_nonbinary_unconstructible_reasons(cfg, q_zh, g_en, g_zh, match):
    pe = parse_named_options("en", "Which is bigger in this image, liver or spleen?", cfg)
    pz = parse_named_options("zh", q_zh, cfg)
    out, reason = nonbinary_slots(pe, pz, g_en, g_zh, cfg)
    if out is not None or match not in reason:
        raise AssertionError((out, reason))


# ----------------------------------------------------------------------------------------------- predicate
def test_reject_equal_gold_in_either_language(cfg):
    t = target()
    seps = cfg["list_separators"]
    if reject_reason(cand("Liver", "肝", "s"), t, ImageInfo(), seps) != "equals_gold":
        raise AssertionError("English-equal candidate accepted")
    if reject_reason(cand("Hepar", "肝脏", "s"), t, ImageInfo(), seps) != "equals_gold":
        raise AssertionError("Chinese-equal candidate accepted")
    if reject_reason(cand("Heart", "心脏", "s"), t, ImageInfo(), seps) != "":
        raise AssertionError("valid candidate rejected")


def test_reject_contained_single(cfg):
    t = target(gold_en="Lung", gold_zh="肺")
    r = reject_reason(cand("Left Lung", "左肺", "s"), t, ImageInfo(), cfg["list_separators"])
    if r != "contains_or_contained_in_gold":
        raise AssertionError(r)


def test_reject_gold_of_same_question_in_image(cfg):
    t = target()
    info = ImageInfo(golds_by_question={("en", "what is the largest organ in the picture"): {"liver", "heart"}})
    r = reject_reason(cand("Heart", "心脏", "s"), t, info, cfg["list_separators"])
    if r != "gold_of_same_question_in_image":
        raise AssertionError(r)


def test_reject_list_equal_set_and_subset_but_allow_overlap(cfg):
    seps = cfg["list_separators"]
    t = target(gold_en="Liver, Heart, Spleen", gold_zh="肝脏,心脏,脾脏", is_list=True)
    info = ImageInfo(structures={"en": {"liver", "heart", "spleen"}, "zh": {"肝脏", "心脏", "脾脏"}})
    if reject_reason(cand("Heart, Spleen, Liver", "心脏、脾脏、肝脏", "s", is_list=True), t, info, seps) != "equal_gold_set":
        raise AssertionError("reordered gold list accepted")
    if reject_reason(cand("Liver, Heart", "肝脏,心脏", "s", is_list=True), t, info, seps) != "subset_of_image_structures":
        raise AssertionError("subset of present structures accepted")
    if reject_reason(cand("Lung, Heart", "肺,心脏", "s", is_list=True), t, info, seps) != "":
        raise AssertionError("partial overlap must be allowed")


# ----------------------------------------------------------------------------------------------- selection
def test_choose_same_sources_both_languages(cfg):
    t = target()
    pools = {("Organ", False): [cand("Liver", "肝脏", "slake_xmlab1_1"), cand("Heart", "心脏", "slake_xmlab2_1"),
                                cand("Spleen", "脾脏", "slake_xmlab3_1"), cand("Lung", "肺", "slake_xmlab4_1"),
                                cand("Heart", "心", "slake_xmlab5_1")]}
    sel = choose_distractors(t, pools, ImageInfo(), cfg)
    if sel["unconstructible"] or len(sel["chosen"]) != 2:
        raise AssertionError(sel)
    rej = sum(sel["rejected"]["Organ"].values())
    if rej + sel["survivors"]["Organ"] != 5:
        raise AssertionError(f"predicate not applied to the whole pool: {sel}")
    en = [c.key_en for c in sel["chosen"]]
    if len(set(en)) != 2:
        raise AssertionError(f"duplicate English distractor text: {en}")
    slots, gi = open_slots(t, sel["chosen"])
    a = assemble(t.item_id, slots, gi, cfg)
    by_src = {c.source_item_id: c for c in sel["chosen"]}
    for i, s in enumerate(a["sources"]):
        if s in by_src and (a["options"]["en"][i], a["options"]["zh"][i]) != (by_src[s].gold_en, by_src[s].gold_zh):
            raise AssertionError(f"slot {i}: English and Chinese texts come from different items: {a}")
    if choose_distractors(t, copy.deepcopy(pools), ImageInfo(), cfg)["chosen"] != sel["chosen"]:
        raise AssertionError("selection not deterministic")


def test_substitution_chain_used_and_recorded(cfg):
    t = target(gold_en="Transverse Plane", gold_zh="横断面", ct="Plane")
    pools = {("Plane", False): [cand("Transverse Plane", "横断面", "p1", ct="Plane")],
             ("Modality", False): [cand("CT", "CT", "m1", ct="Modality"), cand("MRI", "MRI", "m2", ct="Modality")]}
    sel = choose_distractors(t, pools, ImageInfo(), cfg)
    if sel["unconstructible"]:
        raise AssertionError(sel)
    chain = cfg["substitution_chain"]["Plane"]
    for s in sel["slots"]:
        if s["used_content_type"] != chain[0] or s["chain_position"] != 1 or s["requested_content_type"] != "Plane" \
                or s["survivors_in_requested_content_type"] != 0:
            raise AssertionError(s)


def test_unconstructible_when_chain_exhausted(cfg):
    t = target(gold_en="Round", gold_zh="圆形", ct="Shape")
    sel = choose_distractors(t, {}, ImageInfo(), cfg)
    if not sel["unconstructible"] or "only 0 of 2" not in sel["reason"]:
        raise AssertionError(sel)


def test_unknown_content_type_raises(cfg):
    with pytest.raises(ValueError, match="no substitution_chain entry"):
        choose_distractors(target(ct="Mystery"), {}, ImageInfo(), cfg)


def test_mutual_modal():
    keys = [("t2", "t2")] * 5 + [("t2", "t1")] + [("t1", "t1")] * 3 + [("x", "y")]
    got = mutual_modal(keys)
    if got != {("t2", "t2"), ("t1", "t1"), ("x", "y")}:
        raise AssertionError(got)


def test_mutual_modal_tie_is_not_modal():
    """The real case: 'upper right' pairs once each with 上部, 右上, 右上部; 上部 pairs with 'upper' twice."""
    keys = [("upper right", "上部"), ("upper right", "右上"), ("upper right", "右上部"),
            ("upper", "上部"), ("upper", "上部")]
    got = mutual_modal(keys)
    if got != {("upper", "上部")}:
        raise AssertionError(got)


# ----------------------------------------------------------------------------------------------- version 2
def test_reordered_list_distractor_is_a_duplicate(cfg):
    t = target(gold_en="Lung, Heart", gold_zh="肺,心脏", is_list=True)
    pools = {("Organ", True): [cand("Liver, Heart, Lung", "肝脏,心脏,肺", "s1", is_list=True),
                               cand("Lung, Liver, Heart", "肺,肝脏,心脏", "s2", is_list=True),
                               cand("Spleen, Liver", "脾脏,肝脏", "s3", is_list=True)]}
    for i in range(20):                                   # every seeded order must avoid the reordered pair
        tt = target(gold_en="Lung, Heart", gold_zh="肺,心脏", is_list=True, iid=f"slake_xmlab{i}_2")
        sel = choose_distractors(tt, pools, ImageInfo(), cfg)
        srcs = {c.source_item_id for c in sel["chosen"]}
        if sel["unconstructible"] or {"s1", "s2"} <= srcs or "s3" not in srcs:
            raise AssertionError(f"{tt.item_id}: chose {srcs}")
    slots = [{"en": "Lung, Heart", "zh": "肺,心脏", "source": "g"},
             {"en": "Liver, Heart, Lung", "zh": "肝脏,心脏,肺", "source": "s1"},
             {"en": "Lung, Liver, Heart", "zh": "肺,肝脏,心脏", "source": "s2"}]
    with pytest.raises(ValueError, match="element sets"):
        assemble("x", slots, 0, cfg)
    if t.is_list is not True:
        raise AssertionError("fixture")


def test_body_region_candidate_rejected_on_its_own_region(cfg):
    seps = cfg["list_separators"]
    t = target(gold_en="Lower Right", gold_zh="右下角", ct="Position")
    brain = Candidate(key_en="brain", key_zh="大脑", gold_en="Brain", gold_zh="大脑", source_item_id="s",
                      content_type="Position", is_list=False, regions=frozenset({"Brain"}))
    if reject_reason(brain, t, ImageInfo(body_region="Brain"), seps) != "body_region_of_image":
        raise AssertionError("the image's own body region accepted as a distractor")
    if reject_reason(brain, t, ImageInfo(body_region="Chest"), seps) != "":
        raise AssertionError("another image's region rejected")


def test_position_pool_split_by_body_region(cfg):
    def reg(en, zh, sid, r):
        return Candidate(key_en=en.lower(), key_zh=zh, gold_en=en, gold_zh=zh, source_item_id=sid,
                         content_type="Position", is_list=False, regions=frozenset({r}) if r else frozenset())
    pool = [reg("Abdomen", "腹部", "a", "Abdomen"), reg("Brain", "大脑", "b", "Brain"),
            reg("Right", "右侧", "r", None), reg("Center", "中部", "c", None)]
    rel = target(gold_en="Left", gold_zh="左侧", ct="Position")
    sel = choose_distractors(rel, {("Position", False): pool}, ImageInfo(), cfg)
    if {c.source_item_id for c in sel["chosen"]} != {"r", "c"}:
        raise AssertionError(f"relative-position item got {[c.gold_en for c in sel['chosen']]}")
    body = Target(item_id="slake_xmlab5_1", img_name="xmlab5/source.jpg", content_type="Position", is_list=False,
                  question_en="Which part of the body does this image belong to?", question_zh="图像里包含的区域属于身体哪个部分?",
                  gold_en="Chest", gold_zh="胸腔", regions=frozenset({"Chest"}))
    sel = choose_distractors(body, {("Position", False): pool}, ImageInfo(), cfg)
    if {c.source_item_id for c in sel["chosen"]} != {"a", "b"}:
        raise AssertionError(f"body-region item got {[c.gold_en for c in sel['chosen']]}")


@pytest.mark.parametrize("lang,gold,expected", [
    ("en", "Chest", "Chest"), ("zh", "胸腔", "Chest"), ("zh", "头部", "Brain"), ("en", "Brain", "Brain"),
    ("en", "Left", None), ("en", "Lower Left Lung", None), ("zh", "左下", None),
])
def test_body_region_of(cfg, lang, gold, expected):
    if body_region_of(lang, gold, cfg) != expected:
        raise AssertionError(f"{lang} {gold!r}: {body_region_of(lang, gold, cfg)} != {expected}")


# ----------------------------------------------------------------------------------------------- lexicon
@pytest.mark.parametrize("lang,q,expected", [
    ("en", "Is the left lung healthy?", ["Left Lung"]),
    ("en", "Are the kidneys healthy?", ["Kidney"]),
    ("en", "Which is bigger, liver or spleen?", ["Liver", "Spleen"]),
    ("en", "What is the effect of the center organ?", []),
    ("zh", "病人的右肺有异常吗?", ["Right Lung"]),
    ("zh", "这张图片中心的器官可以被用来做什么?", []),
    ("zh", "肝脏和脾脏谁的体积大?", ["Liver", "Spleen"]),
])
def test_organs_named(cfg, lang, q, expected):
    got = organs_named(lang, q, cfg)
    if got != expected:
        raise AssertionError(f"{q!r}: {got} != {expected}")


@pytest.mark.parametrize("lang,q,is_presence", [
    ("en", "Does the picture contain liver?", True), ("en", "How many kidneys in this image?", True),
    ("en", "Is the liver healthy?", False), ("zh", "图片中包含肝脏吗?", True), ("zh", "这张图像里有脊髓吗?", True),
    ("zh", "肝脏是健康的吗?", False), ("zh", "病人的右肺有异常吗?", False),
])
def test_presence_questions(cfg, lang, q, is_presence):
    if bool(is_presence_question(lang, q, cfg)) != is_presence:
        raise AssertionError(f"{q!r}: presence {is_presence_question(lang, q, cfg)}")
