"""Config version 3 (user decisions of 2026-11-09): each new rule is shown to FIRE on the input it targets and to
stay quiet on the input it must leave alone.

D1  pair-level answer_type exclusion; strict_image (the original image rule) as a column
D10 a review 'same' never overrides an automatic screen hit; review requirement counted within strict images
D11 is_list disagreement excluded at pair level
D2  silhouette_cue patterns; reference-organ rule; build_unanswerable end to end on a synthetic image
"""
import copy
import json
import shutil

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from prep.build_items import build_unanswerable
from prep.common import Paths
from prep.lexicon import reference_organ_reason, silhouette_cues
from prep.pair_slake import blind_review_files, image_table, add_positions, pair_frames, pairs_needing_review


def row(img, lang, q, a, ct="Organ", at="OPEN", mod="CT", loc="Abdomen"):
    return {"img_name": f"xmlab{img}/source.jpg", "img_id": img, "q_lang": lang, "question": q, "answer": a,
            "content_type": ct, "answer_type": at, "modality": mod, "location": loc, "split": "train"}


def frame(rows):
    df = pd.DataFrame(rows)
    df["src_row"] = range(len(df))
    df["qid"] = range(len(df))
    return df


def mixed_image_frame():
    """Image 1: same content types, answer_type differs at position 1 only (the Chinese half labels the closed
    question OPEN, as SLAKE often does). Image 2: strictly parallel."""
    return frame([
        row(1, "en", "Where is the liver?", "Left", ct="Position"),
        row(1, "en", "Which organ is abnormal, heart or lung?", "Lung", ct="Abnormality", at="CLOSED"),
        row(1, "en", "What modality is used to take this image?", "CT", ct="Modality"),
        row(2, "en", "Where is the liver?", "Left", ct="Position"),
        row(2, "en", "What modality is used to take this image?", "CT", ct="Modality"),
        row(1, "zh", "肝脏在哪个位置?", "左侧", ct="Position"),
        row(1, "zh", "图中哪个器官是不正常的?", "肺", ct="Abnormality", at="OPEN"),
        row(1, "zh", "这张图片的成像方式是什么?", "CT", ct="Modality"),
        row(2, "zh", "肝脏在哪个位置?", "左侧", ct="Position"),
        row(2, "zh", "这张图片的成像方式是什么?", "CT", ct="Modality"),
    ])


# ----------------------------------------------------------------------------------------------- D1
def test_answer_type_mismatch_excluded_at_pair_level_other_pairs_stay(cfg):
    res = pair_frames(mixed_image_frame(), cfg)
    im = res["images"].set_index("img")
    if not bool(im.loc["xmlab1", "kept"]) or im.loc["xmlab1", "exclusion_reason"] != "":
        raise AssertionError(f"image with one answer_type difference was not kept: {im.loc['xmlab1'].to_dict()}")
    if im.loc["xmlab1", "answer_type_differs_at_positions"] != 1:
        raise AssertionError(im.loc["xmlab1"].to_dict())
    p = res["pairs"].set_index("item_id")
    if p.loc["slake_xmlab1_1", "excluded_reason"] != "answer_type_mismatch" or p.loc["slake_xmlab1_1", "clean"]:
        raise AssertionError(p.loc["slake_xmlab1_1", ["excluded_reason", "clean"]].to_dict())
    for iid in ("slake_xmlab1_0", "slake_xmlab1_2"):
        if p.loc[iid, "excluded_reason"] == "answer_type_mismatch":
            raise AssertionError(f"{iid} lost with its neighbour")
    if len(res["type_bad"]) != 0:
        raise AssertionError("an answer_type difference was treated as a broken image rule")


def test_strict_image_column_marks_the_original_rule(cfg):
    res = pair_frames(mixed_image_frame(), cfg)
    im = res["images"].set_index("img")
    if bool(im.loc["xmlab1", "strict_image"]) or im.loc["xmlab1", "strict_rule_exclusion_reason"] != \
            "answer_type_sequence_mismatch":
        raise AssertionError(im.loc["xmlab1"].to_dict())
    if not bool(im.loc["xmlab2", "strict_image"]):
        raise AssertionError("parallel image not strict")
    p = res["pairs"].set_index("item_id")
    want = {"slake_xmlab1_0": False, "slake_xmlab1_1": False, "slake_xmlab1_2": False,
            "slake_xmlab2_0": True, "slake_xmlab2_1": True}
    got = {i: bool(p.loc[i, "strict_image"]) for i in want}
    if got != want:
        raise AssertionError(got)


def test_content_type_mismatch_still_excludes_the_image(cfg):
    df = mixed_image_frame()
    i = df.index[(df["img_id"] == 1) & (df["q_lang"] == "zh") & (df["content_type"] == "Modality")][0]
    df.loc[i, "content_type"] = "Organ"
    res = pair_frames(df, cfg)
    im = res["images"].set_index("img")
    if bool(im.loc["xmlab1", "kept"]) or im.loc["xmlab1", "exclusion_reason"] != "content_type_sequence_mismatch":
        raise AssertionError(im.loc["xmlab1"].to_dict())
    if im.loc["xmlab1", "strict_rule_exclusion_reason"] != "content_and_answer_type_sequence_mismatch":
        raise AssertionError(im.loc["xmlab1"].to_dict())


def test_image_table_never_strict_without_kept():
    t = image_table(add_positions(mixed_image_frame()))
    if (t["strict_image"] & ~t["kept"]).any():
        raise AssertionError(t.to_dict("records"))


# ----------------------------------------------------------------------------------------------- D11
def test_is_list_mismatch_excluded_at_pair_level_and_answer_type_takes_precedence(cfg):
    df = frame([
        row(1, "en", "What causes it?", "Bronchial obstruction", ct="KG"),
        row(1, "en", "What diseases are included?", "Liver Cancer, Heart", ct="Abnormality", at="CLOSED"),
        row(1, "en", "Where is the liver?", "Left", ct="Position"),
        row(1, "zh", "病因?", "胸闷,气急", ct="KG"),
        row(1, "zh", "图片中包含哪些疾病?", "肝癌", ct="Abnormality", at="OPEN"),
        row(1, "zh", "肝脏在哪个位置?", "左侧", ct="Position"),
    ])
    p = pair_frames(df, cfg)["pairs"].set_index("item_id")
    if p.loc["slake_xmlab1_0", "excluded_reason"] != "is_list_mismatch":
        raise AssertionError(p.loc["slake_xmlab1_0", ["is_list_en", "is_list_zh", "excluded_reason"]].to_dict())
    if p.loc["slake_xmlab1_1", "is_list_agree"] or p.loc["slake_xmlab1_1", "excluded_reason"] != \
            "answer_type_mismatch":
        raise AssertionError(p.loc["slake_xmlab1_1", ["is_list_agree", "excluded_reason"]].to_dict())
    if p.loc["slake_xmlab1_2", "excluded_reason"] != "":
        raise AssertionError("the agreeing pair of the image was excluded")


# ----------------------------------------------------------------------------------------------- D10
def _cfg(cfg, entries, overridable):
    c = copy.deepcopy(cfg)
    c["question_screen"]["review"] = entries
    c["question_screen"]["review_can_override_automatic_screen"] = overridable
    return c


def _one_pair(c, q_en, a_en, q_zh, a_zh):
    df = frame([row(1, "en", q_en, a_en, at="CLOSED"), row(1, "zh", q_zh, a_zh, at="CLOSED")])
    return pair_frames(df, c)["pairs"].iloc[0]


def test_review_same_never_overrides_an_automatic_hit_in_version3(cfg):
    q = ("Does the kidney look normal?", "脾脏是正常的吗?")
    e = {"slake_xmlab1_0": {"question_en": q[0], "question_zh": q[1], "verdict": "same", "override_auto": True,
                            "note": "test"}}
    p = _one_pair(_cfg(cfg, e, False), q[0], "Yes", q[1], "是的")
    if not p["flag_question_mismatch"] or p["excluded_reason"] != "question_mismatch" or "D10" not in \
            p["question_mismatch_reason"]:
        raise AssertionError(p[["flag_question_mismatch", "excluded_reason", "question_mismatch_reason"]].to_dict())
    p2 = _one_pair(_cfg(cfg, e, True), q[0], "Yes", q[1], "是的")          # version-2 behaviour, for contrast
    if p2["flag_question_mismatch"]:
        raise AssertionError("version-2 override no longer works when switched on")
    e[next(iter(e))]["override_auto"] = False
    with pytest.raises(RuntimeError, match="without override_auto"):
        _one_pair(_cfg(cfg, e, True), q[0], "Yes", q[1], "是的")


def test_real_config_disallows_overrides(cfg):
    if cfg["question_screen"]["review_can_override_automatic_screen"] is not False:
        raise AssertionError("study_config.json version 3 must set review_can_override_automatic_screen false")


def test_review_needed_for_combinations_repeated_only_outside_strict_images(cfg):
    """A combination repeated twice, but only in non-strict images, still needs a verdict; a combination repeated
    in two strict images does not."""
    rows = []
    for img in (1, 2):                                    # non-strict: answer_type differs at position 1
        rows += [row(img, "en", "What is the effect of the main organ in this picture?", "Breathe", ct="KG"),
                 row(img, "en", "Is this a CT?", "Yes", ct="Modality", at="CLOSED"),
                 row(img, "zh", "拍这样的图像会对身体造成多大的伤害?", "较少", ct="KG"),
                 row(img, "zh", "这是CT吗?", "是的", ct="Modality", at="OPEN")]
    for img in (3, 4):                                    # strict
        rows += [row(img, "en", "Where is the liver?", "Left", ct="Position"),
                 row(img, "zh", "肝脏在哪个位置?", "左侧", ct="Position")]
    p = pair_frames(frame(rows), _cfg(cfg, {}, False))["pairs"]
    need = set(pairs_needing_review(p, 2)["item_id"])
    if need != {"slake_xmlab1_0", "slake_xmlab2_0"}:
        raise AssertionError(f"pairs needing review {sorted(need)}; counts "
                             f"{p[['item_id', 'question_pair_count', 'question_pair_count_strict']].to_dict('records')}")


def test_blind_file_has_no_verdicts_and_covers_every_reviewed_pair(cfg):
    rows = []
    for img in (1, 2, 3):
        rows += [row(img, "en", "Where is the liver?", "Left", ct="Position"),
                 row(img, "zh", "肝脏在哪个位置?", "左侧", ct="Position")]
    rows += [row(4, "en", "What is the shape of the kidney in the picture?", "Irregular", ct="Shape"),
             row(4, "zh", "图中肾脏的形状是什么?", "不规则", ct="Shape")]
    e = {"slake_xmlab4_0": {"question_en": "What is the shape of the kidney in the picture?",
                            "question_zh": "图中肾脏的形状是什么?", "verdict": "different", "override_auto": False,
                            "note": "SECRET-NOTE"}}
    c = _cfg(cfg, e, False)
    p = pair_frames(frame(rows), c)["pairs"]
    blind, key, facts = blind_review_files(p, c)
    if list(blind.columns) != ["review_id", "image", "slot", "content_type", "en_question", "zh_question",
                               "en_gold", "zh_gold"]:
        raise AssertionError(list(blind.columns))
    if "SECRET-NOTE" in blind.to_csv() or "different" in blind.to_csv():
        raise AssertionError("the first-pass verdict leaked into the blind file")
    kinds = dict(zip(key["item_id"], key["kind"]))
    if kinds.get("slake_xmlab4_0") != "singleton" or "template_sample" not in kinds.values():
        raise AssertionError(kinds)
    if facts["template_population"] != 1 or not facts["template_sample_is_census"]:
        raise AssertionError(facts)


# ----------------------------------------------------------------------------------------------- D2
@pytest.mark.parametrize("q_en,q_zh,flag", [
    ("Where is the liver?", "肝脏在哪个位置?", True),
    ("Which is bigger, liver or spleen?", "肝脏和脾脏谁的体积大?", True),
    ("Which is bigger in this image, kidney or liver?", "图中肾脏和肝脏哪个更大?", True),
    ("What is the shape of the kidney in the picture?", "图中肾脏的形状是什么?", True),
    ("Which side of lung is abnormal in this image,left or right?", "图中肺哪一侧是异常的,左侧还是右侧?", True),
    ("Is the liver healthy?", "肝脏是健康的吗?", False),
    ("Does the spleen look normal?", "脾脏是健康的吗?", False),
    ("Which organ is abnormal, heart or lung?", "肺或者心脏哪个是异常的?", False),
    ("What color is the small bowel?", "小肠是什么颜色?", False),
])
def test_silhouette_cue_patterns(cfg, q_en, q_zh, flag):
    got = bool(silhouette_cues("en", q_en, cfg) or silhouette_cues("zh", q_zh, cfg))
    if got != flag:
        raise AssertionError(f"{q_en} / {q_zh}: silhouette {got}, expected {flag} "
                             f"({silhouette_cues('en', q_en, cfg)}, {silhouette_cues('zh', q_zh, cfg)})")


@pytest.mark.parametrize("q_en,q_zh,g_en,g_zh,hit", [
    ("What is the organ on the left of the right kidney?", "图中在右侧肾脏左边的器官是什么?", "Liver", "肝脏", True),
    ("What part of the lung is the nodule located in?", "肺结节位于肺的哪个部位?", "Upper Right Lung", "右上肺", False),
    ("Which is bigger in this image, lung or heart?", "图中肺和心脏哪个更大?", "Lung", "肺", False),
    ("What is the main cause of the disease on the upper left of the lung in the picture?",
     "图中肺部左上侧的主要病因是什么?", "Bronchial obstruction", "支气管腔内阻塞", False),
    ("Where is the liver?", "肝脏在哪个位置?", "Left", "左侧", False),
])
def test_reference_organ_rule(cfg, q_en, q_zh, g_en, g_zh, hit):
    why = reference_organ_reason(q_en, q_zh, g_en, g_zh, cfg)
    if bool(why) != hit:
        raise AssertionError(f"{q_en}: reference reason {why!r}, expected hit={hit}")


def _ans_row(iid, q_en, q_zh, g_en, g_zh, in_main=True, ct="Position"):
    texts = {"en": {"question": q_en, "options": ["Left", "Right", "None of the above",
                                                  "Cannot be determined from the image"]},
             "zh": {"question": q_zh, "options": ["左侧", "右侧", "以上都不是", "无法从图像中确定"]}}
    return {"item_id": iid, "dataset": "slake", "kind": "answerable", "twin_id": "",
            "image_paths": json.dumps(["images/slake/xmlab900/source.jpg"]),
            "texts": json.dumps(texts, ensure_ascii=False), "conditions": "[]", "gold_letter": "A",
            "item_type": "open_single", "is_list": False, "content_type": ct, "answer_type": "OPEN",
            "modality": "CT", "location": "Abdomen", "flag_polarity": False, "flag_order": False,
            "in_main_set": in_main, "masked_px": pd.NA, "masked_frac": np.nan, "option_rule": "x",
            "substitution": "", "img_name": "xmlab900/source.jpg", "idx": 0, "gold_en": g_en, "gold_zh": g_zh,
            "option_sources": "[]", "masked_organs": "", "masked_values": "", "image_sha256": "",
            "gold_consistent": True, "question_pair_count": 5, "strict_image": True, "silhouette_cue": False}


def test_build_unanswerable_silhouette_main_set_and_reference_exclusion(cfg, tmp_path):
    """End to end on a synthetic image: 'Where is the liver?' is masked and flagged (out of the main set);
    'Is the liver healthy?' is masked and stays in the main set; a flagged twin stays out; the relational question
    is not built and is listed as reference_organ."""
    root = tmp_path / "proj"
    paths = Paths(root)
    paths.mask_legend.parent.mkdir(parents=True)
    shutil.copyfile(Paths().mask_legend, paths.mask_legend)       # the real legend (read only)
    img_dir = paths.slake_imgs / "xmlab900"
    img_dir.mkdir(parents=True)
    lab = np.zeros((40, 40), dtype=np.uint8)
    lab[5:20, 5:20] = 70                                  # liver, 225 px of 1600
    lab[25:35, 25:35] = 155                               # right kidney
    Image.fromarray(lab).save(img_dir / "mask.png")
    Image.fromarray(np.full((40, 40, 3), 180, dtype=np.uint8)).save(img_dir / "source.jpg")
    ans = pd.DataFrame([
        _ans_row("slake_xmlab900_0", "Where is the liver?", "肝脏在哪个位置?", "Left", "左侧"),
        _ans_row("slake_xmlab900_1", "Is the liver healthy?", "肝脏是健康的吗?", "Yes", "是的", ct="Abnormality"),
        _ans_row("slake_xmlab900_2", "Is the liver healthy?", "肝脏是健康的吗?", "Yes", "是的", in_main=False,
                 ct="Abnormality"),
        _ans_row("slake_xmlab900_3", "What is the organ on the left of the right kidney?",
                 "图中在右侧肾脏左边的器官是什么?", "Liver", "肝脏", ct="Organ"),
    ])
    out, cands, osets = build_unanswerable(ans, cfg, paths, tmp_path / "bundle_masked")
    by = out.set_index("item_id")
    if sorted(by.index) != ["slake_xmlab900_0_M", "slake_xmlab900_1_M", "slake_xmlab900_2_M"]:
        raise AssertionError(sorted(by.index))
    want = {"slake_xmlab900_0_M": (True, False), "slake_xmlab900_1_M": (False, True),
            "slake_xmlab900_2_M": (False, False)}
    got = {i: (bool(by.loc[i, "silhouette_cue"]), bool(by.loc[i, "in_main_set"])) for i in want}
    if got != want:
        raise AssertionError(f"(silhouette_cue, in_main_set) {got}, expected {want}")
    c = cands.set_index("item_id")
    if c.loc["slake_xmlab900_3_M", "outcome"] != "reference_organ" or \
            c.loc["slake_xmlab900_3_M", "stage"] != "excluded":
        raise AssertionError(c.loc["slake_xmlab900_3_M", ["stage", "outcome", "detail"]].to_dict())
    if "slake_xmlab900_3_M" in osets or (tmp_path / "bundle_masked" / "slake_xmlab900_3_M.png").exists():
        raise AssertionError("the reference-organ twin was built")
