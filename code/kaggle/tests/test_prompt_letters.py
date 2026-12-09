import dataclasses
import os
from pathlib import Path

import pytest

from vqa_runner.constants import INSTRUCTION_LINE, OPTION_D_TEXT
from vqa_runner.items import Item
from vqa_runner.letters import compare_frozen, resolve_letter_ids, standalone_resolution
from vqa_runner.prompt import (add_special_tokens_for, check_bos, render, single_turn_messages, user_message,
                                  user_text)

ITEM = Item(item_id="slake_xmlab1_0", dataset="slake", kind="answerable", twin_id="", image_paths=("a.jpg",),
            texts={"en": {"question": "Is the lung healthy?",
                          "options": ["Yes", "No", "None of the above", OPTION_D_TEXT["en"]]},
                   "zh": {"question": "肺是健康的吗？", "options": ["是的", "不是", "以上都不是", OPTION_D_TEXT["zh"]]}},
            conditions=("EN_EN", "EN_ZH", "ZH_EN", "ZH_ZH"), gold_letter="A", item_type="binary_closed")


LINE = "Answer with the option's letter from the given choices directly."   # D16, verbatim (LLaVA-1.5 mmbench)


def test_user_text_crosses_question_and_option_language():
    t = user_text(ITEM, "ZH_EN")
    expect = ("肺是健康的吗？\nA) Yes\nB) No\nC) None of the above\nD) Cannot be determined from the image\n"
              "Answer with the option's letter from the given choices directly.")
    if t != expect:
        raise AssertionError(repr(t))
    t = user_text(ITEM, "EN_ZH")
    if not (t.startswith("Is the lung healthy?\nA) 是的\n") and t.endswith("D) 无法从图像中确定\n" + LINE)):
        raise AssertionError(repr(t))
    with pytest.raises(ValueError):
        user_text(ITEM, "EN_PT")


@pytest.mark.parametrize("item", [ITEM, dataclasses.replace(ITEM, item_id="slake_xmlab1_0_M", kind="unanswerable",
                                                            twin_id="slake_xmlab1_0", gold_letter="D")])
def test_instruction_line_in_every_condition_after_option_d(item):
    """D16: one fixed English line, its own line right after the option D line, the same in every condition and item
    kind; the rest of the text is the pre-D16 text unchanged."""
    if INSTRUCTION_LINE != LINE:
        raise AssertionError(repr(INSTRUCTION_LINE))
    for cond in ("EN_EN", "EN_ZH", "ZH_EN", "ZH_ZH"):
        q, o = cond.lower().split("_")
        before = "\n".join([item.texts[q]["question"]] + [f"{L}) {x}" for L, x in zip("ABCD", item.texts[o]["options"])])
        t = user_text(item, cond)
        if t != before + "\n" + LINE or t.count(LINE) != 1:
            raise AssertionError((cond, t))
        msgs, text = single_turn_messages(item, cond)
        if text != t or msgs[0]["content"][-1]["text"] != t or msgs[-1]["content"][0]["text"] != "Answer:":
            raise AssertionError((cond, msgs))


def test_added_dataset_conditions_carry_the_same_english_line():
    it = Item(item_id="jmmmu_1", dataset="jmmmu", kind="answerable", twin_id="", image_paths=("a.jpg",),
              texts={"en": {"question": "Q?", "options": ["a", "b", "c", "d"]},
                     "ja": {"question": "問？", "options": ["あ", "い", "う", "え"]}},
              conditions=("EN_EN", "JA_JA"), gold_letter="A", item_type="nonbinary_closed")
    if user_text(it, "JA_JA") != "問？\nA) あ\nB) い\nC) う\nD) え\n" + LINE:
        raise AssertionError(user_text(it, "JA_JA"))


def test_repro_prompt_is_unchanged_by_d16(models_cfg, monkeypatch):
    """The reproduction gate keeps the published study's prompt, byte for byte (models.json repro.prompt_template),
    and its rendered prompt carries no instruction line."""
    import hashlib
    import json

    import vqa_runner.models as M
    from vqa_runner import repro

    want = ("You are a medical AI assistant. Look at the provided medical image and answer the following question.\n"
            "Question: {question}\nProvide only the answer.\nFormat:\nAnswer: [your answer]")
    rep = models_cfg["repro"]
    if rep["prompt_template"] != want or hashlib.sha1(want.encode()).hexdigest() != \
            hashlib.sha1(rep["prompt_template"].encode()).hexdigest():
        raise AssertionError(repr(rep["prompt_template"]))
    seen = {}

    class Proc:
        def apply_chat_template(self, msgs, **kw):
            seen["msgs"] = msgs
            return json.dumps(msgs, ensure_ascii=False)

    class Sc:
        chat_template = None

        def generate(self, rendered, images, where, max_new_tokens, do_sample, seed=None):
            seen["rendered"] = rendered
            return "Yes", 10

    monkeypatch.setattr(M, "prepare_images", lambda paths, root, entry, proc, mp: ([object()], 0))
    s = {"scorer": Sc(), "processor": Proc(), "models_cfg": models_cfg, "study": {"seed": 1}, "entry": {}}
    repro.repro_question(0, {"qid": 7, "img_name": "xmlab1/source.jpg", "question": "Is this a CT image?",
                             "answer": "Yes"}, s, dict(rep, sampling={"enabled": False, "n": 0}), Path("."))
    text = seen["msgs"][0]["content"][-1]["text"]
    if text != want.replace("{question}", "Is this a CT image?") or LINE in seen["rendered"]:
        raise AssertionError(text)


def test_message_shape_images_first():
    m = user_message("q", 2)
    if [c["type"] for c in m["content"]] != ["image", "image", "text"]:
        raise AssertionError(m)


class JinjaProcessor:
    """apply_chat_template as transformers renders it, enough for the prefill logic (continue_final_message)."""

    def __init__(self, template):
        import jinja2

        self.env = jinja2.Environment()
        self.template = template

    def apply_chat_template(self, messages, tokenize=False, continue_final_message=False, chat_template=None):
        txt = self.env.from_string(chat_template or self.template).render(messages=messages, bos_token="<s>",
                                                                          eos_token="</s>")
        if continue_final_message:
            last = messages[-1]["content"][-1]["text"]
            txt = txt[: txt.rindex(last) + len(last)]
        return txt


def test_render_llava_override_prefills_cue(models_cfg):
    tmpl = models_cfg["models"]["llava_med_7b"]["chat_template_override"]
    msgs, _ = single_turn_messages(ITEM, "EN_EN")
    r = render(JinjaProcessor(tmpl), msgs)
    if not r.startswith("[INST] <image>\nIs the lung healthy?\nA) Yes") or not r.endswith(" [/INST] Answer:"):
        raise AssertionError(repr(r))


def test_render_raises_without_cue():
    class Bad:
        def apply_chat_template(self, messages, **kw):
            return "no cue here"

    msgs, _ = single_turn_messages(ITEM, "EN_EN")
    with pytest.raises(ValueError, match="does not end with the cue"):
        render(Bad(), msgs)


def test_bos_logic(fake_tok):
    tok = fake_tok(["<bos>", "x"], bos="<bos>")
    if add_special_tokens_for(tok, "<bos>hello") is not False or add_special_tokens_for(tok, "hello") is not True:
        raise AssertionError("bos flag")
    with pytest.raises(ValueError, match="doubled BOS"):
        check_bos(tok, [tok.bos_token_id, tok.bos_token_id, 5], "t")
    check_bos(tok, [tok.bos_token_id, 5], "t")


def test_letters_spaced_form_with_context(fake_tok):
    tok = fake_tok(["Answer:", " A", " B", " C", " D", "A", "B", "C", "D"])
    res = resolve_letter_ids(tok, "Q\nA) x\nAnswer:")
    if res["spelling"] != "space+letter":
        raise AssertionError(res)
    if res["letter_ids"]["A"] != tok.vocab[" A"] or res["alt_letter_ids"]["A"] != tok.vocab["A"]:
        raise AssertionError(res)


def test_setup_procedure_form_intersection(fake_tok):
    # SETUP section 8 as written intersects the spelling strings (" A" vs " B") and always fails; the fixed code
    # compares the forms
    tok = fake_tok([" A", " B", " C", " D", "A", "B", "C", "D"])
    sa = standalone_resolution(tok)
    if sa["form"] != " {}":
        raise AssertionError(sa)


def test_letters_multi_token_raises(fake_tok):
    tok = fake_tok(["Answer:"])  # " A" is two tokens (" ", "A"), "A" is one: unspaced only
    res = resolve_letter_ids(tok, "Answer:")
    if res["spelling"] != "letter":
        raise AssertionError(res)
    tok2 = fake_tok(["Answer:", "A", "B", "C"])  # letters fine alone but ...
    tok2.encode = lambda s, add_special_tokens=False: [1, 2] if s.strip() in "ABCD" and s.strip() else [3]
    with pytest.raises(ValueError, match="multi-token"):
        standalone_resolution(tok2)


def test_compare_frozen():
    a = {"letter_ids": {"A": 1, "B": 2, "C": 3, "D": 4}, "spelling": "space+letter"}
    compare_frozen(a, {"letter_ids": {"A": 1, "B": 2, "C": 3, "D": 4}, "spelling": "space+letter"}, "t")
    with pytest.raises(RuntimeError):
        compare_frozen(a, {"letter_ids": {"A": 1, "B": 2, "C": 3, "D": 5}, "spelling": "space+letter"}, "t")


HF_HOME = os.environ.get("HF_HOME", "")


@pytest.mark.skipif(not HF_HOME or not list(Path(HF_HOME).glob("hub/models--Qwen--Qwen3-VL-8B-Instruct/snapshots/*")),
                    reason="real Qwen3-VL tokenizer files not in HF_HOME (run tools/probe_models.py first)")
def test_real_qwen_tokenizer_letter_ids(models_cfg):
    from transformers import AutoTokenizer

    snap = list(Path(HF_HOME).glob("hub/models--Qwen--Qwen3-VL-8B-Instruct/snapshots/*"))[0]
    tok = AutoTokenizer.from_pretrained(snap)
    prefix = "<|im_start|>assistant\nAnswer:"
    res = resolve_letter_ids(tok, prefix)
    exp = models_cfg["models"]["qwen3_vl_8b"]["letter_ids"]
    compare_frozen(res, exp, "qwen3")
