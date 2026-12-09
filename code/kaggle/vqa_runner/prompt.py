"""Prompt builder (SPEC.md section 4).

One user turn: the image(s), then "<question in Q-lang>\nA) <opt A in O-lang>\nB) ...\nC) ...\nD) ...\n<instruction
line>". The instruction line (constants.INSTRUCTION_LINE, user decision D16 of 2026-11-11) is the same English line in
every condition, model and item kind. The assistant turn is prefilled with "Answer:" through the processor's own chat
template (continue_final_message), so each model gets its native turn format and the same user content and cue in
every condition. The reproduction gate uses its own published prompt (repro.py), not this one.
"""
from __future__ import annotations

import hashlib

from .constants import CUE, INSTRUCTION_LINE, INSTRUCTION_LINE_DECISION, LETTERS
from .items import condition_langs, images_for


def user_text(item, condition: str) -> str:
    q_lang, o_lang = condition_langs(condition)
    if q_lang not in item.texts or o_lang not in item.texts:
        raise ValueError(f"item {item.item_id}: condition {condition} needs {q_lang},{o_lang}; "
                         f"texts has {sorted(item.texts)}")
    question = item.texts[q_lang]["question"].strip()
    options = item.texts[o_lang]["options"]
    if len(options) != 4:
        raise ValueError(f"item {item.item_id}: {len(options)} options in {o_lang}")
    lines = [question] + [f"{L}) {opt.strip()}" for L, opt in zip(LETTERS, options)] + [INSTRUCTION_LINE]
    return "\n".join(lines)


def instruction_record() -> dict:
    """What every run_config.json, stateless report and pilot/main summary records about the prompt (D16)."""
    return {"prompt_instruction_line": INSTRUCTION_LINE,
            "prompt_instruction_line_sha1": sha1_text(INSTRUCTION_LINE),
            "prompt_instruction_line_decision": INSTRUCTION_LINE_DECISION}


def user_message(text: str, n_images: int) -> dict:
    if n_images < 0:
        raise ValueError(f"n_images {n_images} < 0")
    content = [{"type": "image"} for _ in range(n_images)] + [{"type": "text", "text": text}]
    return {"role": "user", "content": content}


def assistant_message(text: str) -> dict:
    return {"role": "assistant", "content": [{"type": "text", "text": text}]}


def render(processor, messages: list, chat_template=None) -> str:
    """Render messages and prefill the last assistant turn; raise unless the text ends with the cue."""
    if messages[-1]["role"] != "assistant":
        raise ValueError("the last message must be the prefilled assistant turn")
    kwargs = dict(tokenize=False, continue_final_message=True)
    if chat_template is not None:
        kwargs["chat_template"] = chat_template
    rendered = processor.apply_chat_template(messages, **kwargs)
    if not isinstance(rendered, str):
        raise ValueError(f"apply_chat_template returned {type(rendered).__name__}, expected str")
    if not rendered.endswith(CUE):
        raise ValueError(f"rendered prompt does not end with the cue {CUE!r}: tail {rendered[-80:]!r}")
    return rendered


def single_turn_messages(item, condition: str):
    text = user_text(item, condition)
    return [user_message(text, len(images_for(item, condition))), assistant_message(CUE)], text


def sha1_text(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def add_special_tokens_for(tokenizer, rendered: str) -> bool:
    """False when the template already wrote the BOS token (Gemma 3), else True (the tokenizer adds BOS if its
    model expects one). check_bos() verifies the result."""
    bos = tokenizer.bos_token
    return not (bos is not None and rendered.startswith(bos))


def check_bos(tokenizer, input_ids: list, where: str) -> None:
    bos_id = tokenizer.bos_token_id
    if bos_id is None or len(input_ids) < 2:
        return
    if input_ids[0] == bos_id and input_ids[1] == bos_id:
        raise ValueError(f"{where}: doubled BOS token at the start of the input ids")


def check_tail(tokenizer, input_ids: list, where: str) -> None:
    """The processed input must still end with the cue: decode the last tokens and compare."""
    tail = tokenizer.decode(input_ids[-6:], skip_special_tokens=False)
    if not tail.endswith(CUE):
        raise ValueError(f"{where}: processed input ids end with {tail!r}, not the cue {CUE!r}")
