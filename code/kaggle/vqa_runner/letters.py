"""Resolve the four option-letter token ids once per model (AGENT_BRIEF A4a, SETUP_AND_RESOURCES section 8).

Two steps, both must pass:
1. The SETUP procedure: each letter in both spellings ("A" and " A") encoded alone; single-token spellings kept;
   the four letters must share one single-token spelling; the spaced form is preferred.
2. The context check: after the real rendered prompt (which ends with "Answer:"), the letter written with a space
   and without one must add exactly one token and leave the prompt's tokens unchanged. The frozen form is the
   spaced one when all four letters pass it, else the unspaced one; the frozen ids must be ids that step 1 found.

Step 2 exists because SentencePiece tokenizers (Mistral, Gemma) encode " A" alone as two tokens ("_", "_A") while
"Answer: A" ends in the single token "_A": the token the model emits after the cue is what must be read.
The ids of the other spelling are kept (alt_letter_ids) so the mass on them can be logged on every item.
"""
from __future__ import annotations

from .constants import LETTERS

FORMS = {"space+letter": " {}", "letter": "{}"}


def _enc(tokenizer, s):
    return list(tokenizer.encode(s, add_special_tokens=False))


def standalone_resolution(tokenizer):
    """SETUP section 8 resolve_letter_ids, returning the per-letter candidates as well."""
    chosen, cands_all = {}, {}
    for L in LETTERS:
        cands = {s: _enc(tokenizer, s) for s in (L, " " + L)}
        cands_all[L] = cands
        single = {s: t for s, t in cands.items() if len(t) == 1}
        if not single:
            raise ValueError(f"option letter {L!r} is multi-token in both spellings: {cands}. The lettered "
                             f"instrument does not work with this tokenizer. Report and stop.")
        chosen[L] = single
    # SETUP section 8 intersects set(v) of {spelling: ids}, i.e. the strings " A" vs " B", which never intersect
    # (found by running it: every tokenizer failed). The intended comparison is of the FORM, " {}" or "{}".
    forms = [{s.replace(L, "{}") for s in v} for L, v in chosen.items()]
    common = set.intersection(*forms)
    if not common:
        raise ValueError(f"the four letters have no single-token spelling in common: "
                         f"{ {L: sorted(v) for L, v in chosen.items()} }. Report and stop.")
    form = " {}" if " {}" in common else "{}"
    ids = {L: chosen[L][form.format(L)][0] for L in LETTERS}
    return {"ids": ids, "form": form, "candidates": cands_all, "common_single_forms": sorted(common)}


def context_resolution(tokenizer, rendered_prefix: str):
    base = _enc(tokenizer, rendered_prefix)
    out = {}
    for name, form in FORMS.items():
        per = {}
        for L in LETTERS:
            full = _enc(tokenizer, rendered_prefix + form.format(L))
            if full[:len(base)] == base and len(full) == len(base) + 1:
                per[L] = {"ok": True, "id": full[-1]}
            else:
                per[L] = {"ok": False, "tail": full[max(0, len(base) - 2):]}
        out[name] = per
    return out


def resolve_letter_ids(tokenizer, rendered_prefix: str) -> dict:
    sa = standalone_resolution(tokenizer)
    ctx = context_resolution(tokenizer, rendered_prefix)
    complete = {name: all(ctx[name][L]["ok"] for L in LETTERS) for name in FORMS}
    if complete["space+letter"]:
        spelling = "space+letter"
    elif complete["letter"]:
        spelling = "letter"
    else:
        raise ValueError(f"no spelling of the letters adds exactly one token after the cue: {ctx}")
    ids = {L: ctx[spelling][L]["id"] for L in LETTERS}
    if len(set(ids.values())) != 4:
        raise ValueError(f"the four letters resolve to repeated ids {ids}")
    standalone_single_ids = {L: {t[0] for t in sa["candidates"][L].values() if len(t) == 1} for L in LETTERS}
    off = {L: ids[L] for L in LETTERS if ids[L] not in standalone_single_ids[L]}
    if off:
        raise ValueError(f"context ids {off} are not single-token encodings of the letters alone "
                         f"({standalone_single_ids}); the tokenizer is not behaving as SETUP section 8 expects")
    other = "letter" if spelling == "space+letter" else "space+letter"
    alt, alt_source = None, None
    if complete[other]:
        cand = {L: ctx[other][L]["id"] for L in LETTERS}
        if all(cand[L] != ids[L] for L in LETTERS):
            alt, alt_source = cand, f"context, {other}"
    if alt is None:
        cand = {}
        for L in LETTERS:
            diff = sorted(standalone_single_ids[L] - {ids[L]})
            if len(diff) == 1:
                cand[L] = diff[0]
        if len(cand) == 4:
            alt, alt_source = cand, "standalone single-token spelling with other ids"
    if alt is not None and len(set(alt.values())) != 4:
        raise ValueError(f"alternative letter ids repeat: {alt}")
    tokens = {L: tokenizer.convert_ids_to_tokens(ids[L]) for L in LETTERS}
    return {
        "letter_ids": ids,
        "spelling": spelling,
        "tokens": tokens,
        "alt_letter_ids": alt,
        "alt_tokens": ({L: tokenizer.convert_ids_to_tokens(alt[L]) for L in LETTERS} if alt else None),
        "alt_source": alt_source if alt else "no alternative single-token spelling with other ids",
        "standalone_setup_form": sa["form"],
        "standalone_setup_ids": sa["ids"],
        "standalone_candidates": sa["candidates"],
        "context_check": ctx,
    }


def compare_frozen(new: dict, frozen: dict, where: str) -> None:
    """Resume and expected-id checks: the ids and spelling must be identical."""
    a = {k: int(v) for k, v in new["letter_ids"].items()}
    b = {k: int(v) for k, v in frozen["letter_ids"].items()}
    if a != b or new["spelling"] != frozen["spelling"]:
        raise RuntimeError(f"{where}: letter ids {a} / spelling {new['spelling']!r} differ from the frozen "
                           f"{b} / {frozen['spelling']!r}")
