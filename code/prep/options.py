"""Option construction for SLAKE items (design_v1.tex, Item formats; SPEC.md section 3 and 3.3).

Every item gets four options: A-C are the three content options in one seeded order shared by both languages, and
D is always the fixed "cannot be determined" text. Content options are chosen as SOURCE ITEMS (or, for closed
items, as slots named in the question / yes-no slots), so both languages show the same slots; each language renders
its own text. All functions here are pure (no IO) and unit-tested in tests/test_options.py.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from prep.common import item_rng, list_elements, norm_en, norm_zh
from prep.lexicon import display_option, gold_concept, zh_pair_of

LETTERS = ["A", "B", "C", "D"]


@dataclass(frozen=True)
class Candidate:
    """A distractor candidate: one distinct (English gold, Chinese gold) answer and the source item behind it."""
    key_en: str            # normalised English gold
    key_zh: str            # normalised Chinese gold
    gold_en: str           # display text (the source item's own gold, stripped)
    gold_zh: str
    source_item_id: str
    content_type: str
    is_list: bool
    regions: frozenset = frozenset()   # body regions (cfg body_regions) that the gold names in either language


@dataclass
class ImageInfo:
    """What the image's own annotations say, used by the rejection predicate."""
    golds_by_question: dict = field(default_factory=dict)  # (lang, normalised question) -> set of normalised golds
    structures: dict = field(default_factory=dict)         # lang -> set of normalised elements of non-yes/no golds
    body_region: str | None = None                         # the image's body region (location field, mapped)


@dataclass
class Target:
    item_id: str
    img_name: str
    content_type: str
    is_list: bool
    question_en: str
    question_zh: str
    gold_en: str
    gold_zh: str
    regions: frozenset = frozenset()   # body regions that the target's own gold names


# ----------------------------------------------------------------------------------------------- sources
def mutual_modal(keys: list[tuple[str, str]]) -> set[tuple[str, str]]:
    """The (english, chinese) gold keys whose two sides are each other's UNIQUE most frequent partner, counted over
    the given list of keys (one entry per source pair). A tie is not modal (config version 2): with ties counted,
    'Upper Right' / 上部 was eligible although 'Upper Right' also pairs with 右上 and 上部 also with 'Upper'."""
    from collections import Counter, defaultdict
    e2z, z2e = defaultdict(Counter), defaultdict(Counter)
    for e, z in keys:
        e2z[e][z] += 1
        z2e[z][e] += 1
    out = set()
    for e, z in set(keys):
        top_z = max(e2z[e].values())
        top_e = max(z2e[z].values())
        unique_z = sum(1 for v in e2z[e].values() if v == top_z) == 1
        unique_e = sum(1 for v in z2e[z].values() if v == top_e) == 1
        if e2z[e][z] == top_z and z2e[z][e] == top_e and unique_z and unique_e:
            out.add((e, z))
    return out


def element_sets(lang: str, text: str, separators: dict) -> frozenset:
    """Order-insensitive identity of an option text: its list element set (a single answer is a one-element
    set). Two options with the same element set show the same answer, e.g. 'Lung, Heart' and 'Heart, Lung'."""
    return list_elements(lang, text, separators)


# ----------------------------------------------------------------------------------------------- predicate
def reject_reason(c: Candidate, t: Target, img: ImageInfo, separators: dict) -> str:
    """Why a candidate is rejected as a distractor of target t ('' = accepted). Applied to EVERY candidate before
    any sampling (enumerate-then-filter; no retry loop)."""
    g_en, g_zh = norm_en(t.gold_en), norm_zh(t.gold_zh)
    if c.key_en == g_en or c.key_zh == g_zh:
        return "equals_gold"
    if not t.is_list:
        for a, b in ((c.key_en, g_en), (c.key_zh, g_zh)):
            if a and b and (a in b or b in a):
                return "contains_or_contained_in_gold"
    for lang, q, key in (("en", norm_en(t.question_en), c.key_en), ("zh", norm_zh(t.question_zh), c.key_zh)):
        if key in img.golds_by_question.get((lang, q), set()):
            return "gold_of_same_question_in_image"
    if t.is_list:
        for lang, cand, gold in (("en", c.gold_en, t.gold_en), ("zh", c.gold_zh, t.gold_zh)):
            ce = list_elements(lang, cand, separators)
            ge = list_elements(lang, gold, separators)
            if ce == ge:
                return "equal_gold_set"
            if ce and ce <= img.structures.get(lang, set()):
                return "subset_of_image_structures"
    if img.body_region is not None and img.body_region in c.regions:
        return "body_region_of_image"
    return ""


# ----------------------------------------------------------------------------------------------- selection
def choose_distractors(t: Target, pools: dict, img: ImageInfo, cfg: dict, n_needed: int | None = None) -> dict:
    """Choose the distractor source items of an open item.

    pools: {(content_type, is_list): [Candidate, ...]} in released order. Returns
    {"chosen": [Candidate...], "slots": [{...substitution record...}], "survivors": {ct: n}, "rejected": {ct:
    {reason: n}}, "unconstructible": bool, "reason": str}.
    """
    if n_needed is None:
        n_needed = int(cfg["open_items"]["n_distractors"])
    seps = cfg["list_separators"]
    chain = [t.content_type] + list(cfg["substitution_chain"].get(t.content_type, []))
    if t.content_type not in cfg["substitution_chain"]:
        raise ValueError(f"content_type {t.content_type!r} has no substitution_chain entry; fixed chain has "
                         f"{sorted(cfg['substitution_chain'])}")
    taken_en, taken_zh = {norm_en(t.gold_en)}, {norm_zh(t.gold_zh)}
    taken_set_en, taken_set_zh = {element_sets("en", t.gold_en, seps)}, {element_sets("zh", t.gold_zh, seps)}
    split = set(cfg["open_items"].get("split_pools_by_body_region", []))
    chosen, slots, survivors_by_ct, rejected_by_ct = [], [], {}, {}
    own_survivors = None
    for pos, ct in enumerate(chain):
        if len(chosen) >= n_needed:
            break
        pool = [c for c in pools.get((ct, t.is_list), []) if c.source_item_id != t.item_id]
        if pos == 0 and ct in split:                     # own type split: body-region vs other answers
            pool = [c for c in pool if bool(c.regions) == bool(t.regions)]
        rej = {}
        surv = []
        for c in pool:                                   # predicate on the WHOLE pool first
            r = reject_reason(c, t, img, seps)
            if r:
                rej[r] = rej.get(r, 0) + 1
            else:
                surv.append(c)
        survivors_by_ct[ct] = len(surv)
        rejected_by_ct[ct] = rej
        if pos == 0:
            own_survivors = len(surv)
        rng = item_rng(int(cfg["seed"]), t.item_id, f"distractors|{ct}")
        order = list(range(len(surv)))
        rng.shuffle(order)
        for i in order:                                  # take survivors in seeded order, skip duplicates of text
            if len(chosen) >= n_needed:                  # or of element set (a reordered list is the same answer)
                break
            c = surv[i]
            se, sz = element_sets("en", c.gold_en, seps), element_sets("zh", c.gold_zh, seps)
            if c.key_en in taken_en or c.key_zh in taken_zh or se in taken_set_en or sz in taken_set_zh:
                continue
            chosen.append(c)
            taken_en.add(c.key_en)
            taken_zh.add(c.key_zh)
            taken_set_en.add(se)
            taken_set_zh.add(sz)
            slots.append({"source_item_id": c.source_item_id, "requested_content_type": t.content_type,
                          "used_content_type": ct, "chain_position": pos,
                          "survivors_in_requested_content_type": own_survivors})
    ok = len(chosen) >= n_needed
    return {"chosen": chosen, "slots": slots, "survivors": survivors_by_ct, "rejected": rejected_by_ct,
            "unconstructible": not ok,
            "reason": "" if ok else (f"only {len(chosen)} of {n_needed} distractors after the substitution chain "
                                     f"{chain}; survivors per content type {survivors_by_ct}")}


# ----------------------------------------------------------------------------------------------- assembly
def assemble(item_id: str, content_slots: list[dict], gold_index: int, cfg: dict) -> dict:
    """Shuffle the three content slots with the item's seeded RNG (same order for both languages) and append D.

    content_slots: [{"en": str, "zh": str, "source": str}, ...] (exactly three); gold_index: which of them is
    correct. Returns options per language, the gold letter and the slot order.
    """
    if len(content_slots) != 3:
        raise ValueError(f"{item_id}: {len(content_slots)} content options, need exactly 3 (+ D)")
    if not 0 <= gold_index < 3:
        raise ValueError(f"{item_id}: gold index {gold_index} outside 0..2")
    seps = cfg["list_separators"]
    for lang, nf in (("en", norm_en), ("zh", norm_zh)):
        texts = [nf(s[lang]) for s in content_slots]
        if any(not x for x in texts):
            raise ValueError(f"{item_id}: empty {lang} option in {content_slots}")
        if len(set(texts)) != 3:
            raise ValueError(f"{item_id}: {lang} options not distinct: {[s[lang] for s in content_slots]}")
        sets = [element_sets(lang, s[lang], seps) for s in content_slots]
        if len(set(sets)) != 3:
            raise ValueError(f"{item_id}: {lang} options not distinct as element sets (a reordered list): "
                             f"{[s[lang] for s in content_slots]}")
    order = [0, 1, 2]
    item_rng(int(cfg["seed"]), item_id, "order").shuffle(order)
    opts = {lang: [content_slots[i][lang] for i in order] + [cfg["option_d_text"][lang]] for lang in ("en", "zh")}
    gold_letter = LETTERS[order.index(gold_index)]
    return {"options": opts, "gold_letter": gold_letter, "order": order,
            "sources": [content_slots[i]["source"] for i in order]}


def binary_slots(gold_en: str, gold_zh: str, pol_en: int, pol_zh: int, cfg: dict) -> tuple[list[dict], int]:
    """Yes / no / none-of-the-above. The gold slot shows each language's own gold (English canonical Yes/No) and
    the complement slot its opposite, so the gold letter is language-independent even for a polarity-flagged pair
    (whose two golds have opposite polarity; such pairs are out of the main set)."""
    disp = cfg["en_yes_no"]["display"]
    en_gold = disp["yes"] if pol_en == 1 else disp["no"]
    en_comp = disp["no"] if pol_en == 1 else disp["yes"]
    aff, neg = zh_pair_of(gold_zh, cfg)
    zh_gold = gold_zh.strip()
    zh_comp = neg if zh_gold == aff else aff
    none = cfg["none_of_the_above_text"]
    slots = [{"en": en_gold, "zh": zh_gold, "source": "gold"},
             {"en": en_comp, "zh": zh_comp, "source": "yes_no_complement"},
             {"en": none["en"], "zh": none["zh"], "source": "none_of_the_above"}]
    return slots, 0


def nonbinary_slots(parse_en: dict, parse_zh: dict, gold_en: str, gold_zh: str, cfg: dict):
    """The options named in the question, aligned by concept; 'none of the above' fills an empty third slot.
    Returns (slots, gold_index) or (None, reason)."""
    if not parse_en.get("ok") or not parse_zh.get("ok"):
        return None, "named options could not be parsed in both languages: " + "; ".join(
            p.get("reason", "") for p in (parse_en, parse_zh) if not p.get("ok"))
    ce, cz = parse_en["concepts"], parse_zh["concepts"]
    if set(ce) != set(cz):
        return None, f"named options differ between languages: en {ce} zh {cz}"
    if len(ce) not in (2, 3):
        return None, f"{len(ce)} named options; only 2 or 3 fit in slots A-C"
    g_en, g_zh = gold_concept("en", gold_en, cfg), gold_concept("zh", gold_zh, cfg)
    if g_en is None or g_zh is None:
        return None, f"gold not a named-option term: en {gold_en!r}->{g_en} zh {gold_zh!r}->{g_zh}"
    if g_en != g_zh:
        return None, f"golds name different options: en {g_en} zh {g_zh}"
    if g_en not in ce:
        return None, f"gold {g_en} is not among the named options {ce}"
    zh_span = dict(zip(cz, parse_zh["spans"]))
    slots = [{"en": display_option("en", s), "zh": display_option("zh", zh_span[c]), "source": f"named:{c}"}
             for c, s in zip(ce, parse_en["spans"])]
    gold_index = ce.index(g_en)
    if len(slots) == 2:
        none = cfg["none_of_the_above_text"]
        slots.append({"en": none["en"], "zh": none["zh"], "source": "none_of_the_above"})
    return slots, gold_index


def open_slots(t: Target, chosen: list[Candidate]) -> tuple[list[dict], int]:
    slots = [{"en": t.gold_en.strip(), "zh": t.gold_zh.strip(), "source": t.item_id}]
    slots += [{"en": c.gold_en, "zh": c.gold_zh, "source": c.source_item_id} for c in chosen]
    return slots, 0
