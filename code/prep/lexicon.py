"""Text rules driven by study_config.json: yes/no polarity, organ names in questions, presence questions, and the
options named in a non-binary closed question. Pure functions (unit-tested in tests/test_options.py)."""
from __future__ import annotations

import re

from prep.common import norm, norm_en, norm_zh, title_en


# ----------------------------------------------------------------------------------------------- yes / no
def polarity(lang: str, gold: str, cfg: dict):
    """+1 affirmative, -1 negative, None if the gold is not a yes/no answer of that language."""
    if lang == "en":
        g = norm_en(gold)
        if g in cfg["en_yes_no"]["yes"]:
            return 1
        if g in cfg["en_yes_no"]["no"]:
            return -1
        return None
    if lang == "zh":
        g = str(gold).strip()
        for aff, neg in cfg["zh_yes_no_pairs"]:
            if g == aff:
                return 1
            if g == neg:
                return -1
        return None
    raise ValueError(f"unknown language {lang!r}")


def zh_pair_of(gold: str, cfg: dict) -> tuple[str, str]:
    """The [affirmative, negative] pair that contains this Chinese gold; raises if none or several."""
    g = str(gold).strip()
    hits = [tuple(p) for p in cfg["zh_yes_no_pairs"] if g in p]
    if len(hits) != 1:
        raise ValueError(f"Chinese gold {g!r} is in {len(hits)} yes/no pairs (need exactly 1): {hits}")
    return hits[0]


# ----------------------------------------------------------------------------------------------- term finder
def _term_spans(lang: str, text: str, terms: dict) -> list[tuple[int, int, str, str]]:
    """All (start, end, concept, matched_text) occurrences of lexicon terms in text, longest first,
    non-overlapping. English terms match on word boundaries, case-insensitively; Chinese as substrings."""
    t = text if lang == "zh" else text.lower()
    cands = []
    for concept, by_lang in terms.items():
        for term in by_lang.get(lang, []):
            if lang == "en":
                pat = re.compile(r"(?<![a-z0-9])" + re.escape(term.lower()) + r"(?![a-z0-9])")
            else:
                pat = re.compile(re.escape(term))
            for m in pat.finditer(t):
                cands.append((m.start(), m.end(), concept, text[m.start():m.end()]))
    cands.sort(key=lambda c: (-(c[1] - c[0]), c[0]))
    taken: list[tuple[int, int, str, str]] = []
    for c in cands:
        if all(c[1] <= s or c[0] >= e for s, e, _, _ in taken):
            taken.append(c)
    taken.sort(key=lambda c: c[0])
    return taken


def organs_named(lang: str, question: str, cfg: dict) -> list[str]:
    """Canonical organs named in a question, in order of appearance, without repeats."""
    out = []
    for _, _, concept, _ in _term_spans(lang, question, cfg["question_organ_terms"]):
        if concept not in out:
            out.append(concept)
    return out


def screen_terms(cfg: dict) -> dict:
    """The question-screen lexicon: question_organ_terms merged per concept with question_screen.extra_terms
    (modalities, planes, body regions, organ systems and a few disease names that point to an organ)."""
    merged: dict = {}
    for src in (cfg["question_organ_terms"], cfg["question_screen"]["extra_terms"]):
        for concept, by_lang in src.items():
            slot = merged.setdefault(concept, {"en": [], "zh": []})
            for lang in ("en", "zh"):
                for t in by_lang.get(lang, []):
                    if t not in slot[lang]:
                        slot[lang].append(t)
    return merged


def question_concepts(lang: str, question: str, cfg: dict, terms: dict | None = None) -> list[str]:
    """Sorted concepts (organs, modalities, planes, regions, systems) named in a question, for the pair screen.
    The text is NFKC-normalised and lower-cased in both languages (Chinese questions contain 'MRI', 'X光')."""
    terms = screen_terms(cfg) if terms is None else terms
    text = norm(lang, question) if lang == "en" else nfkc_lower(question)
    return sorted({concept for _, _, concept, _ in _term_spans(lang, text, terms)})


def nfkc_lower(s: str) -> str:
    import unicodedata
    return unicodedata.normalize("NFKC", str(s)).lower()


def question_framing(lang: str, question: str, cfg: dict):
    """+1 if the question is framed positively (healthy/normal), -1 if negatively (abnormal/unhealthy/not normal),
    None if it holds no framing term or terms of both kinds. Longest match first, so 'not healthy' and 不健康 are
    negative, and English matches on word boundaries ('normal' does not match inside 'abnormal')."""
    fr = cfg["question_framing"][lang]
    terms = {"negative": {lang: fr["negative"]}, "positive": {lang: fr["positive"]}}
    text = norm(lang, question) if lang == "en" else nfkc_lower(question)
    kinds = {concept for _, _, concept, _ in _term_spans(lang, text, terms)}
    if kinds == {"negative"}:
        return -1
    if kinds == {"positive"}:
        return 1
    return None


def body_region_of(lang: str, gold: str, cfg: dict):
    """The body region (cfg body_regions) that a gold answer names exactly (after normalisation), else None."""
    g = norm(lang, gold)
    hits = [r for r, by_lang in cfg["body_regions"].items() if any(norm(lang, t) == g for t in by_lang[lang])]
    if len(hits) > 1:
        raise ValueError(f"gold {gold!r} ({lang}) names several body regions {hits}; fix body_regions")
    return hits[0] if hits else None


def is_presence_question(lang: str, question: str, cfg: dict) -> list[str]:
    """The presence/count patterns of that language that the question matches (empty list = not presence)."""
    q = question if lang == "zh" else question.lower()
    return [p for p in cfg["presence_patterns"][lang] if re.search(p, q)]


def silhouette_cues(lang: str, question: str, cfg: dict) -> list[str]:
    """Config version 3 (D2): the silhouette_cue patterns of that language that the question matches. A masked twin
    whose question matches in either language asks where the masked organ is, how big or what shape it is, or
    compares its size, which the black outline of the mask can still answer."""
    q = question if lang == "zh" else question.lower()
    return [p for p in cfg["silhouette_cue"][lang] if re.search(p, q)]


def reference_organ_reason(q_en: str, q_zh: str, gold_en: str, gold_zh: str, cfg: dict) -> str:
    """Config version 3 (D2): why the mask of this question's organs would cover a reference organ instead of the
    structure asked about ('' = it would not). (a) The golds of BOTH languages name an organ that the question does
    not name and whose legend values are not all inside the named organs' values (both, so that a Chinese substring
    such as 气管 inside 支气管 'bronchus' does not count); (b) the question matches a relational pattern."""
    named = set(organs_named("en", q_en, cfg)) | set(organs_named("zh", q_zh, cfg))
    gold = set(organs_named("en", gold_en, cfg)) & set(organs_named("zh", gold_zh, cfg))
    vals = cfg["organ_to_legend_values"]
    all_mapped = bool(named) and all(o in vals for o in named)
    inside = {v for o in named for v in vals.get(o, [])}
    outside = sorted(g for g in gold if g not in named and not (g in vals and all_mapped and set(vals[g]) <= inside))
    pats = cfg["reference_organ"]["patterns"]
    rel = [p for p in pats["en"] if re.search(p, q_en.lower())] + [p for p in pats["zh"] if re.search(p, q_zh)]
    why = []
    if outside:
        why.append(f"gold names {outside}, outside the mask of {sorted(named)}")
    if rel:
        why.append(f"relational question (patterns {rel})")
    return "; ".join(why)


# ----------------------------------------------------------------------------------------------- non-binary
def _concept_of(lang: str, span: str, cfg: dict):
    s = norm(lang, span)
    hits = [c for c, by_lang in cfg["closed_option_terms"].items()
            if any(norm(lang, t) == s for t in by_lang.get(lang, []))]
    if len(hits) > 1:
        raise ValueError(f"term {span!r} ({lang}) maps to several concepts {hits}; fix closed_option_terms")
    return hits[0] if hits else None


def parse_named_options(lang: str, question: str, cfg: dict) -> dict:
    """Options named in a non-binary closed question.

    Returns {"ok": bool, "reason": str, "spans": [...], "concepts": [...]} where spans are the option texts as
    they appear in the question and concepts their language-independent identity (closed_option_terms).
    """
    q = str(question).strip()
    if lang == "en":
        if "," not in q:
            return {"ok": False, "reason": "en: no comma introducing the options", "spans": [], "concepts": []}
        seg = q.split(",", 1)[1]
        seg = seg.split("?", 1)[0]
        parts = re.split(r",|\bor\b", seg, flags=re.IGNORECASE)
    elif lang == "zh":
        rule = cfg["nonbinary_parse"]["zh"]
        pos = [(q.find(w), w) for w in rule["stop_words"] if q.find(w) >= 0]
        if not pos:
            return {"ok": False, "reason": "zh: no 哪个/哪一个/谁 in the question", "spans": [], "concepts": []}
        seg = q[:min(pos)[0]]
        for pre in rule["prefixes"]:
            if seg.startswith(pre):
                seg = seg[len(pre):]
                break
        seps = sorted(rule["separators"], key=len, reverse=True)
        parts = re.split("|".join(re.escape(s) for s in seps), seg)
    else:
        raise ValueError(f"unknown language {lang!r}")
    spans = [p.strip(" \t,，、?？") for p in parts]
    spans = [p for p in spans if p]
    if len(spans) < 2:
        return {"ok": False, "reason": f"{lang}: fewer than two options parsed {spans}", "spans": spans,
                "concepts": []}
    concepts = [_concept_of(lang, s, cfg) for s in spans]
    if any(c is None for c in concepts):
        bad = [s for s, c in zip(spans, concepts) if c is None]
        return {"ok": False, "reason": f"{lang}: option text not in closed_option_terms {bad}", "spans": spans,
                "concepts": concepts}
    if len(set(concepts)) != len(concepts):
        return {"ok": False, "reason": f"{lang}: repeated option {concepts}", "spans": spans, "concepts": concepts}
    return {"ok": True, "reason": "", "spans": spans, "concepts": concepts}


def gold_concept(lang: str, gold: str, cfg: dict):
    return _concept_of(lang, gold, cfg)


def display_option(lang: str, span: str) -> str:
    """Display form of an option named in a question: English title case, Chinese verbatim."""
    return title_en(span) if lang == "en" else span.strip()


def norm_any(lang: str, s: str) -> str:
    return norm_en(s) if lang == "en" else norm_zh(s)
