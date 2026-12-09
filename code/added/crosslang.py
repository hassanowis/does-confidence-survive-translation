"""Automatic cross-language consistency checks for items whose languages come from separate source files
(WorldMedQA-V: one TSV per language; JMMMU: one parquet per language).

The converters compare each language with its own source file; these checks compare the LANGUAGES of one item with
each other, which is what a language comparison needs. Thresholds are pre-registered in added_config.json
("crosslang_checks") before any model ran. A check only proposes candidates: every candidate must be covered by the
pre-registered list of source mismatches (the item is then excluded) or by a reviewed false-positive entry with
its reason, else the build raises. No try/except, no assert (AGENT_BRIEF A9).

Checks
  near_duplicate_question : two items of one source group whose questions are near-identical in one language
                            (character 5-gram Jaccard >= jaccard_high) while the other language differs clearly
                            more (Jaccard lower by at least jaccard_gap). A question copied onto the wrong row in
                            one language file shows up this way; shared vignettes of series questions do not,
                            because they are similar in both languages.
  option_numbers          : for one option letter, a number that occurs only in the English text and a DIFFERENT
                            number that occurs only in the local text (digits after NFKC, thousands/decimal
                            separators between digits removed, Roman numerals II-XIII as numbers). A number on one
                            side only (a number word such as "fifth", or "IV" meaning intravenous) is not a conflict.
  question_numbers        : the same rule on the question text; run only for languages listed in
                            question_number_langs (not Japanese, whose questions write 32万 for 320,000 and give times
                            and dates in other formats, which made the rule unusable there).
  script                  : the local question is written mostly in another script (share of the language's own
                            script among letters below min_script_share; for ja and he), or, for languages written in
                            Latin script (pt, es), the local question or all four options equal the English text.
"""
import re
import unicodedata
from collections import Counter
from itertools import combinations

ROMAN = {"II": 2, "III": 3, "IV": 4, "VI": 6, "VII": 7, "VIII": 8, "IX": 9, "XI": 11, "XII": 12, "XIII": 13}
ROMAN_RE = re.compile(r"(?<![A-Za-z0-9])(XIII|XII|XI|IX|VIII|VII|VI|IV|III|II)(?![A-Za-z0-9])")
# Separators removed between digits, so that 7.38 / 7,37 / 10,000 / 10 000 each become one number.
# English, Japanese, Hebrew: '.' is the decimal mark (always removed between digits), ',' only as a thousands
# separator before exactly three digits (so a list '1,2' stays two numbers). Portuguese, Spanish: ',' is the
# decimal mark and '.' the thousands separator, both removed between digits. A space before exactly three digits
# is a thousands separator in every language.
SEP_RE = {
    "dot_decimal": re.compile(r"(?<=\d)[   ](?=\d{3}(?!\d))|(?<=\d),(?=\d{3}(?!\d))|(?<=\d)\.(?=\d)"),
    "comma_decimal": re.compile(r"(?<=\d)[   ](?=\d{3}(?!\d))|(?<=\d)[.,](?=\d)"),
}
COMMA_DECIMAL_LANGS = {"pt", "es"}
PLACEHOLDER_RE = re.compile(r"<image \d+>")
SCRIPT_RANGES = {
    "ja": [("぀", "ヿ"), ("㐀", "䶿"), ("一", "鿿")],
    "he": [("֐", "׿")],
}


def norm_text(s):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", s).casefold()).strip()


def char_grams(s, n=5):
    t = norm_text(s)
    if len(t) < n:
        return {t}
    return {t[i:i + n] for i in range(len(t) - n + 1)}


def jaccard(a, b):
    u = a | b
    if not u:
        raise ValueError("jaccard of two empty gram sets")
    return len(a & b) / len(u)


def number_tokens(s, lang):
    """Multiset of numbers in a text of language `lang`: NFKC digits (circled and full-width digits become ASCII),
    separators between digits removed per SEP_RE (7.38 -> 738, pt 7,37 -> 737, 10,000 / 10 000 -> 10000), Roman
    numerals II-XIII as numbers."""
    t = unicodedata.normalize("NFKC", s)
    t = SEP_RE["comma_decimal" if lang in COMMA_DECIMAL_LANGS else "dot_decimal"].sub("", t)
    out = Counter(str(int(x)) for x in re.findall(r"\d+", t))
    for r in ROMAN_RE.findall(t):
        out[str(ROMAN[r])] += 1
    return out


def number_conflict(en_text, local_text, lang):
    """(en_only, local_only) when both are non-empty, else None."""
    a, b = number_tokens(en_text, "en"), number_tokens(local_text, lang)
    en_only, loc_only = a - b, b - a
    if en_only and loc_only:
        return dict(sorted(en_only.items())), dict(sorted(loc_only.items()))
    return None


def script_share(s, lang):
    """Share of the language's own script among letters (own + Latin), ignoring JMMMU '<image k>' placeholders."""
    if lang not in SCRIPT_RANGES:
        raise ValueError(f"script_share: no script ranges for language {lang!r}")
    t = PLACEHOLDER_RE.sub("", unicodedata.normalize("NFKC", s))
    latin = sum(1 for ch in t if "a" <= ch.lower() <= "z")
    own = sum(1 for ch in t if any(lo <= ch <= hi for lo, hi in SCRIPT_RANGES[lang]))
    if own + latin == 0:
        return None
    return own / (own + latin)


def detect(group_items, lang, settings):
    """group_items: list of dicts {item_id, en: {question, options}, local: {question, options}} of ONE source group
    (one WorldMedQA-V country, or one JMMMU subject) in source order. Returns a list of detections, each
    {"check", "key", "items", "evidence"}; "key" is the stable id a reviewed false-positive entry refers to."""
    hi, gap = settings["jaccard_high"], settings["jaccard_gap"]
    min_share = settings["min_script_share"]
    out = []
    ge = [char_grams(x["en"]["question"]) for x in group_items]
    gl = [char_grams(x["local"]["question"]) for x in group_items]
    for i, j in combinations(range(len(group_items)), 2):
        je, jl = jaccard(ge[i], ge[j]), jaccard(gl[i], gl[j])
        if max(je, jl) >= hi and abs(je - jl) >= gap:
            a, b = group_items[i]["item_id"], group_items[j]["item_id"]
            out.append({"check": "near_duplicate_question", "key": f"near_duplicate_question:{a}|{b}",
                        "items": [a, b],
                        "evidence": f"question 5-gram Jaccard en {je:.3f}, {lang} {jl:.3f}"})
    for x in group_items:
        iid = x["item_id"]
        for k, letter in enumerate("ABCD"):
            c = number_conflict(x["en"]["options"][k], x["local"]["options"][k], lang)
            if c:
                out.append({"check": "option_numbers", "key": f"option_numbers:{iid}:{letter}", "items": [iid],
                            "evidence": f"option {letter}: numbers only in en {c[0]}, only in {lang} {c[1]}; "
                                        f"en {x['en']['options'][k][:80]!r} / {lang} {x['local']['options'][k][:80]!r}"})
        if lang in settings["question_number_langs"]:
            c = number_conflict(x["en"]["question"], x["local"]["question"], lang)
            if c:
                out.append({"check": "question_numbers", "key": f"question_numbers:{iid}", "items": [iid],
                            "evidence": f"question: numbers only in en {c[0]}, only in {lang} {c[1]}"})
        if lang in SCRIPT_RANGES:
            share = script_share(x["local"]["question"], lang)
            if share is None or share < min_share:
                out.append({"check": "script", "key": f"script:{iid}", "items": [iid],
                            "evidence": f"{lang} question: own-script share {share} (< {min_share})"})
        else:
            if norm_text(x["local"]["question"]) == norm_text(x["en"]["question"]):
                out.append({"check": "script", "key": f"script:{iid}", "items": [iid],
                            "evidence": f"{lang} question equals the English question"})
            elif all(norm_text(a) == norm_text(b) for a, b in zip(x["local"]["options"], x["en"]["options"])):
                out.append({"check": "script", "key": f"script_options:{iid}", "items": [iid],
                            "evidence": f"all four {lang} options equal the English options"})
    return out


def resolve(detections, mismatch_ids, reviewed, where):
    """Every detection must name an item of the pre-registered mismatch list or have a reviewed entry.
    Returns (covered_by_mismatch, covered_by_review). Raises on uncovered detections and on stale review entries
    (a reviewed key that the checks no longer produce)."""
    by_mismatch, by_review, uncovered = [], [], []
    keys = set()
    for d in detections:
        keys.add(d["key"])
        if any(i in mismatch_ids for i in d["items"]):
            by_mismatch.append(d)
        elif d["key"] in reviewed:
            by_review.append(dict(d, review=reviewed[d["key"]]))
        else:
            uncovered.append(d)
    if uncovered:
        lines = "\n".join(f"  {d['key']}: {d['evidence']}" for d in uncovered[:40])
        raise RuntimeError(f"{where}: {len(uncovered)} cross-language check finding(s) are neither in the "
                           f"pre-registered source_mismatch list nor reviewed as false positives in "
                           f"added_config.json:\n{lines}")
    stale = sorted(set(reviewed) - keys)
    if stale:
        raise RuntimeError(f"{where}: reviewed false-positive entries that no check produces any more: {stale}")
    return by_mismatch, by_review
