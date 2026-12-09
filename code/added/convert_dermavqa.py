"""DermaVQA iiyi validation + test (156 human-translated cases, Chinese/English/Spanish) -> added item rows.

Rules (added_config.json "dermavqa", fixed before any model ran):
  question  : query title, newline, query content in each language (dataset text; no study-written words). The
              title/content pattern must match English's in every language; a language that lacks a part the
              English query has (or has one English lacks) is dropped for that item and listed.
  gold      : among the responses the dataset flags contains_freq_ans == 1.0 ("most frequent answer") that have
              text in all three languages and are not agreement-only replies ('Agreed.', 同意), the one whose
              normalised English text is most frequent among them; ties -> shortest English text -> source order.
              The SAME response object gives the option text in all three languages, so the correct option is a
              human translation in each language. Optional fallback for unflagged cases (config switch): the unique
              most frequent English text with count >= 2. User decision D8 (2026-11-09): the fallback is OFF.
  user exclusions: cases listed in dermavqa.excluded_cases (D8: ENC00967, whose flagged responses are all
              agreement-only, so its correct option would be 'Agreed.') are excluded before any other check and
              listed with the decision as the reason; the automatic gold rule's result goes into the detail.
  distractors: gold options of three other constructible cases, in a seeded order, rejecting any candidate whose
              normalised English/Chinese text equals, contains or is contained in a response of the current case
              (it might be correct for this image), duplicates an option already chosen, or is inadmissible: a
              negation or hedge in its first sentence ('It doesn't look like herpes zoster', 'not necessarily
              tinea manus'), test-first advice that defers the diagnosis, or an agreement-only reply.
  letters   : seeded order shared by all languages.
Cases that cannot be built are listed in the exclusions with their reason. The 842 machine-translated training
cases are never read.
"""
import json
import re
import zipfile
from pathlib import Path

from common import LETTERS, check_image, item_rng, join_query, make_row, query_pattern, write_bundle_image

DATASET = "dermavqa"
LANGS = ["en", "zh", "es"]
MIN_EN = 4
MIN_ZH = 2

REASON_NO_FLAG = "no response flagged contains_freq_ans == 1"
REASON_NO_FULL_TEXT = "flagged responses lack text in all three languages"
REASON_ONLY_AGREEMENT = "flagged responses are agreement-only replies"
CASE_ID = re.compile(r"ENC\d{5}")


def norm(s):
    return re.sub(r"\s+", " ", s.casefold()).strip(" .。!！?？,，;；:：")


def en_overlap(a, b):
    """Equal, or one contains the other on word boundaries (both at least MIN_EN characters)."""
    if not a or not b:
        return False
    if a == b:
        return True
    if len(a) < MIN_EN or len(b) < MIN_EN:
        return False
    short, long_ = (a, b) if len(a) <= len(b) else (b, a)
    return re.search(r"(?<!\w)" + re.escape(short) + r"(?!\w)", long_) is not None


def zh_overlap(a, b):
    if not a or not b:
        return False
    if a == b:
        return True
    if len(a) < MIN_ZH or len(b) < MIN_ZH:
        return False
    return a in b or b in a


class Rules:
    """Compiled pre-registered patterns of added_config.json dermavqa (agreement_only, inadmissible_distractor)."""

    def __init__(self, dcfg):
        ag = dcfg["agreement_only"]
        ina = dcfg["inadmissible_distractor"]
        self.agree_en = re.compile(ag["en"])
        self.agree_zh = re.compile(ag["zh"])
        self.split_en = re.compile(ina["first_sentence_split_en"])
        self.split_zh = re.compile(ina["first_sentence_split_zh"])
        self.neg_en = re.compile(ina["negation_hedge_en"], re.IGNORECASE)
        self.neg_zh = re.compile(ina["negation_hedge_zh"])
        self.test_en = re.compile(ina["test_first_en"], re.IGNORECASE)
        self.test_zh = re.compile(ina["test_first_zh"])
        fb = dcfg["unflagged_majority_fallback"]
        if fb["enabled"] not in (True, False):
            raise ValueError(f"dermavqa.unflagged_majority_fallback.enabled is {fb['enabled']!r}, expected a boolean")
        self.fallback = fb["enabled"]
        if "excluded_cases" not in dcfg:
            raise ValueError(f"dermavqa.excluded_cases missing; keys {sorted(dcfg)}")
        exc = dcfg["excluded_cases"]
        if not isinstance(exc, dict):
            raise ValueError(f"dermavqa.excluded_cases is {type(exc).__name__}, expected an object id -> reason")
        bad = {k: v for k, v in exc.items()
               if not CASE_ID.fullmatch(str(k)) or not isinstance(v, str) or not v.strip()}
        if bad:
            raise ValueError(f"dermavqa.excluded_cases entries need an id ENC<5 digits> and a non-empty reason: {bad}")
        self.excluded_cases = dict(exc)

    def agreement_only(self, en, zh):
        return bool(self.agree_en.fullmatch(norm(en)) or self.agree_zh.fullmatch(norm(zh)))

    def first_sentences(self, en, zh):
        return self.split_en.split(en.strip(), maxsplit=1)[0].strip(), self.split_zh.split(zh.strip(), maxsplit=1)[0].strip()

    def inadmissible(self, en, zh):
        """Reason string if a text may not serve as a distractor, else None."""
        if self.agreement_only(en, zh):
            return "agreement_only"
        fe, fz = self.first_sentences(en, zh)
        if self.neg_en.search(fe) or self.neg_zh.search(fz):
            return "negation_or_hedge"
        if self.test_en.search(fe) or self.test_zh.search(fz):
            return "test_first_advice"
        return None


def _full(x):
    return all(x[f"content_{l}"].strip() for l in LANGS)


def fallback_candidate(rec, rules):
    """Unflagged-majority fallback: (index, response, count) of the unique most frequent normalised English text with
    count >= 2 among non-agreement responses with text in all three languages (within that group the shortest
    English text, then source order); None if there is none."""
    pool = [(i, x) for i, x in enumerate(rec["responses"])
            if _full(x) and not rules.agreement_only(x["content_en"], x["content_zh"])]
    counts = {}
    for _, x in pool:
        k = norm(x["content_en"])
        counts[k] = counts.get(k, 0) + 1
    if not counts:
        return None
    top = max(counts.values())
    tops = [k for k, v in counts.items() if v == top]
    if top < 2 or len(tops) != 1:
        return None
    group = [(i, x) for i, x in pool if norm(x["content_en"]) == tops[0]]
    i, x = min(group, key=lambda t: (len(t[1]["content_en"].strip()), t[0]))  # same tie-break as the flagged rule
    return i, x, top


def pick_gold(rec, rules):
    """Return (response_index, response, info). On failure (None, None, info) with info['reason'] one of the
    REASON_* constants, and info['fallback'] describing what the unflagged-majority fallback would give."""
    flagged = [(i, x) for i, x in enumerate(rec["responses"]) if x["contains_freq_ans"] == 1.0]
    full = [(i, x) for i, x in flagged if _full(x)]
    agree = [(i, x) for i, x in full if rules.agreement_only(x["content_en"], x["content_zh"])]
    cand = [(i, x) for i, x in full if not rules.agreement_only(x["content_en"], x["content_zh"])]
    base = {"flagged": len(flagged), "flagged_full_text": len(full), "flagged_agreement_only": len(agree)}
    if cand:
        counts = {}
        for _, x in cand:
            k = norm(x["content_en"])
            counts[k] = counts.get(k, 0) + 1
        ranked = sorted(cand, key=lambda t: (-counts[norm(t[1]["content_en"])], len(t[1]["content_en"].strip()), t[0]))
        i, x = ranked[0]
        top = counts[norm(x["content_en"])]
        info = dict(base, gold_source="flagged", group_count=top,
                    tied_groups=sum(1 for v in counts.values() if v == top), chosen_index=i)
        return i, x, info
    if not flagged:
        reason = REASON_NO_FLAG
    elif not full:
        reason = REASON_NO_FULL_TEXT
    else:
        reason = REASON_ONLY_AGREEMENT
    fb = fallback_candidate(rec, rules)
    fb_desc = None if fb is None else {"chosen_index": fb[0], "group_count": fb[2], "text_en": fb[1]["content_en"].strip()}
    if fb is not None and rules.fallback:
        info = dict(base, gold_source="unflagged_majority_fallback", group_count=fb[2], tied_groups=1,
                    chosen_index=fb[0], unflagged_reason=reason)
        return fb[0], fb[1], info
    return None, None, dict(base, reason=reason, fallback=fb_desc)


def convert(root, cfg, bundle_root):
    dcfg = cfg["dermavqa"]
    rules = Rules(dcfg)
    expected = cfg["expected_table_I"]["dermavqa"]
    seed = cfg["seed"]
    raw = Path(root) / "data" / "added" / "raw"
    cases = []
    split_counts = {}
    for split, rel in dcfg["files"].items():
        recs = json.loads((raw / rel).read_text(encoding="utf-8"))
        split_counts[split] = len(recs)
        for r in recs:
            cases.append((split, r))
    if split_counts.get("valid") != expected["valid"] or split_counts.get("test") != expected["test"]:
        raise RuntimeError(f"DermaVQA split sizes {split_counts}, Table I says valid {expected['valid']} "
                           f"test {expected['test']}")
    ids = [r["encounter_id"] for _, r in cases]
    if len(set(ids)) != len(ids):
        raise RuntimeError(f"duplicate encounter ids across DermaVQA splits: {len(ids) - len(set(ids))}")
    unknown = sorted(set(rules.excluded_cases) - set(ids))
    if unknown:
        raise RuntimeError(f"dermavqa.excluded_cases names {unknown}, which are not DermaVQA valid/test cases "
                           f"({len(ids)} cases read)")

    exclusions = []
    golds = {}
    gold_info = {}
    fallback_would_add = []
    case_langs = {}
    user_excluded = {}
    for split, r in cases:
        eid = r["encounter_id"]
        if eid in rules.excluded_cases:
            # user decision: excluded before any other check; the detail records what the automatic rule gives
            _, rx, rinfo = pick_gold(r, rules)
            flagged = [x for x in r["responses"] if x["contains_freq_ans"] == 1.0]
            detail = {"automatic_gold_rule": rinfo["reason"] if rx is None else "would build an item",
                      "automatic_gold_rule_text_en": None if rx is None else rx["content_en"].strip(),
                      "flagged_responses_en": [x["content_en"].strip() for x in flagged],
                      "flagged_responses_zh": [x["content_zh"].strip() for x in flagged],
                      "unflagged_majority_fallback": rinfo.get("fallback")}
            exclusions.append({"dataset": DATASET, "source_id": eid, "stage": "gold",
                               "reason": rules.excluded_cases[eid],
                               "detail": json.dumps(detail, ensure_ascii=False)})
            user_excluded[eid] = detail["automatic_gold_rule"]
            continue
        # query-part rule: languages whose title/content pattern differs from English are dropped for this item
        pats = {l: query_pattern(r[f"query_title_{l}"], r[f"query_content_{l}"], f"{eid}/{l}") for l in LANGS}
        others_same = [l for l in LANGS[1:] if pats[l] == pats["en"]]
        if not others_same:
            exclusions.append({"dataset": DATASET, "source_id": eid, "stage": "question",
                               "reason": "query title/content pattern of English differs from every other language",
                               "detail": json.dumps(pats)})
            continue
        i, x, info = pick_gold(r, rules)
        if x is None:
            detail = {k: v for k, v in info.items() if k != "reason"}
            exclusions.append({"dataset": DATASET, "source_id": eid, "stage": "gold", "reason": info["reason"],
                               "detail": json.dumps(detail, ensure_ascii=False)})
            if info["fallback"] is not None:
                fallback_would_add.append({"encounter_id": eid, **info["fallback"]})
            continue
        langs = ["en"] + others_same
        for l in LANGS[1:]:
            if l not in others_same:
                exclusions.append({"dataset": DATASET, "source_id": f"{eid}_{l}", "stage": "language",
                                   "reason": "query title/content pattern differs from English (language dropped "
                                             "for this item)",
                                   "detail": f"pattern (title present, content present): en {pats['en']}, {l} {pats[l]}"})
        case_langs[eid] = langs
        golds[eid] = {l: x[f"content_{l}"].strip() for l in LANGS}
        gold_info[eid] = info

    zf = zipfile.ZipFile(raw / dcfg["zip"])
    zip_names = {n.rsplit("/", 1)[-1]: n for n in zf.namelist() if not n.endswith("/")}
    rows = []
    rejections = {"equal_or_contains_case_response_en": 0, "equal_or_contains_case_response_zh": 0,
                  "duplicate_option": 0, "inadmissible_agreement_only": 0, "inadmissible_negation_or_hedge": 0,
                  "inadmissible_test_first_advice": 0}
    inadmissible_pool = {}
    for eid, g in golds.items():
        why = rules.inadmissible(g["en"], g["zh"])
        if why:
            inadmissible_pool[eid] = why
    len_gold, len_distr = [], []
    n_images = 0
    multi_member_groups = 0
    for split, r in cases:
        eid = r["encounter_id"]
        if eid not in golds:
            continue
        langs = case_langs[eid]
        item_id = f"{DATASET}_{eid}"
        rng = item_rng(seed, item_id)
        case_en = [norm(x["content_en"]) for x in r["responses"] if x["content_en"].strip()]
        case_zh = [norm(x["content_zh"]) for x in r["responses"] if x["content_zh"].strip()]
        chosen = [golds[eid]]
        chosen_ids = [eid]
        others = sorted(k for k in golds if k != eid)
        rng.shuffle(others)
        for cand in others:
            if len(chosen) == 4:
                break
            g = golds[cand]
            ge, gz = norm(g["en"]), norm(g["zh"])
            if cand in inadmissible_pool:
                rejections["inadmissible_" + inadmissible_pool[cand]] += 1
                continue
            if any(en_overlap(ge, c) for c in case_en):
                rejections["equal_or_contains_case_response_en"] += 1
                continue
            if any(zh_overlap(gz, c) for c in case_zh):
                rejections["equal_or_contains_case_response_zh"] += 1
                continue
            if any(norm(g[l]) == norm(o[l]) for o in chosen for l in LANGS):
                rejections["duplicate_option"] += 1
                continue
            chosen.append(g)
            chosen_ids.append(cand)
        if len(chosen) < 4:
            exclusions.append({"dataset": DATASET, "source_id": eid, "stage": "distractors",
                               "reason": "fewer than three admissible distractors",
                               "detail": f"found {len(chosen) - 1} of 3 among {len(others)} other cases"})
            continue
        order = list(range(4))
        rng.shuffle(order)
        opts = [chosen[k] for k in order]
        gold_letter = LETTERS[order.index(0)]
        texts = {}
        for l in langs:
            texts[l] = {"question": join_query(r[f"query_title_{l}"], r[f"query_content_{l}"], f"{item_id}/{l}"),
                        "options": [o[l] for o in opts]}
        paths = []
        for img in r["image_ids"]:
            if img not in zip_names:
                raise RuntimeError(f"{eid}: image {img} not in {dcfg['zip']}")
            if f"/images_{split}/" not in zip_names[img]:
                raise RuntimeError(f"{eid}: image {img} found at {zip_names[img]}, expected the images_{split} folder")
            data = zf.read(zip_names[img])
            check_image(data, f"{eid}/{img}")
            paths.append(write_bundle_image(bundle_root, DATASET, img, data))
        n_images += len(paths)
        info = gold_info[eid]
        if info["group_count"] >= 2:
            multi_member_groups += 1
        len_gold.append(len(golds[eid]["en"]))
        len_distr.extend(len(golds[c]["en"]) for c in chosen_ids[1:])
        text_source = {"en": "dataset (human translation, medical translator)",
                       "zh": "dataset (original Chinese)",
                       "es": "dataset (human translation; translator not named)"}
        row = make_row(
            item_id=item_id, dataset=DATASET, image_paths_by_lang={l: paths for l in langs}, texts=texts,
            languages=langs, gold_letter=gold_letter, item_type="open_single", content_type="dermatology_query",
            answer_type="OPEN", modality="user_photo", location="not_recorded", in_main_set=True,
            option_rule="dermavqa_freq_answer_plus_3_other_case_golds", subset="main", case_id=item_id,
            cluster_id="", source_split=split, source_format="constructed_from_free_text",
            text_source={l: text_source[l] for l in langs},
            gold_ref=(f"response {info['chosen_index']} of {len(r['responses'])} "
                      f"(author {r['responses'][info['chosen_index']]['author_id']}; {info['gold_source']}); "
                      f"flagged {info['flagged']}, same-text group {info['group_count']}, tied groups {info['tied_groups']}; "
                      f"distractors from {chosen_ids[1:]}"),
            source_ref=f"{dcfg['files'][split]} encounter {eid}",
        )
        rows.append(row)
    case_level = [e for e in exclusions if e["stage"] != "language"]
    if len(rows) + len(case_level) != len(cases):
        raise RuntimeError(f"DermaVQA: {len(rows)} items + {len(case_level)} case exclusions != {len(cases)} cases")
    stats = {
        "cases": len(cases), "per_split": split_counts, "with_gold": len(golds), "items": len(rows),
        "excluded_cases": len(case_level),
        "excluded_cases_by_reason": {k: sum(1 for e in case_level if e["reason"] == k)
                                     for k in sorted({e["reason"] for e in case_level})},
        "dropped_languages": [e["source_id"] for e in exclusions if e["stage"] == "language"],
        "images": n_images, "distractor_rejections": rejections,
        "inadmissible_gold_texts_in_distractor_pool": dict(sorted(inadmissible_pool.items())),
        "gold_from_repeated_text_group": multi_member_groups,
        "gold_from_single_response_tiebreak": len(rows) - multi_member_groups,
        "gold_from_unflagged_majority_fallback": sum(1 for e in golds
                                                     if gold_info[e]["gold_source"] == "unflagged_majority_fallback"),
        "unflagged_majority_fallback_enabled": rules.fallback,
        "unflagged_majority_fallback_decision": dcfg["unflagged_majority_fallback"]["decision"],
        "unflagged_majority_fallback_would_add": fallback_would_add,
        "user_excluded_cases": {e: {"reason": rules.excluded_cases[e], "automatic_gold_rule": user_excluded[e]}
                                for e in sorted(user_excluded)},
        "mean_en_chars_gold": round(sum(len_gold) / len(len_gold), 1) if len_gold else None,
        "mean_en_chars_distractors": round(sum(len_distr) / len(len_distr), 1) if len_distr else None,
    }
    return {"rows": rows, "exclusions": exclusions, "stats": stats}
