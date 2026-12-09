"""WorldMedQA-V (HuggingFace WorldMedQA/V) -> added item rows.

Each country has a local-language TSV and an English TSV with one row per question, the image inlined as base64.
Rows are paired by position; at every position the source index, the gold letter and the image must agree, else
the pair is excluded and listed (never silently). Options are kept as released (already four, A-D); text is only
stripped of leading/trailing whitespace.

Two further exclusions, both listed in exclusions.csv (added_config.json worldmedqa_v):
  - an item with two identical option strings in a language (it cannot be scored as a four-way letter choice);
  - an item in the pre-registered source_mismatch list: its two language versions are not the same item in the
    source files. The automatic checks of crosslang.py run over every paired item; each finding must be covered by
    that list or by a reviewed false-positive entry, else the build raises.
"""
import base64
import csv
import hashlib
from pathlib import Path

import crosslang
from common import LETTERS, check_image, clean_text, duplicate_option_langs, image_ext, make_row, write_bundle_image

DATASET = "worldmedqa_v"
HEADER = ["index", "image", "question", "A", "B", "C", "D", "answer", "correct_option", "split"]


def read_tsv(path):
    csv.field_size_limit(2**31 - 1)
    with open(path, encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh, delimiter="\t", quotechar='"', doublequote=True, strict=True))
    if len(rows) < 2:
        raise RuntimeError(f"{path}: {len(rows)} rows including header")
    if rows[0] != HEADER:
        raise RuntimeError(f"{path}: header {rows[0]} != expected {HEADER}")
    bad = [i for i, r in enumerate(rows[1:]) if len(r) != len(HEADER)]
    if bad:
        raise RuntimeError(f"{path}: rows with != {len(HEADER)} fields at data positions {bad[:20]}")
    return [dict(zip(HEADER, r)) for r in rows[1:]]


def convert(root, cfg, bundle_root):
    wcfg = cfg["worldmedqa_v"]
    expected = cfg["expected_table_I"]["worldmedqa_v"]
    checks = cfg["crosslang_checks"]
    mismatch = wcfg["source_mismatch"]
    reviewed = wcfg["reviewed_not_mismatch"]
    raw = Path(root) / "data" / "added" / "raw"
    rows, exclusions = [], []
    stats = {"per_country": {}, "crosslang": {"detections": [], "covered_by_source_mismatch": 0,
                                               "reviewed_false_positives": []}}
    all_ids = set()
    reviewed_seen = set()
    for country, lang in wcfg["countries"].items():
        local = read_tsv(raw / wcfg["files"].format(country=country, version="local"))
        english = read_tsv(raw / wcfg["files"].format(country=country, version="english"))
        st = {"local_rows": len(local), "english_rows": len(english), "items": 0, "excluded_pairing": 0,
              "excluded_duplicate_options": 0, "excluded_source_mismatch": 0, "duplicate_source_index": 0}
        if len(local) != len(english):
            raise RuntimeError(f"{country}: {len(local)} local rows vs {len(english)} English rows")
        if len(local) != expected[country]:
            raise RuntimeError(f"{country}: {len(local)} rows, Table I says {expected[country]}")
        idx_counts = {}
        for r in local:
            idx_counts[r["index"]] = idx_counts.get(r["index"], 0) + 1
        st["duplicate_source_index"] = sum(1 for v in idx_counts.values() if v > 1)
        paired = []
        for pos, (lo, en) in enumerate(zip(local, english)):
            source_id = f"{country}_{lo['index']}_r{pos + 1:03d}"
            item_id = f"{DATASET}_{source_id}"
            all_ids.add(item_id)
            mm = []
            if lo["index"] != en["index"]:
                mm.append(f"index {lo['index']} vs {en['index']}")
            if lo["correct_option"] != en["correct_option"]:
                mm.append(f"gold {lo['correct_option']} vs {en['correct_option']}")
            if lo["image"] != en["image"]:
                mm.append("base64 image differs between local and English rows")
            if lo["correct_option"] not in LETTERS:
                mm.append(f"gold {lo['correct_option']!r} not in A-D")
            if lo["split"] != "test" or en["split"] != "test":
                mm.append(f"split {lo['split']}/{en['split']}")
            if mm:
                exclusions.append({"dataset": DATASET, "source_id": source_id, "stage": "pairing",
                                   "reason": "local/English rows disagree", "detail": "; ".join(mm)})
                st["excluded_pairing"] += 1
                continue
            texts = {}
            for code, r in (("en", en), (lang, lo)):
                texts[code] = {
                    "question": clean_text(r["question"], f"{item_id}/{code}/question"),
                    "options": [clean_text(r[k], f"{item_id}/{code}/{k}") for k in LETTERS],
                }
            paired.append({"pos": pos, "source_id": source_id, "item_id": item_id, "lo": lo, "en": en,
                           "texts": texts})
        # cross-language checks over every paired item of this country (before any exclusion, so that a finding
        # involving an item excluded for another reason is still reported and covered)
        det = crosslang.detect([{"item_id": p["item_id"], "en": p["texts"]["en"], "local": p["texts"][lang]}
                                for p in paired], lang, checks)
        rev_here = {k: v for k, v in reviewed.items() if k.split(":", 1)[1].startswith(f"{DATASET}_{country}_")}
        reviewed_seen.update(rev_here)
        by_mm, by_rev = crosslang.resolve(det, set(mismatch), rev_here, f"WorldMedQA-V {country}")
        stats["crosslang"]["detections"] += [{"key": d["key"], "evidence": d["evidence"]} for d in det]
        stats["crosslang"]["covered_by_source_mismatch"] += len(by_mm)
        stats["crosslang"]["reviewed_false_positives"] += [{"key": d["key"], "review": d["review"]} for d in by_rev]
        for p in paired:
            item_id, source_id, lo, en, texts = p["item_id"], p["source_id"], p["lo"], p["en"], p["texts"]
            dup = duplicate_option_langs(texts)
            if dup:
                exclusions.append({"dataset": DATASET, "source_id": source_id, "stage": "options",
                                   "reason": "two identical option strings in one language",
                                   "detail": "; ".join(f"{l}: {texts[l]['options']}" for l in dup)})
                st["excluded_duplicate_options"] += 1
                continue
            if item_id in mismatch:
                m = mismatch[item_id]
                exclusions.append({"dataset": DATASET, "source_id": source_id, "stage": "cross_language",
                                   "reason": "languages are not the same item (pre-registered source mismatch)",
                                   "detail": f"{m['reason']}: {m['evidence']}"})
                st["excluded_source_mismatch"] += 1
                continue
            data = base64.b64decode(lo["image"], validate=True)
            ext = image_ext(data, item_id)
            check_image(data, item_id)
            img = write_bundle_image(bundle_root, DATASET, f"{source_id}.{ext}", data)
            row = make_row(
                item_id=item_id, dataset=DATASET, image_paths_by_lang={"en": [img], lang: [img]},
                texts=texts, languages=["en", lang], gold_letter=lo["correct_option"],
                item_type="nonbinary_closed", content_type=f"exam_question_{country}", answer_type="CLOSED",
                modality="not_recorded", location="not_recorded", in_main_set=True,
                option_rule="native_4_options", subset="main", case_id=item_id, cluster_id="",
                source_split="test", source_format="native_mc4",
                text_source={"en": "dataset (English translation validated by native-speaking clinicians)",
                             lang: "dataset (original exam text)"},
                gold_ref=f"correct_option {lo['correct_option']}",
                source_ref=(f"{country}_{{local,english}}_processed.tsv data row {p['pos'] + 1} (index {lo['index']}); "
                            f"image sha256 {hashlib.sha256(data).hexdigest()}"),
            )
            rows.append(row)
            st["items"] += 1
        if st["items"] + st["excluded_pairing"] + st["excluded_duplicate_options"] + st["excluded_source_mismatch"] \
                != len(local):
            raise RuntimeError(f"{country}: items + exclusions do not add up to {len(local)} rows: {st}")
        stats["per_country"][country] = st
    unknown = sorted(set(mismatch) - all_ids)
    if unknown:
        raise RuntimeError(f"worldmedqa_v.source_mismatch names items that do not exist: {unknown}")
    orphan = sorted(set(reviewed) - reviewed_seen)
    if orphan:
        raise RuntimeError(f"worldmedqa_v.reviewed_not_mismatch keys that name no country's item: {orphan}")
    return {"rows": rows, "exclusions": exclusions, "stats": stats}
