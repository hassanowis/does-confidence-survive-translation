"""JMMMU medical subset paired item for item with English MMMU -> added item rows.

Reads the JSON lines written by extract_parquet.py (data/added/extracted/jmmmu/). Joins JMMMU (test) with MMMU
(validation) on `id`. Keeps the multiple-choice items with exactly four options in both languages and the same
answer letter; every other item is listed in the exclusions with its reason. English uses the MMMU images and
Japanese the JMMMU images. The JMMMU flag image_k_use_original_mmmu is checked against byte identity with MMMU's
image; the 58 items whose images are all original form subset 'original_image', the others 'edited_image'.
The cross-language checks of crosslang.py run over every kept pair (per subject); each finding must be covered by
jmmmu.source_mismatch (the item is then excluded and listed) or jmmmu.reviewed_not_mismatch, else the build
raises. On 2026-11-09 the checks found nothing in JMMMU and both lists are empty.
"""
import ast
import json
from pathlib import Path

import crosslang
from common import LETTERS, check_image, clean_text, duplicate_option_langs, make_row, write_bundle_image

DATASET = "jmmmu"
MAX_SLOTS = 7


def load_jsonl(path):
    out = {}
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        r = json.loads(line)
        if r["id"] in out:
            raise RuntimeError(f"{path}: duplicate id {r['id']} at line {n + 1}")
        out[r["id"]] = r
    return out


def parse_options(s, where):
    if s is None or s == "":
        return []
    v = ast.literal_eval(s)
    if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
        raise ValueError(f"{where}: options did not parse to a list of strings: {s!r}")
    return v


def image_slots(rec):
    return [k for k in range(1, MAX_SLOTS + 1) if rec.get(f"image_{k}")]


def convert(root, cfg, bundle_root):
    jcfg = cfg["jmmmu"]
    expected = cfg["expected_table_I"]["jmmmu"]
    ext_dir = Path(root) / "data" / "added" / "extracted" / "jmmmu"
    mismatch = jcfg["source_mismatch"]
    reviewed = jcfg["reviewed_not_mismatch"]
    rows, exclusions = [], []
    stats = {"per_subject": {}, "flag_vs_bytes_mismatch": 0,
             "crosslang": {"detections": [], "covered_by_source_mismatch": 0, "reviewed_false_positives": []}}
    n_total = 0
    all_ids, reviewed_seen = set(), set()
    for subject in jcfg["subjects"]:
        J = load_jsonl(ext_dir / "JMMMU" / f"{subject}.jsonl")
        M = load_jsonl(ext_dir / "MMMU" / f"{subject}.jsonl")
        if set(J) != set(M):
            raise RuntimeError(f"{subject}: id sets differ; only JMMMU {sorted(set(J) - set(M))[:5]}, "
                               f"only MMMU {sorted(set(M) - set(J))[:5]}")
        st = {"items": len(J), "kept": 0, "original_image": 0, "edited_image": 0, "excluded": 0}
        n_total += len(J)
        cands = []
        for rid in sorted(J, key=lambda x: int(x.rsplit("_", 1)[1])):
            j, m = J[rid], M[rid]
            item_id = f"{DATASET}_{rid}"
            oj = parse_options(j["options"], f"JMMMU {rid}")
            om = parse_options(m["options"], f"MMMU {rid}")
            reasons = []
            if j["question_type"] != "multiple-choice" or m["question_type"] != "multiple-choice":
                reasons.append(f"question_type {j['question_type']}/{m['question_type']}")
            if len(oj) != 4 or len(om) != 4:
                reasons.append(f"option counts JMMMU {len(oj)} / MMMU {len(om)} (not four)")
            if j["answer"] != m["answer"]:
                reasons.append(f"answer {j['answer']} vs {m['answer']}")
            if image_slots(j) != image_slots(m):
                reasons.append(f"image slots {image_slots(j)} vs {image_slots(m)}")
            if reasons:
                exclusions.append({"dataset": DATASET, "source_id": rid, "stage": "selection",
                                   "reason": "not a four-option multiple-choice pair" if any("option counts" in x or "question_type" in x for x in reasons) else "JMMMU/MMMU disagree",
                                   "detail": "; ".join(reasons)})
                st["excluded"] += 1
                continue
            if j["answer"] not in LETTERS:
                raise RuntimeError(f"{rid}: answer {j['answer']!r} not in A-D although four options")
            all_ids.add(item_id)
            texts = {
                "en": {"question": clean_text(m["question"], f"{item_id}/en/question"),
                       "options": [clean_text(o, f"{item_id}/en/option") for o in om]},
                "ja": {"question": clean_text(j["question"], f"{item_id}/ja/question"),
                       "options": [clean_text(o, f"{item_id}/ja/option") for o in oj]},
            }
            cands.append({"item_id": item_id, "en": texts["en"], "local": texts["ja"]})
            dup = duplicate_option_langs(texts)
            if dup:
                exclusions.append({"dataset": DATASET, "source_id": rid, "stage": "options",
                                   "reason": "two identical option strings in one language",
                                   "detail": "; ".join(f"{l}: {texts[l]['options']}" for l in dup)})
                st["excluded"] += 1
                continue
            if item_id in mismatch:
                mm = mismatch[item_id]
                exclusions.append({"dataset": DATASET, "source_id": rid, "stage": "cross_language",
                                   "reason": "languages are not the same item (pre-registered source mismatch)",
                                   "detail": f"{mm['reason']}: {mm['evidence']}"})
                st["excluded"] += 1
                continue
            paths = {"en": [], "ja": []}
            flags, same_bytes = [], []
            for k in image_slots(j):
                ji, mi = j[f"image_{k}"], m[f"image_{k}"]
                jb = (ext_dir / ji["file"]).read_bytes()
                mb = (ext_dir / mi["file"]).read_bytes()
                check_image(jb, f"JMMMU {rid} image_{k}")
                check_image(mb, f"MMMU {rid} image_{k}")
                flag = j.get(f"image_{k}_use_original_mmmu")
                if flag not in (True, False):
                    raise RuntimeError(f"{rid}: image_{k}_use_original_mmmu is {flag!r}, expected a boolean")
                flags.append(flag)
                same = jb == mb
                same_bytes.append(same)
                if flag != same:
                    stats["flag_vs_bytes_mismatch"] += 1
                mext = mi["file"].rsplit(".", 1)[1]
                jext = ji["file"].rsplit(".", 1)[1]
                en_path = write_bundle_image(bundle_root, DATASET, f"{rid}_{k}_mmmu.{mext}", mb)
                paths["en"].append(en_path)
                if same:
                    paths["ja"].append(en_path)
                else:
                    paths["ja"].append(write_bundle_image(bundle_root, DATASET, f"{rid}_{k}_jmmmu.{jext}", jb))
            original = all(flags) and all(same_bytes)
            img_type = j.get("img_type") or ""
            img_types = parse_options(img_type, f"{rid} img_type") if img_type.startswith("[") else [img_type]
            row = make_row(
                item_id=item_id, dataset=DATASET, image_paths_by_lang=paths, texts=texts, languages=["en", "ja"],
                gold_letter=j["answer"], item_type="nonbinary_closed", content_type=subject, answer_type="CLOSED",
                modality="; ".join(img_types) if img_types else "not_recorded", location="not_recorded",
                in_main_set=True, option_rule="native_4_options",
                subset="original_image" if original else "edited_image", case_id=item_id, cluster_id="",
                source_split="JMMMU test / MMMU validation", source_format="native_mc4",
                text_source={"en": "dataset (MMMU original English)",
                             "ja": "dataset (JMMMU: GPT-4o draft refined by native-speaking students)"},
                gold_ref=f"answer {j['answer']}; topic_difficulty {j.get('topic_difficulty')}; subfield {j.get('subfield')}",
                source_ref=f"JMMMU/{subject} test + MMMU/{subject} validation id {rid}; "
                           f"use_original_mmmu {flags}; byte-identical {same_bytes}",
            )
            rows.append(row)
            st["kept"] += 1
            st["original_image" if original else "edited_image"] += 1
        det = crosslang.detect(cands, "ja", cfg["crosslang_checks"])
        rev_here = {k: v for k, v in reviewed.items() if k.split(":", 1)[1].startswith(f"{DATASET}_validation_{subject}_")}
        reviewed_seen.update(rev_here)
        by_mm, by_rev = crosslang.resolve(det, set(mismatch), rev_here, f"JMMMU {subject}")
        stats["crosslang"]["detections"] += [{"key": d["key"], "evidence": d["evidence"]} for d in det]
        stats["crosslang"]["covered_by_source_mismatch"] += len(by_mm)
        stats["crosslang"]["reviewed_false_positives"] += [{"key": d["key"], "review": d["review"]} for d in by_rev]
        stats["per_subject"][subject] = st
    stats["medical_items"] = n_total
    stats["four_option"] = sum(s["kept"] for s in stats["per_subject"].values())
    stats["four_option_original_image"] = sum(s["original_image"] for s in stats["per_subject"].values())
    if stats["flag_vs_bytes_mismatch"]:
        raise RuntimeError(f"{stats['flag_vs_bytes_mismatch']} JMMMU images whose use_original_mmmu flag disagrees "
                           f"with byte identity to MMMU; the 'original image' subset would be mislabelled")
    if n_total != expected["medical_items"]:
        raise RuntimeError(f"JMMMU medical items {n_total}, Table I says {expected['medical_items']}")
    unknown = sorted(set(mismatch) - all_ids)
    if unknown:
        raise RuntimeError(f"jmmmu.source_mismatch names items that are not kept four-option pairs: {unknown}")
    orphan = sorted(set(reviewed) - reviewed_seen)
    if orphan:
        raise RuntimeError(f"jmmmu.reviewed_not_mismatch keys that name no subject's item: {orphan}")
    return {"rows": rows, "exclusions": exclusions, "stats": stats}
