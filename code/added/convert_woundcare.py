"""WoundcareVQA (OSF xsj5u, 477 cases, 748 images) -> closed-form added items, one per case and metadata field.

Five fields give four options (wound_type 8 labels, wound_thickness 6, tissue_color 6, drainage_amount 6,
drainage_type 5); infection (3 labels) and anatomic_locations (multi-label) cannot and are excluded (counted per
case). Gold = annotator1's label in woundcarevqa.json. Options = the gold label + three other labels of the same
field drawn with the seeded per-item generator, in a seeded order. English option text = Table B.20 of the paper;
Chinese option text and the Chinese stem = the study's own wording in code/added/woundcare_zh_labels.json, checked
by two independent model reviews and no human reader (user decision D10, 2026-11-09; review.status
'two_independent_model_reviews_no_human'; every applied change is listed in review.changes_applied and checked
against the label texts here). Every item is in subset 'study_zh_wording' (in_main_set False) and is reported
separately. The question is the case's
own query followed by the fixed stem: the Chinese query is the original patient post (tieba / baiduzhidao), the
English query its human translation. A case whose query title/content pattern differs between the two languages
would be excluded with its five items and listed (none on 2026-11-09). cluster_id = case_id = the encounter, the
whole-case bootstrap unit.
"""
import json
import zipfile
from pathlib import Path

from common import check_image, item_rng, join_query, make_row, query_pattern, write_bundle_image, LETTERS

DATASET = "woundcarevqa"
REVIEW_STATUSES = ("draft_unreviewed", "two_independent_model_reviews_no_human", "reviewed")


def check_review(path, lab):
    """The review block must name a known status; a reviewed status needs reviewer and date; every recorded change
    must be the current text of its label (old -> new); proposals not applied must say why."""
    rv = lab["review"]
    st = rv.get("status")
    if st not in REVIEW_STATUSES:
        raise ValueError(f"{path}: review.status {st!r} not one of {REVIEW_STATUSES}")
    if st != "draft_unreviewed":
        for k in ("reviewer", "date", "changes_applied", "proposals_not_applied"):
            if k not in rv or rv[k] in ("", None):
                raise ValueError(f"{path}: review.status {st!r} needs review.{k}; got {rv.get(k)!r}")
    problems = []
    seen = set()
    for c in rv.get("changes_applied", []):
        for k in ("field", "code", "en", "old", "new", "reviewer_reason", "applied_because"):
            if not isinstance(c.get(k), str) or not c[k].strip():
                problems.append(f"change {c.get('field')}.{c.get('code')}: {k} missing or empty")
        f, code = c.get("field"), c.get("code")
        if (f, code) in seen:
            problems.append(f"change {f}.{code} listed twice")
        seen.add((f, code))
        cur = lab["labels"].get(f, {}).get(code)
        if cur is None:
            problems.append(f"change {f}.{code}: no such label")
            continue
        if cur["zh"] != c.get("new"):
            problems.append(f"change {f}.{code}: recorded new {c.get('new')!r} != current zh {cur['zh']!r}")
        if c.get("old") == c.get("new"):
            problems.append(f"change {f}.{code}: old == new {c.get('old')!r}")
        if cur["en"] != c.get("en"):
            problems.append(f"change {f}.{code}: recorded en {c.get('en')!r} != current en {cur['en']!r}")
    for p in rv.get("proposals_not_applied", []):
        for k in ("field", "code", "proposed", "why_not_applied"):
            if not isinstance(p.get(k), str) or not p[k].strip():
                problems.append(f"proposal not applied {p.get('field')}.{p.get('code')}: {k} missing or empty")
        if (p.get("field"), p.get("code")) in seen:
            problems.append(f"{p.get('field')}.{p.get('code')} is both applied and not applied")
    if problems:
        raise ValueError(f"{path}: {len(problems)} review-block problem(s): {problems}")


def load_labels(root, cfg):
    path = Path(root) / cfg["woundcarevqa"]["labels_file"]
    lab = json.loads(path.read_text(encoding="utf-8"))
    for key in ("review", "stem", "labels"):
        if key not in lab:
            raise ValueError(f"{path}: key {key!r} missing")
    for l in ("en", "zh"):
        if not lab["stem"].get(l, "").strip():
            raise ValueError(f"{path}: stem.{l} empty")
    for field in cfg["woundcarevqa"]["fields"]:
        if field not in lab["labels"]:
            raise ValueError(f"{path}: labels for field {field!r} missing")
        for code, v in lab["labels"][field].items():
            for l in ("en", "zh"):
                if not isinstance(v.get(l), str) or not v[l].strip():
                    raise ValueError(f"{path}: {field}.{code}.{l} missing or empty")
        for l in ("en", "zh"):
            texts = [v[l] for v in lab["labels"][field].values()]
            if len(set(texts)) != len(texts):
                raise ValueError(f"{path}: duplicate {l} label texts in field {field}")
        if len(lab["labels"][field]) < 4:
            raise ValueError(f"{path}: field {field} has {len(lab['labels'][field])} labels, need at least 4")
    check_review(path, lab)
    return lab


def convert(root, cfg, bundle_root):
    wcfg = cfg["woundcarevqa"]
    expected = cfg["expected_table_I"]["woundcarevqa"]
    seed = cfg["seed"]
    raw = Path(root) / "data" / "added" / "raw"
    lab = load_labels(root, cfg)
    review_status = lab["review"]["status"]
    zh_source = ("study-authored stem and options (" + review_status + ") + dataset query (original Chinese post)")
    en_source = "dataset query (human translation) + paper stem and Table B.20 labels"
    recs = json.loads((raw / wcfg["corpus"]).read_text(encoding="utf-8"))
    if len(recs) != expected["cases"]:
        raise RuntimeError(f"woundcarevqa.json has {len(recs)} cases, Table I says {expected['cases']}")
    ids = [r["encounter_id"] for r in recs]
    if len(set(ids)) != len(ids):
        raise RuntimeError("duplicate encounter ids in woundcarevqa.json")

    zips = {s: zipfile.ZipFile(raw / p) for s, p in wcfg["split_zips"].items()}
    names = {s: {n.rsplit("/", 1)[-1]: n for n in z.namelist() if not n.endswith("/") and not n.startswith("__MACOSX")}
             for s, z in zips.items()}
    final = zipfile.ZipFile(raw / wcfg["final_zip"])
    final_names = {n.rsplit("/", 1)[-1]: n for n in final.namelist()
                   if n.startswith("images_final/") and not n.endswith("/")}

    rows, exclusions = [], []
    n_images = 0
    n_images_excluded_cases = 0
    gold_counts = {f: {} for f in wcfg["fields"]}
    per_split = {}
    src_counts = {}
    query_part_excluded = []
    for r in recs:
        eid = r["encounter_id"]
        split = r["split"]
        per_split[split] = per_split.get(split, 0) + 1
        src_counts[r["src"]] = src_counts.get(r["src"], 0) + 1
        pats = {l: query_pattern(r[f"query_title_{l}"], r[f"query_content_{l}"], f"{eid}/{l}") for l in ("en", "zh")}
        if pats["en"] != pats["zh"]:
            for field in wcfg["fields"]:
                exclusions.append({"dataset": DATASET, "source_id": f"{eid}_{field}", "stage": "question",
                                   "reason": "query title/content pattern differs between English and Chinese",
                                   "detail": json.dumps(pats)})
            for field, why in wcfg["excluded_fields"].items():
                exclusions.append({"dataset": DATASET, "source_id": f"{eid}_{field}", "stage": "field",
                                   "reason": "field cannot give a four-option single-answer item", "detail": why})
            query_part_excluded.append(eid)
            n_images_excluded_cases += len(r["image_ids"])
            continue
        if len(r["image_ids"]) != len(r["images_original"]) or len(r["image_ids"]) == 0:
            raise RuntimeError(f"{eid}: {len(r['image_ids'])} image ids vs {len(r['images_original'])} originals")
        paths = []
        for iid, orig in zip(r["image_ids"], r["images_original"]):
            if iid not in names[split]:
                raise RuntimeError(f"{eid}: {iid} not in images_{split}.zip")
            data = zips[split].read(names[split][iid])
            if orig not in final_names or final.read(final_names[orig]) != data:
                raise RuntimeError(f"{eid}: {iid} is not byte-identical to images_final/{orig}")
            check_image(data, f"{eid}/{iid}")
            paths.append(write_bundle_image(bundle_root, DATASET, iid, data))
        n_images += len(paths)
        questions = {
            "en": join_query(r["query_title_en"], r["query_content_en"], f"{eid}/en") + "\n" + lab["stem"]["en"],
            "zh": join_query(r["query_title_zh"], r["query_content_zh"], f"{eid}/zh") + "\n" + lab["stem"]["zh"],
        }
        for field, why in wcfg["excluded_fields"].items():
            exclusions.append({"dataset": DATASET, "source_id": f"{eid}_{field}", "stage": "field",
                               "reason": "field cannot give a four-option single-answer item", "detail": why})
        for field in wcfg["fields"]:
            gold = r[field]
            labels = lab["labels"][field]
            if gold not in labels:
                raise RuntimeError(f"{eid}: {field} label {gold!r} not in the closed set {sorted(labels)}")
            gold_counts[field][gold] = gold_counts[field].get(gold, 0) + 1
            item_id = f"{DATASET}_{eid}_{field}"
            rng = item_rng(seed, item_id)
            others = sorted(k for k in labels if k != gold)
            distractors = rng.sample(others, 3)
            order = [gold] + distractors
            rng.shuffle(order)
            gold_letter = LETTERS[order.index(gold)]
            texts = {l: {"question": questions[l], "options": [labels[c][l] for c in order]} for l in ("en", "zh")}
            row = make_row(
                item_id=item_id, dataset=DATASET, image_paths_by_lang={"en": paths, "zh": paths}, texts=texts,
                languages=["en", "zh"], gold_letter=gold_letter, item_type="nonbinary_closed", content_type=field,
                answer_type="CLOSED", modality="user_photo",
                location="; ".join(r["anatomic_locations"]) if r["anatomic_locations"] else "not_recorded",
                in_main_set=False, option_rule="woundcare_gold_label_plus_3_seeded_labels_same_field",
                subset="study_zh_wording", case_id=f"{DATASET}_{eid}", cluster_id=f"{DATASET}_{eid}",
                source_split=split, source_format="constructed_from_label_set",
                text_source={"en": en_source, "zh": zh_source},
                gold_ref=f"{field}={gold} (annotator1); options {order}",
                source_ref=f"woundcarevqa.json encounter {eid}",
            )
            rows.append(row)
    if n_images + n_images_excluded_cases != expected["images"]:
        raise RuntimeError(f"WoundcareVQA images {n_images} + {n_images_excluded_cases} of excluded cases, "
                           f"Table I says {expected['images']}")
    n_cases = len(recs) - len(query_part_excluded)
    stats = {"cases": len(recs), "cases_built": n_cases, "per_split": per_split, "query_source_forum": src_counts,
             "images": n_images, "items": len(rows),
             "items_per_field": {f: n_cases for f in wcfg["fields"]},
             "excluded_cases_query_part": query_part_excluded,
             "exclusion_records": len(exclusions), "gold_label_counts": gold_counts,
             "zh_wording_review_status": review_status,
             "zh_wording_reviewer": lab["review"].get("reviewer", ""),
             "zh_wording_changes_applied": [f"{c['field']}.{c['code']}"
                                            for c in lab["review"].get("changes_applied", [])],
             "zh_wording_proposals_not_applied": [f"{p['field']}.{p['code']}"
                                                  for p in lab["review"].get("proposals_not_applied", [])]}
    return {"rows": rows, "exclusions": exclusions, "stats": stats}
