"""Build data/added/eval_items_added.csv and the image bundle from the verified raw downloads.

Usage:
    code/.venv/Scripts/python.exe -X utf8 code/added/build_added.py [--root PROJECT_ROOT]

Prerequisites: download.py (raw files, verified) and extract_parquet.py (JMMMU/MMMU parquet -> JSON lines).
Writes (all paths owned by the added-datasets module):
    data/added/eval_items_added.csv          SPEC section 3 item file (one row per item)
    data/added/bundle_images/images/<dataset>/...   images, bytes copied unchanged; data/added/bundle_images is the
                                             image root of the item file (image_paths are relative to it)
    data/added/bundle_manifest.csv           every image with bytes, sha256, width, height
    data/added/SOURCES.md                    URL, revision, licence, bytes, SHA256 of every raw file; the DermaVQA
                                             gold decision (D8) and the WoundcareVQA Chinese label review (D10)
    results/phase5/added/exclusions.csv      every source row/field/language not turned into an item, with its reason
    results/phase5/added/counts.json, counts.md   items per dataset and language against Table I
    results/phase5/added/null_scan.txt       row count and isna().sum() per column of every CSV written
    results/phase5/added/build_report.json   converter statistics
The image folder is deleted and rebuilt on every run so that no stale image survives. It holds only images/: it
is not uploaded on its own; code/kaggle/make_bundle.py merges it into the one Kaggle bundle with
    --items data/added/eval_items_added.csv=data/added/bundle_images
"""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402
import convert_dermavqa  # noqa: E402
import convert_jmmmu  # noqa: E402
import convert_woundcare  # noqa: E402
import convert_worldmedqa  # noqa: E402
from sources import LICENCES  # noqa: E402

CONVERTERS = [
    ("worldmedqa_v", convert_worldmedqa.convert),
    ("jmmmu", convert_jmmmu.convert),
    ("dermavqa", convert_dermavqa.convert),
    ("woundcarevqa", convert_woundcare.convert),
]


def counts_table(df, excl, cfg):
    exp = cfg["expected_table_I"]
    out = []
    for ds in common.DATASETS:
        sub = df[df["dataset"] == ds]
        sx = excl[excl["dataset"] == ds]
        langs = {}
        for _, r in sub.iterrows():
            for l in json.loads(r["languages"]):
                langs[l] = langs.get(l, 0) + 1
        rec = {"dataset": ds, "items": int(len(sub)), "items_per_language": langs,
               "in_main_set": int(sub["in_main_set"].sum()), "forward_passes_per_model": int(sum(langs.values())),
               "images_per_item": {int(k): int(v) for k, v in sub["n_images"].value_counts().sort_index().items()},
               "exclusion_records_by_stage": {k: int(v) for k, v in sx["stage"].value_counts().sort_index().items()}}
        if ds == "worldmedqa_v":
            by_c = {}
            for c, lang in cfg["worldmedqa_v"]["countries"].items():
                n = int(sub["content_type"].eq(f"exam_question_{c}").sum())
                cx = sx[sx["source_id"].str.startswith(f"{c}_")]
                by_c[c] = {"language": lang, "items": n, "excluded": int(len(cx)), "table_I": exp[ds][c],
                           "excluded_by_stage": {k: int(v) for k, v in cx["stage"].value_counts().sort_index().items()}}
            rec["per_country"] = by_c
            rec["table_I_total"] = exp[ds]["total"]
        elif ds == "jmmmu":
            rec["original_image"] = int(sub["subset"].eq("original_image").sum())
            rec["edited_image"] = int(sub["subset"].eq("edited_image").sum())
            rec["table_I"] = {"four_option": exp[ds]["four_option"],
                              "four_option_original_image": exp[ds]["four_option_original_image"]}
        elif ds == "dermavqa":
            rec["per_split"] = {s: int(sub["source_split"].eq(s).sum()) for s in ("valid", "test")}
            rec["table_I"] = {"cases": exp[ds]["cases"], "valid": exp[ds]["valid"], "test": exp[ds]["test"]}
            rec["images"] = int(sub["n_images"].sum())
            rec["dropped_languages"] = sorted(sx[sx["stage"] == "language"]["source_id"].tolist())
        elif ds == "woundcarevqa":
            rec["cases"] = int(sub["case_id"].nunique())
            rec["clusters"] = int(sub["cluster_id"].nunique())
            rec["per_field"] = {f: int(sub["content_type"].eq(f).sum()) for f in cfg["woundcarevqa"]["fields"]}
            rec["table_I"] = {"cases": exp[ds]["cases"], "images": exp[ds]["images"], "fields": exp[ds]["fields"],
                              "items_if_all_cases": exp[ds]["cases"] * exp[ds]["fields"]}
            imgs = set()
            for v in sub["image_paths"]:
                imgs.update(json.loads(v))
            rec["images"] = len(imgs)
        out.append(rec)
    return out


def counts_md(counts):
    L = ["# Added datasets: items per dataset and language against Table I (tab:datasets)", "",
         "Generated by code/added/build_added.py from data/added/eval_items_added.csv. One item is answered once",
         "per language (matched conditions only), so forward passes per model = sum over languages.", "",
         "| Dataset | Language | Items built | Table I | Note |", "|---|---|---|---|---|"]
    for c in counts:
        ds = c["dataset"]
        if ds == "worldmedqa_v":
            for country, v in c["per_country"].items():
                note = ", ".join(f"{n} excluded at stage {s}" for s, n in v["excluded_by_stage"].items())
                L.append(f"| WorldMedQA-V {country} | en + {v['language']} | {v['items']} each | {v['table_I']} | {note} |")
            L.append(f"| WorldMedQA-V total | | {c['items']} | {c['table_I_total']} | see exclusions.csv |")
        elif ds == "jmmmu":
            L.append(f"| JMMMU medical (4 options) | en + ja | {c['items']} each | {c['table_I']['four_option']} | "
                     f"original image {c['original_image']} (Table I {c['table_I']['four_option_original_image']}), "
                     f"edited image {c['edited_image']} |")
        elif ds == "dermavqa":
            per_l = ", ".join(f"{l} {n}" for l, n in c["items_per_language"].items())
            L.append(f"| DermaVQA iiyi valid+test | en + zh + es | {c['items']} ({per_l}) | {c['table_I']['cases']} cases | "
                     f"valid {c['per_split']['valid']}/{c['table_I']['valid']}, test {c['per_split']['test']}/"
                     f"{c['table_I']['test']}; {c['images']} images; language dropped: "
                     f"{', '.join(c['dropped_languages']) or 'none'} |")
        elif ds == "woundcarevqa":
            L.append(f"| WoundcareVQA (separate subset, study Chinese wording) | en + zh | {c['items']} each "
                     f"({c['cases']} cases x 5 fields) | {c['table_I']['cases']} cases, {c['table_I']['images']} images, "
                     f"5 fields = {c['table_I']['items_if_all_cases']} | {c['images']} images; "
                     f"{c['clusters']} bootstrap clusters (cluster_id) |")
    L += ["", "| Dataset | Items | Forward passes per model | In main set | Images per item (count: items) |",
          "|---|---|---|---|---|"]
    for c in counts:
        dist = ", ".join(f"{k}: {v}" for k, v in c["images_per_item"].items())
        L.append(f"| {c['dataset']} | {c['items']} | {c['forward_passes_per_model']} | {c['in_main_set']} | {dist} |")
    return "\n".join(L) + "\n"


def null_scan(paths):
    out = []
    for p in paths:
        df = pd.read_csv(p)
        out.append(f"== {p.as_posix()}  rows {len(df)}")
        na = df.isna().sum()
        for col in df.columns:
            out.append(f"  {col}: {int(na[col])}")
    return "\n".join(out) + "\n"


def dermavqa_decision_md(cfg, dstats):
    """D8 record for SOURCES.md, from the config and the converter statistics of this build."""
    fb = cfg["dermavqa"]["unflagged_majority_fallback"]
    would = ", ".join(f"{w['encounter_id']} ('{w['text_en']}', {w['group_count']} identical responses)"
                      for w in dstats["unflagged_majority_fallback_would_add"]) or "none"
    L = ["### DermaVQA gold option: user decision D8 (2026-11-09)", "",
         f"- Unflagged-majority fallback: {'ON' if fb['enabled'] else 'OFF'}. {fb['decision']}",
         f"- Cases the fallback would have added (not added): {would}.",
         f"- Excluded cases by reason: " + "; ".join(f"{k}: {v}" for k, v in
                                                    dstats["excluded_cases_by_reason"].items()) + "."]
    for eid, v in dstats["user_excluded_cases"].items():
        L.append(f"- {eid} excluded by user decision and listed in results/phase5/added/exclusions.csv. Reason: "
                 f"{v['reason']}. The automatic gold rule gives: {v['automatic_gold_rule']}.")
    L.append(f"- DermaVQA items built: {dstats['items']} of {dstats['cases']} cases.")
    return L + [""]


def woundcare_review_md(root, cfg):
    """D10 record for SOURCES.md, from the labels file's review block."""
    lab = json.loads((root / cfg["woundcarevqa"]["labels_file"]).read_text(encoding="utf-8"))
    rv = lab["review"]
    L = ["### WoundcareVQA Chinese stem and option labels (study-authored; user decision D10, 2026-11-09)", "",
         f"File: `{cfg['woundcarevqa']['labels_file']}`. Status: `{rv['status']}`. Reviewer: {rv.get('reviewer', '')}. "
         f"Date: {rv.get('date', '')}.", ""]
    if rv.get("decision"):
        L += [rv["decision"], ""]
    if rv.get("second_review_file"):
        L += [f"Second review: `{rv['second_review_file']}`. {rv.get('second_review_result', '')}", ""]
    ch = rv.get("changes_applied", [])
    L += [f"Changes applied ({len(ch)}):", ""]
    if ch:
        L += ["| Field.code | English | Old Chinese | New Chinese | Reviewer's reason | Why applied |",
              "|---|---|---|---|---|---|"]
        for c in ch:
            L.append(f"| {c['field']}.{c['code']} | {c['en']} | {c['old']} | {c['new']} | {c['reviewer_reason']} | "
                     f"{c['applied_because']} |")
    else:
        L.append("none")
    na = rv.get("proposals_not_applied", [])
    L += ["", f"Proposals of the second review not applied ({len(na)}): "
          + ("none." if not na else "; ".join(f"{p['field']}.{p['code']} ({p['proposed']}): {p['why_not_applied']}"
                                              for p in na))]
    alt = rv.get("alternatives_mentioned_not_proposed", [])
    if alt:
        L += ["", "Alternatives the reviewer mentioned but did not propose (not applied):", ""]
        L += [f"- {a['field']}.{a['code']}: {a['alternative']} (current: {a['current']}). {a['why_not_applied']}"
              for a in alt]
    lim = rv.get("limitations", [])
    if lim:
        L += ["", "Limitations kept on purpose:", ""] + [f"- {x}" for x in lim]
    return L + [""]


def write_sources_md(root, cfg, extract_report, stats):
    man = json.loads((root / "data" / "added" / "download_manifest.json").read_text(encoding="utf-8"))
    names = {"worldmedqa_v": "WorldMedQA-V (Matos et al., Findings of NAACL 2025)",
             "jmmmu": "JMMMU medical subset (Onohara et al., NAACL 2025) with English MMMU (Yue et al., CVPR 2024)",
             "dermavqa": "DermaVQA, iiyi subset (Yim et al., MICCAI 2024)",
             "woundcarevqa": "WoundcareVQA (Yim et al., J Biomed Inform 170:104888, 2025)"}
    L = ["# Added datasets: sources, revisions, licences, sizes and checksums", "",
         "Generated by code/added/build_added.py from data/added/download_manifest.json (written by",
         "code/added/download.py). Every file was downloaded from its pinned source and its size and SHA256",
         "(and git blob id for non-LFS HuggingFace/GitHub files) were checked against the pin before use. HuggingFace",
         "and GitHub files are pinned to a commit. OSF files are pinned to their file id and version: the URL carries",
         "?revision=<n>, the version the OSF API listed on 2026-11-09, whose bytes were re-downloaded from that URL",
         "and matched the pinned SHA256. Raw files are in data/added/raw/. Nothing here is redistributed; the study",
         "uses the data for non-commercial research evaluation only.", ""]
    for ds in common.DATASETS:
        recs = [m for m in man if m["dataset"] == ds]
        repos = sorted({(m["host"], m["repo"], m["revision"] if m["host"] != "osf" else "per file (column Revision)")
                        for m in recs})
        L += [f"## {names[ds]}", "", f"Licence: {LICENCES[ds]}", ""]
        for h, rp, rev in repos:
            L.append(f"- {h}: `{rp}` revision `{rev}`")
        L += ["", "| File | URL | Revision | Bytes | SHA256 |", "|---|---|---|---|---|"]
        for m in sorted(recs, key=lambda m: m["dest"]):
            L.append(f"| `{m['local_path']}` | {m['url']} | {m['revision']} | {m['bytes']:,} | "
                     f"`{m['sha256_computed']}` |")
        L.append("")
        if ds == "jmmmu":
            L.append(f"Parquet files were read with pyarrow {extract_report['pyarrow_version']} by "
                     "code/added/extract_parquet.py (the shared venv has no parquet reader) into "
                     "data/added/extracted/jmmmu/; image bytes were copied unchanged.")
            L.append("")
        if ds == "dermavqa":
            L.append("Files used: " + "; ".join(f"{k}: `{v}`" for k, v in cfg["dermavqa"]["files"].items())
                     + ". " + cfg["dermavqa"]["file_choice"] + ". The GitHub copies are kept for comparison. "
                     "The 842 machine-translated training cases (train.json) were not downloaded.")
            L.append("")
            L += dermavqa_decision_md(cfg, stats["dermavqa"])
        if ds == "woundcarevqa":
            L.append("Images are taken from the per-split archives (canonical IMG_ENC names) and checked to be "
                     "byte-identical to images_final.zip via the images_original field of woundcarevqa.json.")
            L.append("")
            L += woundcare_review_md(root, cfg)
    (root / "data" / "added" / "SOURCES.md").write_text("\n".join(L), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(common.project_root()))
    args = ap.parse_args()
    root = Path(args.root)
    cfg = common.load_config(root)
    bundle_root = root / cfg["bundle_dir"]
    if bundle_root.exists():
        shutil.rmtree(bundle_root)
    bundle_root.mkdir(parents=True)
    out_dir = root / "results" / "phase5" / "added"
    out_dir.mkdir(parents=True, exist_ok=True)

    all_rows, all_excl, stats = [], [], {}
    for name, fn in CONVERTERS:
        res = fn(root, cfg, bundle_root)
        if len(res["rows"]) == 0:
            raise RuntimeError(f"{name}: converter produced zero rows")
        all_rows += res["rows"]
        all_excl += res["exclusions"]
        stats[name] = res["stats"]
        print(f"{name}: {len(res['rows'])} items, {len(res['exclusions'])} exclusion records")

    common.validate_rows(all_rows, bundle_root)

    df = pd.DataFrame(all_rows, columns=common.ALL_COLUMNS)
    items_csv = root / cfg["items_csv"]
    df.to_csv(items_csv, index=False, encoding="utf-8")
    back = pd.read_csv(items_csv, keep_default_na=False, dtype=str)
    if len(back) != len(df) or list(back.columns) != common.ALL_COLUMNS:
        raise RuntimeError(f"round trip of {items_csv}: {len(back)} rows / {list(back.columns)[:5]}... vs {len(df)}")
    for col in ("texts", "image_paths", "conditions", "image_paths_by_lang", "languages", "text_source"):
        for v in back[col]:
            json.loads(v)
    for col in ("texts", "cluster_id", "case_id", "item_id"):
        mism = int((back[col] != df[col].astype(str)).sum())
        if mism:
            raise RuntimeError(f"{mism} {col} cells changed in the CSV round trip")

    excl = pd.DataFrame(all_excl, columns=["dataset", "source_id", "stage", "reason", "detail"])
    excl_csv = out_dir / "exclusions.csv"
    excl.to_csv(excl_csv, index=False, encoding="utf-8")

    referenced = set()
    for v in df["image_paths_by_lang"]:
        for paths in json.loads(v).values():
            referenced.update(paths)
    on_disk = {p.relative_to(bundle_root).as_posix() for p in bundle_root.rglob("*") if p.is_file()}
    if referenced != on_disk:
        raise RuntimeError(f"bundle mismatch: {len(on_disk - referenced)} unreferenced files "
                           f"{sorted(on_disk - referenced)[:5]}, {len(referenced - on_disk)} missing")
    man_rows = []
    for rel in sorted(on_disk):
        data = (bundle_root / rel).read_bytes()
        w, h, fmt = common.check_image(data, rel)
        man_rows.append({"path": rel, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
                         "width": w, "height": h, "format": fmt})
    man_df = pd.DataFrame(man_rows)
    bundle_manifest = root / "data" / "added" / "bundle_manifest.csv"
    man_df.to_csv(bundle_manifest, index=False, encoding="utf-8")

    counts = counts_table(df, excl, cfg)
    (out_dir / "counts.json").write_text(json.dumps(counts, indent=1, ensure_ascii=False), encoding="utf-8")
    (out_dir / "counts.md").write_text(counts_md(counts), encoding="utf-8")

    extract_report = json.loads((root / "data" / "added" / "extracted" / "jmmmu" / "extract_report.json")
                                .read_text(encoding="utf-8"))
    write_sources_md(root, cfg, extract_report, stats)

    exclusions_by = excl.groupby(["dataset", "stage", "reason"]).size().reset_index(name="n").to_dict("records") \
        if len(excl) else []
    report = {
        "items_total": int(len(df)),
        "items_in_main_set": int(df["in_main_set"].sum()),
        "forward_passes_per_model": {c["dataset"]: c["forward_passes_per_model"] for c in counts},
        "exclusion_records": int(len(excl)),
        "exclusions_by_reason": exclusions_by,
        "cross_language_source_mismatch_excluded": sorted(
            excl[excl["stage"] == "cross_language"]["dataset"].str.cat(
                excl[excl["stage"] == "cross_language"]["source_id"], sep="_").tolist()),
        "bundle_images": int(len(man_df)),
        "bundle_bytes": int(man_df["bytes"].sum()),
        "max_image_width": int(man_df["width"].max()),
        "max_image_height": int(man_df["height"].max()),
        "max_image_pixels": int((man_df["width"] * man_df["height"]).max()),
        "seed": cfg["seed"],
        "seed_checked_against_study_config": cfg["_seed_checked_against_study_config"],
        "config_changes": cfg.get("config_changes", []),
        "converter_stats": stats,
    }
    # The image folder is the image root of the item file; it is not uploaded on its own. make_bundle.py (kaggle
    # module) merges these images into the one Kaggle bundle together with the SLAKE items.
    top = sorted(p.name for p in bundle_root.iterdir())
    if top != ["images"]:
        raise RuntimeError(f"{bundle_root} should hold only images/, found {top}")
    rel_items = str(items_csv.relative_to(root)).replace("\\", "/")
    rel_bundle = str(bundle_root.relative_to(root)).replace("\\", "/")
    report["image_root"] = rel_bundle
    report["make_bundle_items_arg"] = f"--items {rel_items}={rel_bundle}"
    report["item_file_sha256"] = common.sha256_file(items_csv)
    report["bundle_manifest_sha256"] = common.sha256_file(bundle_manifest)
    (out_dir / "build_report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    (out_dir / "null_scan.txt").write_text(null_scan([items_csv, excl_csv, bundle_manifest]), encoding="utf-8")
    print(f"wrote {items_csv} ({len(df)} items), {len(man_df)} images ({report['bundle_bytes']:,} B), "
          f"{len(excl)} exclusion records")
    print(counts_md(counts))


if __name__ == "__main__":
    main()
