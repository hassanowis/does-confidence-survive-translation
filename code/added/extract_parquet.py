"""Extract the JMMMU (test) and MMMU (validation) medical parquet files into JSON lines plus raw image files.

Why a separate step: the shared project venv (code/.venv) has no parquet reader (pyarrow is not installed and must
not be installed there). This script needs only the standard library and pyarrow, so it runs with any Python
>= 3.9 that has pyarrow (Kaggle images have it; on the study PC the system Python 3.11 has pyarrow 15). Every
other step of the added-datasets module runs in code/.venv.

Usage:
    python -P -X utf8 code/added/extract_parquet.py --root PROJECT_ROOT

Output (all under data/added/extracted/jmmmu/):
    <repo>/<subject>.jsonl   one JSON object per parquet row: every non-image column, plus for each image slot
                             image_k = {"file": relative path, "sha256", "bytes", "source_path"} or null
    <repo>/images/<id>_<k>.<ext>  the image bytes exactly as stored in the parquet (no re-encoding)
    extract_report.json      row counts per file and image counts
Raises on any unexpected schema, row count or image format.
"""
import argparse
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq

SUBJECTS = [
    "Basic_Medical_Science",
    "Clinical_Medicine",
    "Diagnostics_and_Laboratory_Medicine",
    "Pharmacy",
    "Public_Health",
]
FILES = {
    "JMMMU": "JMMMU/{s}/test-00000-of-00001.parquet",
    "MMMU": "MMMU/{s}/validation-00000-of-00001.parquet",
}
EXPECTED_ROWS = 30
MAGIC = [
    (b"\x89PNG\r\n\x1a\n", "png"),
    (b"\xff\xd8\xff", "jpg"),
    (b"GIF87a", "gif"),
    (b"GIF89a", "gif"),
    (b"BM", "bmp"),
]


def image_ext(data, where):
    for sig, ext in MAGIC:
        if data.startswith(sig):
            return ext
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    raise ValueError(f"{where}: unknown image format, first bytes {data[:12]!r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    args = ap.parse_args()
    root = Path(args.root)
    raw = root / "data" / "added" / "raw" / "jmmmu"
    out = root / "data" / "added" / "extracted" / "jmmmu"
    import pyarrow
    report = {"files": [], "pyarrow_version": pyarrow.__version__}
    for repo, pattern in FILES.items():
        img_dir = out / repo / "images"
        img_dir.mkdir(parents=True, exist_ok=True)
        for s in SUBJECTS:
            src = raw / pattern.format(s=s)
            table = pq.read_table(src)
            if table.num_rows != EXPECTED_ROWS:
                raise RuntimeError(f"{src}: {table.num_rows} rows, expected {EXPECTED_ROWS}")
            names = table.column_names
            for col in ("id", "question", "options", "answer", "question_type", "image_1"):
                if col not in names:
                    raise RuntimeError(f"{src}: column {col!r} missing; columns {names}")
            slots = sorted(int(c.split("_")[1]) for c in names
                           if c.startswith("image_") and c.split("_")[1].isdigit() and c.count("_") == 1)
            n_images = 0
            lines = []
            seen_ids = set()
            for row in table.to_pylist():
                rid = row["id"]
                if rid in seen_ids:
                    raise RuntimeError(f"{src}: duplicate id {rid}")
                seen_ids.add(rid)
                rec = {}
                for k, v in row.items():
                    if k.startswith("image_") and k.count("_") == 1 and k.split("_")[1].isdigit():
                        continue
                    rec[k] = v
                for k in slots:
                    v = row[f"image_{k}"]
                    if v is None:
                        rec[f"image_{k}"] = None
                        continue
                    data = v.get("bytes")
                    if data is None or len(data) == 0:
                        raise RuntimeError(f"{src}: {rid} image_{k} has a struct but no bytes (path {v.get('path')})")
                    ext = image_ext(data, f"{src}:{rid}:image_{k}")
                    fname = f"{rid}_{k}.{ext}"
                    (img_dir / fname).write_bytes(data)
                    rec[f"image_{k}"] = {
                        "file": f"{repo}/images/{fname}",
                        "sha256": hashlib.sha256(data).hexdigest(),
                        "bytes": len(data),
                        "source_path": v.get("path"),
                    }
                    n_images += 1
                lines.append(json.dumps(rec, ensure_ascii=False))
            dest = out / repo / f"{s}.jsonl"
            dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
            report["files"].append({"repo": repo, "subject": s, "parquet": str(src.relative_to(root)).replace("\\", "/"),
                                    "rows": table.num_rows, "images": n_images, "image_slots": slots,
                                    "jsonl": str(dest.relative_to(root)).replace("\\", "/")})
            print(f"{repo} {s}: {table.num_rows} rows, {n_images} images")
    (out / "extract_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"wrote {out / 'extract_report.json'}")


if __name__ == "__main__":
    main()
