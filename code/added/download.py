"""Download and verify the raw files of the four added datasets.

Usage (from anywhere):
    python -X utf8 code/added/download.py [--root PROJECT_ROOT] [--dataset worldmedqa_v|jmmmu|dermavqa|woundcarevqa ...]

Every file in sources.SOURCES is fetched from its pinned URL into data/added/raw/<dest>, its byte size, SHA256 and
(when given) git blob sha1 are checked against the pinned values, and a record is written to
data/added/download_manifest.json. A mismatch raises RuntimeError with both values. A file already on disk is
re-hashed and accepted only if it matches. There is no retry loop: a failed download stops the script, and a
rerun resumes from the files that are already verified.
"""
import argparse
import hashlib
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from sources import SOURCES, LICENCES  # noqa: E402

CHUNK = 1 << 20
USER_AGENT = "added-datasets/1.0 (research download; contact CONTACT_EMAIL)"


def project_root_default():
    return HERE.parent.parent


def hash_file(path, size_for_git):
    sha256 = hashlib.sha256()
    git = hashlib.sha1()
    git.update(f"blob {size_for_git}\0".encode("ascii"))
    n = 0
    with open(path, "rb") as f:
        while True:
            b = f.read(CHUNK)
            if not b:
                break
            sha256.update(b)
            git.update(b)
            n += len(b)
    return n, sha256.hexdigest(), git.hexdigest()


def verify(src, nbytes, sha256, git_sha1):
    problems = []
    if nbytes != src["size"]:
        problems.append(f"size {nbytes} != pinned {src['size']}")
    if src["sha256"] is not None and sha256 != src["sha256"]:
        problems.append(f"sha256 {sha256} != pinned {src['sha256']}")
    if src["git_sha1"] is not None and git_sha1 != src["git_sha1"]:
        problems.append(f"git blob sha1 {git_sha1} != pinned {src['git_sha1']}")
    if src["sha256"] is None and src["git_sha1"] is None:
        problems.append("no pinned hash for this source; refusing an unverifiable file")
    return problems


def fetch(src, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(src["url"], headers={"User-Agent": USER_AGENT})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=300) as r, open(part, "wb") as out:
        status = r.status
        final_url = r.geturl()
        while True:
            b = r.read(CHUNK)
            if not b:
                break
            out.write(b)
    elapsed = time.time() - t0
    return part, status, final_url, elapsed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(project_root_default()))
    ap.add_argument("--dataset", nargs="*", default=None)
    args = ap.parse_args()
    root = Path(args.root)
    raw = root / "data" / "added" / "raw"
    manifest_path = root / "data" / "added" / "download_manifest.json"
    manifest = {}
    if manifest_path.exists():
        for rec in json.loads(manifest_path.read_text(encoding="utf-8")):
            manifest[rec["dest"]] = rec

    wanted = SOURCES if not args.dataset else [s for s in SOURCES if s["dataset"] in set(args.dataset)]
    if args.dataset:
        unknown = set(args.dataset) - {s["dataset"] for s in SOURCES}
        if unknown:
            raise ValueError(f"unknown dataset(s) {sorted(unknown)}; known {sorted({s['dataset'] for s in SOURCES})}")
    if len(wanted) == 0:
        raise RuntimeError("no sources selected")

    for src in wanted:
        dest = raw / src["dest"]
        if dest.exists():
            nbytes, sha256, git_sha1 = hash_file(dest, src["size"])
            problems = verify(src, nbytes, sha256, git_sha1)
            if problems:
                raise RuntimeError(f"existing file {dest} does not match its pin: {problems}. Delete it and rerun.")
            status_note = "already present, verified"
            http_status, final_url, elapsed = None, None, None
        else:
            print(f"downloading {src['url']} -> {dest} ({src['size']:,} B)", flush=True)
            part, http_status, final_url, elapsed = fetch(src, dest)
            nbytes, sha256, git_sha1 = hash_file(part, src["size"])
            problems = verify(src, nbytes, sha256, git_sha1)
            if problems:
                raise RuntimeError(f"downloaded {src['url']} does not match its pin: {problems}; "
                                   f"partial file left at {part}")
            os.replace(part, dest)
            status_note = "downloaded, verified"
        prev = manifest.get(src["dest"])
        rec = dict(src)
        # keep the record of the actual download when a later run only re-verifies the file on disk (for example
        # after the OSF URLs were pinned to ?revision=<n>)
        if prev is not None and prev.get("http_status") is not None:
            rec["first_download"] = {k: prev[k] for k in ("url", "http_status", "final_url_host", "seconds")}
        elif prev is not None and "first_download" in prev:
            rec["first_download"] = prev["first_download"]
        rec.update({
            "local_path": str(dest.relative_to(root)).replace("\\", "/"),
            "bytes": nbytes,
            "sha256_computed": sha256,
            "git_sha1_computed": git_sha1 if src["git_sha1"] is not None else None,
            "status": status_note,
            "http_status": http_status,
            "final_url_host": (final_url.split("/")[2] if final_url else None),
            "seconds": round(elapsed, 1) if elapsed is not None else None,
            "licence": LICENCES[src["dataset"]],
        })
        manifest[src["dest"]] = rec
        manifest_path.write_text(json.dumps(sorted(manifest.values(), key=lambda r: r["dest"]), indent=1,
                                            ensure_ascii=False), encoding="utf-8")
        print(f"  {status_note}: {nbytes:,} B sha256 {sha256}", flush=True)
    print(f"done: {len(wanted)} files verified; manifest {manifest_path}")


if __name__ == "__main__":
    main()
