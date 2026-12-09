"""D10 merge step: combine the blind second question review with the first-pass verdicts (rule in review_merge.py).

Reads   code/prep/question_pair_review.json                        first-pass verdicts (item_id -> verdict, note)
        results/phase5/prep/pairing/question_pairs_blind.csv       what the second reviewer saw
        results/phase5/prep/pairing/question_pairs_blind_key.csv   review_id -> kind, combination, item_ids
        results/phase5/prep/pairing/question_pair_review_second.csv the second verdicts (never edited here)
        results/phase5/prep/pairing/question_pairs_blind_templates.csv what the third reviewer saw (the template-sample
                                                                   rows of the blind file; --write-third-blind)
        results/phase5/prep/pairing/question_pair_review_third.csv the third verdicts on the template-sample
                                                                   combinations (never edited here)
        code/config/study_config.json, the raw SLAKE JSON          to re-form the pairs (classified without the
                                                                   second review) for the framing check and for
                                                                   every pair of a template combination
Writes  results/phase5/prep/pairing/question_pair_review_merged.csv     one row per pair: both verdicts, reasons,
                                                                        framing check, final decision
        results/phase5/prep/pairing/question_review_merge_summary.json   counts and input/output sha256
        results/phase5/prep/pairing/question_review_merge_excluded.csv   pairs that the build without the second
                                                                        review kept and the merge excludes

Before merging, the blind file and the key on disk must be byte-identical to the ones pair_slake.py forms from the
current pairs and config (so the second verdicts refer to the combinations the key names). Then run
write_config.py --overwrite (it pins the sha256 of the four review files) and pair_slake.py, which reads the merged
table.

The template-sample combinations were accepted by the repetition rule and never had a first-pass verdict, so they
get a third, blind review by another independent agent (2026-11-09, before any model output): --write-third-blind
writes question_pairs_blind_templates.csv (the template-sample rows of the blind file, same columns and order; it
refuses to overwrite a different file); the merge recomputes it and compares bytes, like the blind file and key.

Usage: python code/prep/merge_question_review.py [--project-root PATH] [--write-third-blind]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prep.common import Paths, load_config, log, norm_en, norm_zh, sha256_file, write_csv, write_json  # noqa: E402
from prep.pair_slake import (blind_review_files, check_img_names, check_null_keys, check_total,  # noqa: E402
                             csv_bytes, load_pooled, pair_frames)
from prep import review_merge  # noqa: E402
from prep.review_merge import merge_reviews, third_blind_frame  # noqa: E402
from prep.write_config import REVIEW_FILE, read_review  # noqa: E402

BLIND = "question_pairs_blind.csv"
KEY = "question_pairs_blind_key.csv"
SECOND = "question_pair_review_second.csv"
THIRD_BLIND = "question_pairs_blind_templates.csv"
THIRD = "question_pair_review_third.csv"
MERGED = "question_pair_review_merged.csv"
SUMMARY = "question_review_merge_summary.json"
EXCLUDED = "question_review_merge_excluded.csv"


def read_str_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise RuntimeError(f"{path} not found")
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project-root", default=None)
    ap.add_argument("--write-third-blind", action="store_true",
                    help=f"write {THIRD_BLIND} (the blind file of the third review) and stop")
    args = ap.parse_args(argv)
    paths = Paths(args.project_root)
    cfg = load_config(paths)
    out = paths.res_pairing

    first_doc = read_review()
    first = first_doc["entries"]
    cfg_first = cfg["question_screen"]["review"]
    if first != cfg_first:
        diff = sorted(set(first) ^ set(cfg_first)) or sorted(i for i in first if first[i] != cfg_first.get(i))
        raise RuntimeError(f"{REVIEW_FILE} and study_config.json question_screen.review differ ({len(diff)} ids, "
                           f"e.g. {diff[:5]}); rerun write_config.py before merging")
    blind = read_str_csv(out / BLIND)
    key = read_str_csv(out / KEY)

    # the pairs, classified with the first-pass verdicts only (the second review is what is being merged)
    df = load_pooled(paths)
    check_total(df)
    nulls = check_null_keys(df)
    if len(nulls):
        raise RuntimeError(f"{len(nulls)} rows have a null/empty key; run pair_slake.py for the listing")
    check_img_names(df)
    pairs = pair_frames(df, cfg)["pairs"]

    # the key must describe the current pairing: recompute the blind file and key and compare bytes
    blind_now, key_now, _ = blind_review_files(pairs, cfg)
    for name, frame in ((BLIND, blind_now), (KEY, key_now)):
        got = hashlib.sha256(csv_bytes(frame)).hexdigest()
        disk = sha256_file(out / name)
        if got != disk:
            raise RuntimeError(f"{name} on disk (sha256 {disk}) is not the file the current pairing forms ({got}): "
                               f"the second verdicts would refer to other combinations")
    third_blind = third_blind_frame(key, blind)
    tb_bytes = csv_bytes(third_blind)
    if args.write_third_blind:
        if (out / THIRD_BLIND).exists() and (out / THIRD_BLIND).read_bytes() != tb_bytes:
            raise RuntimeError(f"{out / THIRD_BLIND} exists and differs from the file the current blind file and key "
                               f"form; it is never overwritten (a third review may refer to it)")
        write_csv(out / THIRD_BLIND, third_blind)
        log(f"wrote {out / THIRD_BLIND}: {len(third_blind)} template-sample rows, sha256 "
            f"{sha256_file(out / THIRD_BLIND)}")
        return 0
    got = hashlib.sha256(tb_bytes).hexdigest()
    if not (out / THIRD_BLIND).exists() or sha256_file(out / THIRD_BLIND) != got:
        raise RuntimeError(f"{THIRD_BLIND} is missing or is not the file the current blind file and key form "
                           f"({got}): the third verdicts would refer to other combinations")
    second = read_str_csv(out / SECOND)
    third = read_str_csv(out / THIRD)

    merged, facts = merge_reviews(key, blind, second, first, pairs, norm_en, norm_zh, third)
    write_csv(out / MERGED, merged)
    excl = pd.DataFrame(facts["excluded_by_the_merge"]["listing"],
                        columns=["item_id", "review_id", "kind", "final_decision", "item_type", "closed_native",
                                 "clean_natively_closed_before_merge", "strict_image", "question_en", "question_zh",
                                 "second_reason", "third_reason"])
    write_csv(out / EXCLUDED, excl)
    summary = {
        "about": ("D10 merge of the blind second question review with the first-pass verdicts "
                  "(code/prep/merge_question_review.py, rule in code/prep/review_merge.py)"),
        "rule": review_merge.__doc__.split("Rule (D10). ", 1)[1].strip(),
        "inputs_sha256": {
            "code/prep/question_pair_review.json": sha256_file(REVIEW_FILE),
            f"results/phase5/prep/pairing/{BLIND}": sha256_file(out / BLIND),
            f"results/phase5/prep/pairing/{KEY}": sha256_file(out / KEY),
            f"results/phase5/prep/pairing/{SECOND}": sha256_file(out / SECOND),
            f"results/phase5/prep/pairing/{THIRD_BLIND}": sha256_file(out / THIRD_BLIND),
            f"results/phase5/prep/pairing/{THIRD}": sha256_file(out / THIRD),
        },
        "outputs_sha256": {f"results/phase5/prep/pairing/{MERGED}": sha256_file(out / MERGED),
                           f"results/phase5/prep/pairing/{EXCLUDED}": sha256_file(out / EXCLUDED)},
        "first_pass_entries": len(first),
        **{k: v for k, v in facts.items()},
    }
    summary["excluded_by_the_merge"] = {k: v for k, v in facts["excluded_by_the_merge"].items() if k != "listing"}
    summary["excluded_by_the_merge"]["listing_file"] = f"results/phase5/prep/pairing/{EXCLUDED}"
    write_json(out / SUMMARY, summary)
    log(json.dumps({k: v for k, v in summary.items() if k not in ("rule",)}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
