"""Tests for the added-dataset converters (run after download.py, extract_parquet.py and build_added.py).

    code/.venv/Scripts/python.exe -X utf8 -m pytest code/added/tests -q

Checks, per the task: four distinct options in every language, a valid gold letter, the same source options in
every language (re-derived from the raw files, not from the converter), the two languages of an item being the
same item (cross-language checks re-run on the built file), image paths that exist, counts against Table I, that
every source record is either an item or a listed exclusion, and the cluster_id contract of the analysis. No
`assert` statements (AGENT_BRIEF A9): failures go through expect(), which reports the actual values.
"""
import ast
import base64
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
ADDED = HERE.parent
ROOT = Path(os.environ.get("ADDED_ROOT", str(ADDED.parent.parent)))
sys.path.insert(0, str(ADDED))
import common  # noqa: E402
import convert_dermavqa  # noqa: E402
import convert_woundcare  # noqa: E402
import crosslang  # noqa: E402

RAW = ROOT / "data" / "added" / "raw"
BUNDLE = ROOT / "data" / "added" / "bundle_images"
ITEMS = ROOT / "data" / "added" / "eval_items_added.csv"
EXCL = ROOT / "results" / "phase5" / "added" / "exclusions.csv"


def expect(cond, msg):
    if not cond:
        pytest.fail(msg)


@pytest.fixture(scope="module")
def cfg():
    return common.load_config(ROOT)


@pytest.fixture(scope="module")
def df():
    if not ITEMS.exists():
        pytest.fail(f"{ITEMS} missing - run build_added.py first")
    d = pd.read_csv(ITEMS, keep_default_na=False, dtype=str)
    expect(len(d) > 0, "item file is empty")
    return d


@pytest.fixture(scope="module")
def excl():
    return pd.read_csv(EXCL, keep_default_na=False, dtype=str)


@pytest.fixture(scope="module")
def rules(cfg):
    return convert_dermavqa.Rules(cfg["dermavqa"])


def texts_of(row):
    return json.loads(row["texts"])


# ---------------------------------------------------------------- contract checks over every row


def test_columns_follow_spec(df):
    expect(list(df.columns) == common.ALL_COLUMNS,
           f"columns {list(df.columns)} != SPEC + extras {common.ALL_COLUMNS}")
    expect(list(df.columns[:len(common.SPEC_COLUMNS)]) == common.SPEC_COLUMNS, "SPEC columns not first")


def test_item_ids_unique_and_prefixed(df):
    dup = df["item_id"][df["item_id"].duplicated()].tolist()
    expect(not dup, f"duplicate item ids {dup[:10]}")
    bad = [r.item_id for r in df.itertuples() if not r.item_id.startswith(r.dataset + "_")]
    expect(not bad, f"item ids without <dataset>_ prefix: {bad[:10]}")
    expect(set(df["dataset"]) == set(common.DATASETS), f"datasets {sorted(set(df['dataset']))}")


def test_four_distinct_options_every_language(df):
    """Exactly four non-empty, pairwise different option strings per language: the kaggle runner refuses a file with
    a repeated option string (items.py read_items), and such an item cannot be scored as a four-way choice."""
    bad = []
    for _, r in df.iterrows():
        t = texts_of(r)
        langs = json.loads(r["languages"])
        if list(t) != langs:
            bad.append((r["item_id"], "languages", list(t), langs))
        for l, v in t.items():
            opts = v["options"]
            if not isinstance(opts, list) or len(opts) != 4:
                bad.append((r["item_id"], l, "n_options", opts))
                continue
            if any((not isinstance(o, str)) or not o.strip() for o in opts):
                bad.append((r["item_id"], l, "empty option", opts))
            if len(set(opts)) != 4 or len({o.strip() for o in opts}) != 4:
                bad.append((r["item_id"], l, "repeated option string", opts))
            if not v["question"].strip():
                bad.append((r["item_id"], l, "empty question"))
    expect(not bad, f"{len(bad)} rows break the four-option rule: {bad[:5]}")
    expect(set(df["flag_duplicate_options"]) == {"False"}, f"flag_duplicate_options {set(df['flag_duplicate_options'])}")


def test_gold_letter_valid(df):
    bad = df[~df["gold_letter"].isin(["A", "B", "C", "D"])]
    expect(len(bad) == 0, f"invalid gold letters: {bad[['item_id', 'gold_letter']].head().values.tolist()}")


def test_conditions_matched_only(df):
    bad = []
    for _, r in df.iterrows():
        langs = json.loads(r["languages"])
        conds = json.loads(r["conditions"])
        want = [f"{common.LANG_TO_CODE[l]}_{common.LANG_TO_CODE[l]}" for l in langs]
        if conds != want or langs[0] != "en" or len(langs) < 2:
            bad.append((r["item_id"], conds, langs))
    expect(not bad, f"conditions not matched-only per language: {bad[:5]}")


def test_kind_and_empty_spec_fields(df):
    expect(set(df["kind"]) == {"answerable"}, f"kinds {set(df['kind'])}")
    for col in ("twin_id", "masked_px", "masked_frac", "substitution"):
        expect(set(df[col]) == {""}, f"{col} should be empty for answerable added items: {set(df[col])}")


def test_main_set_and_subsets(df):
    """Only WoundcareVQA (study-written Chinese) is outside the main set; every other excluded case is not in the
    file at all, because the analysis does not read in_main_set for the added datasets."""
    w = df[df["dataset"] == "woundcarevqa"]
    o = df[df["dataset"] != "woundcarevqa"]
    expect(set(w["in_main_set"]) == {"False"} and set(w["subset"]) == {"study_zh_wording"},
           f"WoundcareVQA in_main_set {set(w['in_main_set'])} subset {set(w['subset'])}")
    expect(set(o["in_main_set"]) == {"True"}, f"other datasets in_main_set {set(o['in_main_set'])}")
    expect(set(df[df["dataset"] == "worldmedqa_v"]["subset"]) == {"main"}, "WorldMedQA-V subsets")


def test_cluster_id_contract(df, cfg):
    """analysis/added.py resamples whole cases by cluster_id: filled with the encounter for every WoundcareVQA item,
    empty for every other added item (cluster_rule in added_config.json)."""
    expect("cluster_id" in df.columns, "cluster_id column missing")
    w = df[df["dataset"] == "woundcarevqa"]
    o = df[df["dataset"] != "woundcarevqa"]
    expect((w["cluster_id"] == w["case_id"]).all() and (w["cluster_id"] != "").all(),
           "WoundcareVQA cluster_id must equal case_id and be non-empty")
    expect(w["cluster_id"].nunique() == cfg["expected_table_I"]["woundcarevqa"]["cases"],
           f"WoundcareVQA clusters {w['cluster_id'].nunique()}")
    expect(w.groupby("cluster_id").size().eq(5).all(), "every WoundcareVQA cluster must hold five items")
    expect((o["cluster_id"] == "").all(), f"cluster_id filled outside WoundcareVQA: {o[o['cluster_id'] != '']['item_id'].tolist()[:5]}")


def test_image_paths_exist_and_match_manifest(df):
    missing, outside = [], []
    referenced = set()
    for _, r in df.iterrows():
        by_lang = json.loads(r["image_paths_by_lang"])
        expect(json.loads(r["image_paths"]) == by_lang["en"], f"{r['item_id']}: image_paths != image_paths_by_lang.en")
        expect(set(by_lang) == set(json.loads(r["languages"])), f"{r['item_id']}: image languages {sorted(by_lang)}")
        for paths in by_lang.values():
            expect(len(paths) >= 1, f"{r['item_id']}: no image")
            for p in paths:
                referenced.add(p)
                if not p.startswith("images/" + r["dataset"] + "/"):
                    outside.append(p)
                if not (BUNDLE / p).is_file():
                    missing.append(p)
    expect(not outside, f"paths outside images/<dataset>/: {outside[:5]}")
    expect(not missing, f"{len(missing)} image files missing: {missing[:5]}")
    man = pd.read_csv(ROOT / "data" / "added" / "bundle_manifest.csv", keep_default_na=False, dtype=str)
    expect(set(man["path"]) == referenced, f"manifest {len(man)} paths vs referenced {len(referenced)}")
    bad = [p for p, h in zip(man["path"], man["sha256"]) if common.sha256_file(BUNDLE / p) != h]
    expect(not bad, f"bundle files whose sha256 differs from the manifest: {bad[:5]}")
    on_disk = {p.relative_to(BUNDLE).as_posix() for p in BUNDLE.rglob("*") if p.is_file()}
    expect(on_disk == referenced, f"{len(on_disk - referenced)} unreferenced image files, e.g. {sorted(on_disk - referenced)[:5]}")


def test_image_folder_holds_only_images():
    """data/added/bundle_images is the image root for make_bundle.py, not a separate upload."""
    top = sorted(p.name for p in BUNDLE.iterdir())
    expect(top == ["images"], f"unexpected top-level entries in {BUNDLE}: {top}")


def test_same_image_flag_consistent(df):
    for _, r in df.iterrows():
        by_lang = json.loads(r["image_paths_by_lang"])
        same = len({tuple(v) for v in by_lang.values()}) == 1
        expect(str(same) == r["same_image_all_langs"], f"{r['item_id']}: same_image_all_langs {r['same_image_all_langs']}")
        if r["dataset"] != "jmmmu":
            expect(same, f"{r['item_id']}: only JMMMU may use different images per language")


# ---------------------------------------------------------------- counts against Table I and accounting


def test_counts_against_table_I(df, cfg, excl):
    exp = cfg["expected_table_I"]
    w = df[df["dataset"] == "worldmedqa_v"]
    wx = excl[excl["dataset"] == "worldmedqa_v"]
    for country in ("brazil", "israel", "japan", "spain"):
        n = int((w["content_type"] == f"exam_question_{country}").sum())
        nx = int(wx["source_id"].str.startswith(f"{country}_").sum())
        expect(n + nx == exp["worldmedqa_v"][country],
               f"WorldMedQA-V {country}: {n} items + {nx} exclusions vs Table I {exp['worldmedqa_v'][country]}")
    j = df[df["dataset"] == "jmmmu"]
    expect(len(j) == exp["jmmmu"]["four_option"], f"JMMMU {len(j)} vs {exp['jmmmu']['four_option']}")
    n_orig = int((j["subset"] == "original_image").sum())
    expect(n_orig == exp["jmmmu"]["four_option_original_image"], f"JMMMU original-image {n_orig}")
    jx = excl[excl["dataset"] == "jmmmu"]
    expect(len(j) + len(jx) == exp["jmmmu"]["medical_items"], f"JMMMU {len(j)} items + {len(jx)} exclusions != 150")
    d = df[df["dataset"] == "dermavqa"]
    dx = excl[(excl["dataset"] == "dermavqa") & (excl["stage"] != "language")]
    expect(len(d) + len(dx) == exp["dermavqa"]["cases"], f"DermaVQA {len(d)} items + {len(dx)} case exclusions != 156")
    expect(set(d["item_id"].str.replace("dermavqa_", "", regex=False)).isdisjoint(set(dx["source_id"])),
           "a DermaVQA case is both an item and an exclusion")
    dl = excl[(excl["dataset"] == "dermavqa") & (excl["stage"] == "language")]
    for sid in dl["source_id"]:
        eid, lang = sid.rsplit("_", 1)
        expect(f"dermavqa_{eid}" in set(d["item_id"]), f"dropped language {sid} of a case that is not an item")
        langs = json.loads(d[d["item_id"] == f"dermavqa_{eid}"].iloc[0]["languages"])
        expect(lang not in langs, f"{sid} listed as dropped but the item still has {langs}")
    n_lang = sum(len(json.loads(v)) for v in d["languages"])
    expect(n_lang + len(dl) == 3 * len(d), f"DermaVQA languages {n_lang} + dropped {len(dl)} != 3 x {len(d)}")
    wc = df[df["dataset"] == "woundcarevqa"]
    expect(wc["case_id"].nunique() == exp["woundcarevqa"]["cases"], f"WoundcareVQA cases {wc['case_id'].nunique()}")
    expect(len(wc) == exp["woundcarevqa"]["cases"] * exp["woundcarevqa"]["fields"], f"WoundcareVQA items {len(wc)}")
    imgs = set()
    for v in wc["image_paths"]:
        imgs.update(json.loads(v))
    expect(len(imgs) == exp["woundcarevqa"]["images"], f"WoundcareVQA images {len(imgs)}")
    wcx = excl[excl["dataset"] == "woundcarevqa"]
    expect(len(wcx) == exp["woundcarevqa"]["cases"] * 2, f"WoundcareVQA field exclusions {len(wcx)} != 477 x 2")


# ---------------------------------------------------------------- same source options in every language


def read_tsv(path):
    csv.field_size_limit(2**31 - 1)
    with open(path, encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh, delimiter="\t", quotechar='"', doublequote=True, strict=True))
    return [dict(zip(rows[0], r)) for r in rows[1:]]


def test_worldmedqa_options_and_gold_from_source(df, cfg, excl):
    sub = df[df["dataset"] == "worldmedqa_v"].set_index("item_id")
    wx = excl[excl["dataset"] == "worldmedqa_v"].set_index("source_id")
    mismatch = cfg["worldmedqa_v"]["source_mismatch"]
    checked, excluded = 0, 0
    for country, lang in cfg["worldmedqa_v"]["countries"].items():
        loc = read_tsv(RAW / "worldmedqa_v" / f"{country}_local_processed.tsv")
        eng = read_tsv(RAW / "worldmedqa_v" / f"{country}_english_processed.tsv")
        for pos, (lo, en) in enumerate(zip(loc, eng)):
            sid = f"{country}_{lo['index']}_r{pos + 1:03d}"
            iid = f"worldmedqa_v_{sid}"
            dup = any(len({x[k].strip() for k in "ABCD"}) < 4 for x in (lo, en))
            if dup or iid in mismatch:
                expect(iid not in sub.index, f"{iid} should be excluded (duplicate options {dup}, "
                                             f"source mismatch {iid in mismatch})")
                expect(sid in wx.index, f"{sid} excluded but not listed in exclusions.csv")
                want = "options" if dup else "cross_language"
                expect(wx.loc[sid, "stage"] == want, f"{sid}: stage {wx.loc[sid, 'stage']} != {want}")
                excluded += 1
                continue
            expect(iid in sub.index, f"{iid} missing")
            r = sub.loc[iid]
            t = json.loads(r["texts"])
            expect(t["en"]["options"] == [en[k].strip() for k in "ABCD"], f"{iid}: English options differ from source")
            expect(t[lang]["options"] == [lo[k].strip() for k in "ABCD"], f"{iid}: {lang} options differ from source")
            expect(r["gold_letter"] == lo["correct_option"] == en["correct_option"], f"{iid}: gold differs")
            img = (BUNDLE / json.loads(r["image_paths"])[0]).read_bytes()
            expect(img == base64.b64decode(lo["image"]) == base64.b64decode(en["image"]), f"{iid}: image bytes differ")
            checked += 1
    expect(checked + excluded == 568, f"checked {checked} + excluded {excluded} WorldMedQA-V items, expected 568")
    expect(excluded == len(wx), f"{excluded} source rows excluded, exclusions.csv lists {len(wx)}")


def _crosslang_groups(df):
    groups = {}
    for _, r in df[df["dataset"].isin(["worldmedqa_v", "jmmmu"])].iterrows():
        t = json.loads(r["texts"])
        langs = json.loads(r["languages"])
        groups.setdefault((r["dataset"], r["content_type"], langs[1]), []).append(
            {"item_id": r["item_id"], "en": t["en"], "local": t[langs[1]]})
    return groups


def test_crosslang_checks_rerun_on_built_items(df, cfg):
    """Re-run the automatic cross-language checks on the BUILT item file: every remaining finding must be a reviewed
    false positive, and every reviewed false positive must still be found (no stale review)."""
    reviewed = {**cfg["worldmedqa_v"]["reviewed_not_mismatch"], **cfg["jmmmu"]["reviewed_not_mismatch"]}
    found = set()
    unexplained = []
    for (ds, ct, lang), items in _crosslang_groups(df).items():
        for d in crosslang.detect(items, lang, cfg["crosslang_checks"]):
            found.add(d["key"])
            if d["key"] not in reviewed:
                unexplained.append((d["key"], d["evidence"]))
    expect(not unexplained, f"{len(unexplained)} cross-language findings in the built file: {unexplained[:5]}")
    expect(found == set(reviewed), f"reviewed entries not reproduced: {sorted(set(reviewed) - found)}")


def test_source_mismatch_items_are_excluded(df, cfg, excl):
    ids = set(df["item_id"])
    for ds in ("worldmedqa_v", "jmmmu"):
        for iid, m in cfg[ds]["source_mismatch"].items():
            expect(iid not in ids, f"{iid} is in the pre-registered source_mismatch list but still in the item file")
            sid = iid[len(ds) + 1:]
            row = excl[(excl["dataset"] == ds) & (excl["source_id"] == sid)]
            expect(len(row) == 1 and row.iloc[0]["stage"] == "cross_language" and m["evidence"] in row.iloc[0]["detail"],
                   f"{iid}: exclusion record {row.to_dict('records')}")
    expect(len(cfg["worldmedqa_v"]["source_mismatch"]) == 8, "the eight WorldMedQA-V source mismatches of 2026-11-09")


def test_jmmmu_options_and_gold_from_source(df):
    ext = ROOT / "data" / "added" / "extracted" / "jmmmu"
    J, M = {}, {}
    for f in (ext / "JMMMU").glob("*.jsonl"):
        for line in f.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            J[r["id"]] = r
    for f in (ext / "MMMU").glob("*.jsonl"):
        for line in f.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            M[r["id"]] = r
    sub = df[df["dataset"] == "jmmmu"]
    expect(len(sub) == 92, f"{len(sub)} JMMMU items")
    for _, r in sub.iterrows():
        rid = r["item_id"][len("jmmmu_"):]
        t = json.loads(r["texts"])
        expect(t["en"]["options"] == [o.strip() for o in ast.literal_eval(M[rid]["options"])], f"{rid}: en options")
        expect(t["ja"]["options"] == [o.strip() for o in ast.literal_eval(J[rid]["options"])], f"{rid}: ja options")
        expect(r["gold_letter"] == J[rid]["answer"] == M[rid]["answer"], f"{rid}: gold")
        by_lang = json.loads(r["image_paths_by_lang"])
        same_bytes = all((BUNDLE / a).read_bytes() == (BUNDLE / b).read_bytes() for a, b in zip(by_lang["en"], by_lang["ja"]))
        expect((r["subset"] == "original_image") == same_bytes, f"{rid}: subset {r['subset']} but byte-identical {same_bytes}")
        for k, p in enumerate(by_lang["en"], start=1):
            expect(hashlib.sha256((BUNDLE / p).read_bytes()).hexdigest() == M[rid][f"image_{k}"]["sha256"], f"{rid}: en image {k}")
        for k, p in enumerate(by_lang["ja"], start=1):
            expect(hashlib.sha256((BUNDLE / p).read_bytes()).hexdigest() == J[rid][f"image_{k}"]["sha256"], f"{rid}: ja image {k}")


def load_derma(cfg):
    recs = []
    for split, rel in cfg["dermavqa"]["files"].items():
        for r in json.loads((RAW / rel).read_text(encoding="utf-8")):
            recs.append((split, r))
    return recs


def test_dermavqa_every_option_is_one_source_response_in_all_languages(df, cfg, rules):
    recs = load_derma(cfg)
    by_pair = {}
    for _, r in recs:
        for x in r["responses"]:
            key = (x["content_en"].strip(), x["content_zh"].strip())
            by_pair.setdefault(key, []).append((r["encounter_id"], x))
    own = {r["encounter_id"]: r for _, r in recs}
    sub = df[df["dataset"] == "dermavqa"]
    expect(len(sub) > 0, "no DermaVQA items")
    for _, r in sub.iterrows():
        eid = r["item_id"][len("dermavqa_"):]
        t = json.loads(r["texts"])
        langs = json.loads(r["languages"])
        expect(list(t) == langs and langs[:2] == ["en", "zh"] and set(langs) <= {"en", "zh", "es"},
               f"{eid}: languages {list(t)}")
        sources = []
        for k in range(4):
            key = (t["en"]["options"][k], t["zh"]["options"][k])
            expect(key in by_pair, f"{eid} option {'ABCD'[k]}: en/zh texts are not one source response: {key}")
            hits = by_pair[key]
            if "es" in t:
                hits = [(e, x) for e, x in hits if x["content_es"].strip() == t["es"]["options"][k]]
                expect(hits, f"{eid} option {'ABCD'[k]}: Spanish text is not the same source response")
            sources.append(hits)
        g = "ABCD".index(r["gold_letter"])
        flagged_own = [x for e, x in sources[g] if e == eid and x["contains_freq_ans"] == 1.0]
        expect(len(flagged_own) >= 1, f"{eid}: gold option is not a flagged response of its own case")
        expect(not rules.agreement_only(t["en"]["options"][g], t["zh"]["options"][g]), f"{eid}: gold is agreement-only")
        own_norm = [convert_dermavqa.norm(x["content_en"]) for x in own[eid]["responses"]]
        for k in range(4):
            if k == g:
                continue
            expect(any(e != eid for e, _ in sources[k]), f"{eid}: distractor {'ABCD'[k]} is not another case's response")
            expect(convert_dermavqa.norm(t["en"]["options"][k]) not in own_norm,
                   f"{eid}: distractor {'ABCD'[k]} equals a response of its own case")
            why = rules.inadmissible(t["en"]["options"][k], t["zh"]["options"][k])
            expect(why is None, f"{eid}: distractor {'ABCD'[k]} is inadmissible ({why}): {t['en']['options'][k]!r}")
        q = t["en"]["question"]
        expect(own[eid]["query_content_en"].strip() in q, f"{eid}: English question is not the case's query")


def test_dermavqa_gold_exclusions_match_the_rule(cfg, excl, rules):
    """Gold-stage exclusions = the cases the automatic rule cannot build, with the rule's reason, except the cases
    the user excluded by name (dermavqa.excluded_cases, D8), which carry the decision as their reason."""
    recs = load_derma(cfg)
    user = cfg["dermavqa"]["excluded_cases"]
    want = {}
    for _, r in recs:
        i, x, info = convert_dermavqa.pick_gold(r, rules)
        if x is None:
            want[r["encounter_id"]] = info["reason"]
    want.update(user)
    dx = excl[(excl["dataset"] == "dermavqa") & (excl["stage"] == "gold")]
    got = dict(zip(dx["source_id"], dx["reason"]))
    expect(len(dx) == len(got), f"a DermaVQA case has more than one gold-stage record: {dx['source_id'].tolist()}")
    expect(got == want, f"gold-stage exclusions differ from the rule: {sorted(set(got.items()) ^ set(want.items()))}")
    expect("no constructible correct option" not in set(dx["reason"]), "old, inaccurate exclusion reason still used")
    other = excl[(excl["dataset"] == "dermavqa") & (excl["stage"] != "gold")]
    expect(set(other["stage"]) <= {"distractors", "language", "question"}, f"unexpected DermaVQA stages {set(other['stage'])}")


# ---------------------------------------------------------------- user decision D8 (DermaVQA gold)


def test_d8_fallback_off_and_decision_recorded(cfg):
    fb = cfg["dermavqa"]["unflagged_majority_fallback"]
    expect(fb["enabled"] is False, f"D8: unflagged_majority_fallback.enabled must be False, got {fb['enabled']!r}")
    expect("D8" in fb["decision"] and "OFF" in fb["decision"] and "PENDING" not in fb["decision"],
           f"D8 decision not recorded in the config: {fb['decision']!r}")
    d8 = [c for c in cfg["config_changes"] if c["id"] == "D8"]
    expect(len(d8) == 1, f"config_changes D8 entries: {d8}")
    for k in ("date", "when", "what", "why"):
        expect(d8[0].get(k, "").strip() != "", f"config_changes D8 lacks {k}: {d8[0]}")
    expect(d8[0]["date"] == "2026-11-09" and "before any model output" in d8[0]["when"], f"D8 timing {d8[0]}")
    expect(set(cfg["dermavqa"]["excluded_cases"]) == {"ENC00967"},
           f"D8 excludes exactly ENC00967 by name: {cfg['dermavqa']['excluded_cases']}")


def test_d8_enc00967_excluded_listed_and_18_unflagged_stay_excluded(df, cfg, excl, rules):
    ids = set(df["item_id"])
    expect("dermavqa_ENC00967" not in ids, "ENC00967 is in the item file")
    row = excl[(excl["dataset"] == "dermavqa") & (excl["source_id"] == "ENC00967")]
    expect(len(row) == 1, f"ENC00967 exclusion records: {row.to_dict('records')}")
    r = row.iloc[0]
    expect(r["stage"] == "gold" and r["reason"] == cfg["dermavqa"]["excluded_cases"]["ENC00967"],
           f"ENC00967 record {r.to_dict()}")
    expect("D8" in r["reason"] and "'Agreed.'" in r["reason"], f"ENC00967 reason does not state the decision: {r['reason']}")
    det = json.loads(r["detail"])
    expect(det["automatic_gold_rule"] == convert_dermavqa.REASON_ONLY_AGREEMENT,
           f"ENC00967: the automatic rule should also find only agreement replies, detail {det}")
    expect("Agreed." in det["flagged_responses_en"] and len(det["flagged_responses_en"]) == 3,
           f"ENC00967 flagged responses {det['flagged_responses_en']}")
    expect(all(rules.agreement_only(e, z) for e, z in zip(det["flagged_responses_en"], det["flagged_responses_zh"])),
           f"ENC00967 flagged responses are not all agreement-only: {det}")
    noflag = excl[(excl["dataset"] == "dermavqa") & (excl["reason"] == convert_dermavqa.REASON_NO_FLAG)]
    expect(len(noflag) == 18, f"D8: the 18 unflagged cases stay excluded, found {len(noflag)}")
    expect(not ({f"dermavqa_{e}" for e in noflag["source_id"]} & ids), "an unflagged case is in the item file")
    rep = json.loads((ROOT / "results" / "phase5" / "added" / "build_report.json").read_text(encoding="utf-8"))
    st = rep["converter_stats"]["dermavqa"]
    expect(st["unflagged_majority_fallback_enabled"] is False and st["gold_from_unflagged_majority_fallback"] == 0,
           f"fallback used: {st['unflagged_majority_fallback_enabled']} {st['gold_from_unflagged_majority_fallback']}")
    would = {w["encounter_id"] for w in st["unflagged_majority_fallback_would_add"]}
    expect(would == {"ENC00868", "ENC00972", "ENC00981"} and not ({f"dermavqa_{e}" for e in would} & ids),
           f"fallback cases listed / built: {would}")
    expect(set(st["user_excluded_cases"]) == {"ENC00967"}, f"build report user exclusions {st['user_excluded_cases']}")
    expect(st["items"] == 137 and st["excluded_cases"] == 19, f"DermaVQA items {st['items']}, excluded {st['excluded_cases']}")
    expect(any(c["id"] == "D8" for c in rep["config_changes"]), "build report lacks the D8 config change")


def test_d8_rules_reject_malformed_exclusions(cfg):
    base = cfg["dermavqa"]
    for bad in ({"ENC0096": "short id"}, {"ENC00967": ""}, {"ENC00967": None}, ["ENC00967"]):
        d = dict(base, excluded_cases=bad)
        with pytest.raises(ValueError):
            convert_dermavqa.Rules(d)
    d = {k: v for k, v in base.items() if k != "excluded_cases"}
    with pytest.raises(ValueError):
        convert_dermavqa.Rules(d)
    d = dict(base, unflagged_majority_fallback=dict(base["unflagged_majority_fallback"], enabled="off"))
    with pytest.raises(ValueError):
        convert_dermavqa.Rules(d)


def test_d8_unknown_excluded_case_raises_before_writing(cfg, tmp_path):
    c = dict(cfg, dermavqa=dict(cfg["dermavqa"], excluded_cases={"ENC00967": "x", "ENC99999": "not a case"}))
    with pytest.raises(RuntimeError, match="ENC99999"):
        convert_dermavqa.convert(ROOT, c, tmp_path)
    expect(not any(tmp_path.iterdir()), f"files written before the check raised: {list(tmp_path.iterdir())}")


def test_query_parts_same_in_every_language(df, cfg):
    """No language of an item may lack a query title or content that another language of the item has."""
    recs = {r["encounter_id"]: r for _, r in load_derma(cfg)}
    wrecs = {r["encounter_id"]: r for r in json.loads((RAW / cfg["woundcarevqa"]["corpus"]).read_text(encoding="utf-8"))}
    bad = []
    for _, row in df[df["dataset"].isin(["dermavqa", "woundcarevqa"])].iterrows():
        if row["dataset"] == "dermavqa":
            rec = recs[row["item_id"][len("dermavqa_"):]]
        else:
            rec = wrecs[row["case_id"][len("woundcarevqa_"):]]
        pats = {l: common.query_pattern(rec[f"query_title_{l}"], rec[f"query_content_{l}"], row["item_id"])
                for l in json.loads(row["languages"])}
        if len(set(pats.values())) != 1:
            bad.append((row["item_id"], pats))
    expect(not bad, f"{len(bad)} items whose languages carry different query parts: {bad[:5]}")


def test_woundcare_options_are_same_labels_in_both_languages(df, cfg):
    lab = json.loads((ROOT / cfg["woundcarevqa"]["labels_file"]).read_text(encoding="utf-8"))
    recs = {r["encounter_id"]: r for r in json.loads((RAW / cfg["woundcarevqa"]["corpus"]).read_text(encoding="utf-8"))}
    sub = df[df["dataset"] == "woundcarevqa"]
    for _, r in sub.iterrows():
        eid, field = r["item_id"][len("woundcarevqa_"):].split("_", 1)
        labels = lab["labels"][field]
        en2code = {v["en"]: c for c, v in labels.items()}
        zh2code = {v["zh"]: c for c, v in labels.items()}
        t = json.loads(r["texts"])
        codes_en = [en2code.get(o) for o in t["en"]["options"]]
        codes_zh = [zh2code.get(o) for o in t["zh"]["options"]]
        expect(None not in codes_en and codes_en == codes_zh, f"{r['item_id']}: en codes {codes_en} vs zh codes {codes_zh}")
        expect(len(set(codes_en)) == 4, f"{r['item_id']}: repeated labels {codes_en}")
        gold = recs[eid][field]
        expect(codes_en["ABCD".index(r["gold_letter"])] == gold, f"{r['item_id']}: gold letter does not point at {gold}")
        rng = common.item_rng(cfg["seed"], r["item_id"])
        order = [gold] + rng.sample(sorted(c for c in labels if c != gold), 3)
        rng.shuffle(order)
        expect(order == codes_en, f"{r['item_id']}: options {codes_en} are not the seeded draw {order}")
        expect(r["subset"] == "study_zh_wording" and r["in_main_set"] == "False", f"{r['item_id']}: not a separate subset")
        expect(t["zh"]["question"].endswith(lab["stem"]["zh"]), f"{r['item_id']}: zh stem missing")
        expect(t["en"]["question"].endswith(lab["stem"]["en"]), f"{r['item_id']}: en stem missing")
        ts = json.loads(r["text_source"])
        expect(lab["review"]["status"] in ts["zh"], f"{r['item_id']}: review status not recorded")
        expect("original Chinese post" in ts["zh"] and "human translation" in ts["en"]
               and "human translation" not in ts["zh"], f"{r['item_id']}: query provenance {ts}")


def test_woundcare_zh_file_is_marked_study_authored():
    lab = json.loads((ADDED / "woundcare_zh_labels.json").read_text(encoding="utf-8"))
    expect("STUDY-AUTHORED" in lab["_STATUS"], "labels file lost its study-authored marking")
    expect(lab["review"]["status"] in convert_woundcare.REVIEW_STATUSES, f"review status {lab['review']['status']}")


# ---------------------------------------------------------------- user decision D10 (WoundcareVQA Chinese labels)

REVIEW_FILE = ROOT / "results" / "phase5" / "added" / "woundcare_zh_review.json"
D10_STATUS = "two_independent_model_reviews_no_human"


@pytest.fixture(scope="module")
def labels(cfg):
    return json.loads((ROOT / cfg["woundcarevqa"]["labels_file"]).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def review():
    if not REVIEW_FILE.exists():
        pytest.fail(f"{REVIEW_FILE} missing (second review of the Chinese labels)")
    return json.loads(REVIEW_FILE.read_text(encoding="utf-8"))


def test_d10_review_block(labels, cfg):
    rv = labels["review"]
    expect(rv["status"] == D10_STATUS, f"D10: review.status {rv['status']!r}, expected {D10_STATUS!r}")
    expect("no human reader" in rv["reviewer"] and "two independent model reviews" in rv["reviewer"],
           f"D10 reviewer text {rv['reviewer']!r}")
    expect(rv["date"] == "2026-11-09" and "D10" in rv["decision"], f"date {rv['date']!r} decision {rv.get('decision')!r}")
    expect(rv["second_review_file"] == REVIEW_FILE.relative_to(ROOT).as_posix(), f"review file {rv['second_review_file']}")
    d10 = [c for c in cfg["config_changes"] if c["id"] == "D10"]
    expect(len(d10) == 1 and all(d10[0].get(k, "").strip() for k in ("date", "when", "what", "why")),
           f"config_changes D10 entry {d10}")
    convert_woundcare.check_review(Path("labels"), labels)  # raises on an inconsistent block


def test_d10_every_review_verdict_is_applied_or_explained(labels, review):
    """Each 'change' verdict of the second review is either applied (current text = proposal, old = reviewed draft)
    or listed as not applied with a reason; every 'ok' string is unchanged; nothing else changed."""
    rv = labels["review"]
    applied = {(c["field"], c["code"]): c for c in rv["changes_applied"]}
    not_applied = {(p["field"], p["code"]): p for p in rv["proposals_not_applied"]}
    expect(review["stem"]["verdict"] == "ok" and labels["stem"]["zh"] == review["stem"]["zh_draft"]
           and labels["stem"]["en"] == review["stem"]["en"], "stem changed although the review said ok")
    n_change, n_ok = 0, 0
    for field, codes in review["labels"].items():
        expect(set(codes) == set(labels["labels"][field]), f"{field}: reviewed codes {sorted(codes)}")
        for code, v in codes.items():
            cur = labels["labels"][field][code]
            expect(cur["en"] == v["en"], f"{field}.{code}: English label differs from the reviewed one")
            if v["verdict"] == "ok":
                n_ok += 1
                expect(cur["zh"] == v["zh_draft"] and (field, code) not in applied,
                       f"{field}.{code}: reviewed ok but changed: {v['zh_draft']!r} -> {cur['zh']!r}")
                continue
            expect(v["verdict"] == "change", f"{field}.{code}: unknown verdict {v['verdict']!r}")
            n_change += 1
            key = (field, code)
            expect((key in applied) != (key in not_applied), f"{field}.{code}: proposal neither/both applied and not")
            if key in applied:
                c = applied[key]
                expect(c["old"] == v["zh_draft"] and c["new"] == v["zh_suggested"] == cur["zh"],
                       f"{field}.{code}: recorded {c['old']!r} -> {c['new']!r}, review {v['zh_draft']!r} -> "
                       f"{v['zh_suggested']!r}, current {cur['zh']!r}")
                expect(c["reviewer_reason"] == v["reason"], f"{field}.{code}: reviewer reason not copied verbatim")
            else:
                expect(cur["zh"] == v["zh_draft"] and not_applied[key]["why_not_applied"].strip(),
                       f"{field}.{code}: not applied but text changed, or no reason given")
    expect(set(applied) | set(not_applied) <= {(f, c) for f, cs in review["labels"].items() for c, v in cs.items()
                                               if v["verdict"] == "change"},
           f"changes recorded that the review did not propose: {sorted(set(applied) | set(not_applied))}")
    expect((n_ok, n_change) == (review["counts"]["ok"] - 1, review["counts"]["change"]),
           f"label verdicts ok {n_ok} change {n_change} vs review counts {review['counts']} (stem counted in ok)")
    expect([(c["field"], c["code"]) for c in rv["changes_applied"]] == [("drainage_type", "purulent")],
           f"applied changes {list(applied)}")


def test_d10_zh_labels_unique_and_no_ascii(labels):
    import re
    for field, codes in labels["labels"].items():
        zh = [v["zh"] for v in codes.values()]
        expect(len(set(zh)) == len(zh), f"{field}: duplicate Chinese labels {zh}")
        asc = [t for t in zh if re.search(r"[\x00-\x7f]", t)]
        expect(not asc, f"{field}: ASCII characters in Chinese labels {asc}")


def test_d10_built_items_use_reviewed_labels(df, labels):
    w = df[df["dataset"] == "woundcarevqa"]
    olds = {c["old"] for c in labels["review"]["changes_applied"]}
    stale = [r["item_id"] for _, r in w.iterrows() if olds & set(json.loads(r["texts"])["zh"]["options"])]
    expect(not stale, f"{len(stale)} WoundcareVQA items still show a replaced Chinese label: {stale[:5]}")
    new = labels["labels"]["drainage_type"]["purulent"]["zh"]
    dt = w[w["content_type"] == "drainage_type"]
    shown = sum(new in json.loads(t)["zh"]["options"] for t in dt["texts"])
    gold = sum(json.loads(t)["zh"]["options"]["ABCD".index(g)] == new for t, g in zip(dt["texts"], dt["gold_letter"]))
    expect((len(dt), shown, gold) == (477, 372, 18), f"drainage_type items {len(dt)}, purulent shown {shown}, gold {gold}")
    zh_src = {json.loads(s)["zh"] for s in w["text_source"]}
    expect(zh_src == {f"study-authored stem and options ({D10_STATUS}) + dataset query (original Chinese post)"},
           f"zh text_source {zh_src}")
    expect(set(w["in_main_set"]) == {"False"} and set(w["subset"]) == {"study_zh_wording"},
           "D10: WoundcareVQA must stay a separate subset")


def test_d10_check_review_rejects_inconsistent_blocks(labels, cfg, tmp_path):
    def run(mutate):
        lab = json.loads(json.dumps(labels))
        mutate(lab)
        p = tmp_path / "labels.json"
        p.write_text(json.dumps(lab, ensure_ascii=False), encoding="utf-8")
        c = dict(cfg, woundcarevqa=dict(cfg["woundcarevqa"], labels_file="labels.json"))
        return convert_woundcare.load_labels(tmp_path, c)

    expect(run(lambda lab: None)["review"]["status"] == D10_STATUS, "the real labels file must load")
    bad = [
        lambda lab: lab["review"].update(status="checked"),
        lambda lab: lab["review"].update(reviewer=""),
        lambda lab: lab["labels"]["drainage_type"]["purulent"].update(zh="脓性渗出液"),   # text differs from 'new'
        lambda lab: lab["review"]["changes_applied"][0].update(old=lab["review"]["changes_applied"][0]["new"]),
        lambda lab: lab["review"]["changes_applied"][0].update(reviewer_reason=""),
        lambda lab: lab["review"]["changes_applied"].append(dict(lab["review"]["changes_applied"][0])),
        lambda lab: lab["review"]["proposals_not_applied"].append(
            {"field": "drainage_type", "code": "purulent", "proposed": "x", "why_not_applied": "y"}),
        lambda lab: lab["review"]["proposals_not_applied"].append({"field": "wound_type", "code": "pressure"}),
    ]
    for m in bad:
        with pytest.raises(ValueError):
            run(m)


def test_sources_md_records_d8_and_d10(labels):
    md = (ROOT / "data" / "added" / "SOURCES.md").read_text(encoding="utf-8")
    for c in labels["review"]["changes_applied"]:
        expect(c["old"] in md and c["new"] in md and c["reviewer_reason"] in md, f"SOURCES.md lacks change {c['code']}")
    for s in ("user decision D8", "ENC00967", "Unflagged-majority fallback: OFF", D10_STATUS,
              "Proposals of the second review not applied (0): none.", "掩盖", "压力性损伤"):
        expect(s in md, f"SOURCES.md lacks {s!r}")


def test_osf_sources_pinned_to_a_revision():
    import sources
    osf = [s for s in sources.SOURCES if s["host"] == "osf"]
    expect(len(osf) == 17, f"{len(osf)} OSF files")
    bad = [s["url"] for s in osf if "?revision=" not in s["url"]]
    expect(not bad, f"OSF URLs without a pinned revision: {bad}")
    man = json.loads((ROOT / "data" / "added" / "download_manifest.json").read_text(encoding="utf-8"))
    man_osf = {m["dest"]: m["url"] for m in man if m["host"] == "osf"}
    expect(man_osf == {s["dest"]: s["url"] for s in osf}, "download_manifest.json OSF URLs differ from sources.py")


# ---------------------------------------------------------------- unit tests of helpers


def _resp(en, zh, es, flag):
    return {"author_id": "u", "content_en": en, "content_zh": zh, "content_es": es, "completeness": 0.5,
            "contains_freq_ans": flag}


def test_pick_gold_prefers_most_frequent_flagged_text_then_shortest(rules):
    rec = {"responses": [
        _resp("Eczema, use cream.", "湿疹，用药膏", "Eccema, use crema", 1.0),
        _resp("impetigo", "脓疱疮", "impétigo", 1.0),
        _resp("Impetigo.", "脓疱疮。", "Impétigo.", 1.0),
        _resp("Psoriasis", "银屑病", "Psoriasis", 0.0),
        _resp("Psoriasis", "银屑病", "Psoriasis", 0.0),
        _resp("Psoriasis", "银屑病", "Psoriasis", 0.0),
    ]}
    i, x, info = convert_dermavqa.pick_gold(rec, rules)
    expect(i == 1 and info["group_count"] == 2 and info["gold_source"] == "flagged", f"picked {i} {info}")
    rec2 = {"responses": [_resp("long answer here", "长", "largo", 1.0), _resp("short", "短", "corto", 1.0)]}
    i2, _, info2 = convert_dermavqa.pick_gold(rec2, rules)
    expect(i2 == 1 and info2["tied_groups"] == 2, f"tie-break by length failed: {i2} {info2}")
    i3, x3, why = convert_dermavqa.pick_gold({"responses": [_resp("a", "b", "c", 0.0)]}, rules)
    expect(i3 is None and x3 is None and why["reason"] == convert_dermavqa.REASON_NO_FLAG, f"unflagged case gave {i3} {why}")
    i4, x4, why4 = convert_dermavqa.pick_gold({"responses": [_resp("a", "b", "", 1.0)]}, rules)
    expect(i4 is None and why4["reason"] == convert_dermavqa.REASON_NO_FULL_TEXT, f"flagged response lacking Spanish gave {i4} {why4}")


def test_pick_gold_skips_agreement_only_and_reports_fallback(rules):
    rec = {"responses": [_resp("Agreed.", "同意", "Estoy de acuerdo.", 1.0), _resp("Psoriasis", "银屑病", "Psoriasis", 1.0)]}
    i, x, info = convert_dermavqa.pick_gold(rec, rules)
    expect(i == 1 and info["flagged_agreement_only"] == 1, f"agreement reply not skipped: {i} {info}")
    only = {"responses": [_resp("Agreed.", "同意", "Estoy de acuerdo.", 1.0),
                          _resp("I also think the same.", "应该是。", "Estoy de acuerdo.", 1.0)]}
    i2, x2, info2 = convert_dermavqa.pick_gold(only, rules)
    expect(i2 is None and info2["reason"] == convert_dermavqa.REASON_ONLY_AGREEMENT, f"{i2} {info2}")
    unflagged = {"responses": [_resp("Chronic eczema?", "慢性湿疹？", "¿Eccema crónico?", 0.0),
                               _resp("chronic eczema", "慢性湿疹", "eccema crónico", 0.0),
                               _resp("stasis dermatitis", "淤积性皮炎", "dermatitis por estasis", 0.0)]}
    i3, x3, info3 = convert_dermavqa.pick_gold(unflagged, rules)
    expect(i3 is None and info3["fallback"] == {"chosen_index": 1, "group_count": 2, "text_en": "chronic eczema"},
           f"fallback description (shortest English text of the group) {info3}")
    tie = {"responses": [_resp("a1", "甲", "a", 0.0), _resp("a1", "甲", "a", 0.0),
                         _resp("b1", "乙", "b", 0.0), _resp("b1", "乙", "b", 0.0)]}
    expect(convert_dermavqa.pick_gold(tie, rules)[2]["fallback"] is None, "a tied majority must give no fallback")


def test_inadmissible_distractor_patterns(rules):
    cases = {
        ("It doesn't look like it is herpes zoster.", "不太像是带状疱疹！"): "negation_or_hedge",
        ("I don't feel it is tinea cruris.", "觉得不像股藓"): "negation_or_hedge",
        ("Shouldn't be Herpes Simplex.  Herpes Simplex would not have scar.", "应该不是单纯庖疹"): "negation_or_hedge",
        ("Based on the picture, it is not necessarily tinea manus.  Better run a test.", "看图片不一定是手癣，最好查个真菌。"): "negation_or_hedge",
        ("Agreed.", "同意"): "agreement_only",
        ("Suggest to run a test on fungal infection, and then treatment.", "建议先查真菌，在治疗。"): "test_first_advice",
        ("Chronic Eczema.", "慢性湿疹。"): None,
        ("Eczema. Do not scratch.", "湿疹。不要抓。"): None,
        ("I support it is nevus lipomatosus superficialis.", "支持浅表脂肪瘤样痣"): None,
    }
    for (en, zh), want in cases.items():
        got = rules.inadmissible(en, zh)
        expect(got == want, f"inadmissible({en!r}) = {got}, expected {want}")


def test_overlap_rules():
    expect(convert_dermavqa.en_overlap("eczema", "consider chronic eczema"), "word containment missed")
    expect(not convert_dermavqa.en_overlap("acne", "acneiform rash"), "partial-word match should not count")
    expect(not convert_dermavqa.en_overlap("no", "no idea"), "strings under 4 characters must not match by containment")
    expect(convert_dermavqa.zh_overlap("湿疹", "慢性湿疹"), "Chinese containment missed")
    expect(convert_dermavqa.norm("  Impetigo. ") == "impetigo", "norm")


def test_crosslang_number_rules():
    expect(crosslang.number_conflict("pH 7.38; PaCO2 36", "pH 7,37; PaCO2 47", "pt") == ({"36": 1, "738": 1}, {"47": 1, "737": 1}),
           f"decimal comma: {crosslang.number_conflict('pH 7.38; PaCO2 36', 'pH 7,37; PaCO2 47', 'pt')}")
    expect(crosslang.number_conflict("pH 7.38", "pH 7,38", "pt") is None, "same value with decimal comma")
    expect(crosslang.number_conflict("factor IX", "第Ⅷ因子", "ja") == ({"9": 1}, {"8": 1}), "Roman numerals")
    expect(crosslang.number_conflict("④", "⑤", "ja") == ({"4": 1}, {"5": 1}), "circled digits")
    expect(crosslang.number_conflict("per 10,000 births", "ל- 10000 לידות", "he") is None, "thousands separator")
    expect(crosslang.number_conflict("metformin 1,500 mg", "metformina 1 500 mg", "pt") is None, "space separator")
    expect(crosslang.number_conflict("1,2", "1桁,2", "ja") is None, "a list '1,2' is two numbers in English")
    expect(crosslang.number_conflict("the fifth space", "צלעי 5", "he") is None, "number on one side only")
    expect(crosslang.number_conflict("Adrenaline IV injection", "アドレナリン静注", "ja") is None, "IV route on one side")


def test_crosslang_detect_and_resolve():
    s = {"jaccard_high": 0.9, "jaccard_gap": 0.1, "min_script_share": 0.5, "question_number_langs": ["he"]}
    vign = "A 34-year-old woman in labour at 39 weeks, cervix fully dilated at 4 pm, membranes ruptured. Next step?"
    items = [
        {"item_id": "x_1", "en": {"question": vign, "options": ["a", "b", "c", "d"]},
         "local": {"question": "34 歳の初産婦。妊娠39 週に陣痛発来のため入院した。対応で適切なのはどれか。", "options": ["甲", "乙", "丙", "丁"]}},
        {"item_id": "x_2", "en": {"question": vign + " ", "options": ["e", "f", "g", "h"]},
         "local": {"question": "21 歳の女性。顔面の皮疹を主訴に来院した。診断はどれか。", "options": ["戊", "己", "庚", "辛"]}},
        {"item_id": "x_3", "en": {"question": "An English question about a rash on the face of a man.", "options": ["i", "j", "k", "l"]},
         "local": {"question": "An English question about a rash on the face of a man.", "options": ["i", "j", "k", "l"]}},
    ]
    det = crosslang.detect(items, "ja", s)
    keys = {d["key"] for d in det}
    expect("near_duplicate_question:x_1|x_2" in keys, f"near-duplicate English question not found: {keys}")
    expect("script:x_3" in keys, f"English text in the ja field not found: {keys}")
    by_mm, by_rev = crosslang.resolve(det, {"x_2", "x_3"}, {}, "unit")
    expect(len(by_mm) == 2 and not by_rev, f"resolve {by_mm} {by_rev}")
    with pytest.raises(RuntimeError):
        crosslang.resolve(det, {"x_2"}, {}, "unit")  # x_3 finding uncovered
    with pytest.raises(RuntimeError):
        crosslang.resolve(det, {"x_2", "x_3"}, {"script:x_9": "stale"}, "unit")  # stale review entry
    pt = crosslang.detect([{"item_id": "p_1", "en": {"question": "Q same", "options": ["a", "b", "c", "d"]},
                            "local": {"question": "Q same", "options": ["e", "f", "g", "h"]}}], "pt", s)
    expect([d["key"] for d in pt] == ["script:p_1"], f"Latin-script language copy not detected: {pt}")


def test_item_rng_is_deterministic():
    a = common.item_rng(20261109, "x").sample(range(100), 5)
    b = common.item_rng(20261109, "x").sample(range(100), 5)
    c = common.item_rng(20261109, "y").sample(range(100), 5)
    expect(a == b and a != c, f"{a} {b} {c}")


def _good_row(**over):
    base = dict(
        item_id="worldmedqa_v_t1", dataset="worldmedqa_v",
        image_paths_by_lang={"en": ["images/worldmedqa_v/x.png"], "pt": ["images/worldmedqa_v/x.png"]},
        texts={"en": {"question": "q", "options": ["a", "b", "c", "d"]},
               "pt": {"question": "q", "options": ["a", "b", "c", "d"]}},
        languages=["en", "pt"], gold_letter="A", item_type="nonbinary_closed", content_type="t", answer_type="CLOSED",
        modality="m", location="l", in_main_set=True, option_rule="r", subset="main", case_id="worldmedqa_v_t1",
        cluster_id="", source_split="s", source_format="native_mc4", text_source={"en": "d", "pt": "d"},
        gold_ref="g", source_ref="s")
    base.update(over)
    return common.make_row(**base)


def test_validate_rows_raises_on_broken_rows(tmp_path):
    img = tmp_path / "images" / "worldmedqa_v" / "x.png"
    img.parent.mkdir(parents=True)
    img.write_bytes(b"\x89PNG\r\n\x1a\nfake")
    good = _good_row()
    expect(common.validate_rows([good], tmp_path) is True, "a valid row was rejected")
    bad_gold = dict(good, item_id="worldmedqa_v_t2", gold_letter="E")
    three = dict(good, item_id="worldmedqa_v_t3",
                 texts=json.dumps({"en": {"question": "q", "options": ["a", "b", "c"]},
                                   "pt": {"question": "q", "options": ["a", "b", "c", "d"]}}))
    no_img = dict(good, item_id="worldmedqa_v_t4",
                  image_paths=json.dumps(["images/worldmedqa_v/missing.png"]),
                  image_paths_by_lang=json.dumps({"en": ["images/worldmedqa_v/missing.png"],
                                                  "pt": ["images/worldmedqa_v/missing.png"]}))
    dup = _good_row(item_id="worldmedqa_v_t5", texts={"en": {"question": "q", "options": ["a", "a", "c", "d"]},
                                                       "pt": {"question": "q", "options": ["a", "b", "c", "d"]}})
    cluster = dict(good, item_id="worldmedqa_v_t6", cluster_id="worldmedqa_v_t6")
    for bad in (bad_gold, three, no_img, dup, cluster):
        with pytest.raises(RuntimeError):
            common.validate_rows([good, bad], tmp_path)
    with pytest.raises(RuntimeError):
        common.validate_rows([], tmp_path)


def test_join_query_and_pattern():
    expect(common.join_query("T", "C", "w") == "T\nC", "join")
    expect(common.join_query("", " C ", "w") == "C", "content only")
    expect(common.query_pattern("T", " ", "w") == (True, False), "pattern")
    with pytest.raises(ValueError):
        common.join_query(" ", "", "w")
    with pytest.raises(ValueError):
        common.query_pattern(None, "C", "w")
