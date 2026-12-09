"""Independent check of the prep outputs. Re-derives the pairing from the raw SLAKE JSON with its own simple code
(it does not import pair_slake.py, build_items.py, options.py or lexicon.py; it reads only the rules in
study_config.json), then checks every item, image and bundle file. Collects every problem, writes them to
results/phase5/prep/verify_report.json, and raises if any exist.

Re-derived here, per pair of the kept images: the version-3 image rule (equal counts and the same content_type
sequence, D1) and strict_image (the original rule: content_type AND answer_type sequences), the pair-level
answer_type check (D1), empty golds, is_list agreement (excluded at pair level, D11), the question screen (concepts
named, swapped slots, review verdicts; no review overrides an automatic hit, D10), the review requirement (every
screened pair whose combination is not repeated within the strict images has a verdict), yes/no framing (polarity
flip vs contradictory gold), the option-order flag (from the raw question text), clean natively closed pairs. Per
item: strict_image, four options distinct as text AND as list element sets, gold option text in both languages
(non-binary: both languages' named option), no item from an excluded pair, in_main_set (masked twins: twin in the
main set and no silhouette cue, D2), silhouette_cue from the config patterns (D2), the same concepts in both
questions, no distractor naming the image's own body region, every open distractor from an eligible source (unique
mutual mode, repeated question pair), masked_px an integer string. Masking candidates: the reference-organ rule (D2)
recomputed for every answerable item. Blind review file (D10): columns, no verdicts, every reviewed pair covered.
Merged question review (D10): the four review files match the sha256 pinned in the config; the merge is re-derived
here from the first-pass verdicts (config), the key and the second verdicts with this file's own framing code, and
must equal question_pair_review_merged.csv pair by pair; the question screen and flag_review_framing use it.
Gate-acceptance contract (D12, 2026-11-10; check_gate_contract, own code): the threshold is the pre-registered 500;
the min_clean_closed_pairs entry in pair_summary.json and summary.json has the status, count, strict count and (in
summary.json) buildable count recounted here; the failed-gate list is the same in pair_summary.json, summary.json and
MANIFEST.json; acceptance is decided here (exactly one decision names the gate, status exactly 'confirmed by user
decision', its values at decision equal the recounted values) and must match accepted_by, gates_failed_accepted,
build_kind, cleared_for_main_run, cleared_by and the bundle files (GATE_DECISIONS.txt with the gate, values, decision
id and date for a normal build; GATES_FAILED.txt otherwise). Decision records: every decision has {id, date, status,
timing, what, why, values}; D3/D9 models_json_status_field equals code/config/models.json now; D5/D7 values agree with
their top-level keys; D12-D14 dates, statuses (D14 an orchestrator decision) and recorded counts recounted here.

Usage: python code/prep/verify_outputs.py [--project-root PATH]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT_DEFAULT = Path(__file__).resolve().parents[2]
SPEC_COLS = ["item_id", "dataset", "kind", "twin_id", "image_paths", "texts", "conditions", "gold_letter",
             "item_type", "is_list", "content_type", "answer_type", "modality", "location", "flag_polarity",
             "flag_order", "in_main_set", "masked_px", "masked_frac", "option_rule", "substitution"]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def low(s: str) -> str:
    return unicodedata.normalize("NFKC", str(s)).strip().lower()


def ken(s: str) -> str:                                  # English comparison key
    return re.sub(r"\s+", " ", low(s)).strip(".?!。？！ ")


def kzh(s: str) -> str:                                  # Chinese comparison key
    return re.sub(r"\s+", "", low(s)).strip(".?!。？！ ")


def find_terms(lang: str, text: str, terms: dict) -> list:
    """Concepts named in text, longest match first, non-overlapping, in order of appearance (own implementation:
    str.find with explicit ASCII word boundaries for English)."""
    t = low(text)
    cands = []
    for concept, by in terms.items():
        for term in by.get(lang, []):
            term = low(term)
            start = 0
            while True:
                i = t.find(term, start)
                if i < 0:
                    break
                j = i + len(term)
                if lang == "zh" or ((i == 0 or not re.match(r"[a-z0-9]", t[i - 1])) and
                                    (j == len(t) or not re.match(r"[a-z0-9]", t[j]))):
                    cands.append((i, j, concept))
                start = i + 1
    cands.sort(key=lambda c: (-(c[1] - c[0]), c[0]))
    taken = []
    for c in cands:
        if all(c[1] <= a or c[0] >= b for a, b, _ in taken):
            taken.append(c)
    return [c[2] for c in sorted(taken)]


def has_sep(lang: str, s: str, seps: dict) -> bool:
    """is_list: the gold holds a list separator of its language (chars anywhere; English words on boundaries)."""
    e = seps[lang]
    t = str(s).strip()
    if any(c in t for c in e["chars"]):
        return True
    if lang == "en":
        return any(re.search(r"\b" + re.escape(w) + r"\b", t, flags=re.I) for w in e["words"])
    return any(w in t for w in e["words"])


def elems(lang: str, s: str, seps: dict) -> frozenset:
    e = seps[lang]
    parts = [re.escape(c) for c in e["chars"]]
    parts += [(r"\b" + re.escape(w) + r"\b") if lang == "en" else re.escape(w) for w in e["words"]]
    out = {(ken if lang == "en" else kzh)(p) for p in re.split("|".join(parts), str(s).strip(), flags=re.I)}
    out.discard("")
    return frozenset(out)


# ---- gate-acceptance contract (D12, 2026-11-10) and the decision records: own code, recounted values
ACCEPTING = "confirmed by user decision"
ORCHESTRATOR = "orchestrator decision"
DECISION_SHAPE = ("id", "date", "status", "timing", "what", "why", "values")    # SPEC section 2
MIN_CLEAN_CLOSED_PREREGISTERED = 500          # design_v1.tex; a different config value would weaken the gate
CC_GATE = "min_clean_closed_pairs"


def check_gate_contract(cfg: dict, models_cfg: dict, psum: dict, bsum: dict, manifest: dict, bundle: Path,
                        manual: str, rec: dict) -> tuple:
    """Check the gate-acceptance contract and the decision records against values recounted by this file (rec:
    clean_closed, clean_closed_strict, count_buildable, main_answerable, main_answerable_strict, J_main_answerable,
    J_kept, masked_twins, main_unanswerable, J_main_unanswerable, silhouette_cue, other_flagged_unanswerable).
    Returns (problems, facts); never raises on a finding."""
    P = []
    decs = cfg.get("user_decisions")
    if not isinstance(decs, list) or not all(isinstance(d, dict) for d in decs):
        return [f"user_decisions is not a list of objects: {type(decs).__name__}"], {}
    ids = [d.get("id") for d in decs]
    if len(set(ids)) != len(ids):
        P.append(f"user_decisions repeats an id: {ids}")
    by = {d.get("id"): d for d in decs}
    want_ids = [f"D{i}" for i in range(1, 15)]
    if [i for i in want_ids if i not in by]:
        P.append(f"user_decisions lacks {[i for i in want_ids if i not in by]}")
    for d in decs:
        miss = [k for k in DECISION_SHAPE if k not in d or d[k] in (None, "")]
        if miss:
            P.append(f"decision {d.get('id')} lacks {miss} of the SPEC section 2 shape {list(DECISION_SHAPE)}")
        elif not isinstance(d["values"], dict):
            P.append(f"decision {d.get('id')} values is {type(d['values']).__name__}, expected an object")
    # D3 / D9: the status snapshot equals code/config/models.json now
    for did, block in (("D3", "input_limits"), ("D9", "repro")):
        got, want = by.get(did, {}).get("models_json_status_field"), models_cfg.get(block, {}).get("status")
        if got != want:
            P.append(f"{did} models_json_status_field {got!r} vs code/config/models.json {block}.status {want!r}")
    # D5 / D7: the values also at the top level (the kaggle runner reads them there)
    d5, d7 = by.get("D5", {}), by.get("D7", {})
    if not (d5.get("pilot_models") == (d5.get("values") or {}).get("pilot_models") == cfg.get("pilot_models")
            and isinstance(cfg.get("pilot_models"), list) and len(cfg["pilot_models"]) == 2):
        P.append(f"D5 pilot_models top level {d5.get('pilot_models')!r}, values {(d5.get('values') or {}).get('pilot_models')!r}, "
                 f"config {cfg.get('pilot_models')!r} must agree (two models)")
    if not (d7.get("failure_scope") == (d7.get("values") or {}).get("failure_scope") == "model x dataset"):
        P.append(f"D7 failure_scope top level {d7.get('failure_scope')!r}, values "
                 f"{(d7.get('values') or {}).get('failure_scope')!r}, expected 'model x dataset' in both")
    # D12-D14: status, date, and the counts they were decided on, recounted here
    for did in ("D12", "D13"):
        d = by.get(did, {})
        if d.get("status") != ACCEPTING or d.get("date") != "2026-11-10":
            P.append(f"{did} status {d.get('status')!r} date {d.get('date')!r}; expected {ACCEPTING!r}, 2026-11-10")
    d14 = by.get("D14", {})
    if d14.get("status") != ORCHESTRATOR or d14.get("date") != "2026-11-10" or "user" in str(d14.get("status")):
        P.append(f"D14 status {d14.get('status')!r} date {d14.get('date')!r}; expected {ORCHESTRATOR!r} (not a user "
                 f"decision), 2026-11-10")
    v12 = by.get("D12", {}).get("values") or {}
    want_at = {"count": rec["clean_closed"], "count_buildable": rec["count_buildable"],
               "count_strict_image_subset": rec["clean_closed_strict"], "threshold": cfg.get("min_clean_closed_pairs")}
    if v12.get("accepts_failed_gate") != CC_GATE or v12.get("gate_values_at_decision") != want_at:
        P.append(f"D12 accepts {v12.get('accepts_failed_gate')!r} with gate values "
                 f"{v12.get('gate_values_at_decision')} vs recounted {want_at}")
    want12 = {"main_set_answerable_items": rec["main_answerable"],
              "main_set_answerable_items_strict_image": rec["main_answerable_strict"],
              "J_kept_images": rec["J_kept"], "J_images_with_a_main_set_item": rec["J_main_answerable"]}
    if v12.get("counts_at_decision") != want12:
        P.append(f"D12 counts_at_decision {v12.get('counts_at_decision')} vs recounted {want12}")
    v13 = by.get("D13", {}).get("values") or {}
    want13 = {"n_U_main_set": rec["main_unanswerable"], "J_U_main_set": rec["J_main_unanswerable"],
              "n_silhouette_cue": rec["silhouette_cue"]}
    if v13.get("counts_at_decision") != want13 or v13.get("in_holm_family") is not False or \
            v13.get("hypothesis_verdict") is not False or v13.get("h3_mode") != "descriptive":
        P.append(f"D13 values {v13} vs recounted {want13}, descriptive, no verdict, no Holm family")
    v14 = d14.get("values") or {}
    want14 = {"masked_twins": rec["masked_twins"], "main_set": rec["main_unanswerable"],
              "silhouette_cue": rec["silhouette_cue"], "out_of_main_set_twin_flagged": rec["other_flagged_unanswerable"]}
    if v14.get("counts_at_decision") != want14 or sum(list(want14.values())[1:]) != want14["masked_twins"]:
        P.append(f"D14 counts_at_decision {v14.get('counts_at_decision')} vs recounted {want14}")
    if (cfg.get("gate_acceptance") or {}).get("accepting_status") != ACCEPTING:
        P.append(f"study_config.json gate_acceptance.accepting_status is "
                 f"{(cfg.get('gate_acceptance') or {}).get('accepting_status')!r}")
    # the gate itself: pre-registered threshold, status from the recounted value, values in both summaries
    thr = cfg.get("min_clean_closed_pairs")
    if thr != MIN_CLEAN_CLOSED_PREREGISTERED:
        P.append(f"min_clean_closed_pairs is {thr!r}, pre-registered {MIN_CLEAN_CLOSED_PREREGISTERED}")
    want_status = "failed" if rec["clean_closed"] < MIN_CLEAN_CLOSED_PREREGISTERED else "passed"
    gp, gb = psum.get("gates") or {}, bsum.get("gates") or {}
    for where, gates in (("pair_summary.json", gp), ("summary.json", gb)):
        e = gates.get(CC_GATE)
        if not isinstance(e, dict):
            P.append(f"{where} has no gate entry {CC_GATE}")
            continue
        got = (e.get("status"), e.get("count"), e.get("threshold"), e.get("count_strict_image_subset"))
        want = (want_status, rec["clean_closed"], MIN_CLEAN_CLOSED_PREREGISTERED, rec["clean_closed_strict"])
        if got != want:
            P.append(f"{where} {CC_GATE} (status, count, threshold, strict) {got} vs recounted {want}")
    if (gb.get(CC_GATE) or {}).get("count_buildable") != rec["count_buildable"]:
        P.append(f"summary.json {CC_GATE} count_buildable {(gb.get(CC_GATE) or {}).get('count_buildable')!r} vs "
                 f"recounted {rec['count_buildable']}")
    # failed gates: the same list everywhere (the failure stays visible)
    failed = [g for g, e in gp.items() if isinstance(e, dict) and e.get("status") == "failed"]
    failed_b = [g for g, e in gb.items() if isinstance(e, dict) and e.get("status") == "failed"]
    for where, lst in (("pair_summary.json gates_failed", psum.get("gates_failed")),
                       ("summary.json gates (status failed)", failed_b),
                       ("summary.json gates_failed_in_pairing", bsum.get("gates_failed_in_pairing")),
                       ("bundle/MANIFEST.json gates_failed", manifest.get("gates_failed"))):
        if lst != failed:
            P.append(f"{where} {lst} vs failed gates of pair_summary.json {failed}")

    # acceptance, decided here: exactly one decision names the gate, status exactly ACCEPTING, and its values at
    # decision equal the values recounted here (min_clean_closed_pairs) or the entry's values (any other gate)
    def accept(g):
        naming = [d for d in decs if isinstance(d.get("values"), dict) and d["values"].get("accepts_failed_gate") == g]
        if len(naming) != 1 or naming[0].get("status") != ACCEPTING:
            return None
        at = naming[0]["values"].get("gate_values_at_decision")
        if g == CC_GATE:
            return naming[0]["id"] if at == want_at else None
        e = gb.get(g) or {}
        return naming[0]["id"] if isinstance(at, dict) and at and all(e.get(k) == v for k, v in at.items()) else None
    expected = {g: accept(g) for g in failed}
    acc = {g: i for g, i in expected.items() if i}
    all_ok = all(expected.values())
    for where, gates in (("pair_summary.json", gp), ("summary.json", gb)):
        for g, e in gates.items():
            if not isinstance(e, dict):
                continue
            if e.get("accepted_by") != expected.get(g):
                P.append(f"{where} gate {g} accepted_by {e.get('accepted_by')!r}, expected {expected.get(g)!r}")
            if g in acc and (e.get("acceptance") or {}).get("id") != acc[g]:
                P.append(f"{where} gate {g} acceptance record {e.get('acceptance')!r} does not name {acc[g]}")
    want_kind = "normal" if all_ok else "development"
    checks = [("pair_summary.json gates_failed_accepted", psum.get("gates_failed_accepted"), acc),
              ("summary.json gates_failed_accepted", bsum.get("gates_failed_accepted"), acc),
              ("bundle/MANIFEST.json gates_failed_accepted", manifest.get("gates_failed_accepted"), acc),
              ("summary.json gates_failed_not_accepted", bsum.get("gates_failed_not_accepted"),
               sorted(g for g, i in expected.items() if not i)),
              ("pair_summary.json build_kind", psum.get("build_kind"), want_kind),
              ("summary.json build_kind", bsum.get("build_kind"), want_kind),
              ("bundle/MANIFEST.json build_kind", manifest.get("build_kind"), want_kind),
              ("summary.json development_build_with_failed_gates", bsum.get("development_build_with_failed_gates"),
               not all_ok),
              ("summary.json cleared_for_main_run", bsum.get("cleared_for_main_run"), all_ok),
              ("summary.json cleared_by", bsum.get("cleared_by"), sorted(set(acc.values())) if all_ok else [])]
    for where, got, want in checks:
        if got != want or type(got) is not type(want):
            P.append(f"{where} is {got!r}, the contract gives {want!r}")
    # bundle files: GATE_DECISIONS.txt for a normal build with accepted failures, GATES_FAILED.txt otherwise
    gd, gf = bundle / "GATE_DECISIONS.txt", bundle / "GATES_FAILED.txt"
    if gf.exists() != (not all_ok):
        P.append(f"bundle/GATES_FAILED.txt exists {gf.exists()} but every failed gate accepted is {all_ok}")
    if gd.exists() != (bool(failed) and all_ok):
        P.append(f"bundle/GATE_DECISIONS.txt exists {gd.exists()} but failed {failed}, all accepted {all_ok}")
    if gd.exists():
        txt = gd.read_text(encoding="utf-8")
        for g, did in acc.items():
            e = gb.get(g) or {}
            need = [f"failed gate: {g}", "status: failed", f"accepted_by: {did}",
                    f"decision date: {by[did]['date']}", f"\"count\": {e.get('count')}",
                    f"\"threshold\": {e.get('threshold')}"]
            if g == CC_GATE:
                need.append(f"\"count_buildable\": {rec['count_buildable']}")
            lacking = [n for n in need if n not in txt]
            if lacking:
                P.append(f"bundle/GATE_DECISIONS.txt lacks {lacking}")
    # construction_manual.md and summary.json deviations state the failure and the decisions
    if failed and all_ok and ("ACCEPTED BY USER DECISION" not in manual
                              or any(f"accepted_by {i}" not in manual for i in acc.values())):
        P.append("construction_manual.md does not state the accepted gate failure with its decision")
    devs = bsum.get("deviations") or []
    for did in ("D12", "D13", "D14"):
        if not any(did in x for x in devs):
            P.append(f"summary.json deviations has no entry for {did}")
    v2 = [x for x in devs if x.startswith("Version 2 (after an independent check")]
    if len(v2) != 1 or "in this build (version 3" not in v2[0]:
        P.append(f"the version-2 question-screen deviation does not label the current count as version 3: {v2}")
    facts = {"failed": failed, "accepted": acc, "build_kind_expected": want_kind,
             "count_buildable_recounted": rec["count_buildable"], "decisions": ids}
    return P, facts


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", default=None)
    args = ap.parse_args(argv)
    root = Path(args.project_root) if args.project_root else ROOT_DEFAULT
    slake = root / "data" / "slake"
    der = slake / "derived"
    bundle = der / "bundle"
    res = root / "results" / "phase5" / "prep"
    cfg = json.loads((root / "code" / "config" / "study_config.json").read_text(encoding="utf-8"))
    psum = json.loads((res / "pairing" / "pair_summary.json").read_text(encoding="utf-8"))
    bsum = json.loads((der / "summary.json").read_text(encoding="utf-8"))
    problems: list[str] = []
    facts: dict = {"config_version": cfg.get("config_version")}
    seps = cfg["list_separators"]

    # ---- 0. the pairs.csv on disk is the one the last pairing run wrote
    pc = psum.get("pairs_csv", {})
    if not pc.get("written_by_this_run") or pc.get("sha256") != sha(der / "pairs.csv"):
        problems.append(f"pairs.csv is not vouched for by pair_summary.json ({pc})")

    # ---- 1. pairing from raw JSON, independent code
    rows = []
    for s in ["train", "validation", "test"]:
        rows += json.loads((slake / f"{s}.json").read_text(encoding="utf-8"))
    facts["rows"] = len(rows)
    if len(rows) != 14028:
        problems.append(f"raw rows {len(rows)} != 14028")
    seq = defaultdict(list)                      # (img, lang) -> list of rows in released order
    for r in rows:
        seq[(r["img_name"], r["q_lang"])].append(r)
    imgs = sorted({k[0] for k in seq})
    kept, strict, reasons = [], set(), Counter()
    for im in imgs:
        en, zh = seq.get((im, "en"), []), seq.get((im, "zh"), [])
        if len(en) != len(zh) or not en:
            reasons["unequal_counts"] += 1
            continue
        ct = [a["content_type"] for a in en] == [b["content_type"] for b in zh]
        at = [a["answer_type"] for a in en] == [b["answer_type"] for b in zh]
        if ct:                                   # version 3 (D1): content_type sequence only
            kept.append(im)
            if at:                               # the original design rule
                strict.add(im)
        else:
            reasons["type_sequence_mismatch"] += 1
    n0 = sum(len(seq[(im, "en")]) for im in kept)
    facts.update({"images": len(imgs), "kept_J": len(kept), "strict_J": len(strict), "pairs_n0": n0,
                  "excluded": dict(reasons)})
    if len(kept) != psum["images"]["kept_J"]:
        problems.append(f"J recomputed {len(kept)} vs pair_summary {psum['images']['kept_J']}")
    if len(strict) != psum["images"]["strict_rule_J"]:
        problems.append(f"strict J recomputed {len(strict)} vs pair_summary {psum['images']['strict_rule_J']}")
    if n0 != psum["rows"]["pairs_in_kept_images_n0"]:
        problems.append(f"n0 recomputed {n0} vs pair_summary {psum['rows']['pairs_in_kept_images_n0']}")
    ps = psum["images"]["excluded_by_reason"]
    if reasons["unequal_counts"] != ps.get("unequal_counts", 0) + ps.get("one_language_only", 0) or \
            reasons["type_sequence_mismatch"] != sum(v for k, v in ps.items() if "sequence" in k):
        problems.append(f"exclusion reasons recomputed {dict(reasons)} vs {ps}")

    yes_en, no_en = set(cfg["en_yes_no"]["yes"]), set(cfg["en_yes_no"]["no"])
    pol_zh = {a: 1 for a, b in cfg["zh_yes_no_pairs"]} | {b: -1 for a, b in cfg["zh_yes_no_pairs"]}

    def polz(s):
        return pol_zh.get(s.strip())

    def pole(s):
        t = s.strip().lower()
        return 1 if t in yes_en else (-1 if t in no_en else None)

    screen = {c: {"en": list(v.get("en", [])), "zh": list(v.get("zh", []))}
              for c, v in cfg["question_organ_terms"].items()}
    for c, v in cfg["question_screen"]["extra_terms"].items():
        slot = screen.setdefault(c, {"en": [], "zh": []})
        for lang in ("en", "zh"):
            slot[lang] += [t for t in v.get(lang, []) if t not in slot[lang]]
    fr = cfg["question_framing"]

    def framing(lang, q):
        k = set(find_terms(lang, q, {"neg": {lang: fr[lang]["negative"]}, "pos": {lang: fr[lang]["positive"]}}))
        return -1 if k == {"neg"} else (1 if k == {"pos"} else None)

    review = cfg["question_screen"]["review"]
    min_t = int(cfg["question_screen"]["min_template_count"])
    overridable = cfg["question_screen"]["review_can_override_automatic_screen"]
    if overridable is not False:
        problems.append(f"config version 3 (D10) needs review_can_override_automatic_screen false, got "
                        f"{overridable!r}")
    plist = []                                   # every pair of the kept images, recomputed
    for im in kept:
        for i, (a, b) in enumerate(zip(seq[(im, "en")], seq[(im, "zh")])):
            plist.append({"item_id": f"slake_{im.split('/')[0]}_{i}", "img": im, "idx": i, "a": a, "b": b,
                          "qe": ken(a["question"]), "qz": kzh(b["question"]), "strict": im in strict})
    qcount = Counter((p["qe"], p["qz"]) for p in plist)
    qcount_strict = Counter((p["qe"], p["qz"]) for p in plist if p["strict"])
    frequent = {k for k, v in qcount.items() if v >= min_t}
    by_img = defaultdict(list)
    for p in plist:
        by_img[p["img"]].append(p)
    # ---- D10: the merged question review, re-derived from the raw review files with this file's own code
    sr = cfg["question_screen"].get("second_review", {})
    if sr.get("merged") is not True:
        problems.append(f"question_screen.second_review.merged is {sr.get('merged')!r}, expected true")
    want_rev = ("two independent model reviews (first pass during the build, second blind), no human reader; for the "
                "repeated-template combinations, which had no first-pass review, the two reviews are the blind second "
                "review and a blind third review by another independent agent")
    if cfg["question_screen"].get("review_reviewer") != want_rev:
        problems.append(f"review_reviewer is {cfg['question_screen'].get('review_reviewer')!r}")
    want_files = {"blind", "key", "second", "third_blind", "third", "merged"}
    if set(sr.get("files", {})) != want_files:
        problems.append(f"second_review.files names {sorted(sr.get('files', {}))}, expected {sorted(want_files)}")
    for k, rel in sr.get("files", {}).items():
        if not (root / rel).exists() or sha(root / rel) != sr["sha256"][k]:
            problems.append(f"{rel} missing or differs from the sha256 pinned in the config")
    rkey = pd.read_csv(res / "pairing" / "question_pairs_blind_key.csv", dtype=str, keep_default_na=False)
    sec = pd.read_csv(res / "pairing" / "question_pair_review_second.csv", dtype=str, keep_default_na=False)
    thr = pd.read_csv(res / "pairing" / "question_pair_review_third.csv", dtype=str, keep_default_na=False)
    mtab = pd.read_csv(res / "pairing" / "question_pair_review_merged.csv", dtype=str, keep_default_na=False)
    # the third review covers exactly the template-sample combinations; its blind file is their rows of the blind
    # file (same columns and order) and holds nothing else
    tpl_ids = list(rkey.loc[rkey["kind"] == "template_sample", "review_id"])
    tb = pd.read_csv(res / "pairing" / "question_pairs_blind_templates.csv", dtype=str, keep_default_na=False)
    blind_all = pd.read_csv(res / "pairing" / "question_pairs_blind.csv", dtype=str, keep_default_na=False)
    if not tb.equals(blind_all[blind_all["review_id"].isin(set(tpl_ids))].reset_index(drop=True)):
        problems.append("question_pairs_blind_templates.csv is not the template-sample rows of the blind file")
    tv = dict(zip(thr["review_id"], thr["verdict"]))
    if sorted(tv) != sorted(tpl_ids) or set(tv.values()) - {"same", "same_flipped", "different"} or \
            (thr["reason"].str.strip() == "").any():
        problems.append(f"third verdicts: ids {len(tv)} vs {len(tpl_ids)} template combinations, verdicts "
                        f"{sorted(set(tv.values()))}, or a row without a reason")
    pmap = {p["item_id"]: p for p in plist}
    by_combo = defaultdict(list)
    for p in plist:
        by_combo[(p["qe"], p["qz"])].append(p["item_id"])
    sv = dict(zip(sec["review_id"], sec["verdict"]))
    if set(sv) != set(rkey["review_id"]) or set(sv.values()) - {"same", "same_flipped", "different"}:
        problems.append(f"second verdicts: ids differ from the key or verdicts {sorted(set(sv.values()))}")

    def flip_ok(p):
        pe, pz = pole(p["a"]["answer"].strip()), polz(p["b"]["answer"].strip())
        if pe is None or pz is None:
            return False
        fe, fz = framing("en", p["a"]["question"]), framing("zh", p["b"]["question"])
        return fe is not None and fz is not None and fe != fz

    own_dec = {}
    for _, k in rkey.iterrows():
        v = sv.get(k["review_id"], "")
        ids = json.loads(k["item_ids"])
        if k["kind"] == "template_sample":
            t = tv.get(k["review_id"], "")
            same2, same3 = v in ("same", "same_flipped"), t in ("same", "same_flipped")
            if not (same2 and same3):          # an excluded template combination: every pair using it
                ids = sorted(set(ids) | set(by_combo[(k["combination_en"], k["combination_zh"])]))
            for i in ids:
                if i not in pmap:
                    problems.append(f"key {k['review_id']} names {i}, not a pair of the kept images")
                    continue
                if not same2 and not same3:
                    own_dec[i] = "template_different"
                elif same2 != same3:
                    own_dec[i] = "review_disagreement"
                elif "same_flipped" in (v, t):
                    own_dec[i] = "same_flipped" if flip_ok(pmap[i]) else "same_flipped_framing_disagrees"
                else:
                    own_dec[i] = "same"
        else:
            for i in ids:
                if i not in pmap:
                    problems.append(f"key {k['review_id']} names {i}, not a pair of the kept images")
                    continue
                f = review.get(i, {}).get("verdict", "")
                if f == "same" and v in ("same", "same_flipped"):
                    own_dec[i] = "same" if v == "same" else ("same_flipped" if flip_ok(pmap[i]) else
                                                             "same_flipped_framing_disagrees")
                elif f == "different" and v == "different":
                    own_dec[i] = "different"
                else:
                    own_dec[i] = "review_disagreement"
    mt = dict(zip(mtab["item_id"], mtab["final_decision"]))
    dec_diff = sorted(i for i in set(own_dec) | set(mt) if own_dec.get(i) != mt.get(i))
    if dec_diff:
        problems.append(f"{len(dec_diff)} merged decisions differ from the re-derived merge: "
                        f"{[(i, own_dec.get(i), mt.get(i)) for i in dec_diff[:5]]}")
    excl_dec = {"different", "review_disagreement", "template_different"}
    facts["merged_review"] = {"pairs": len(own_dec), "by_decision": dict(Counter(own_dec.values())),
                              "differences_with_merged_csv": len(dec_diff)}

    closed_terms = cfg["closed_option_terms"]
    v2 = {}                                      # item_id -> recomputed classification
    for p in plist:
        a, b = p["a"], p["b"]
        ga, gb = a["answer"].strip(), b["answer"].strip()
        empty = not ga or not gb
        il_agree = has_sep("en", ga, seps) == has_sep("zh", gb, seps)
        ce, cz = set(find_terms("en", a["question"], screen)), set(find_terms("zh", b["question"], screen))
        swap = (p["qe"], p["qz"]) not in frequent and any(
            o is not p and ((p["qe"], o["qz"]) in frequent or (o["qe"], p["qz"]) in frequent) for o in by_img[p["img"]])
        dec = own_dec.get(p["item_id"], "")                         # merged first + second review (D10)
        auto_hit = ce != cz or swap
        mismatch = dec in excl_dec or auto_hit                      # D10: a review never overrides an automatic hit
        rframe = dec == "same_flipped_framing_disagrees" and not auto_hit
        at_agree = a["answer_type"] == b["answer_type"]
        pe, pz = pole(ga), polz(gb)
        both_bin = pe is not None and pz is not None
        flip = contra = False
        if both_bin:
            fe, fz = framing("en", a["question"]), framing("zh", b["question"])
            gd = pe != pz
            if fe is not None and fz is not None:
                flip = (fe != fz) and gd
                contra = (fe != fz) != gd
            else:
                contra = gd
        order = False
        if a["answer_type"] == "CLOSED" and pe is None and pz is None:
            oe, oz = find_terms("en", a["question"], closed_terms), find_terms("zh", b["question"], closed_terms)
            if len(oe) >= 2 and len(set(oe)) == len(oe) and set(oe) == set(oz) and len(oz) == len(set(oz)):
                order = oe != oz
        excl = ("answer_type_mismatch" if not at_agree else "empty_gold" if empty else "is_list_mismatch"
                if not il_agree else "question_mismatch" if mismatch else "contradictory_gold" if contra else "")
        v2[p["item_id"]] = {"excluded_reason": excl, "flag_polarity": flip, "flag_order": order,
                            "flag_review_framing": rframe,
                            "closed": a["answer_type"] == "CLOSED", "concepts_en": ce, "concepts_zh": cz,
                            "qcount": qcount[(p["qe"], p["qz"])], "qcount_strict": qcount_strict[(p["qe"], p["qz"])],
                            "gold_en": ga, "gold_zh": gb, "binary": both_bin, "location": a["location"],
                            "strict_image": p["strict"], "q_en": a["question"], "q_zh": b["question"],
                            "screened": at_agree and not empty and il_agree}
    # D10: every pair kept as the same question rests on two model reviews that both say same (first pass and
    # second review, or for a template combination the second and third reviews); none rests on repetition alone
    no_two = sorted(i for i, v in v2.items() if v["excluded_reason"] == "" and
                    own_dec.get(i) not in ("same", "same_flipped", "same_flipped_framing_disagrees"))
    if no_two:
        problems.append(f"{len(no_two)} kept pairs without two reviews that both say same: {no_two[:10]}")
    facts["merged_review"]["kept_pairs_without_two_same_reviews"] = len(no_two)
    mkind = dict(zip(mtab["item_id"], mtab["kind"]))
    facts["merged_review"]["kept_pairs_resting_on_second_and_third_review"] = sum(
        1 for i, v in v2.items() if v["excluded_reason"] == "" and mkind.get(i) == "template_sample")
    pairs = pd.read_csv(der / "pairs.csv", dtype=str, keep_default_na=False).set_index("item_id")
    if set(pairs.index) != set(v2):
        problems.append(f"pairs.csv ids differ from the recomputed pairs: {len(set(pairs.index) ^ set(v2))}")
    dis = Counter()
    for iid, v in v2.items():
        if iid not in pairs.index:
            continue
        r = pairs.loc[iid]
        for col in ("excluded_reason", "flag_polarity", "flag_order", "strict_image", "flag_review_framing"):
            got = r[col] if col == "excluded_reason" else r[col] == "True"
            if got != v[col]:
                dis[col] += 1
                if dis[col] <= 5:
                    problems.append(f"{iid}: {col} recomputed {v[col]!r} vs pairs.csv {got!r}")
    clean_closed = sum(1 for v in v2.values() if v["excluded_reason"] == "" and v["closed"]
                       and not v["flag_polarity"] and not v["flag_order"] and not v["flag_review_framing"])
    facts["recomputed"] = {
        "excluded_by_reason": dict(Counter(v["excluded_reason"] for v in v2.values() if v["excluded_reason"])),
        "flag_polarity": sum(v["flag_polarity"] for v in v2.values() if not v["excluded_reason"]),
        "flag_order": sum(v["flag_order"] for v in v2.values() if not v["excluded_reason"]),
        "clean_natively_closed": clean_closed, "disagreements_with_pairs_csv": dict(dis)}
    if clean_closed != psum["pairs_kept_images"]["clean_natively_closed_pairs"]:
        problems.append(f"clean closed recomputed {clean_closed} vs "
                        f"{psum['pairs_kept_images']['clean_natively_closed_pairs']}")
    # version 3: every screened pair whose combination is not repeated within the strict images needs a verdict
    need_review = {i for i, v in v2.items() if v["qcount_strict"] < min_t and v["screened"]}
    missing_review = sorted(need_review - set(review))
    if missing_review:
        problems.append(f"{len(missing_review)} pairs needing review without a verdict: {missing_review[:10]}")
    facts["review"] = {"pairs_needing_review": len(need_review), "entries": len(review),
                       "entries_on_unknown_pairs": sorted(set(review) - set(v2))[:10]}
    if set(review) - set(v2):
        problems.append(f"review entries name no pair of the kept images: {sorted(set(review) - set(v2))[:10]}")
    if len(need_review) != psum["pairs_kept_images"]["question_review"]["pairs_needing_review"]:
        problems.append(f"pairs needing review recomputed {len(need_review)} vs pair_summary "
                        f"{psum['pairs_kept_images']['question_review']['pairs_needing_review']}")
    n_atm = sum(v["excluded_reason"] == "answer_type_mismatch" for v in v2.values())
    n_ilm = sum(v["excluded_reason"] == "is_list_mismatch" for v in v2.values())
    facts["recomputed"].update({"answer_type_mismatches": n_atm, "is_list_mismatch_exclusions": n_ilm,
                                "clean_natively_closed_strict_images": sum(
                                    1 for v in v2.values() if v["excluded_reason"] == "" and v["closed"]
                                    and not v["flag_polarity"] and not v["flag_order"] and not v["flag_review_framing"]
                                    and v["strict_image"])})
    if n_atm != psum["pairs_kept_images"]["answer_type_mismatches"]:
        problems.append(f"answer_type mismatches recomputed {n_atm} vs "
                        f"{psum['pairs_kept_images']['answer_type_mismatches']}")
    # D10 merged: every reviewed pair has a merged decision; the status and clearance follow the gates only
    no_dec = sorted((need_review | (set(review) & set(v2))) - set(own_dec))
    if no_dec:
        problems.append(f"{len(no_dec)} reviewed pairs without a merged decision: {no_dec[:10]}")
    merged_status = "second question review merged"
    gates_failed = list(psum.get("gates_failed", []))
    # the clearance itself follows the gate-acceptance contract (check_gate_contract, section 4b)
    if psum.get("question_review_status") != merged_status or bsum.get("question_review_status") != merged_status:
        problems.append(f"status is not '{merged_status}' ({psum.get('question_review_status')}, "
                        f"{bsum.get('question_review_status')})")
    if (bundle / "PENDING_SECOND_QUESTION_REVIEW.txt").exists():
        problems.append("bundle/PENDING_SECOND_QUESTION_REVIEW.txt still exists after the merge")
    facts["review"]["reviewed_pairs_with_merged_decision"] = len((need_review | (set(review) & set(v2))) & set(own_dec))
    facts["status"] = {"question_review_status": psum.get("question_review_status"), "gates_failed": gates_failed,
                       "cleared_for_main_run": bsum.get("cleared_for_main_run"), "cleared_by": bsum.get("cleared_by"),
                       "build_kind": bsum.get("build_kind")}

    # ---- blind file for the second review (D10): no verdicts, every reviewed pair covered
    blind = pd.read_csv(res / "pairing" / "question_pairs_blind.csv", dtype=str, keep_default_na=False)
    bkey = pd.read_csv(res / "pairing" / "question_pairs_blind_key.csv", dtype=str, keep_default_na=False)
    want_cols = ["review_id", "image", "slot", "content_type", "en_question", "zh_question", "en_gold", "zh_gold"]
    if list(blind.columns) != want_cols:
        problems.append(f"blind file columns {list(blind.columns)} != {want_cols}")
    if list(blind["review_id"]) != list(bkey["review_id"]) or blind["review_id"].duplicated().any():
        problems.append("blind file and key disagree on review ids, or ids repeat")
    covered = {i for s in bkey["item_ids"] for i in json.loads(s)}
    if not (need_review | (set(review) & set(v2))) <= covered:
        problems.append(f"{len((need_review | set(review)) - covered)} reviewed pairs are in no blind row")
    for _, b in blind.merge(bkey, on="review_id").iterrows():
        v = v2.get(b["item_id"])
        if v is None or b["en_question"] != v["q_en"] or b["zh_question"] != v["q_zh"] or \
                b["en_gold"] != v["gold_en"] or b["zh_gold"] != v["gold_zh"] or \
                f"slake_{b['image']}_{b['slot']}" != b["item_id"]:
            problems.append(f"blind row {b['review_id']} does not show its key pair {b['item_id']}")
            break
    leak = [c for c in blind.columns if any(w in c.lower() for w in ("verdict", "screen", "note", "kind", "flag"))]
    if leak:
        problems.append(f"blind file has columns that could reveal the first review: {leak}")
    facts["blind"] = {"rows": int(len(blind)), "by_kind": bkey["kind"].value_counts().to_dict(),
                      "pairs_covered": len(covered)}

    # distractor sources: unique mutual mode over the open source pairs, recomputed
    src = [(i, ken(v["gold_en"]), kzh(v["gold_zh"])) for i, v in v2.items()
           if v["excluded_reason"] == "" and not v["closed"] and pole(v["gold_en"]) is None
           and polz(v["gold_zh"]) is None]
    e2z, z2e = defaultdict(Counter), defaultdict(Counter)
    for _, e, z in src:
        e2z[e][z] += 1
        z2e[z][e] += 1

    def unique_mode(e, z):
        te, tz = max(e2z[e].values()), max(z2e[z].values())
        return (e2z[e][z] == te and z2e[z][e] == tz and list(e2z[e].values()).count(te) == 1
                and list(z2e[z].values()).count(tz) == 1)

    regions = cfg["body_regions"]
    loc_region = cfg["location_to_body_region"]

    def region_of(en, zh):
        out = set()
        for r, by in regions.items():
            if ken(en) in {ken(t) for t in by["en"]} or kzh(zh) in {kzh(t) for t in by["zh"]}:
                out.add(r)
        return out

    # ---- 2. items
    items = pd.read_csv(der / "eval_items.csv", dtype=str, keep_default_na=False)
    if list(items.columns[:len(SPEC_COLS)]) != SPEC_COLS:
        problems.append(f"eval_items columns {list(items.columns[:len(SPEC_COLS)])} != SPEC")
    if items["item_id"].duplicated().any():
        problems.append("duplicate item_id")
    by_id = items.set_index("item_id")
    D = cfg["option_d_text"]
    overrides = set()                           # D10: no review overrides an automatic hit in version 3
    sil_pat = cfg["silhouette_cue"]

    def silhouette(q_en, q_zh):
        return any(re.search(x, q_en.lower()) for x in sil_pat["en"]) or \
            any(re.search(x, q_zh) for x in sil_pat["zh"])

    n_checked = Counter()
    for _, r in items.iterrows():
        t = json.loads(r["texts"])
        base = r["twin_id"] if r["kind"] == "unanswerable" else r["item_id"]
        v = v2.get(base)
        if v is None:
            problems.append(f"{r['item_id']}: not a pair of the kept images")
            continue
        if v["excluded_reason"]:
            problems.append(f"{r['item_id']}: built from an excluded pair ({v['excluded_reason']})")
        sil = r["kind"] == "unanswerable" and silhouette(t["en"]["question"], t["zh"]["question"])
        if (r["silhouette_cue"] == "True") != sil:
            problems.append(f"{r['item_id']}: silhouette_cue {r['silhouette_cue']} vs recomputed {sil}")
        if (r["in_main_set"] == "True") != (not v["flag_polarity"] and not v["flag_order"]
                                            and not v["flag_review_framing"] and not sil):
            problems.append(f"{r['item_id']}: in_main_set {r['in_main_set']} vs recomputed flags "
                            f"polarity {v['flag_polarity']} order {v['flag_order']} review_framing "
                            f"{v['flag_review_framing']} silhouette {sil}")
        if (r["strict_image"] == "True") != v["strict_image"]:
            problems.append(f"{r['item_id']}: strict_image {r['strict_image']} vs recomputed {v['strict_image']}")
        n_checked["strict_image"] += 1
        if v["concepts_en"] != v["concepts_zh"] and base not in overrides:
            problems.append(f"{r['item_id']}: questions name different concepts {v['concepts_en']} / "
                            f"{v['concepts_zh']}")
        for lang in ("en", "zh"):
            o = t[lang]["options"]
            if len(o) != 4 or o[3] != D[lang] or len(set(o)) != 4:
                problems.append(f"{r['item_id']} {lang} options {o}")
            if len({elems(lang, x, seps) for x in o}) != 4:
                problems.append(f"{r['item_id']} {lang}: two options are the same answer as element sets {o}")
        n_checked["options"] += 1
        if json.loads(r["conditions"]) != ["EN_EN", "EN_ZH", "ZH_EN", "ZH_ZH"]:
            problems.append(f"{r['item_id']} conditions {r['conditions']}")
        gi = "ABCD".index(r["gold_letter"])
        if r["kind"] == "answerable":
            if r["masked_px"] != "" or r["masked_frac"] != "":
                problems.append(f"{r['item_id']}: masked_px/frac not empty on an answerable item")
            if gi == 3:
                problems.append(f"{r['item_id']} answerable with gold D")
                continue
            ge, gz = t["en"]["options"][gi], t["zh"]["options"][gi]
            if r["item_type"] in ("open_single", "open_list"):
                if ge != r["gold_en"].strip() or gz != r["gold_zh"].strip():
                    problems.append(f"{r['item_id']} gold option ({ge}|{gz}) != gold ({r['gold_en']}|{r['gold_zh']})")
                img_reg = loc_region.get(v["location"])
                srcs = json.loads(r["option_sources"])
                for k, s in enumerate(srcs):
                    if k == gi or k == 3:
                        continue
                    if img_reg in region_of(t["en"]["options"][k], t["zh"]["options"][k]):
                        problems.append(f"{r['item_id']}: distractor {t['en']['options'][k]!r} names the image's "
                                        f"body region {img_reg}")
                    sv = v2.get(s)
                    if sv is None or sv["excluded_reason"] or sv["qcount"] < min_t or \
                            not unique_mode(ken(sv["gold_en"]), kzh(sv["gold_zh"])):
                        problems.append(f"{r['item_id']}: distractor source {s} is not eligible "
                                        f"(unique mutual mode, question pair seen >= {min_t})")
                    n_checked["open_distractors"] += 1
            elif r["item_type"] == "binary_closed":
                exp = "Yes" if pole(r["gold_en"]) == 1 else "No"
                if ge != exp or gz != r["gold_zh"].strip():
                    problems.append(f"{r['item_id']} binary gold option ({ge}|{gz}) vs ({exp}|{r['gold_zh']})")
            elif r["item_type"] == "nonbinary_closed":
                ce = find_terms("en", ge, closed_terms)
                cz = find_terms("zh", gz, closed_terms)
                ge_c = find_terms("en", r["gold_en"], closed_terms)
                gz_c = find_terms("zh", r["gold_zh"], closed_terms)
                if not ce or ce != ge_c or not cz or cz != gz_c or ce != cz:
                    problems.append(f"{r['item_id']} nonbinary gold option ({ge}|{gz}) -> {ce}|{cz} vs gold "
                                    f"({r['gold_en']}|{r['gold_zh']}) -> {ge_c}|{gz_c}")
                n_checked["nonbinary_both_languages"] += 1
            ip = bundle / json.loads(r["image_paths"])[0]
            srcimg = slake / "imgs" / "imgs" / r["img_name"].split("/")[0] / "source.jpg"
            if not ip.exists() or sha(ip) != sha(srcimg) or sha(ip) != r["image_sha256"]:
                problems.append(f"{r['item_id']} source image copy/sha mismatch")
        else:
            if not re.fullmatch(r"\d+", r["masked_px"]):
                problems.append(f"{r['item_id']}: masked_px {r['masked_px']!r} is not an integer string")
                continue
            if r["gold_letter"] != "D" or r["twin_id"] not in by_id.index:
                problems.append(f"{r['item_id']} unanswerable gold/twin")
                continue
            tw = by_id.loc[r["twin_id"]]
            if tw["texts"] != r["texts"]:
                problems.append(f"{r['item_id']} texts differ from twin")
            if (r["in_main_set"] == "True") != (tw["in_main_set"] == "True" and r["silhouette_cue"] != "True"):
                problems.append(f"{r['item_id']} in_main_set {r['in_main_set']} vs twin {tw['in_main_set']} and "
                                f"silhouette_cue {r['silhouette_cue']}")
            ip = bundle / json.loads(r["image_paths"])[0]
            if not ip.exists() or sha(ip) != r["image_sha256"]:
                problems.append(f"{r['item_id']} masked image missing or sha mismatch")
                continue
            img = r["img_name"].split("/")[0]
            srcimg = np.array(Image.open(slake / "imgs" / "imgs" / img / "source.jpg"))
            msk = np.array(Image.open(slake / "imgs" / "imgs" / img / "mask.png"))[..., 0]
            out = np.array(Image.open(ip))
            sel = np.isin(msk, json.loads(r["masked_values"]))
            if (out[sel] != 0).any() or not np.array_equal(out[~sel], srcimg[~sel]):
                problems.append(f"{r['item_id']} masked pixels wrong")
            frac = sel.sum() / sel.size
            if int(sel.sum()) != int(r["masked_px"]) or abs(frac - float(r["masked_frac"])) > 1e-12:
                problems.append(f"{r['item_id']} masked_px/frac {r['masked_px']}/{r['masked_frac']} vs "
                                f"{sel.sum()}/{frac}")
            if frac < cfg["min_masked_frac"]:
                problems.append(f"{r['item_id']} below floor {frac}")
            organs = json.loads(r["masked_organs"])
            need = {x for o in organs for x in cfg["organ_to_legend_values"][o]}
            if not need <= set(np.unique(msk).tolist()):
                problems.append(f"{r['item_id']} organ values {need} not all in mask")
    facts["checked"] = dict(n_checked)

    # ---- 3. reconciliation by id
    entering = {i for i, v in v2.items() if v["excluded_reason"] == ""}
    built = set(items.loc[items["kind"] == "answerable", "item_id"])
    unc = set(pd.read_csv(res / "items" / "unconstructible_items.csv", dtype=str, keep_default_na=False)["item_id"])
    if built | unc != entering or built & unc:
        problems.append(f"answerable reconciliation: entering {len(entering)}, built {len(built)}, "
                        f"unconstructible {len(unc)}, overlap {len(built & unc)}")
    cands = pd.read_csv(res / "items" / "unanswerable_candidates.csv", dtype=str, keep_default_na=False)
    if set(cands["twin_id"]) != built:
        problems.append("unanswerable_candidates does not cover every built answerable item")
    masked_ids = set(cands.loc[cands["outcome"] == "masked", "item_id"])
    if masked_ids != set(items.loc[items["kind"] == "unanswerable", "item_id"]):
        problems.append("masked candidates != unanswerable rows")
    # D2 reference organ, recomputed with this file's own term finder: organs named, not a presence question, and
    # (a) both golds name an organ the question does not name whose values are not inside the named organs' values,
    # or (b) a relational pattern
    oterms = cfg["question_organ_terms"]
    ovals = cfg["organ_to_legend_values"]
    pres = cfg["presence_patterns"]
    rpat = cfg["reference_organ"]["patterns"]
    expect_ref = set()
    for _, r in items[items["kind"] == "answerable"].iterrows():
        t = json.loads(r["texts"])
        qe, qz = t["en"]["question"], t["zh"]["question"]
        named = set(find_terms("en", qe, oterms)) | set(find_terms("zh", qz, oterms))
        if not named or any(re.search(x, qe.lower()) for x in pres["en"]) or any(re.search(x, qz) for x in pres["zh"]):
            continue
        gold = set(find_terms("en", r["gold_en"], oterms)) & set(find_terms("zh", r["gold_zh"], oterms))
        inside = {x for o in named for x in ovals.get(o, [])}
        mapped = all(o in ovals for o in named)
        out_a = [g for g in gold if g not in named and not (g in ovals and mapped and set(ovals[g]) <= inside)]
        rel = any(re.search(x, qe.lower()) for x in rpat["en"]) or any(re.search(x, qz) for x in rpat["zh"])
        if out_a or rel:
            expect_ref.add(r["item_id"] + "_M")
    got_ref = set(cands.loc[cands["outcome"] == "reference_organ", "item_id"])
    listed = set(pd.read_csv(res / "items" / "reference_organ_excluded.csv", dtype=str,
                             keep_default_na=False)["item_id"])
    if expect_ref != got_ref or got_ref != listed:
        problems.append(f"reference-organ exclusions recomputed {sorted(expect_ref)} vs candidates "
                        f"{sorted(got_ref)} vs listing {sorted(listed)}")
    if expect_ref & set(items["item_id"]):
        problems.append(f"reference-organ twins were built: {sorted(expect_ref & set(items['item_id']))}")
    facts["reference_organ_excluded"] = sorted(expect_ref)
    facts["items"] = {"answerable": len(built), "unconstructible": len(unc), "unanswerable": len(masked_ids),
                      "main_answerable": int(((items["kind"] == "answerable") & (items["in_main_set"] == "True")).sum()),
                      "main_unanswerable": int(((items["kind"] == "unanswerable") &
                                                (items["in_main_set"] == "True")).sum()),
                      "silhouette_cue": int((items["silhouette_cue"] == "True").sum()),
                      "main_answerable_strict_image": int(((items["kind"] == "answerable") &
                                                           (items["in_main_set"] == "True") &
                                                           (items["strict_image"] == "True")).sum())}
    if facts["items"]["answerable"] != bsum["answerable"]["built"] or \
            facts["items"]["unanswerable"] != bsum["unanswerable"]["masked_out"] or \
            facts["items"]["main_answerable"] != bsum["answerable"]["main_set"] or \
            facts["items"]["main_unanswerable"] != bsum["unanswerable"]["main_set"] or \
            facts["items"]["silhouette_cue"] != bsum["unanswerable"]["silhouette_cue_flagged"] or \
            facts["items"]["main_answerable_strict_image"] != bsum["answerable"]["main_set_strict_image"]:
        problems.append(f"summary.json counts differ from the CSV: {facts['items']}")

    # ---- 4. bundle manifest
    man = json.loads((bundle / "MANIFEST.json").read_text(encoding="utf-8"))
    on_disk = {str(p.relative_to(bundle)).replace("\\", "/") for p in bundle.rglob("*")
               if p.is_file() and p.name != "MANIFEST.json"}
    if set(man["files"]) != on_disk:
        problems.append(f"manifest lists {len(man['files'])} files, disk holds {len(on_disk)}")
    for f, h in man["files"].items():
        if (bundle / f).exists() and sha(bundle / f) != h:
            problems.append(f"manifest sha mismatch {f}")
    if sha(bundle / "eval_items.csv") != sha(der / "eval_items.csv"):
        problems.append("bundle eval_items.csv differs from data/slake/derived/eval_items.csv")
    if sha(bundle / "study_config.json") != sha(root / "code" / "config" / "study_config.json"):
        problems.append("bundle study_config.json differs from code/config/study_config.json")

    # ---- 4b. gate-acceptance contract (D12) and the decision records, against values recounted here
    ans_rows = items[items["kind"] == "answerable"]
    un_rows = items[items["kind"] == "unanswerable"]
    main_ans_rows = ans_rows[ans_rows["in_main_set"] == "True"]
    main_un_rows = un_rows[un_rows["in_main_set"] == "True"]
    cc_ids = {i for i, v in v2.items() if v["excluded_reason"] == "" and v["closed"] and not v["flag_polarity"]
              and not v["flag_order"] and not v["flag_review_framing"]}
    built_cc = set(main_ans_rows.loc[main_ans_rows["answer_type"] == "CLOSED", "item_id"])
    if not built_cc <= cc_ids or not (cc_ids - built_cc) <= unc:
        problems.append(f"buildable clean closed pairs: {len(built_cc - cc_ids)} main-set CLOSED items not from a "
                        f"clean closed pair, {len((cc_ids - built_cc) - unc)} clean closed pairs neither built nor "
                        f"listed as unconstructible")
    rec = {"clean_closed": clean_closed,
           "clean_closed_strict": facts["recomputed"]["clean_natively_closed_strict_images"],
           "count_buildable": len(built_cc),
           "main_answerable": int(len(main_ans_rows)),
           "main_answerable_strict": int((main_ans_rows["strict_image"] == "True").sum()),
           "J_main_answerable": int(main_ans_rows["img_name"].nunique()),
           "J_kept": len(kept),
           "masked_twins": int(len(un_rows)),
           "main_unanswerable": int(len(main_un_rows)),
           "J_main_unanswerable": int(main_un_rows["img_name"].nunique()),
           "silhouette_cue": int((un_rows["silhouette_cue"] == "True").sum()),
           "other_flagged_unanswerable": int(((un_rows["in_main_set"] != "True") &
                                              (un_rows["silhouette_cue"] != "True")).sum())}
    models_cfg = json.loads((root / "code" / "config" / "models.json").read_text(encoding="utf-8"))
    manual = (der / "construction_manual.md").read_text(encoding="utf-8")
    gc_problems, gc_facts = check_gate_contract(cfg, models_cfg, psum, bsum, man, bundle, manual, rec)
    problems += gc_problems
    facts["gate_contract"] = {**gc_facts, "recounted": rec, "problems": len(gc_problems)}

    # ---- 5. null scan of every CSV the module wrote
    scans = {}
    for p in sorted(list(der.glob("*.csv")) + list((res / "pairing").glob("*.csv")) + list((res / "items").glob("*.csv"))):
        df = pd.read_csv(p, dtype=str)            # default NA parsing: an empty field counts as null here
        scans[str(p.relative_to(root)).replace("\\", "/")] = {"rows": len(df),
                                                               "nulls": {c: int(v) for c, v in df.isna().sum().items() if v}}
    facts["null_scan"] = scans
    report = {"problems": problems, "n_problems": len(problems), "facts": facts}
    (res / "verify_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=list),
                                            encoding="utf-8")
    print(json.dumps({k: v for k, v in facts.items() if k != "null_scan"}, ensure_ascii=False, indent=1,
                     default=list))
    if problems:
        raise RuntimeError(f"{len(problems)} problems, e.g. {problems[:10]}; all in verify_report.json")
    print("verify_outputs: 0 problems")
    return 0


if __name__ == "__main__":
    sys.exit(main())
