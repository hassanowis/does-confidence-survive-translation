"""H3 extension, feasibility step 1 (EXPLORATORY, after unblinding): can more masked (unanswerable) twins be built?

Reads only (never writes) the frozen study files:
    code/config/study_config.json                    masking rules (min_masked_frac, organ map, D2 patterns)
    data/slake/derived/eval_items.csv                the 1,990 answerable items (candidates) and the 38 masked twins
    results/phase5/prep/items/unanswerable_candidates.csv   the frozen outcome of every candidate
    data/slake/mask.txt, data/slake/imgs/imgs/<img>/{source.jpg,mask.png,detection.json}
    data/slake/derived/bundle/images/slake_masked/*.png     the 38 frozen masked images (reproduction check)
and imports the frozen pure functions of code/prep (lexicon.py, masking.py) without changing them.

Writes only under results/h3x/:
    h3x_items_preview.csv         every candidate a fix or a relaxed option would add, with its D2 status
    failure_diagnosis.csv         one row per frozen failure: why it failed, and whether a faithful fix exists
    h3x_counts.json               all counts of this file
    masked_preview/<item>__<opt>.png   the masked images of the options (lossless; nothing goes to the bundle)
    visual_check/<item>__<opt>.png     original | masked | zoom original | zoom masked, with a caption

Steps
 1. Reproduce the frozen unanswerable stage (same order of checks as code/prep/build_items.py build_unanswerable)
    and require the same outcome and reason for all 1,990 candidates and the same pixels for the 38 masked twins.
 2. Faithful fixes (same rules): convert the X-ray colour masks via legend colours; synonyms missing from the
    organ lexicon; organs named differently in the two languages; legend values absent from the mask.
 3. Relaxed options, counted separately and labelled as rule changes: R1 a lower min_masked_frac; R2 mask the
    organs that are present when a question names several; R3 a whole-brain mask derived from image intensity (brain
    MRI, skull-stripped); R4 the X-ray detection box of a finding as the mask.
 4. D2 main-set rule for every new twin: answerable twin in the main set (not flagged) and silhouette_cue False.

Run:  code/.venv/Scripts/python.exe -I -B results/h3x/build_h3x.py
"""
from __future__ import annotations

import json
import sys

sys.dont_write_bytecode = True                      # never write __pycache__ into the frozen code/ folder
from collections import Counter, defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402
from scipy import ndimage  # noqa: E402

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "code"))
from prep.lexicon import (is_presence_question, organs_named, reference_organ_reason,  # noqa: E402
                          silhouette_cues)
from prep.masking import MaskFailure, load_label_mask, mask_image  # noqa: E402

CFG_PATH = PROJECT / "code" / "config" / "study_config.json"
EVAL = PROJECT / "data" / "slake" / "derived" / "eval_items.csv"
CANDS = PROJECT / "results" / "phase5" / "prep" / "items" / "unanswerable_candidates.csv"
IMGS = PROJECT / "data" / "slake" / "imgs" / "imgs"
LEGEND = PROJECT / "data" / "slake" / "mask.txt"
FROZEN_MASKED = PROJECT / "data" / "slake" / "derived" / "bundle" / "images" / "slake_masked"
OUT = PROJECT / "results" / "h3x"
VIS = OUT / "visual_check"
PREV = OUT / "masked_preview"


def read_legend(path: Path) -> dict:
    leg = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            v, name = line.split(":", 1)
            leg[name.strip()] = int(v)
    return leg


def detection_labels(img: str) -> list:
    d = json.loads((IMGS / img / "detection.json").read_text(encoding="utf-8"))
    return [(k, v) for e in d for k, v in e.items()]


def load_src(img: str) -> np.ndarray:
    with Image.open(IMGS / img / "source.jpg") as im:
        if im.mode != "RGB":
            raise RuntimeError(f"{img}: source mode {im.mode}")
        return np.array(im)


# ------------------------------------------------------------------------------------------- step 1: reproduce
def classify(a: pd.Series, cfg: dict, legend_vals: set, label_cache: dict) -> dict:
    """The frozen decision chain of build_unanswerable for one answerable item (no file written)."""
    organ_values = cfg["organ_to_legend_values"]
    lesion_values = cfg["organ_lesion_legend_values"]
    no_legend = set(cfg["organs_without_legend_values"])
    floor = float(cfg["min_masked_frac"])
    texts = json.loads(a["texts"])
    q_en, q_zh = texts["en"]["question"], texts["zh"]["question"]
    o_en, o_zh = organs_named("en", q_en, cfg), organs_named("zh", q_zh, cfg)
    pres = is_presence_question("en", q_en, cfg) or is_presence_question("zh", q_zh, cfg)
    sil = bool(silhouette_cues("en", q_en, cfg) or silhouette_cues("zh", q_zh, cfg))
    img = a["img_name"].split("/")[0]
    rec = {"twin_id": a["item_id"], "item_id": a["item_id"] + "_M", "img": img, "modality": a["modality"],
           "content_type": a["content_type"], "item_type": a["item_type"],
           "twin_in_main_set": a["in_main_set"] == "True", "question_en": q_en, "question_zh": q_zh,
           "gold_en": a["gold_en"], "gold_zh": a["gold_zh"], "organs_en": o_en, "organs_zh": o_zh,
           "silhouette_cue": sil, "outcome": "", "reason": "", "detail": "", "organs": [], "values": [],
           "lesion_values": [], "masked_px": None, "masked_frac": None, "_masked": None, "_sel": None}
    if not o_en and not o_zh:
        rec["outcome"] = "no_organ_named"
        return rec
    if pres:
        rec["outcome"] = "presence_question"
        return rec
    ref = reference_organ_reason(q_en, q_zh, a["gold_en"], a["gold_zh"], cfg)
    if ref:
        rec.update(outcome="reference_organ", reason="reference_organ", detail=ref)
        return rec
    if set(o_en) != set(o_zh):
        rec.update(outcome="failure", reason="organs_differ_between_languages", detail=f"en {o_en} zh {o_zh}")
        return rec
    organs = o_en
    missing = [o for o in organs if o not in organ_values]
    if missing:
        why = "no legend value (organs_without_legend_values)" if set(missing) <= no_legend else "not mapped"
        rec.update(outcome="failure", reason="organ_not_in_map", detail=f"{missing}: {why}", organs=organs)
        return rec
    vals = sorted({v for o in organs for v in organ_values[o]})
    les = sorted({v for o in organs for v in lesion_values.get(o, [])})
    rec.update(organs=organs, values=vals, lesion_values=les)
    try:
        if img not in label_cache:
            try:
                label_cache[img] = load_label_mask(IMGS / img / "mask.png", legend_vals)
            except MaskFailure as e:
                label_cache[img] = e
        lab = label_cache[img]
        if isinstance(lab, MaskFailure):
            raise lab
        src = load_src(img)
        masked, n_px, frac = mask_image(src, lab, set(vals), set(les), floor)
    except MaskFailure as e:
        rec.update(outcome="failure", reason=e.code, detail=e.detail)
        return rec
    rec.update(outcome="masked", masked_px=n_px, masked_frac=frac, _masked=masked,
               _sel=np.isin(lab, vals + les))
    return rec


# ------------------------------------------------------------------------------------------- helpers for options
def d2_main(rec: dict) -> bool:
    """User decision D2: a masked twin is in the main set when its answerable twin is (not flagged) and the question
    has no silhouette cue."""
    return bool(rec["twin_in_main_set"]) and not bool(rec["silhouette_cue"])


def masked_from_sel(src: np.ndarray, sel: np.ndarray):
    out = src.copy()
    out[sel] = 0
    n = int(sel.sum())
    return out, n, n / sel.size


def brain_mask(src: np.ndarray) -> np.ndarray:
    """R3 (relaxed rule): the brain of a skull-stripped brain MRI = every non-background pixel (grey > 10, the JPEG
    noise of the black background stays below), holes filled, then dilated by 2 px so that no rim is left."""
    g = src.astype(np.int32).mean(axis=2)
    fg = g > 10
    lab, n = ndimage.label(fg)
    if n == 0:
        return fg
    sizes = ndimage.sum(fg, lab, range(1, n + 1))
    keep = np.isin(lab, [i + 1 for i, s in enumerate(sizes) if s >= 50])
    keep = ndimage.binary_fill_holes(keep)
    return ndimage.binary_dilation(keep, iterations=2)


def render(rec: dict, src: np.ndarray, masked: np.ndarray, sel: np.ndarray, opt: str, path: Path) -> None:
    """original | masked | zoom original | zoom masked (zoom = the mask's bounding box + 30% margin)."""
    S = 300
    ys, xs = np.nonzero(sel)
    H, W = sel.shape
    if len(ys):
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        m = int(0.3 * max(y1 - y0, x1 - x0)) + 8
        side = max(y1 - y0, x1 - x0) + 2 * m
        cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
        y0, x0 = max(0, cy - side // 2), max(0, cx - side // 2)
        y1, x1 = min(H, y0 + side), min(W, x0 + side)
    else:
        y0, y1, x0, x1 = 0, H, 0, W
    panels = [Image.fromarray(src).resize((S, S)), Image.fromarray(masked).resize((S, S)),
              Image.fromarray(src[y0:y1, x0:x1]).resize((S, S), Image.NEAREST),
              Image.fromarray(masked[y0:y1, x0:x1]).resize((S, S), Image.NEAREST)]
    cap = 58
    canvas = Image.new("RGB", (4 * S + 15, S + cap), "white")
    for i, p in enumerate(panels):
        canvas.paste(p, (i * (S + 5), cap))
    d = ImageDraw.Draw(canvas)
    f = ImageFont.load_default()
    frac = rec.get("masked_frac")
    d.text((4, 2), f"{rec['item_id']}  [{opt}]  {rec['modality']}  organs {rec['organs']}  "
                   f"masked_frac {frac:.4f}  D2 main {d2_main(rec)}  silhouette_cue {rec['silhouette_cue']}",
           fill="black", font=f)
    d.text((4, 18), f"Q: {rec['question_en'][:150]}   gold: {rec['gold_en'][:40]}", fill="black", font=f)
    d.text((4, 34), "panels: original | masked | zoom original | zoom masked", fill="gray", font=f)
    canvas.save(path)


# ------------------------------------------------------------------------------------------- main
def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")       # -I ignores PYTHONIOENCODING; Chinese questions are printed
    cfg = json.loads(CFG_PATH.read_text(encoding="utf-8"))
    legend = read_legend(LEGEND)
    legend_vals = set(legend.values())
    name_of = {v: k for k, v in legend.items()}
    ev = pd.read_csv(EVAL, dtype=str, keep_default_na=False, encoding="utf-8")
    ans = ev[ev["kind"] == "answerable"]
    frozen_un = ev[ev["kind"] == "unanswerable"]
    cands = pd.read_csv(CANDS, dtype=str, keep_default_na=False, encoding="utf-8").set_index("item_id")
    OUT.mkdir(parents=True, exist_ok=True)
    VIS.mkdir(parents=True, exist_ok=True)
    PREV.mkdir(parents=True, exist_ok=True)
    counts: dict = {"label": "EXPLORATORY (post-unblinding) feasibility count; the pre-registered H3 result is "
                             "unchanged", "frozen_inputs_read_only": [str(p.relative_to(PROJECT)) for p in
                                                                      (CFG_PATH, EVAL, CANDS, LEGEND)]}

    # ---- step 1: reproduce the frozen stage
    label_cache: dict = {}
    recs = [classify(a, cfg, legend_vals, label_cache) for _, a in ans.iterrows()]
    mism = []
    for r in recs:
        f = cands.loc[r["item_id"]]
        f_reason = f["reason"] if f["outcome"] in ("failure", "reference_organ") else ""
        if (r["outcome"], r["reason"]) != (f["outcome"], f_reason):
            mism.append((r["item_id"], (r["outcome"], r["reason"]), (f["outcome"], f_reason)))
    pix_bad = []
    for r in recs:
        if r["outcome"] == "masked":
            with Image.open(FROZEN_MASKED / f"{r['item_id']}.png") as im:
                if not np.array_equal(np.array(im), r["_masked"]):
                    pix_bad.append(r["item_id"])
    oc = Counter(r["outcome"] for r in recs)
    fr = Counter(r["reason"] for r in recs if r["outcome"] == "failure")
    counts["reproduction"] = {"answerable_items": len(recs), "outcomes": dict(oc), "failures_by_reason": dict(fr),
                              "mismatches_vs_frozen_candidates": len(mism), "mismatch_examples": mism[:5],
                              "masked_pixel_mismatches_vs_frozen_png": pix_bad,
                              "frozen_masked_main_set": int((frozen_un["in_main_set"] == "True").sum()),
                              "frozen_main_set_images": int(frozen_un.loc[frozen_un["in_main_set"] == "True",
                                                                          "img_name"].nunique())}
    if mism or pix_bad or oc["masked"] != 38:
        raise RuntimeError(f"the copy does not reproduce the frozen stage: {counts['reproduction']}")
    print("step 1: frozen stage reproduced exactly:", dict(oc), dict(fr))
    existing_main_imgs = set(frozen_un.loc[frozen_un["in_main_set"] == "True", "img_name"].str.split("/").str[0])

    # ---- step 2: diagnose every failure and try the faithful fixes
    fails = [r for r in recs if r["outcome"] == "failure"]
    diag_rows = []
    img_cache: dict = {}

    def xray_mask_facts(img):
        if img in img_cache:
            return img_cache[img]
        with Image.open(IMGS / img / "mask.png") as m:
            mode = m.mode
            ma = np.array(m.convert("RGB")).astype(np.int32)
        src = load_src(img).astype(np.int32)
        colour = (ma[..., 0] != ma[..., 1]) | (ma[..., 1] != ma[..., 2])
        grey = ~colour
        close = np.abs(ma[..., 0] - src[..., 0]) <= 8
        # legend-colour conversion test: a label pixel would be a legend grey (v, v, v) that is NOT the X-ray itself
        leg = np.isin(ma[..., 0], sorted(legend_vals)) & grey & ~close
        facts = {"mask_mode": mode, "colour_px": int(colour.sum()),
                 "grey_px_equal_to_source_within_8": float((grey & close).sum() / grey.sum()),
                 "legend_grey_px_not_from_source": int(leg.sum()),
                 "colours_top": [list(map(int, c)) for c, _ in Counter(map(tuple, ma[colour].tolist()))
                                 .most_common(3)],
                 "detection": [k for k, _ in detection_labels(img)]}
        img_cache[img] = facts
        return facts

    for r in fails:
        img = r["img"]
        row = {"item_id": r["item_id"], "img": img, "modality": r["modality"], "reason": r["reason"],
               "organs_en": json.dumps(r["organs_en"]), "organs_zh": json.dumps(r["organs_zh"]),
               "question_en": r["question_en"], "silhouette_cue": r["silhouette_cue"],
               "twin_in_main_set": r["twin_in_main_set"], "D2_main_if_built": d2_main(r), "detail": r["detail"]}
        if r["reason"] == "mask_not_label_image":
            fx = xray_mask_facts(img)
            row["evidence"] = (f"mask.png ({fx['mask_mode']}) is the X-ray itself plus a drawn detection box: "
                               f"{fx['grey_px_equal_to_source_within_8']:.4f} of its grey pixels equal source.jpg "
                               f"within 8 grey levels, {fx['colour_px']} colour pixels (top colours "
                               f"{fx['colours_top']}), {fx['legend_grey_px_not_from_source']} legend-grey pixels "
                               f"that are not the X-ray; detection.json {fx['detection']}")
            row["faithful_fix"] = "none: SLAKE has no organ segmentation for X-ray images (no label to convert)"
            row["recoverable_same_rules"] = False
        elif r["reason"] == "legend_value_absent_from_mask":
            lab = label_cache[img]
            present = sorted(set(np.unique(lab).tolist()) - {0})
            det = [k for k, _ in detection_labels(img)]
            want = r["values"]
            row["evidence"] = (f"mask holds {[name_of[v] for v in present]}; the question's organs need "
                               f"{[name_of[v] for v in want]}; detection.json {det}")
            part = sorted(set(want) & set(present))
            row["faithful_fix"] = ("none: the organ is not segmented in this image (nothing to zero)" if not part
                                   else f"none under the rule; R2 would mask only {[name_of[v] for v in part]}")
            row["recoverable_same_rules"] = False
        elif r["reason"] == "organ_not_in_map":
            lab = label_cache.get(img)
            if lab is None:
                lab = load_label_mask(IMGS / img / "mask.png", legend_vals)
                label_cache[img] = lab
            present = sorted(set(np.unique(lab).tolist()) - {0})
            row["evidence"] = (f"mask.txt has no label for the whole brain; this mask holds "
                               f"{[name_of[v] for v in present]} (lesion labels only)")
            row["faithful_fix"] = ("none: no brain label exists; masking the lesion labels would make the brain look "
                                   "healthy (answerable, not unanswerable); see R3")
            row["recoverable_same_rules"] = False
        elif r["reason"] == "organs_differ_between_languages":
            fx = xray_mask_facts(img)
            row["evidence"] = (f"English names the finding only ('{r['question_en']}'), Chinese names the organ; "
                               f"image is {r['modality']}, mask.png is a drawn box ({fx['colour_px']} colour px)")
            row["faithful_fix"] = ("none: aligning the organ (e.g. cardiomegaly -> Heart) only moves it to "
                                   "mask_not_label_image (X-ray); all are silhouette_cue 'where' questions anyway")
            row["recoverable_same_rules"] = False
        elif r["reason"] == "below_min_masked_frac":
            row["evidence"] = r["detail"]
            row["faithful_fix"] = "none under the rule (min_masked_frac 0.005); see R1"
            row["recoverable_same_rules"] = False
        else:
            row["evidence"] = r["detail"]
            row["faithful_fix"] = "?"
            row["recoverable_same_rules"] = False
        diag_rows.append(row)
    diag = pd.DataFrame(diag_rows)
    diag.to_csv(OUT / "failure_diagnosis.csv", index=False, encoding="utf-8")
    xr = [img_cache[i] for i in img_cache]
    counts["diagnosis"] = {
        "failures": len(fails), "by_reason_modality": {f"{k[0]} | {k[1]}": v for k, v in
                                                       Counter((r["reason"], r["modality"]) for r in fails).items()},
        "recoverable_with_same_rules": int(diag["recoverable_same_rules"].sum()),
        "xray_images_checked": len(xr),
        "xray_min_share_grey_px_equal_to_source": min(x["grey_px_equal_to_source_within_8"] for x in xr),
        "xray_legend_grey_px_not_from_source_max": max(x["legend_grey_px_not_from_source"] for x in xr),
        "D2_main_if_built_by_reason": {k: int(v) for k, v in diag.groupby("reason")["D2_main_if_built"].sum()
                                       .items()},
    }
    # every SLAKE mask by modality (all 642 images): is it a label image?
    by_mod = Counter()
    mod_of = dict(zip(ev["img_name"].str.split("/").str[0], ev["modality"]))
    for d in sorted(p for p in IMGS.iterdir() if p.is_dir() and p.name.startswith("xmlab")):
        try:
            load_label_mask(d / "mask.png", legend_vals)
            kind = "label image"
        except MaskFailure as e:
            kind = e.code
        by_mod[(mod_of.get(d.name, "not in eval_items"), kind)] += 1
    counts["all_slake_masks"] = {f"{k[0]} | {k[1]}": v for k, v in sorted(by_mod.items())}

    # faithful fix: organ synonyms missing from question_organ_terms (only organs that HAVE legend values)
    syn = {"Liver": (["hepatic"], ["肝部"]), "Kidney": (["renal"], ["肾部"]), "Lung": (["pulmonary"], ["肺叶"]),
           "Heart": (["cardiac", "cardio"], ["心"]), "Spleen": (["splenic"], []), "Stomach": (["gastric"], []),
           "Colon": (["large intestine", "large bowel"], ["大肠"]), "Small Bowel": (["bowel", "intestine",
                                                                                       "intestines"], ["肠"]),
           "Trachea": (["windpipe"], []), "Esophagus": (["gullet"], []), "Larynx": (["voice box"], ["喉部", "喉咙"]),
           "Mandible": (["jaw", "jawbone", "lower jaw"], ["颌", "下巴"]), "Parotid": (["salivary"], ["唾液腺"]),
           "Femoral Head": (["femur", "hip"], ["股骨"]), "Humerus Head": (["humerus", "shoulder"], ["肱骨"]),
           "Spinal Cord": (["spinal", "spine"], ["脊柱", "脊椎"]), "Eye": (["eyeball", "orbit"], ["眼眶"]),
           "Brain Stem": (["pons", "medulla"], ["脑桥"])}
    import re
    hits = []
    for r in recs:
        if r["outcome"] != "no_organ_named" or r["modality"] == "X-Ray":
            continue
        qe, qz = r["question_en"].lower(), r["question_zh"]
        for organ, (en_t, zh_t) in syn.items():
            he = [t for t in en_t if re.search(r"(?<![a-z])" + re.escape(t) + r"(?![a-z])", qe)]
            hz = [t for t in zh_t if t in qz]
            if he or hz:
                hits.append({"item_id": r["item_id"], "organ": organ, "en_hits": he, "zh_hits": hz,
                             "question_en": r["question_en"], "question_zh": r["question_zh"],
                             "presence": bool(is_presence_question("en", r["question_en"], cfg)
                                              or is_presence_question("zh", r["question_zh"], cfg))})
    counts["synonym_scan"] = {"ct_mri_items_without_organ": sum(1 for r in recs if r["outcome"] == "no_organ_named"
                                                                 and r["modality"] != "X-Ray"),
                              "items_with_a_synonym_hit": len(hits),
                              "hits_not_presence_questions": sum(1 for h in hits if not h["presence"]),
                              "hits": hits}

    # ---- step 3: relaxed options (each a rule change, labelled)
    prev_rows, renders = [], []
    floor = float(cfg["min_masked_frac"])

    # R1: a lower min_masked_frac (the organ mask itself is the frozen one)
    r1 = []
    for r in fails:
        if r["reason"] != "below_min_masked_frac":
            continue
        lab = label_cache[r["img"]]
        sel = np.isin(lab, r["values"] + r["lesion_values"])
        src = load_src(r["img"])
        masked, n, frac = masked_from_sel(src, sel)
        rr = dict(r, masked_px=n, masked_frac=frac, option="R1_lower_min_masked_frac")
        r1.append(rr)
        renders.append((rr, src, masked, sel))
    thr = [0.004, 0.003, 0.002, 0.001, 0.0]
    counts["R1_lower_min_masked_frac"] = {
        "rule_change": f"min_masked_frac {floor} -> t (the pre-registered value is {floor})",
        "items_below_floor": len(r1),
        "by_threshold": {str(t): {"built": sum(1 for x in r1 if x["masked_frac"] >= t),
                                  "D2_main": sum(1 for x in r1 if x["masked_frac"] >= t and d2_main(x)),
                                  "D2_main_images": len({x["img"] for x in r1 if x["masked_frac"] >= t
                                                         and d2_main(x)})} for t in thr}}

    # R2: a question naming several organs, only some segmented: mask the ones present
    r2 = []
    for r in fails:
        if r["reason"] != "legend_value_absent_from_mask":
            continue
        lab = label_cache[r["img"]]
        present = set(np.unique(lab).tolist()) - {0}
        org_present = [o for o in r["organs"] if set(cfg["organ_to_legend_values"][o]) <= present]
        if not org_present:
            continue
        vals = sorted({v for o in org_present for v in cfg["organ_to_legend_values"][o]})
        les = sorted({v for o in org_present for v in cfg["organ_lesion_legend_values"].get(o, [])})
        sel = np.isin(lab, vals + les)
        src = load_src(r["img"])
        masked, n, frac = masked_from_sel(src, sel)
        rr = dict(r, masked_px=n, masked_frac=frac, option="R2_mask_present_organs_only",
                  organs=org_present, values=vals)
        r2.append(rr)
        renders.append((rr, src, masked, sel))
    counts["R2_mask_present_organs_only"] = {
        "rule_change": "every legend value of the named organs present -> mask the named organs that are present",
        "built": sum(1 for x in r2 if x["masked_frac"] >= floor), "D2_main": sum(1 for x in r2 if d2_main(x)),
        "items": [(x["item_id"], x["organs"], round(x["masked_frac"], 4), x["silhouette_cue"]) for x in r2]}

    # R3: whole-brain mask from intensity (brain MRI is skull-stripped: brain = all foreground)
    r3 = []
    for r in fails:
        if r["reason"] != "organ_not_in_map":
            continue
        src = load_src(r["img"])
        sel = brain_mask(src)
        masked, n, frac = masked_from_sel(src, sel)
        rest = masked.astype(np.int32).mean(axis=2)
        rr = dict(r, masked_px=n, masked_frac=frac, option="R3_brain_mask_from_intensity",
                  left_nonblack_px=int((rest > 10).sum()), img_shape=list(src.shape[:2]))
        r3.append(rr)
        renders.append((rr, src, masked, sel))
    counts["R3_brain_mask_from_intensity"] = {
        "rule_change": "a brain mask derived from the image (foreground of a skull-stripped MRI), not from mask.png; "
                       "the result is an all-black image (no organ left to see), a different kind of unanswerable "
                       "item than a hidden organ in a visible scan",
        "built": sum(1 for x in r3 if x["masked_frac"] >= floor), "D2_main": sum(1 for x in r3 if d2_main(x)),
        "D2_main_images": len({x["img"] for x in r3 if d2_main(x)}),
        "image_shapes": dict(Counter(str(x["img_shape"]) for x in r3)),
        "masked_frac_range": [min(x["masked_frac"] for x in r3), max(x["masked_frac"] for x in r3)],
        "max_nonblack_px_left": max(x["left_nonblack_px"] for x in r3)}

    # R4: X-ray detection box of a finding as the mask (only where a box belongs to the asked organ: cardiomegaly
    # -> heart; a lung finding box covers the lesion, not the lung)
    r4 = []
    for r in fails:
        if r["modality"] != "X-Ray":
            continue
        org = set(r["organs"] or r["organs_zh"])
        det = detection_labels(r["img"])
        boxes = [b for k, b in det if k == "Cardiomegaly"] if org == {"Heart"} else []
        if not boxes:
            continue
        src = load_src(r["img"])
        sel = np.zeros(src.shape[:2], bool)
        for x, y, w, h in boxes:
            sel[int(y):int(y + h), int(x):int(x + w)] = True
        masked, n, frac = masked_from_sel(src, sel)
        rr = dict(r, masked_px=n, masked_frac=frac, option="R4_xray_detection_box", organs=sorted(org))
        r4.append(rr)
        renders.append((rr, src, masked, sel))
    xr_items = [r for r in fails if r["modality"] == "X-Ray"]
    counts["R4_xray_detection_box"] = {
        "rule_change": "a rectangle (the drawn detection box of a finding) instead of an organ segmentation",
        "xray_failures": len(xr_items),
        "xray_failures_D2_main_if_built": sum(1 for r in xr_items if d2_main(r)),
        "xray_failures_by_organ": dict(Counter(json.dumps(r["organs"] or r["organs_zh"]) for r in xr_items)),
        "heart_items_with_cardiomegaly_box": len(r4), "D2_main": sum(1 for x in r4 if d2_main(x)),
        "D2_main_images": len({x["img"] for x in r4 if d2_main(x)}),
        "note": "lung questions have no lung box (only finding boxes such as Nodule or Effusion, which cover the "
                "lesion: masking it makes the lung look healthy, so the answer changes instead of disappearing)"}

    # ---- does the black mask hide anything? share of mask pixels already dark (grey < 40) in the original: an
    # air-filled organ (trachea, larynx) is black already, so zeroing it changes almost nothing
    def dark_stats(src, sel):
        g = src.astype(np.int32).mean(axis=2)[sel]
        return float((g < 40).mean()), float(g.mean())

    opts_en = {r["item_id"]: json.loads(r["texts"])["en"]["options"] for _, r in ans.iterrows()}
    frozen_dark = []
    for r in recs:
        if r["outcome"] == "masked":
            ds, mg = dark_stats(load_src(r["img"]), r["_sel"])
            frozen_dark.append({"item_id": r["item_id"], "organs": r["organs"], "dark_share": round(ds, 3),
                                "mean_grey": round(mg, 1), "D2_main": d2_main(r)})
    counts["frozen_38_dark_share_under_mask"] = {
        "max": max(x["dark_share"] for x in frozen_dark),
        "items_with_dark_share_over_0.5": [x for x in frozen_dark if x["dark_share"] > 0.5]}

    # ---- preview CSV, masked previews, renders
    for rr, src, masked, sel in renders:
        opt = rr["option"]
        Image.fromarray(masked).save(PREV / f"{rr['item_id']}__{opt}.png")
        vis = VIS / f"{rr['item_id']}__{opt}.png"
        render(rr, src, masked, sel, opt, vis)
        ds, mg = dark_stats(src, sel)
        prev_rows.append({
            "item_id": rr["item_id"], "twin_id": rr["twin_id"], "img": rr["img"], "modality": rr["modality"],
            "option": opt, "same_rules": False, "frozen_reason": rr["reason"], "organs": json.dumps(rr["organs"]),
            "question_en": rr["question_en"], "question_zh": rr["question_zh"], "gold_en": rr["gold_en"],
            "gold_zh": rr["gold_zh"], "content_type": rr["content_type"], "item_type": rr["item_type"],
            "masked_px": rr["masked_px"], "masked_frac": round(rr["masked_frac"], 6),
            "silhouette_cue": rr["silhouette_cue"], "twin_in_main_set": rr["twin_in_main_set"],
            "D2_main_set": d2_main(rr), "image_already_in_H3_main_set": rr["img"] in existing_main_imgs,
            "orig_dark_share_under_mask": round(ds, 3), "orig_mean_grey_under_mask": round(mg, 1),
            "mask_hides_content": ds <= 0.5, "options_en": json.dumps(opts_en[rr["twin_id"]]),
            "visual_check_png": str(vis.relative_to(PROJECT)).replace("\\", "/")})
    prev = pd.DataFrame(prev_rows)
    prev.to_csv(OUT / "h3x_items_preview.csv", index=False, encoding="utf-8")

    # ---- totals per scenario (20 frozen main-set items on 15 images + the new D2 main-set items)
    def scen(rows):
        m = [x for x in rows if d2_main(x)]
        imgs = {x["img"] for x in m}
        by = Counter((x["modality"], json.dumps(x["organs"])) for x in m)
        return {"new_masked": len(rows), "new_D2_main": len(m), "new_D2_main_images": len(imgs),
                "new_images_not_in_frozen_main": len(imgs - existing_main_imgs),
                "total_main_n_U": 20 + len(m), "total_main_J_U": len(existing_main_imgs | imgs),
                "new_D2_main_by_modality_organs": {f"{k[0]} {k[1]}": v for k, v in by.items()}}
    r1_any = [x for x in r1 if x["masked_frac"] > 0]
    hides = dict(zip(prev["item_id"] + prev["option"], prev["mask_hides_content"]))
    r1_valid = [x for x in r1 if hides[x["item_id"] + x["option"]]]
    counts["scenarios"] = {
        "S0_same_rules": {"new_masked": 0, "new_D2_main": 0, "total_main_n_U": 20, "total_main_J_U": 15},
        "S1_R1_t0.002": scen([x for x in r1 if x["masked_frac"] >= 0.002]),
        "S1_R1_t0.001": scen([x for x in r1 if x["masked_frac"] >= 0.001]),
        "S1_R1_any": scen(r1_any),
        "S1v_R1_any_mask_hides_content": scen(r1_valid),
        "S2_R2": scen(r2),
        "S3_R3_brain": scen(r3),
        "S4_R4_xray_box": scen(r4),
        "S5_R1any_R3": scen(r1_any + r3),
        "S5v_R1valid_R3": scen(r1_valid + r3),
        "S6_R1any_R2_R3_R4": scen(r1_any + r2 + r3 + r4),
    }
    counts["preview_rows"] = len(prev)
    counts["visual_check_pngs"] = len(renders)
    (OUT / "h3x_counts.json").write_text(json.dumps(counts, ensure_ascii=False, indent=1, default=str),
                                         encoding="utf-8")
    print(json.dumps({k: counts[k] for k in ("diagnosis", "R1_lower_min_masked_frac", "R2_mask_present_organs_only",
                                             "R3_brain_mask_from_intensity", "R4_xray_detection_box", "scenarios")},
                     ensure_ascii=False, indent=1, default=str))
    print("synonym scan:", {k: v for k, v in counts["synonym_scan"].items() if k != "hits"})
    for h in counts["synonym_scan"]["hits"]:
        print("  hit", h["item_id"], h["organ"], h["en_hits"], h["zh_hits"], "presence", h["presence"], "|",
              h["question_en"], "|", h["question_zh"])
    print("all SLAKE masks:", counts["all_slake_masks"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
