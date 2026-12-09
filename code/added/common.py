"""Shared helpers for the added-dataset converters (SPEC.md section 3 item-file contract).

No try/except anywhere in this module: every check raises RuntimeError/ValueError with the actual values
(AGENT_BRIEF A9). Rows that a converter does not turn into items are returned as exclusion records with a reason,
never dropped silently.
"""
import hashlib
import io
import json
import random
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
LETTERS = ["A", "B", "C", "D"]

# SPEC.md section 3, in this order; extra columns follow.
SPEC_COLUMNS = [
    "item_id", "dataset", "kind", "twin_id", "image_paths", "texts", "conditions", "gold_letter",
    "item_type", "is_list", "content_type", "answer_type", "modality", "location", "flag_polarity",
    "flag_order", "in_main_set", "masked_px", "masked_frac", "option_rule", "substitution",
]
EXTRA_COLUMNS = [
    "subset",                # dataset-specific labelled subset (see README)
    "languages",             # JSON list of language codes, first = English
    "language_pair",         # e.g. "en-pt"; DermaVQA "en-zh-es"
    "case_id",               # source case (WoundcareVQA: the encounter; others: the item itself)
    "cluster_id",            # bootstrap unit the analysis reads: WoundcareVQA encounter (= case_id); empty elsewhere
    "source_split",          # split in the source release
    "source_format",         # native_mc4 | constructed_from_free_text | constructed_from_label_set
    "text_source",           # JSON object lang -> who wrote the item text in that language
    "image_paths_by_lang",   # JSON object lang -> image list (differs from image_paths only for 34 JMMMU items)
    "same_image_all_langs",  # True unless the languages use different image files
    "n_images",
    "flag_duplicate_options",  # always False: items with two identical option strings are excluded (validate_rows)
    "gold_ref",              # what the gold option is in the source (label code, response index, letter)
    "source_ref",            # file and row of the source record
]
ALL_COLUMNS = SPEC_COLUMNS + EXTRA_COLUMNS

DATASETS = ["worldmedqa_v", "jmmmu", "dermavqa", "woundcarevqa"]
LANG_TO_CODE = {"en": "EN", "pt": "PT", "he": "HE", "ja": "JA", "es": "ES", "zh": "ZH"}

MAGIC = [
    (b"\x89PNG\r\n\x1a\n", "png"),
    (b"\xff\xd8\xff", "jpg"),
    (b"GIF87a", "gif"),
    (b"GIF89a", "gif"),
    (b"BM", "bmp"),
]


def project_root():
    return HERE.parent.parent


def load_config(root):
    """Read code/added/added_config.json and cross-check the seed with code/config/study_config.json if present."""
    cfg_path = Path(root) / "code" / "added" / "added_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    for key in ("seed", "worldmedqa_v", "jmmmu", "dermavqa", "woundcarevqa", "expected_table_I"):
        if key not in cfg:
            raise ValueError(f"{cfg_path}: required key {key!r} missing; keys {sorted(cfg)}")
    study = Path(root) / "code" / "config" / "study_config.json"
    if study.exists():
        sc = json.loads(study.read_text(encoding="utf-8"))
        if "seed" not in sc:
            raise ValueError(f"{study} exists but has no 'seed' key; keys {sorted(sc)}")
        if sc["seed"] != cfg["seed"]:
            raise RuntimeError(f"seed mismatch: added_config.json {cfg['seed']} vs study_config.json {sc['seed']}")
        cfg["_seed_checked_against_study_config"] = True
    else:
        cfg["_seed_checked_against_study_config"] = False
    return cfg


def item_rng(seed, item_id):
    """Deterministic per-item generator (str seeds are hashed with SHA-512 by CPython, stable across platforms)."""
    return random.Random(f"{seed}|{item_id}")


def image_ext(data, where):
    for sig, ext in MAGIC:
        if data.startswith(sig):
            return ext
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    raise ValueError(f"{where}: unknown image format, first bytes {data[:12]!r}")


def check_image(data, where):
    """Decode the image fully with Pillow; return (width, height, format). Raises if it cannot be decoded."""
    if len(data) == 0:
        raise ValueError(f"{where}: empty image bytes")
    with Image.open(io.BytesIO(data)) as im:
        im.load()
        return im.width, im.height, im.format


def write_bundle_image(bundle_root, dataset, filename, data):
    """Copy image bytes unchanged to <bundle_root>/images/<dataset>/<filename>; return the bundle-relative path."""
    rel = f"images/{dataset}/{filename}"
    dest = Path(bundle_root) / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        old = dest.read_bytes()
        if old != data:
            raise RuntimeError(f"{dest} already exists with different bytes (sha256 "
                               f"{hashlib.sha256(old).hexdigest()} vs {hashlib.sha256(data).hexdigest()})")
    else:
        dest.write_bytes(data)
    return rel


def clean_text(s, where):
    """Strip leading/trailing whitespace only; content is kept verbatim. Raises on non-strings and empty text."""
    if not isinstance(s, str):
        raise ValueError(f"{where}: expected a string, got {type(s).__name__} {s!r}")
    t = s.strip()
    if t == "":
        raise ValueError(f"{where}: empty text after stripping whitespace (raw {s!r})")
    return t


def _part(s, where):
    if not isinstance(s, str):
        raise ValueError(f"{where}: query part is {type(s).__name__} {s!r}, expected a string")
    return s.strip()


def query_pattern(title, content, where):
    """Which query parts are non-empty: (title present, content present)."""
    return bool(_part(title, f"{where}/title")), bool(_part(content, f"{where}/content"))


def join_query(title, content, where):
    """'{title}\\n{content}' (a newline adds no study-written character in any language); one part alone when the
    other is empty. Converters first check with query_pattern() that every language of an item has the same
    pattern, so that one language never silently lacks a part the others carry."""
    t = _part(title, f"{where}/title")
    c = _part(content, f"{where}/content")
    if t and c:
        return f"{t}\n{c}"
    if t or c:
        return t or c
    raise ValueError(f"{where}: both query title and content are empty")


def conditions_for(languages):
    return [f"{LANG_TO_CODE[l]}_{LANG_TO_CODE[l]}" for l in languages]


def duplicate_option_langs(texts):
    """Languages in which two of the four options are the same string (after stripping outer whitespace)."""
    return [l for l, v in texts.items() if len({o.strip() for o in v["options"]}) < 4]


def make_row(*, item_id, dataset, image_paths_by_lang, texts, languages, gold_letter, item_type, content_type,
             answer_type, modality, location, in_main_set, option_rule, subset, case_id, cluster_id, source_split,
             source_format, text_source, gold_ref, source_ref):
    if languages[0] != "en":
        raise ValueError(f"{item_id}: languages must start with 'en', got {languages}")
    if set(texts) != set(languages):
        raise ValueError(f"{item_id}: texts languages {sorted(texts)} != languages {languages}")
    if set(image_paths_by_lang) != set(languages):
        raise ValueError(f"{item_id}: image languages {sorted(image_paths_by_lang)} != {languages}")
    lists = [tuple(image_paths_by_lang[l]) for l in languages]
    same = len(set(lists)) == 1
    # image_paths holds the English-condition images; for every item except 34 JMMMU items it is the same list
    # for all languages (see image_paths_by_lang and the contract change request in the README).
    image_paths = list(image_paths_by_lang["en"])
    row = {
        "item_id": item_id,
        "dataset": dataset,
        "kind": "answerable",
        "twin_id": "",
        "image_paths": json.dumps(image_paths, ensure_ascii=False),
        "texts": json.dumps({l: texts[l] for l in languages}, ensure_ascii=False),
        "conditions": json.dumps(conditions_for(languages)),
        "gold_letter": gold_letter,
        "item_type": item_type,
        "is_list": False,
        "content_type": content_type,
        "answer_type": answer_type,
        "modality": modality,
        "location": location,
        "flag_polarity": False,
        "flag_order": False,
        "in_main_set": bool(in_main_set),
        "masked_px": "",
        "masked_frac": "",
        "option_rule": option_rule,
        "substitution": "",
        "subset": subset,
        "languages": json.dumps(languages),
        "language_pair": "-".join(languages),
        "case_id": case_id,
        "cluster_id": cluster_id,
        "source_split": source_split,
        "source_format": source_format,
        "text_source": json.dumps(text_source, ensure_ascii=False),
        "image_paths_by_lang": json.dumps({l: list(image_paths_by_lang[l]) for l in languages}, ensure_ascii=False),
        "same_image_all_langs": same,
        "n_images": len(image_paths),
        "flag_duplicate_options": bool(duplicate_option_langs(texts)),
        "gold_ref": gold_ref,
        "source_ref": source_ref,
    }
    return row


def validate_rows(rows, bundle_root):
    """Collect every contract violation over all rows, then raise once with the full list (A9: collect, then raise)."""
    problems = []
    if len(rows) == 0:
        raise RuntimeError("validate_rows: zero rows - a converter produced nothing")
    seen = set()
    for r in rows:
        iid = r["item_id"]
        if iid in seen:
            problems.append(f"{iid}: duplicate item_id")
        seen.add(iid)
        if not iid.startswith(r["dataset"] + "_"):
            problems.append(f"{iid}: item_id does not start with dataset {r['dataset']}_")
        if r["dataset"] not in DATASETS:
            problems.append(f"{iid}: unknown dataset {r['dataset']}")
        if r["gold_letter"] not in LETTERS:
            problems.append(f"{iid}: gold_letter {r['gold_letter']!r} not in A-D")
        texts = json.loads(r["texts"])
        langs = json.loads(r["languages"])
        conds = json.loads(r["conditions"])
        if conds != conditions_for(langs):
            problems.append(f"{iid}: conditions {conds} != matched conditions of {langs}")
        if list(texts) != langs:
            problems.append(f"{iid}: texts keys {list(texts)} != languages {langs}")
        if len(langs) < 2:
            problems.append(f"{iid}: fewer than two languages {langs}")
        for l, v in texts.items():
            if set(v) != {"question", "options"}:
                problems.append(f"{iid}/{l}: text keys {sorted(v)}")
                continue
            if not isinstance(v["question"], str) or not v["question"].strip():
                problems.append(f"{iid}/{l}: empty question")
            if not isinstance(v["options"], list) or len(v["options"]) != 4:
                problems.append(f"{iid}/{l}: options is not a list of four: {v['options']!r}")
                continue
            for k, o in enumerate(v["options"]):
                if not isinstance(o, str) or not o.strip():
                    problems.append(f"{iid}/{l}: option {LETTERS[k]} empty or not a string: {o!r}")
            if len({o.strip() for o in v["options"] if isinstance(o, str)}) < 4:
                problems.append(f"{iid}/{l}: two options are the same string {v['options']!r} (cannot be scored as "
                                f"a four-way letter choice; the converter must exclude the item)")
        if r["flag_duplicate_options"] is not False:
            problems.append(f"{iid}: flag_duplicate_options {r['flag_duplicate_options']!r}, must be False")
        want_cluster = r["case_id"] if r["dataset"] == "woundcarevqa" else ""
        if r["cluster_id"] != want_cluster:
            problems.append(f"{iid}: cluster_id {r['cluster_id']!r}, expected {want_cluster!r} (cluster_rule)")
        if r["dataset"] == "woundcarevqa" and not r["cluster_id"]:
            problems.append(f"{iid}: WoundcareVQA item without cluster_id")
        paths_by_lang = json.loads(r["image_paths_by_lang"])
        if json.loads(r["image_paths"]) != paths_by_lang["en"]:
            problems.append(f"{iid}: image_paths != image_paths_by_lang['en']")
        for l, paths in paths_by_lang.items():
            if len(paths) == 0:
                problems.append(f"{iid}/{l}: no images")
            for p in paths:
                if not p.startswith("images/"):
                    problems.append(f"{iid}/{l}: image path {p} not bundle-relative images/...")
                if not (Path(bundle_root) / p).is_file():
                    problems.append(f"{iid}/{l}: image file missing {p}")
    if problems:
        head = "\n".join(problems[:50])
        raise RuntimeError(f"{len(problems)} contract violation(s) in {len(rows)} rows; first 50:\n{head}")
    return True


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()
