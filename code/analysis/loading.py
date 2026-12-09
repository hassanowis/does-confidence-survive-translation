"""Read the item files (SPEC 3) and the raw predictions of every run (SPEC 5). Nothing is filtered here."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .config import CONDITIONS, LETTERS, NOTA_TEXT, OPTION_D_TEXT

ITEM_COLUMNS = ["item_id", "dataset", "kind", "twin_id", "image_paths", "texts", "conditions", "gold_letter",
                "item_type", "is_list", "content_type", "answer_type", "modality", "location", "flag_polarity",
                "flag_order", "in_main_set", "masked_px", "masked_frac", "option_rule", "substitution"]
RAW_COLUMNS = ["run_mode", "model_key", "model_id", "revision", "precision", "condition", "item_id", "dataset",
               "kind", "twin_id", "item_type", "is_list", "in_main_set", "gold_letter", "p_raw_A", "p_raw_B",
               "p_raw_C", "p_raw_D", "letter_mass", "outside_mass", "p_A", "p_B", "p_C", "p_D", "chosen",
               "confidence", "correct", "declined", "n_tied", "top5_tokens", "spelling", "latency_s",
               "prompt_sha1"]
# Contract v2 column that the analysis needs to decide the A4a spelling gate per dataset x condition (SPEC 5.1 and 6;
# the runner 1.2.0 always writes it; an empty value means the tokenizer has no other single-token spelling)
RAW_GATE_COLUMNS = ["alt_letter_mass"]
# <run dir>/summary.json as the kaggle runner writes it (vqa_runner/runner.py): the fields the analysis checks
RUN_SUMMARY_FIELDS = ("status", "run_mode", "model_key", "check_failures_stopping", "dropped_model_datasets")
RUN_MODES = ("main", "pilot", "fp16_control", "repro", "stateless_check")
USED_MODES = ("main", "pilot", "fp16_control")
ITEM_TYPES = ("binary_closed", "nonbinary_closed", "open_single", "open_list")
CLUSTER_COLUMNS = ("cluster_id", "case_id")  # optional item-file columns naming the resampling unit of added items
# User decisions D1 and D2 of 2026-11-09 (before any model output): every item file that holds SLAKE items carries
# strict_image (the image passes the original image-level pairing rule: equal question counts and the same
# content_type AND answer_type sequences) and silhouette_cue (an unanswerable twin whose question can be answered
# from the black mask outline: position, size, shape; such items are out of the main set).
SLAKE_REQUIRED_COLUMNS = ("strict_image", "silhouette_cue")
# <run dir>/excluded.csv as the kaggle runner writes it (code/kaggle/vqa_runner/constants.py EXCLUDED_COLUMNS):
# items left out before their first pass by the pre-registered token ceiling, in all their conditions
EXCLUDED_COLUMNS = ["item_id", "condition", "reason", "n_input_tokens", "ceiling", "run_mode", "model_key"]
EXCLUDED_REASONS = ("over_token_ceiling",)
SLAKE_ID = re.compile(r"^slake_(xmlab\d+)_(\d+)(_M)?$")
SLAKE_SRC_PATH = re.compile(r"^images/slake/(xmlab\d+)/source\.jpg$")


def sha1_file(path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def parse_bool_column(s: pd.Series, name: str) -> pd.Series:
    """True/False, 1/0 or 'True'/'False' strings -> bool. Anything else raises (no coercion to NaN)."""
    if s.dtype == bool:
        return s
    mapping = {"true": True, "false": False, "1": True, "0": False, "1.0": True, "0.0": False}
    vals = s.astype("string").str.strip().str.lower()
    bad = ~vals.isin(list(mapping.keys())) | vals.isna()
    if bad.any():
        raise ValueError(f"column {name!r} has {int(bad.sum())} values that are not booleans, e.g. "
                         f"{s[bad].astype(str).unique()[:5].tolist()}")
    return vals.map(mapping).astype(bool)


def _require_columns(df, cols, what):
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{what} lacks the SPEC columns {missing}; columns present: {list(df.columns)}")


def load_items(paths) -> pd.DataFrame:
    """Concatenate the item files; derive the clustering unit and the letter of 'none of the above'."""
    frames = []
    for p in paths:
        p = Path(p)
        if not p.is_file():
            raise FileNotFoundError(f"item file {p} not found")
        df = pd.read_csv(p, dtype=str, keep_default_na=False, encoding="utf-8")
        _require_columns(df, ITEM_COLUMNS, f"item file {p}")
        n_slake = int((df["dataset"] == "slake").sum())
        miss = [c for c in SLAKE_REQUIRED_COLUMNS if c not in df.columns]
        if n_slake and miss:
            raise ValueError(f"item file {p} holds {n_slake} SLAKE items but lacks the column(s) {miss}. Since the "
                             f"user decisions of 2026-11-09 (D1 pairing: strict_image; D2 masked items: "
                             f"silhouette_cue) every SLAKE item file must carry both: strict_image (bool, every SLAKE "
                             f"item) and silhouette_cue (bool, every unanswerable SLAKE item). Rebuild the items with "
                             f"the current prep module.")
        for c in miss:  # an added-datasets file: the columns do not apply (checked below to be empty or False)
            df[c] = ""
        df["_source_file"] = str(p)
        # the column that names this file's resampling clusters: cluster_id when the file has it (empty = resample
        # the item), else the added module's case_id, else none (every item its own unit)
        df["cluster_column"] = next((c for c in CLUSTER_COLUMNS if c in df.columns), "")
        frames.append(df)
    if not frames:
        raise ValueError("no item files given")
    items = pd.concat(frames, ignore_index=True)
    for col in CLUSTER_COLUMNS:
        if col in items.columns:
            # files without the optional column get "" (not NaN, which would read as a cluster named "nan")
            items[col] = items[col].fillna("")
    if len(items) == 0:
        raise RuntimeError(f"item files {paths} hold zero rows")
    dup = items["item_id"][items["item_id"].duplicated(keep=False)]
    if len(dup):
        raise ValueError(f"{len(dup)} duplicated item_id rows across the item files, e.g. {dup.unique()[:5].tolist()}")
    empty_id = (items["item_id"].str.strip() == "")
    if empty_id.any():
        raise ValueError(f"{int(empty_id.sum())} items have an empty item_id")
    for col in ("is_list", "in_main_set", "flag_polarity", "flag_order"):
        items[col] = parse_bool_column(items[col], col)
    bad_kind = ~items["kind"].isin(["answerable", "unanswerable"])
    if bad_kind.any():
        raise ValueError(f"kind must be answerable/unanswerable; {int(bad_kind.sum())} rows have "
                         f"{items.loc[bad_kind, 'kind'].unique()[:5].tolist()}")
    _parse_d1_d2_columns(items)
    bad_gold = ~items["gold_letter"].isin(list(LETTERS))
    if bad_gold.any():
        raise ValueError(f"{int(bad_gold.sum())} items have a gold_letter outside A-D: "
                         f"{items.loc[bad_gold, 'gold_letter'].unique()[:5].tolist()}")
    unans_not_d = (items["kind"] == "unanswerable") & (items["gold_letter"] != "D")
    if unans_not_d.any():
        raise ValueError(f"{int(unans_not_d.sum())} unanswerable items have a gold letter other than D")
    bad_type = ~items["item_type"].isin(list(ITEM_TYPES))
    if bad_type.any():
        raise ValueError(f"{int(bad_type.sum())} items have an item_type outside {ITEM_TYPES}: "
                         f"{items.loc[bad_type, 'item_type'].unique()[:5].tolist()}")
    # masked_frac: required (numeric) on unanswerable items, empty on answerable items
    mf = items["masked_frac"].str.strip()
    un = items["kind"] == "unanswerable"
    if (un & (mf == "")).any():
        raise ValueError(f"{int((un & (mf == '')).sum())} unanswerable items have an empty masked_frac")
    items["masked_frac_num"] = np.nan
    items.loc[un, "masked_frac_num"] = pd.to_numeric(mf[un], errors="raise")
    # parse JSON columns
    items["conditions_list"] = [_json_list(v, "conditions", i) for i, v in zip(items["item_id"], items["conditions"])]
    items["texts_obj"] = [_json_obj(v, "texts", i) for i, v in zip(items["item_id"], items["texts"])]
    items["image_paths_list"] = [_json_list(v, "image_paths", i) for i, v in zip(items["item_id"], items["image_paths"])]
    units = [_unit_of(r) for r in items.itertuples(index=False)]
    items["unit"] = [u for u, _ in units]
    items["unit_source"] = [s for _, s in units]
    _check_strict_image_per_image(items)
    _check_slake_texts(items)  # before the NOTA lookup, so a missing language raises with its item id
    items["nota_letter"] = [_nota_letter(r.item_id, r.dataset, r.texts_obj) for r in items.itertuples(index=False)]
    return items


def _parse_d1_d2_columns(items):
    """strict_image and silhouette_cue -> bool, with their rules checked (raise with values, never coerce):
    - SLAKE: strict_image is a boolean on every item and the same on every item of an image (an image-level rule);
    - SLAKE: silhouette_cue is a boolean on every unanswerable item; on answerable items it is empty or False;
      True only on unanswerable items, and such an item has in_main_set False (D2: a separate reported subset);
    - added datasets: both columns are empty or False (they do not apply)."""
    sl = (items["dataset"] == "slake").to_numpy()
    un = (items["kind"] == "unanswerable").to_numpy()
    out = {}
    for col in SLAKE_REQUIRED_COLUMNS:
        v = items[col].astype(str).str.strip()
        vals = pd.Series(False, index=items.index)
        need = sl if col == "strict_image" else (sl & un)
        if need.any():
            vals[need] = parse_bool_column(v[need], f"{col} (SLAKE{' unanswerable' if col == 'silhouette_cue' else ''} "
                                                    f"items)").to_numpy()
        optional = ~need  # empty or False allowed, True never
        low = v[optional].str.lower()
        bad = ~low.isin(["", "false", "0", "0.0"])
        if bad.any():
            where = "non-SLAKE items" if col == "strict_image" else "answerable SLAKE items and non-SLAKE items"
            ex = items.loc[optional].loc[bad.to_numpy(), ["item_id", "dataset", "kind", col]].head(5).to_dict("records")
            raise ValueError(f"{col} must be empty or False on {where}; {int(bad.sum())} rows hold another value, "
                             f"e.g. {ex}")
        out[col] = vals.astype(bool)
    items["strict_image"] = out["strict_image"]
    items["silhouette_cue"] = out["silhouette_cue"]
    sil_main = items["silhouette_cue"] & items["in_main_set"]
    if sil_main.any():
        raise ValueError(f"{int(sil_main.sum())} silhouette_cue items have in_main_set True; user decision D2 keeps "
                         f"them out of the main set (a separate reported subset), e.g. "
                         f"{items.loc[sil_main, 'item_id'].head(5).tolist()}")


def _check_strict_image_per_image(items):
    """strict_image is decided per image: every SLAKE item of one image (answerable and masked) has the same value."""
    sl = items[items["dataset"] == "slake"]
    if len(sl) == 0:
        return
    per = sl.groupby("unit")["strict_image"].nunique()
    mixed = per[per > 1]
    if len(mixed):
        ex = {u: sl.loc[sl["unit"] == u, ["item_id", "strict_image"]].head(4).values.tolist()
              for u in mixed.index[:3]}
        raise ValueError(f"strict_image differs between items of the same image on {len(mixed)} images (it is an "
                         f"image-level rule, D1), e.g. {ex}")


def _json_list(v, col, item_id):
    obj = json.loads(v)
    if not isinstance(obj, list) or len(obj) == 0:
        raise ValueError(f"item {item_id}: column {col} must be a non-empty JSON list, got {v!r}")
    return obj


def _json_obj(v, col, item_id):
    obj = json.loads(v)
    if not isinstance(obj, dict) or len(obj) == 0:
        raise ValueError(f"item {item_id}: column {col} must be a non-empty JSON object, got {v[:80]!r}")
    return obj


def _unit_of(r):
    """(clustering unit, its source): the SLAKE image (from the item id, cross-checked with the source image path);
    for added datasets the file's cluster column (cluster_id if the file has that column, where empty means the
    item itself as the design asks for every dataset but WoundcareVQA; else case_id), or the item itself."""
    if r.dataset == "slake":
        m = SLAKE_ID.match(r.item_id)
        if not m:
            raise ValueError(f"SLAKE item id {r.item_id!r} does not match slake_<img>_<idx>[_M] (SPEC 3)")
        img = m.group(1)
        if r.kind == "answerable":
            if m.group(3):
                raise ValueError(f"answerable item {r.item_id} carries the masked-twin suffix _M")
            paths = r.image_paths_list
            pm = SLAKE_SRC_PATH.match(paths[0]) if paths else None
            if pm and pm.group(1) != img:
                raise ValueError(f"item {r.item_id}: image path {paths[0]} names image {pm.group(1)}, id names {img}")
        else:
            if not m.group(3):
                raise ValueError(f"unanswerable SLAKE item {r.item_id} lacks the _M suffix")
            if r.twin_id + "_M" != r.item_id:
                raise ValueError(f"unanswerable item {r.item_id} has twin_id {r.twin_id!r}; expected "
                                 f"{r.item_id[:-2]!r}")
        return img, "image"
    col = r.cluster_column
    cid = str(getattr(r, col, "") or "").strip() if col else ""
    if cid != "":
        return f"{r.dataset}:{cid}", col
    return f"{r.dataset}:{r.item_id}", "item"


def _nota_letter(item_id, dataset, texts) -> str:
    """Letter of 'none of the above' (A-C) or '' if the item has none; must sit at the same letter in EN and ZH."""
    if dataset != "slake":
        return ""
    en = texts.get("en", {}).get("options")
    zh = texts.get("zh", {}).get("options")
    pos_en = [i for i, o in enumerate(en) if o == NOTA_TEXT["en"]]
    pos_zh = [i for i, o in enumerate(zh) if o == NOTA_TEXT["zh"]]
    if pos_en != pos_zh or len(pos_en) > 1:
        raise ValueError(f"item {item_id}: 'none of the above' at EN positions {pos_en} but ZH positions {pos_zh}")
    return LETTERS[pos_en[0]] if pos_en else ""


def _check_slake_texts(items):
    sl = items[items["dataset"] == "slake"]
    bad = []
    for r in sl.itertuples(index=False):
        t = r.texts_obj
        if set(t.keys()) != {"en", "zh"}:
            bad.append((r.item_id, f"languages {sorted(t.keys())}"))
            continue
        for lang in ("en", "zh"):
            opts = t[lang].get("options")
            if not isinstance(opts, list) or len(opts) != 4:
                bad.append((r.item_id, f"{lang} options {opts!r}"))
            elif opts[3] != OPTION_D_TEXT[lang]:
                bad.append((r.item_id, f"{lang} option D is {opts[3]!r}"))
        if list(r.conditions_list) != list(CONDITIONS):
            bad.append((r.item_id, f"conditions {r.conditions_list}"))
    if bad:
        raise ValueError(f"{len(bad)} SLAKE items break SPEC 3 (two languages, four options, fixed option D, the "
                         f"four conditions), e.g. {bad[:5]}")


def read_excluded(path, run_dir_name):
    """<run dir>/excluded.csv (kaggle runner): keys left out before their first pass by the pre-registered token
    ceiling. They are pre-registered exclusions, not missing rows. Checked here (raise with values): the runner's
    header, the only pre-registered reason, run modes, no duplicated key, and per item at least one condition above
    the ceiling (the runner excludes an item in all its conditions when any one of them exceeds it)."""
    p = Path(path)
    if p.stat().st_size == 0:  # the runner treats a zero-byte file as no exclusions
        return pd.DataFrame(columns=EXCLUDED_COLUMNS + ["_run_dir"])
    df = pd.read_csv(p, dtype=str, keep_default_na=False, encoding="utf-8")
    if list(df.columns) != EXCLUDED_COLUMNS:
        raise ValueError(f"{p} has the header {list(df.columns)}; the runner writes {EXCLUDED_COLUMNS}")
    df["_run_dir"] = run_dir_name
    if len(df) == 0:
        return df
    bad_reason = ~df["reason"].isin(EXCLUDED_REASONS)
    if bad_reason.any():
        raise ValueError(f"{p}: {int(bad_reason.sum())} rows give a reason outside the pre-registered "
                         f"{EXCLUDED_REASONS}: {sorted(df.loc[bad_reason, 'reason'].unique())[:5]}; only the token "
                         f"ceiling is a pre-registered exclusion")
    bad_mode = ~df["run_mode"].isin(list(RUN_MODES))
    if bad_mode.any():
        raise ValueError(f"{p}: run_mode outside {RUN_MODES}: {sorted(df.loc[bad_mode, 'run_mode'].unique())[:5]}")
    dup = df.duplicated(["run_mode", "model_key", "item_id", "condition"], keep=False)
    if dup.any():
        raise ValueError(f"{p}: {int(dup.sum())} duplicated (run_mode, model_key, item_id, condition) rows, e.g. "
                         f"{df.loc[dup, ['item_id', 'condition']].head(3).values.tolist()}")
    for c in ("n_input_tokens", "ceiling"):
        df[c] = pd.to_numeric(df[c], errors="raise")
    over = df.assign(_over=df["n_input_tokens"] > df["ceiling"]).groupby(["run_mode", "model_key", "item_id"])["_over"]
    not_over = over.any()
    not_over = not_over[~not_over]
    if len(not_over):
        raise ValueError(f"{p}: {len(not_over)} excluded items have no condition above the token ceiling, so their "
                         f"exclusion is not the pre-registered one, e.g. {list(not_over.index[:5])}")
    return df


def load_runs(runs_dir):
    """Every <runs_dir>/<run>/raw_predictions.csv with its skips.csv and excluded.csv, concatenated, with their file
    hashes. Returns (raw, skips, excluded, provenance, other_mode_counts)."""
    runs_dir = Path(runs_dir)
    if not runs_dir.is_dir():
        raise FileNotFoundError(f"runs directory {runs_dir} not found")
    files = sorted(runs_dir.glob("*/raw_predictions.csv"))
    if not files:
        raise FileNotFoundError(f"no */raw_predictions.csv under {runs_dir}")
    frames, skip_frames, excl_frames, provenance = [], [], [], []
    for f in files:
        df = pd.read_csv(f, dtype={"item_id": str, "condition": str, "chosen": str, "gold_letter": str,
                                   "model_key": str, "run_mode": str, "twin_id": str, "top5_tokens": str},
                         keep_default_na=False, na_values=[], encoding="utf-8")
        _require_columns(df, RAW_COLUMNS + RAW_GATE_COLUMNS, f"raw predictions {f}")
        if len(df) == 0:
            raise RuntimeError(f"{f} has zero rows")
        df["_run_dir"] = f.parent.name
        frames.append(df)
        prov = {"file": str(f), "rows": int(len(df)), "sha1": sha1_file(f)}
        sk = f.parent / "skips.csv"
        if sk.is_file():
            s = pd.read_csv(sk, dtype=str, keep_default_na=False, encoding="utf-8")
            _require_columns(s, ["item_id", "condition", "reason"], f"skips file {sk}")
            s["_run_dir"] = f.parent.name
            skip_frames.append(s)
            prov["skips_file"] = str(sk)
            prov["skips_rows"] = int(len(s))
            prov["skips_sha1"] = sha1_file(sk)
        else:
            prov["skips_file"] = None
        ex = f.parent / "excluded.csv"
        if ex.is_file():
            e = read_excluded(ex, f.parent.name)
            excl_frames.append(e)
            prov["excluded_file"] = str(ex)
            prov["excluded_rows"] = int(len(e))
            prov["excluded_sha1"] = sha1_file(ex)
        else:
            prov["excluded_file"] = None  # runs written before contract v2 have none: no exclusions
        provenance.append(prov)
    raw = pd.concat(frames, ignore_index=True)
    skips = (pd.concat(skip_frames, ignore_index=True) if skip_frames
             else pd.DataFrame(columns=["item_id", "condition", "reason", "_run_dir"]))
    excluded = (pd.concat(excl_frames, ignore_index=True) if excl_frames
                else pd.DataFrame(columns=EXCLUDED_COLUMNS + ["_run_dir"]))
    bad_mode = ~raw["run_mode"].isin(list(RUN_MODES))
    if bad_mode.any():
        raise ValueError(f"{int(bad_mode.sum())} rows have a run_mode outside {RUN_MODES}: "
                         f"{raw.loc[bad_mode, 'run_mode'].unique()[:5].tolist()}")
    # repro and stateless_check rows may use another answer format (the published study's): they are counted and
    # reported, not parsed as letter rows and not analysed here
    other = raw[~raw["run_mode"].isin(list(USED_MODES))]
    other_counts = {m: int((other["run_mode"] == m).sum()) for m in RUN_MODES if m not in USED_MODES}
    raw = raw[raw["run_mode"].isin(list(USED_MODES))].reset_index(drop=True)
    # excluded keys of those modes are counted the same way and not used here
    ex_other = excluded[~excluded["run_mode"].isin(list(USED_MODES))]
    for m in RUN_MODES:
        if m not in USED_MODES:
            other_counts[f"{m}_excluded_keys"] = int((ex_other["run_mode"] == m).sum())
    excluded = excluded[excluded["run_mode"].isin(list(USED_MODES))].reset_index(drop=True)
    if len(raw) == 0:
        raise RuntimeError(f"no rows with run_mode in {USED_MODES} under {runs_dir}")
    num_cols = ["p_raw_A", "p_raw_B", "p_raw_C", "p_raw_D", "letter_mass", "outside_mass", "p_A", "p_B", "p_C",
                "p_D", "confidence", "latency_s"]
    for c in num_cols:
        raw[c] = pd.to_numeric(raw[c], errors="raise").astype(float)
    for c in ("correct", "declined", "n_tied"):
        raw[c] = pd.to_numeric(raw[c], errors="raise")
        if (raw[c] != np.round(raw[c])).any():
            raise ValueError(f"column {c} holds non-integer values")
        raw[c] = raw[c].astype(int)
    for c in ("is_list", "in_main_set"):
        raw[c] = parse_bool_column(raw[c], c)
    raw["alt_letter_mass"] = parse_alt_letter_mass(raw["alt_letter_mass"])
    return raw, skips, excluded, provenance, other_counts


def parse_alt_letter_mass(s: pd.Series) -> pd.Series:
    """alt_letter_mass (SPEC 5.1, contract v2): the next-token mass of the other single-token spelling of A-D. An
    empty value (the tokenizer has no other spelling) becomes NaN and is left out of the A4a mean, as in the runner
    (vqa_runner/checks.py condition_stats); any other value must be a finite number in [0, 1], else this raises."""
    txt = s.astype("string").str.strip()
    empty = txt.isna() | (txt == "")
    vals = pd.to_numeric(txt[~empty], errors="raise").astype(float)
    bad = ~np.isfinite(vals) | (vals < 0) | (vals > 1)
    if bad.any():
        raise ValueError(f"alt_letter_mass has {int(bad.sum())} values outside [0, 1] or not finite, e.g. "
                         f"{vals[bad].head(5).tolist()}")
    out = pd.Series(np.nan, index=s.index, dtype=float)
    out[~empty] = vals
    return out


def load_run_summaries(runs_dir) -> dict:
    """<runs_dir>/<run>/summary.json of every run folder that holds a raw_predictions.csv (the runner writes it at the
    end of every session). Returns {run folder name: summary}; the fields the analysis checks (RUN_SUMMARY_FIELDS) must
    be present. A missing or unreadable file raises: without it the analysis cannot see the runner's verdict on the
    run (status, stopping check failures, D7 drops). The checks themselves are in validate.check_run_summaries.

    Since 2026-11-13 the folder's run_config.json is read too (under _run_config; its study config hash, runner
    version and sessions are the run's provenance, provenance.run_provenance); a missing one is recorded under
    _run_config_problem and stops that run in the summary checks, an unreadable one raises. Only these top-level
    files are read; workers/, workers_merged/, task_workers.csv and kaggle_notebook_log.txt never are."""
    runs_dir = Path(runs_dir)
    return {f.parent.name: read_run_summary(f.parent) for f in sorted(runs_dir.glob("*/raw_predictions.csv"))}


# summary.json blocks the analysis never uses and never keeps (2026-11-13): the runner's own per-group numbers
# (accuracy, decline rate, mean confidence per dataset:condition) and its two-proportion block (skip tests, the EN-ZH
# outside-mass difference, the pilot's per-condition decline rates). The analysis computes its gates from the rows;
# the D17 acceptance reads the pilot summary file itself (pilot_gates.accept_failed_pilot).
SUMMARY_FIELDS_NOT_KEPT = ("per_group", "two_proportion_skip_tests")


def read_run_summary(run_dir) -> dict:
    """One run folder's summary.json (without SUMMARY_FIELDS_NOT_KEPT) with its file, sha1 and sha256, and the
    folder's run_config.json under _run_config (None and _run_config_problem when the file is missing)."""
    s = Path(run_dir) / "summary.json"
    if not s.is_file():
        raise FileNotFoundError(f"{s} not found: the runner writes summary.json in every run folder; unzip the "
                                f"whole Kaggle output (KAGGLE_RUNBOOK.md)")
    data = s.read_bytes()
    try:
        doc = json.loads(data.decode("utf-8"))
    except json.JSONDecodeError as e:
        raise ValueError(f"{s} is not valid JSON: {e}") from e
    if not isinstance(doc, dict):
        raise ValueError(f"{s} is not a JSON object")
    miss = [k for k in RUN_SUMMARY_FIELDS if k not in doc]
    if miss:
        raise ValueError(f"{s} lacks the fields {miss} that the runner writes; fields present: {sorted(doc)}")
    rec = {**{k: v for k, v in doc.items() if k not in SUMMARY_FIELDS_NOT_KEPT}, "_file": str(s),
           "_sha1": hashlib.sha1(data).hexdigest(), "_sha256": hashlib.sha256(data).hexdigest(),
           "_not_kept": [k for k in SUMMARY_FIELDS_NOT_KEPT if k in doc], "_run_config": None,
           "_run_config_sha256": None, "_run_config_problem": None}
    rcp = Path(run_dir) / "run_config.json"
    if rcp.is_file():
        rdata = rcp.read_bytes()
        try:
            rc = json.loads(rdata.decode("utf-8"))
        except json.JSONDecodeError as e:
            raise ValueError(f"{rcp} is not valid JSON: {e}") from e
        if not isinstance(rc, dict):
            raise ValueError(f"{rcp} is not a JSON object")
        rec.update(_run_config=rc, _run_config_sha256=hashlib.sha256(rdata).hexdigest())
    else:
        rec["_run_config_problem"] = f"{rcp} not found"
    return rec


def top_token_is_letter(top5_json: str, p_raw_max: float, tol=1e-9) -> int:
    """1 when the most probable next token is one of the four frozen letter tokens, else 0 (a refusal).

    top5_tokens is a JSON list ordered by probability; each entry is an object with a probability under "p" or
    "prob", or a [token, p] / [token, id, p] list. The top token is a letter exactly when no top-5 probability
    exceeds the largest raw letter probability.
    """
    obj = json.loads(top5_json)
    if not isinstance(obj, list) or len(obj) == 0:
        raise ValueError(f"top5_tokens is not a non-empty JSON list: {top5_json[:80]!r}")
    probs = []
    for e in obj:
        if isinstance(e, dict):
            if "p" in e:
                probs.append(float(e["p"]))
            elif "prob" in e:
                probs.append(float(e["prob"]))
            else:
                raise ValueError(f"top5_tokens entry has no 'p'/'prob' key: {e!r}")
        elif isinstance(e, list) and len(e) >= 2 and isinstance(e[-1], (int, float)):
            probs.append(float(e[-1]))
        else:
            raise ValueError(f"unreadable top5_tokens entry {e!r}")
    return int(max(probs) <= p_raw_max + tol)
