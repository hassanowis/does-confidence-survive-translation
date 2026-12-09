"""Read item files (SPEC.md section 3) and build the list of item x condition tasks for a run mode.

Nothing is filtered silently: every selection a mode makes is counted in the returned report.
"""
from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from .constants import (ITEM_COLUMNS_NEEDED, ITEM_KINDS, ITEM_TYPES, LETTERS, MATCHED_PAIR, OPTION_D_TEXT,
                        PILOT_ITEM_RULES, SLAKE_CONDITIONS)

COND_RE = re.compile(r"^([A-Z]{2})_([A-Z]{2})$")
BOOL_STR = {"true": True, "false": False, "1": True, "0": False}


@dataclass(frozen=True)
class Item:
    item_id: str
    dataset: str
    kind: str
    twin_id: str
    image_paths: tuple
    texts: dict = field(hash=False, compare=False)
    conditions: tuple = ()
    gold_letter: str = ""
    item_type: str = ""
    is_list: bool = False
    in_main_set: bool = True
    source_file: str = ""
    # language -> image list, when an item shows a different image per language (JMMMU's edited Japanese images;
    # column image_paths_by_lang of the added item file). Empty: image_paths serves every language.
    image_paths_by_lang: dict = field(default_factory=dict, hash=False, compare=False)
    # SLAKE column silhouette_cue (D2): True only on masked twins whose question the organ's outline can answer;
    # None when the item file has no such column (added datasets). Reported in the pilot's task report (D14).
    silhouette_cue: bool | None = None


@dataclass(frozen=True)
class Task:
    item: Item
    condition: str

    @property
    def key(self):
        return (self.item.item_id, self.condition)


def condition_langs(condition: str):
    """'EN_ZH' -> ('en', 'zh'): question language, option language."""
    m = COND_RE.match(condition)
    if not m:
        raise ValueError(f"condition {condition!r} is not of the form XX_YY")
    return m.group(1).lower(), m.group(2).lower()


def images_for(item: Item, condition: str) -> tuple:
    """The images sent in a condition: image_paths_by_lang[question language] when the item has that column, else
    image_paths. read_items() guarantees that every condition's question language has an entry."""
    if item.image_paths_by_lang:
        q_lang = condition_langs(condition)[0]
        if q_lang not in item.image_paths_by_lang:
            raise ValueError(f"item {item.item_id}: image_paths_by_lang has {sorted(item.image_paths_by_lang)}, "
                             f"no {q_lang!r} for condition {condition}")
        return tuple(item.image_paths_by_lang[q_lang])
    return item.image_paths


def _parse_bool(value: str, col: str, item_id: str) -> bool:
    v = str(value).strip().lower()
    if v not in BOOL_STR:
        raise ValueError(f"item {item_id}: column {col} = {value!r} is not a boolean")
    return BOOL_STR[v]


def _parse_json(value: str, col: str, item_id: str):
    try:
        return json.loads(value)
    except json.JSONDecodeError as e:
        raise ValueError(f"item {item_id}: column {col} is not valid JSON ({e}): {value[:120]!r}") from e


def read_items(path, bundle_root) -> list:
    """Read one item file; validate every row against SPEC section 3; raise listing every bad row."""
    path = Path(path)
    bundle_root = Path(bundle_root)
    if not path.is_file():
        raise FileNotFoundError(f"item file {path} not found")
    with open(path, encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        header = reader.fieldnames or []
        miss = [c for c in ITEM_COLUMNS_NEEDED if c not in header]
        if miss:
            raise ValueError(f"{path} lacks the SPEC section 3 columns {miss}; header: {header}")
        has_by_lang = "image_paths_by_lang" in header
        has_sil = "silhouette_cue" in header
        rows = list(reader)
    if len(rows) == 0:
        raise RuntimeError(f"{path} has zero item rows")
    items, problems, seen = [], [], set()
    missing_images = []
    for n, r in enumerate(rows, start=2):
        iid = r["item_id"]
        try:
            if not iid:
                raise ValueError(f"line {n}: empty item_id")
            if iid in seen:
                raise ValueError(f"duplicated item_id {iid}")
            seen.add(iid)
            kind = r["kind"]
            if kind not in ITEM_KINDS:
                raise ValueError(f"item {iid}: kind {kind!r} not in {ITEM_KINDS}")
            if r["item_type"] not in ITEM_TYPES:
                raise ValueError(f"item {iid}: item_type {r['item_type']!r} not in {ITEM_TYPES}")
            gold = r["gold_letter"]
            if gold not in LETTERS:
                raise ValueError(f"item {iid}: gold_letter {gold!r} not in {LETTERS}")
            if kind == "unanswerable":
                if gold != "D":
                    raise ValueError(f"item {iid}: unanswerable item with gold {gold!r}, SPEC says D")
                if not r["twin_id"]:
                    raise ValueError(f"item {iid}: unanswerable item without twin_id")
            imgs = _parse_json(r["image_paths"], "image_paths", iid)
            if not (isinstance(imgs, list) and len(imgs) >= 1 and all(isinstance(p, str) and p for p in imgs)):
                raise ValueError(f"item {iid}: image_paths must be a non-empty JSON list of strings: {imgs!r}")
            for p in imgs:
                if p.startswith("/") or ".." in Path(p).parts:
                    raise ValueError(f"item {iid}: image path {p!r} is not relative to the bundle root")
                if not (bundle_root / p).is_file():
                    missing_images.append((iid, p))
            texts = _parse_json(r["texts"], "texts", iid)
            if not isinstance(texts, dict) or not texts:
                raise ValueError(f"item {iid}: texts must be a non-empty JSON object")
            for lang, t in texts.items():
                if not (isinstance(t, dict) and set(t) >= {"question", "options"}):
                    raise ValueError(f"item {iid}: texts[{lang!r}] lacks question/options: {t!r}")
                if not (isinstance(t["question"], str) and t["question"].strip()):
                    raise ValueError(f"item {iid}: empty question in {lang!r}")
                opts = t["options"]
                if not (isinstance(opts, list) and len(opts) == 4 and all(isinstance(o, str) and o.strip()
                                                                         for o in opts)):
                    raise ValueError(f"item {iid}: texts[{lang!r}].options must be four non-empty strings: {opts!r}")
                if len(set(opts)) != 4:
                    raise ValueError(f"item {iid}: texts[{lang!r}].options repeat a string: {opts!r}")
            conds = _parse_json(r["conditions"], "conditions", iid)
            if not (isinstance(conds, list) and conds and all(isinstance(c, str) for c in conds)):
                raise ValueError(f"item {iid}: conditions must be a non-empty JSON list: {conds!r}")
            if len(set(conds)) != len(conds):
                raise ValueError(f"item {iid}: repeated condition in {conds!r}")
            for c in conds:
                q, o = condition_langs(c)
                if q not in texts or o not in texts:
                    raise ValueError(f"item {iid}: condition {c} needs languages {q},{o}; texts has {sorted(texts)}")
            by_lang = {}
            if has_by_lang and (r.get("image_paths_by_lang") or "").strip():
                by_lang = _parse_json(r["image_paths_by_lang"], "image_paths_by_lang", iid)
                if not (isinstance(by_lang, dict) and by_lang and all(
                        isinstance(v, list) and v and all(isinstance(p, str) and p for p in v)
                        for v in by_lang.values())):
                    raise ValueError(f"item {iid}: image_paths_by_lang must map languages to non-empty lists of "
                                     f"paths: {by_lang!r}")
                for c in conds:
                    if condition_langs(c)[0] not in by_lang:
                        raise ValueError(f"item {iid}: image_paths_by_lang {sorted(by_lang)} lacks the question "
                                         f"language of condition {c}")
                for lst in by_lang.values():
                    for p in lst:
                        if p.startswith("/") or ".." in Path(p).parts:
                            raise ValueError(f"item {iid}: image path {p!r} is not relative to the bundle root")
                        if not (bundle_root / p).is_file():
                            missing_images.append((iid, p))
            if r["dataset"] == "slake":
                if sorted(texts) != ["en", "zh"]:
                    raise ValueError(f"item {iid}: SLAKE item with languages {sorted(texts)}")
                if list(conds) != list(SLAKE_CONDITIONS):
                    raise ValueError(f"item {iid}: SLAKE conditions {conds} != {list(SLAKE_CONDITIONS)}")
                for lang in ("en", "zh"):
                    if texts[lang]["options"][3] != OPTION_D_TEXT[lang]:
                        raise ValueError(f"item {iid}: option D in {lang} is {texts[lang]['options'][3]!r}, "
                                         f"SPEC section 2 fixes {OPTION_D_TEXT[lang]!r}")
            sil = None
            if has_sil and (r.get("silhouette_cue") or "").strip():
                sil = _parse_bool(r["silhouette_cue"], "silhouette_cue", iid)
            items.append(Item(item_id=iid, dataset=r["dataset"], kind=kind, twin_id=r["twin_id"],
                              image_paths=tuple(imgs), texts=texts, conditions=tuple(conds), gold_letter=gold,
                              item_type=r["item_type"], is_list=_parse_bool(r["is_list"], "is_list", iid),
                              in_main_set=_parse_bool(r["in_main_set"], "in_main_set", iid),
                              source_file=str(path), image_paths_by_lang=by_lang, silhouette_cue=sil))
        except ValueError as e:  # collect every bad row, then raise once (AGENT_BRIEF A9: collect, then raise)
            problems.append(str(e))
    if problems:
        raise ValueError(f"{len(problems)} of {len(rows)} rows of {path} break SPEC section 3, e.g. {problems[:8]}")
    if missing_images:
        raise FileNotFoundError(f"{len(missing_images)} image files referenced by {path} are missing under "
                                f"{bundle_root}, e.g. {missing_images[:5]}")
    ids = {it.item_id for it in items}
    orphan = [it.item_id for it in items if it.kind == "unanswerable" and it.twin_id not in ids]
    if orphan:
        raise ValueError(f"{len(orphan)} unanswerable items name a twin_id that is not in {path}: {orphan[:5]}")
    return items


def read_item_files(paths, bundle_root) -> list:
    items = []
    for p in paths:
        items.extend(read_items(p, bundle_root))
    ids = [it.item_id for it in items]
    if len(set(ids)) != len(ids):
        raise ValueError(f"item ids repeat across the item files {list(map(str, paths))}")
    return items


def build_tasks(items, mode: str, datasets=None, pilot_rule=None):
    """Tasks of a run mode, and a report of how the item set was narrowed (every narrowing counted).

    pilot_rule (pilot mode only, required there; models.json pilot.item_rule, decision D14 of 2026-11-10):
    'every_unanswerable_item' takes every masked twin of the selected items, in the main set or not (silhouette_cue,
    flagged), in EN_EN and ZH_ZH; the report counts them by subset."""
    report = {"mode": mode, "items_in": len(items)}
    if mode == "pilot" and pilot_rule not in PILOT_ITEM_RULES:
        raise ValueError(f"pilot mode needs a pilot item rule of {PILOT_ITEM_RULES} (models.json pilot.item_rule), "
                         f"got {pilot_rule!r}")
    if datasets:
        unknown = sorted(set(datasets) - {it.dataset for it in items})
        if unknown:
            raise ValueError(f"datasets {unknown} requested but absent from the item files")
        sel = [it for it in items if it.dataset in set(datasets)]
        report["kept_by_dataset_filter"] = len(sel)
        report["left_out_by_dataset_filter"] = len(items) - len(sel)
    else:
        sel = list(items)
    tasks = []
    if mode == "main":
        for it in sel:
            for c in it.conditions:
                tasks.append(Task(it, c))
    elif mode == "pilot":
        un = [it for it in sel if it.kind == "unanswerable"]   # every_unanswerable_item (D14): no subset dropped
        report["pilot_item_rule"] = pilot_rule
        report["unanswerable_items"] = len(un)
        report["answerable_items_not_in_pilot"] = len(sel) - len(un)
        by_ds = {}
        for it in un:
            by_ds[it.dataset] = by_ds.get(it.dataset, 0) + 1
        report["unanswerable_items_by_dataset"] = by_ds
        report["unanswerable_in_main_set"] = sum(1 for it in un if it.in_main_set)
        report["unanswerable_out_of_main_set"] = sum(1 for it in un if not it.in_main_set)
        report["unanswerable_silhouette_cue"] = sum(1 for it in un if it.silhouette_cue is True)
        report["unanswerable_out_of_main_set_not_silhouette_cue"] = sum(
            1 for it in un if not it.in_main_set and it.silhouette_cue is not True)
        report["unanswerable_silhouette_cue_unknown"] = sum(1 for it in un if it.silhouette_cue is None)
        if not un:
            raise RuntimeError("pilot mode: no unanswerable items in the item files")
        for it in un:
            for c in MATCHED_PAIR:
                if c not in it.conditions:
                    raise ValueError(f"pilot: item {it.item_id} lacks condition {c}")
                tasks.append(Task(it, c))
    elif mode == "fp16_control":
        ans = [it for it in sel if it.kind == "answerable" and it.dataset == "slake"]
        report["answerable_slake_items"] = len(ans)
        report["items_not_in_control"] = len(sel) - len(ans)
        if not ans:
            raise RuntimeError("fp16_control mode: no answerable SLAKE items in the item files")
        for it in ans:
            for c in MATCHED_PAIR:
                tasks.append(Task(it, c))
    else:
        raise ValueError(f"build_tasks does not serve mode {mode!r}")
    keys = [t.key for t in tasks]
    if len(set(keys)) != len(keys):
        raise RuntimeError("duplicated item x condition keys in the task list")
    report["tasks"] = len(tasks)
    by_cond = {}
    for t in tasks:
        by_cond[t.condition] = by_cond.get(t.condition, 0) + 1
    report["tasks_by_condition"] = by_cond
    return tasks, report
