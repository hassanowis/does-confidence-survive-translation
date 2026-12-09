"""Per-model wide tables: one row per item, the measures of each condition side by side.

Every item that leaves a set is counted with its reason (exclusions list), never dropped silently.
Columns: <measure>__<condition>, e.g. correct__EN_EN, confidence__ZH_ZH, p_A__EN_ZH.
"""
from __future__ import annotations

import pandas as pd

from .config import CONDITIONS, LETTERS

MEASURES = ["correct", "confidence", "chosen", "declined", "outside_mass", "top_is_letter", "n_tied"] + \
           [f"p_{L}" for L in LETTERS]
ITEM_META = ["item_id", "unit", "dataset", "kind", "item_type", "is_list", "in_main_set", "gold_letter",
             "nota_letter", "masked_frac_num", "twin_id", "strict_image", "silhouette_cue"]
# reason of an item whose missing conditions are all pre-registered exclusions (excluded.csv, token ceiling)
PRE_EXCLUDED_REASON = "over_token_ceiling (excluded.csv: left out before the run by the pre-registered token ceiling)"


def wide_table(rows: pd.DataFrame, items: pd.DataFrame, item_ids, conditions, label: str, pre_excluded=None):
    """Pivot the rows of one model and run mode to one row per item for the given conditions.

    Returns (wide frame, exclusions frame). An item lacking any of the conditions is excluded and listed: as a
    pre-registered exclusion when every missing condition is in pre_excluded (the run's excluded.csv keys), else as
    missing (skipped).
    """
    item_ids = list(item_ids)
    pre_excluded = pre_excluded or set()
    sub = rows[rows["item_id"].isin(item_ids) & rows["condition"].isin(conditions)]
    if len(sub) == 0:
        raise RuntimeError(f"{label}: no rows for {len(item_ids)} items in conditions {conditions}")
    present = sub.groupby("item_id")["condition"].apply(set)
    excl = []
    keep = []
    for iid in item_ids:
        have = present.get(iid, set())
        miss = [c for c in conditions if c not in have]
        if miss:
            pre = [c for c in miss if (iid, c) in pre_excluded]
            if len(pre) == len(miss):
                reason = f"{PRE_EXCLUDED_REASON}: " + ",".join(miss)
            elif pre:
                reason = (f"missing condition(s) {','.join(c for c in miss if c not in pre)}; "
                          f"{PRE_EXCLUDED_REASON}: {','.join(pre)}")
            else:
                reason = "missing condition(s) " + ",".join(miss)
            excl.append({"set": label, "item_id": iid, "reason": reason})
        else:
            keep.append(iid)
    if not keep:
        raise RuntimeError(f"{label}: no item has all of the conditions {conditions}")
    sub = sub[sub["item_id"].isin(keep)]
    wide = sub.pivot(index="item_id", columns="condition", values=MEASURES)
    wide.columns = [f"{m}__{c}" for m, c in wide.columns]
    meta = items.set_index("item_id").loc[keep, [c for c in ITEM_META if c != "item_id"]]
    out = meta.join(wide, how="left")
    out.index.name = "item_id"
    out = out.reset_index()
    if len(out) != len(keep):
        raise RuntimeError(f"{label}: pivot produced {len(out)} rows for {len(keep)} items")
    for c in conditions:
        for m in ("correct", "confidence", "declined", "outside_mass"):
            col = f"{m}__{c}"
            if out[col].isna().any():
                raise RuntimeError(f"{label}: {int(out[col].isna().sum())} missing values in {col} after the pivot")
        out[f"correct__{c}"] = out[f"correct__{c}"].astype(int)
        out[f"declined__{c}"] = out[f"declined__{c}"].astype(int)
        out[f"confidence__{c}"] = out[f"confidence__{c}"].astype(float)
        out[f"gap__{c}"] = out[f"confidence__{c}"] - out[f"correct__{c}"]
        for L in LETTERS:
            out[f"p_{L}__{c}"] = out[f"p_{L}__{c}"].astype(float)
    return out, pd.DataFrame(excl, columns=["set", "item_id", "reason"])


def model_sets(rows_model: pd.DataFrame, items: pd.DataFrame, model_key: str, pre_excluded=None) -> dict:
    """The item sets of one model's main SLAKE run.

    h1: answerable, main set, EN_EN and ZH_ZH. h2: answerable, main set, all four conditions.
    h3: unanswerable, main set, EN_EN and ZH_ZH. h3_4: unanswerable, main set, all four.
    h1_flag / h3_flag: the same with the pairs kept out of the main set added back (sensitivity); h3_flag leaves out
    the silhouette-cue items, which are their own subset (user decision D2, 2026-11-09).
    h3_silhouette / h3_silhouette_4: unanswerable items with silhouette_cue True (out of the main set: the black mask
    outline can answer a question about the organ's position, size or shape), reported as a separate descriptive H3
    subset. The strict-image subsets (D1) are taken from h1 and h2 by the strict_image column (strict.py).
    pre_excluded: the model's excluded.csv keys, so that their items are listed with that reason.
    """
    sl = items[items["dataset"] == "slake"]
    ans = sl[sl["kind"] == "answerable"]
    una = sl[sl["kind"] == "unanswerable"]
    sil = una["silhouette_cue"].astype(bool)
    sets = {}
    excl = []
    specs = {
        "h1": (ans[ans["in_main_set"]]["item_id"], ("EN_EN", "ZH_ZH")),
        "h2": (ans[ans["in_main_set"]]["item_id"], CONDITIONS),
        "h3": (una[una["in_main_set"]]["item_id"], ("EN_EN", "ZH_ZH")),
        "h3_4": (una[una["in_main_set"]]["item_id"], CONDITIONS),
        "h1_flag": (ans["item_id"], ("EN_EN", "ZH_ZH")),
        "h3_flag": (una[~sil]["item_id"], ("EN_EN", "ZH_ZH")),
        "h3_silhouette": (una[sil]["item_id"], ("EN_EN", "ZH_ZH")),
        "h3_silhouette_4": (una[sil]["item_id"], CONDITIONS),
    }
    for name, (ids, conds) in specs.items():
        if len(ids) == 0:
            sets[name] = None
            excl.append(pd.DataFrame([{"set": f"{model_key}:{name}", "item_id": "", "reason": "no items in the item "
                                       "file for this set"}]))
            continue
        w, e = wide_table(rows_model, items, ids, list(conds), f"{model_key}:{name}", pre_excluded=pre_excluded)
        sets[name] = w
        excl.append(e)
    flag_any = una["flag_polarity"] | una["flag_order"]
    flagged = {"answerable_flagged": int((~ans["in_main_set"]).sum()),
               "unanswerable_flagged": int((~una["in_main_set"] & ~sil).sum()),
               "unanswerable_silhouette_cue": int(sil.sum()),
               "unanswerable_not_main_without_flag_or_silhouette": int((~una["in_main_set"] & ~sil & ~flag_any).sum())}
    return {"sets": sets, "exclusions": pd.concat(excl, ignore_index=True), "flagged_counts": flagged}
