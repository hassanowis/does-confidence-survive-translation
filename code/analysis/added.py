"""Secondary analysis of the added datasets (design_v1.tex, Added datasets): for each dataset, model and language
pair, the differences in accuracy, ECE, mean overconfidence gap and AUROC with 95% bootstrap intervals that resample
items (or whole cases where the item file names a cluster, required for WoundcareVQA: cluster_id or the added
module's case_id), and the agreement point with the confidence baselines matched to its coverage. Descriptions only,
no tests.

Which items enter (fixed rules, counted, never silent):
- A dataset's block holds its in_main_set True items. Its in_main_set False items are left out and listed in
  excluded_items.csv with the item file's reason (column `subset` when present), and counted in statistics.json.
- A dataset whose items are all in_main_set False (WoundcareVQA: its Chinese wording is the study's own, a draft;
  design_v1.tex: "WoundcareVQA is reported separately") is analysed as its own labelled block, marked in
  statistics.json, the table and the report.
- A model whose run on a dataset failed an instrument gate (validate.instrument_gates "added_invalid") is left out
  of that dataset's results, with the failed gates recorded.
Each block has its own whole-unit bootstrap (same seed and B as the main analysis) over the units of its items.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

from .abstention import h4_analysis
from .config import LETTERS
from .measures import PRE_EXCLUDED_REASON, wide_table
from .stats_core import (ImageBootstrap, auroc_weighted, boot_ci, boot_summary_defined, ece_point, ece_resampled,
                         ece_unit_arrays)


def _lang(cond):
    a, b = cond.split("_")
    if a != b:
        raise ValueError(f"added datasets run matched conditions only (SPEC 3), got {cond}")
    return a


def _reason(df) -> str:
    """The item file's reason for in_main_set False (column `subset`, when present), else a plain label."""
    if "subset" in df.columns:
        vals = sorted({str(v) for v in df["subset"] if str(v).strip() != ""})
        if vals:
            return ", ".join(vals)
    return "no reason given in the item file"


def _resampling_unit(it) -> str:
    """'item' when every unit holds one item; otherwise 'case (<column>)'."""
    per_unit = it.groupby("unit").size()
    if int(per_unit.max()) <= 1:
        return "item"
    srcs = sorted(set(it["unit_source"]))
    return f"case ({', '.join(srcs)})"


def added_analysis(rows, items, settings, B, seed, models, invalid=None, pre_excluded=None):
    """invalid: {model_key: {dataset: [failed gates]}} from validate.instrument_gates; those runs are left out (user
    decision D7: only that model x dataset). pre_excluded: {model_key: set of (item_id, condition)} from the runs'
    excluded.csv (token ceiling): those items are listed with that reason and counted per model and pair.

    AUROC difference: a resample where one language holds only one answer class has no AUROC; it is dropped for this
    measure only and counted, and the interval is "unreliable" when more than 1% of the resamples were dropped."""
    invalid = invalid or {}
    pre_excluded = pre_excluded or {}
    add = items[items["dataset"] != "slake"]
    if len(add) == 0:
        return {"status": "no added-dataset items in the item files"}
    wc = add[add["dataset"] == "woundcarevqa"]
    if len(wc) and (wc["unit_source"] == "item").any():
        raise ValueError(f"{int((wc['unit_source'] == 'item').sum())} of {len(wc)} WoundcareVQA items have no "
                         f"cluster_id or case_id (its five items share a case and the design resamples whole cases)")
    main = rows[(rows["run_mode"] == "main") & (rows["dataset"] != "slake")]
    nb, (lo, hi) = settings["ece_bins"], settings["ece_range"]
    out = {"status": "estimated", "datasets": {}, "_exclusions": [], "not_in_main_set_excluded": {},
           "invalid_runs_left_out": {}}
    for ds, it_all in add.groupby("dataset", sort=True):
        in_main = it_all["in_main_set"].astype(bool)
        off = it_all[~in_main]
        if in_main.any():
            it = it_all[in_main]
            block = "main set"
            labelled = False
            if len(off):
                reason = _reason(off)
                out["_exclusions"].append(pd.DataFrame({
                    "set": f"added:{ds}", "item_id": off["item_id"].to_numpy(),
                    "reason": f"in_main_set False ({reason}): left out of the added-dataset block"}).assign(
                    model_key="(all models)"))
                out["not_in_main_set_excluded"][ds] = {"n": int(len(off)), "reason": reason}
        else:
            it = it_all
            block = f"not in main set, reported separately ({_reason(it_all)})"
            labelled = True
        units = sorted(it["unit"].unique())
        boot = ImageBootstrap(units, B, seed)
        conds = sorted({c for cl in it["conditions_list"] for c in cl}, key=lambda c: (c != "EN_EN", c))
        dsout = {"n_items": int(len(it)), "n_items_in_file": int(len(it_all)), "n_units": len(units),
                 "conditions": conds, "resampling_unit": _resampling_unit(it), "block": block,
                 "labelled_not_in_main_set": labelled, "pairs": {}}
        for c1, c2 in combinations(conds, 2):
            ids = it[[c1 in cl and c2 in cl for cl in it["conditions_list"]]]["item_id"]
            if len(ids) == 0:
                continue
            pair = f"{_lang(c1)}-{_lang(c2)}"
            dsout["pairs"][pair] = {}
            for mk in models:
                if ds in invalid.get(mk, {}):
                    dsout["pairs"][pair][mk] = {"status": "invalid run: instrument gates failed on this dataset; "
                                                          "left out", "failed_gates": invalid[mk][ds]}
                    out["invalid_runs_left_out"].setdefault(ds, [])
                    if mk not in out["invalid_runs_left_out"][ds]:
                        out["invalid_runs_left_out"][ds].append(mk)
                    continue
                rm = main[main["model_key"] == mk]
                rm = rm[rm["item_id"].isin(ids)]
                pre = pre_excluded.get(mk, set())
                pre_ids = sorted(i for i in ids if (i, c1) in pre or (i, c2) in pre)
                n_pre = len(pre_ids)
                if len(rm) == 0:
                    dsout["pairs"][pair][mk] = {"status": "no rows for this model" + (
                        f" (all {n_pre} items excluded before the run by the token ceiling, excluded.csv)"
                        if n_pre == len(ids) else ""), "excluded_over_token_ceiling": n_pre}
                    if n_pre:
                        out["_exclusions"].append(pd.DataFrame({
                            "set": f"{mk}:{ds}:{pair}", "item_id": pre_ids,
                            "reason": f"{PRE_EXCLUDED_REASON}: {c1},{c2}"}).assign(model_key=mk))
                    continue
                w, excl = wide_table(rm, items, ids, [c1, c2], f"{mk}:{ds}:{pair}", pre_excluded=pre)
                out["_exclusions"].append(excl.assign(model_key=mk))
                uidx = boot.unit_index(w["unit"])
                k1 = w[f"correct__{c1}"].to_numpy(float)
                k2 = w[f"correct__{c2}"].to_numpy(float)
                p1 = w[f"confidence__{c1}"].to_numpy(float)
                p2 = w[f"confidence__{c2}"].to_numpy(float)
                g1, g2 = p1 - k1, p2 - k2
                Bm = boot.ratio_means(uidx, np.column_stack([k2 - k1, g2 - g1]))
                res = {"n": int(len(w)), "units": int(w["unit"].nunique()), "excluded": int(len(excl)),
                       "excluded_over_token_ceiling": n_pre,
                       "accuracy": [float(k1.mean()), float(k2.mean())],
                       "accuracy_difference": float((k2 - k1).mean()), "accuracy_difference_ci95": boot_ci(Bm[:, 0]),
                       "mean_gap": [float(g1.mean()), float(g2.mean())],
                       "mean_gap_difference": float((g2 - g1).mean()), "mean_gap_difference_ci95": boot_ci(Bm[:, 1])}
                e1 = ece_point(p1, k1, nb, lo, hi)["ece"]
                e2 = ece_point(p2, k2, nb, lo, hi)["ece"]
                D1, N1 = ece_unit_arrays(uidx, boot.J, p1, k1, nb, lo, hi)
                D2, N2 = ece_unit_arrays(uidx, boot.J, p2, k2, nb, lo, hi)
                res["ece"] = [e1, e2]
                res["ece_difference"] = e2 - e1
                res["ece_difference_ci95"] = boot_ci(ece_resampled(boot.counts, D2, N2) - ece_resampled(boot.counts, D1, N1))
                one_class = any(v.sum() in (0, len(v)) for v in (k1, k2))
                if one_class:
                    res["auroc"] = "undefined (one language has only correct or only wrong answers)"
                else:
                    one = np.ones((1, len(w)))
                    a1 = float(auroc_weighted(p1, k1.astype(int), one)[0])
                    a2 = float(auroc_weighted(p2, k2.astype(int), one)[0])
                    bd = np.empty(boot.B)
                    for sl, W in boot.iter_item_weights(uidx):
                        bd[sl] = (auroc_weighted(p2, k2.astype(int), W, undefined="nan")
                                  - auroc_weighted(p1, k1.astype(int), W, undefined="nan"))
                    sd = boot_summary_defined(bd, boot.B, what=f"the {pair} AUROC difference")
                    res["auroc"] = [a1, a2]
                    res["auroc_difference"] = a2 - a1
                    res["auroc_difference_ci95"] = sd["ci"]
                    res["auroc_difference_bootstrap"] = sd["bootstrap"]
                    res["auroc_difference_status"] = sd["status"]
                h4 = h4_analysis(w, boot, uidx, list(LETTERS), seed, conds=(c1, c2), langs=(_lang(c1), _lang(c2)),
                                 abstain_letter=None)
                res["agreement"] = {k: h4[k] for k in ("n", "k", "coverage", "coverage_ci95", "risk_agreement",
                                                       "risk_agreement_ci95")}
                res["agreement"]["baselines"] = {nm: {kk: v[kk] for kk in ("risk", "risk_ci95", "risk_difference",
                                                                         "risk_difference_ci95")}
                                                 for nm, v in h4["baselines"].items()}
                res["curves"] = h4["curves"]
                dsout["pairs"][pair][mk] = res
        out["datasets"][ds] = dsout
    return out
