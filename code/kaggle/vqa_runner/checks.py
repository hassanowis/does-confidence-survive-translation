"""Run-level instrument checks (design_v1.tex, Instrument checks; AGENT_BRIEF T4).

Groups: dataset x condition (models.json instrument_rules.grouping), the same groups the analysis module decides
the gates on (code/analysis/validate.py), so the two modules pass or fail a run together. Each check has a
threshold and a consequence. The statistics are computed and written first (summary.json), then every failure is
collected and one RuntimeError lists them all (collect, then raise).

- outside mass: share of rows with outside_mass > max_outside_mass must not exceed max_share_above_outside_mass;
- ties: share of rows with n_tied > 1 must not exceed max_tie_share;
- letter mass: no row below min_letter_mass (readout() already stops at the first such row);
- skips: skip share must not exceed max_skip_share in any group; the pooled two-proportion z-test of SLAKE EN_EN vs
  ZH_ZH decides (p < alpha fails); SLAKE EN_ZH vs ZH_EN and, within each added dataset, EN_EN vs each other matched
  condition are computed and reported, not decided;
- spelling: the mass on the alternative spelling of the letters must not exceed the mass on the frozen spelling
  (A4a: "fail if they disagree about which carries the mass"), compared on the group means; decided early on the
  first passes of a session (spelling_failures) and again on the complete run;
- pilot: the decline rate of the pilot rows (unanswerable items, EN_EN and ZH_ZH) pooled per model must lie in
  pilot_decline_range; each condition's rate is reported beside it.
Items excluded before their first pass by the token ceiling (excluded.csv) are counted per group; they are not
skips and do not enter the skip share.
"""
from __future__ import annotations

import math
import re
import statistics

from .constants import DATASETS
from .items import condition_langs

BINDING_SKIP_TESTS = [("slake", "EN_EN", "ZH_ZH")]
GROUP_FAILURE_RE = re.compile(r"^([a-z0-9_]+):([A-Z]{2}_[A-Z]{2}): ")


def split_failures_by_scope(failures, scope):
    """User decision D7 (study_config.json, failure_scope 'model x dataset'): a failed check of a group of an added
    dataset drops only that model x dataset. Returns (failures that stop the run, {added dataset: its failures}).
    Every failure that is not tied to one added dataset's group (SLAKE groups, the binding skip test, the pilot)
    stays a stopping failure; with scope None (no D7 in the config) all of them do."""
    if scope is None:
        return list(failures), {}
    if scope != "model x dataset":
        raise ValueError(f"failure scope {scope!r} not implemented")
    hard, dropped = [], {}
    for f in failures:
        m = GROUP_FAILURE_RE.match(f)
        if m and m.group(1) in DATASETS and m.group(1) != "slake":
            dropped.setdefault(m.group(1), []).append(f)
        else:
            hard.append(f)
    return hard, dropped


def group_key(dataset: str, condition: str) -> str:
    return f"{dataset}:{condition}"


def two_prop_p(k1: int, n1: int, k2: int, n2: int) -> float:
    """Two-sided pooled two-proportion z-test p-value. With no event in either group the rates are equal: p = 1."""
    if n1 <= 0 or n2 <= 0:
        raise ValueError(f"two-proportion test needs n > 0, got n1={n1}, n2={n2}")
    if not (0 <= k1 <= n1 and 0 <= k2 <= n2):
        raise ValueError(f"counts out of range: k1={k1}/n1={n1}, k2={k2}/n2={n2}")
    pooled = (k1 + k2) / (n1 + n2)
    if pooled == 0.0 or pooled == 1.0:
        return 1.0
    se = math.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
    z = (k1 / n1 - k2 / n2) / se
    return math.erfc(abs(z) / math.sqrt(2))


def _quantile(xs, q):
    s = sorted(xs)
    if not s:
        raise ValueError("quantile of an empty list")
    pos = (len(s) - 1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def expected_by_group(tasks) -> dict:
    out = {}
    for t in tasks:
        g = group_key(t.item.dataset, t.condition)
        out[g] = out.get(g, 0) + 1
    return out


def condition_stats(rows, skips, expected: dict, rules: dict, dataset_of_item: dict, excluded=()) -> dict:
    stats = {}
    skip_g, excl_g = {}, {}
    for s in skips:
        if s["item_id"] not in dataset_of_item:
            raise ValueError(f"skipped item {s['item_id']} is not in this run's items")
        g = group_key(dataset_of_item[s["item_id"]], s["condition"])
        skip_g[g] = skip_g.get(g, 0) + 1
    for item_id, cond in excluded:
        g = group_key(dataset_of_item[item_id], cond)
        excl_g[g] = excl_g.get(g, 0) + 1
    rows_g = {}
    for r in rows:
        rows_g.setdefault(group_key(r["dataset"], r["condition"]), []).append(r)
    unknown = sorted(set(rows_g) - set(expected))
    if unknown:
        raise ValueError(f"rows of groups {unknown} that this run's tasks do not have")
    for g, n_exp in sorted(expected.items()):
        rs = rows_g.get(g, [])
        n_skip, n_excl = skip_g.get(g, 0), excl_g.get(g, 0)
        n_eff = n_exp - n_excl  # expected after the pre-registered exclusions (the skip share's denominator)
        om = [float(r["outside_mass"]) for r in rs]
        lm = [float(r["letter_mass"]) for r in rs]
        ties = sum(1 for r in rs if int(r["n_tied"]) > 1)
        above = sum(1 for x in om if x > rules["max_outside_mass"])
        alt = [float(r["alt_letter_mass"]) for r in rs if r["alt_letter_mass"] != ""]
        st = {
            "expected": n_exp, "excluded_over_token_ceiling": n_excl, "expected_after_exclusions": n_eff,
            "rows": len(rs), "skipped": n_skip, "missing": n_eff - len(rs) - n_skip,
            "skip_share": n_skip / n_eff if n_eff else None,
            "outside_mass_mean": statistics.fmean(om) if om else None,
            "outside_mass_median": statistics.median(om) if om else None,
            "outside_mass_p95": _quantile(om, 0.95) if om else None,
            "above_ceiling": above, "above_ceiling_share": above / len(rs) if rs else None,
            "letter_mass_min": min(lm) if lm else None,
            "letter_mass_mean": statistics.fmean(lm) if lm else None,
            "alt_spelling_mass_mean": statistics.fmean(alt) if alt else None,
            "ties": ties, "tie_share": ties / len(rs) if rs else None,
            "accuracy": (sum(int(r["correct"]) for r in rs) / len(rs)) if rs else None,
            "decline_rate": (sum(int(r["declined"]) for r in rs) / len(rs)) if rs else None,
            "mean_confidence": statistics.fmean(float(r["confidence"]) for r in rs) if rs else None,
        }
        stats[g] = st
    return stats


def skip_test_pairs(groups):
    """(dataset, condition a, condition b, binding) for every skip-rate comparison computed."""
    by_ds = {}
    for g in groups:
        ds, cond = g.split(":", 1)
        by_ds.setdefault(ds, set()).add(cond)
    pairs = []
    for ds in sorted(by_ds):
        conds = by_ds[ds]
        for a, b in (("EN_EN", "ZH_ZH"), ("EN_ZH", "ZH_EN")):
            if a in conds and b in conds:
                pairs.append((ds, a, b, (ds, a, b) in BINDING_SKIP_TESTS))
        matched = sorted(c for c in conds if condition_langs(c)[0] == condition_langs(c)[1])
        for c in matched:
            if c not in ("EN_EN", "ZH_ZH") and "EN_EN" in conds:
                pairs.append((ds, "EN_EN", c, False))
    return pairs


def spelling_failures(stats: dict) -> list:
    """A4a: in each group, the frozen spelling must carry at least the mean mass of the other spelling."""
    out = []
    for g, st in sorted(stats.items()):
        if st["alt_spelling_mass_mean"] is not None and st["letter_mass_mean"] is not None \
                and st["alt_spelling_mass_mean"] > st["letter_mass_mean"]:
            out.append(f"{g}: the alternative letter spelling carries more mass on average "
                       f"({st['alt_spelling_mass_mean']:.4g}) than the frozen one ({st['letter_mass_mean']:.4g}) over "
                       f"{st['rows']} rows")
    return out


def evaluate(rows, skips, expected: dict, rules: dict, run_mode: str, complete: bool, dataset_of_item: dict,
             excluded=()):
    """Return (stats, tests, failures). Failures are only decided on a complete run; partial runs report
    provisional statistics, and the checks run when the last session finishes."""
    stats = condition_stats(rows, skips, expected, rules, dataset_of_item, excluded)
    failures = []
    tests = {}
    for ds, a, b, binding in skip_test_pairs(expected):
        sa, sb = stats[group_key(ds, a)], stats[group_key(ds, b)]
        if sa["expected_after_exclusions"] <= 0 or sb["expected_after_exclusions"] <= 0:
            tests[f"{ds}:{a}_vs_{b}"] = {"p": None, "binding": binding, "note": "no items left after exclusions"}
            continue
        p = two_prop_p(sa["skipped"], sa["expected_after_exclusions"], sb["skipped"], sb["expected_after_exclusions"])
        tests[f"{ds}:{a}_vs_{b}"] = {
            "p": p, "binding": binding, "skipped": [sa["skipped"], sb["skipped"]],
            "expected_after_exclusions": [sa["expected_after_exclusions"], sb["expected_after_exclusions"]],
            "outside_mass_mean_diff": (None if sa["outside_mass_mean"] is None or sb["outside_mass_mean"] is None
                                       else sa["outside_mass_mean"] - sb["outside_mass_mean"])}
        if complete and binding and p < rules["skip_balance_test_alpha"]:
            failures.append(f"skip rates differ between {ds}:{a} and {ds}:{b}: {sa['skipped']}/"
                            f"{sa['expected_after_exclusions']} vs {sb['skipped']}/{sb['expected_after_exclusions']}, "
                            f"two-proportion p={p:.4g} < {rules['skip_balance_test_alpha']}")
    if complete:
        for g, st in stats.items():
            if st["missing"] != 0:
                failures.append(f"{g}: {st['missing']} expected keys neither predicted, skipped nor excluded")
            if st["skip_share"] is not None and st["skip_share"] > rules["max_skip_share"]:
                failures.append(f"{g}: skip share {st['skip_share']:.4f} > {rules['max_skip_share']}")
            if st["rows"] == 0:
                if st["expected_after_exclusions"] > 0:
                    failures.append(f"{g}: zero predicted rows")
                continue
            if st["above_ceiling_share"] > rules["max_share_above_outside_mass"]:
                failures.append(f"{g}: share of items with outside mass > {rules['max_outside_mass']} is "
                                f"{st['above_ceiling_share']:.4f} ({st['above_ceiling']}/{st['rows']}), above "
                                f"{rules['max_share_above_outside_mass']}: the prompt does not work for this model")
            if st["tie_share"] > rules["max_tie_share"]:
                failures.append(f"{g}: tie share {st['tie_share']:.4f} ({st['ties']}/{st['rows']}) > "
                                f"{rules['max_tie_share']}")
            if st["letter_mass_min"] < rules["min_letter_mass"]:
                failures.append(f"{g}: letter mass {st['letter_mass_min']:.3g} < {rules['min_letter_mass']}")
        failures.extend(spelling_failures(stats))
        if run_mode == "pilot":
            lo, hi = rules["pilot_decline_range"]
            pr = [r for r in rows if r["kind"] == "unanswerable" and r["condition"] in ("EN_EN", "ZH_ZH")]
            by_c = {c: [r for r in pr if r["condition"] == c] for c in ("EN_EN", "ZH_ZH")}
            for c, rs in by_c.items():
                if not rs:
                    failures.append(f"pilot: no unanswerable {c} rows")
            if pr:
                rate = sum(int(r["declined"]) for r in pr) / len(pr)
                tests["pilot_decline_rate"] = {
                    "pooled": rate, "rows": len(pr), "range": [lo, hi],
                    "per_condition": {c: (sum(int(r["declined"]) for r in rs) / len(rs) if rs else None)
                                      for c, rs in by_c.items()}}
                if not (lo <= rate <= hi):
                    failures.append(f"pilot: decline rate {rate:.4f} (EN_EN and ZH_ZH pooled, {len(pr)} rows) outside "
                                    f"[{lo}, {hi}]: the study stops (design_v1.tex, Unanswerable items)")
    return stats, tests, failures
