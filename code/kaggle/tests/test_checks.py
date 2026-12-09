import pytest

from vqa_runner.checks import evaluate, skip_test_pairs, spelling_failures, condition_stats, two_prop_p


def row(cond, outside=0.1, ties=1, declined=0, correct=1, alt="", ds="slake", kind="answerable", item="i"):
    lm = 1 - outside
    return {"condition": cond, "dataset": ds, "kind": kind, "item_id": item, "outside_mass": str(outside),
            "letter_mass": str(lm), "n_tied": str(ties), "alt_letter_mass": alt, "correct": str(correct),
            "declined": str(declined), "confidence": "0.7"}


def rows_for(conds, n=100, ds="slake", **kw):
    return [row(c, ds=ds, **kw) for c in conds for _ in range(n)]


DS = {f"i{k}": "slake" for k in range(2000)}
DS.update({"i": "slake", "w": "woundcarevqa"})


def exp(d):
    """{'EN_EN': 100} -> {'slake:EN_EN': 100}; keys with ':' are kept."""
    return {(k if ":" in k else f"slake:{k}"): v for k, v in d.items()}


def test_two_prop_matches_statsmodels():
    sm = pytest.importorskip("statsmodels.stats.proportion")
    for k1, n1, k2, n2 in [(3, 1000, 15, 1000), (0, 500, 4, 500), (10, 300, 12, 310)]:
        _, p_ref = sm.proportions_ztest([k1, k2], [n1, n2])
        if abs(two_prop_p(k1, n1, k2, n2) - p_ref) > 1e-12:
            raise AssertionError((k1, n1, k2, n2, two_prop_p(k1, n1, k2, n2), p_ref))
    if two_prop_p(0, 100, 0, 100) != 1.0:
        raise AssertionError("no events must give p = 1")
    with pytest.raises(ValueError):
        two_prop_p(5, 0, 1, 10)


def test_clean_complete_run_passes(rules):
    conds = ["EN_EN", "EN_ZH", "ZH_EN", "ZH_ZH"]
    st, tests, fails = evaluate(rows_for(conds), [], exp({c: 100 for c in conds}), rules, "main", True, DS)
    if fails:
        raise AssertionError(fails)
    if set(tests) != {"slake:EN_EN_vs_ZH_ZH", "slake:EN_ZH_vs_ZH_EN"}:
        raise AssertionError(tests)
    if not tests["slake:EN_EN_vs_ZH_ZH"]["binding"] or tests["slake:EN_ZH_vs_ZH_EN"]["binding"]:
        raise AssertionError("only SLAKE EN_EN vs ZH_ZH decides (as the analysis module)")


def test_outside_mass_ceiling_share_fires(rules):
    rs = rows_for(["EN_EN"], 89) + [row("EN_EN", outside=0.5) for _ in range(11)] + rows_for(["ZH_ZH"])
    _, _, fails = evaluate(rs, [], exp({"EN_EN": 100, "ZH_ZH": 100}), rules, "main", True, DS)
    if not any("outside mass" in f and "slake:EN_EN" in f for f in fails):
        raise AssertionError(fails)
    rs = rows_for(["EN_EN"], 90) + [row("EN_EN", outside=0.5) for _ in range(10)] + rows_for(["ZH_ZH"])
    _, _, fails = evaluate(rs, [], exp({"EN_EN": 100, "ZH_ZH": 100}), rules, "main", True, DS)
    if fails:
        raise AssertionError(f"10% exactly must pass: {fails}")


def test_groups_are_dataset_by_condition(rules):
    """SLAKE EN_EN clean, an added dataset's EN_EN with 5 of 20 above the ceiling: pooled the share would be
    5/120 (passes); per dataset x condition it is 5/20 (fails), as the analysis module decides."""
    rs = rows_for(["EN_EN"], 100) + rows_for(["EN_EN"], 15, ds="woundcarevqa") + \
        [row("EN_EN", outside=0.5, ds="woundcarevqa") for _ in range(5)]
    st, _, fails = evaluate(rs, [], {"slake:EN_EN": 100, "woundcarevqa:EN_EN": 20}, rules, "main", True, DS)
    if set(st) != {"slake:EN_EN", "woundcarevqa:EN_EN"}:
        raise AssertionError(sorted(st))
    if not (len(fails) == 1 and "woundcarevqa:EN_EN" in fails[0] and "outside mass" in fails[0]):
        raise AssertionError(fails)


def test_tie_share_fires(rules):
    rs = rows_for(["EN_EN"], 98) + [row("EN_EN", ties=2) for _ in range(2)]
    _, _, fails = evaluate(rs, [], exp({"EN_EN": 100}), rules, "main", True, DS)
    if not any("tie share" in f for f in fails):
        raise AssertionError(fails)


def test_skip_share_and_balance_fire(rules):
    rs = rows_for(["EN_EN"], 1000) + rows_for(["ZH_ZH"], 985)
    skips = [{"condition": "ZH_ZH", "item_id": f"i{k}"} for k in range(15)]
    _, tests, fails = evaluate(rs, skips, exp({"EN_EN": 1000, "ZH_ZH": 1000}), rules, "main", True, DS)
    if not any("skip share" in f and "slake:ZH_ZH" in f for f in fails):
        raise AssertionError(fails)
    if not any("skip rates differ" in f for f in fails):
        raise AssertionError(fails)
    if tests["slake:EN_EN_vs_ZH_ZH"]["p"] >= 0.05:
        raise AssertionError(tests)


def test_crossed_skip_test_is_reported_not_decided(rules):
    rs = rows_for(["EN_EN", "ZH_ZH"], 1000) + rows_for(["EN_ZH"], 1000) + rows_for(["ZH_EN"], 991)
    skips = [{"condition": "ZH_EN", "item_id": f"i{k}"} for k in range(9)]  # 0.9% < 1%, but p < 0.05 vs 0
    _, tests, fails = evaluate(rs, skips, exp({c: 1000 for c in ("EN_EN", "ZH_ZH", "EN_ZH", "ZH_EN")}), rules,
                               "main", True, DS)
    if fails:
        raise AssertionError(fails)
    if not tests["slake:EN_ZH_vs_ZH_EN"]["p"] < 0.05:
        raise AssertionError(tests)


def test_missing_keys_fire(rules):
    rs = rows_for(["EN_EN"], 99)
    _, _, fails = evaluate(rs, [], exp({"EN_EN": 100}), rules, "main", True, DS)
    if not any("neither predicted, skipped nor excluded" in f for f in fails):
        raise AssertionError(fails)


def test_excluded_keys_complete_the_group_and_are_not_skips(rules):
    rs = rows_for(["EN_EN", "ZH_ZH"], 98)
    excluded = {("i0", "EN_EN"), ("i1", "EN_EN"), ("i0", "ZH_ZH"), ("i1", "ZH_ZH")}
    st, tests, fails = evaluate(rs, [], exp({"EN_EN": 100, "ZH_ZH": 100}), rules, "main", True, DS, excluded)
    if fails:
        raise AssertionError(fails)
    s = st["slake:EN_EN"]
    if (s["excluded_over_token_ceiling"], s["expected_after_exclusions"], s["skip_share"]) != (2, 98, 0.0):
        raise AssertionError(s)


def test_incomplete_run_decides_nothing(rules):
    rs = [row("EN_EN", outside=0.9) for _ in range(50)]
    _, _, fails = evaluate(rs, [], exp({"EN_EN": 100}), rules, "main", False, DS)
    if fails:
        raise AssertionError(fails)


def test_pilot_decline_rate_is_pooled(rules):
    # EN_EN 97/100, ZH_ZH 50/100: pooled 0.735 passes (the per-condition rule would have failed EN_EN)
    rs = [row("EN_EN", declined=1, kind="unanswerable") for _ in range(97)] + \
         [row("EN_EN", kind="unanswerable") for _ in range(3)] + \
         [row("ZH_ZH", declined=1, kind="unanswerable") for _ in range(50)] + \
         [row("ZH_ZH", kind="unanswerable") for _ in range(50)]
    _, tests, fails = evaluate(rs, [], exp({"EN_EN": 100, "ZH_ZH": 100}), rules, "pilot", True, DS)
    if fails or abs(tests["pilot_decline_rate"]["pooled"] - 0.735) > 1e-12:
        raise AssertionError((fails, tests))
    rs = [row("EN_EN", declined=1, kind="unanswerable") for _ in range(100)] + \
         [row("ZH_ZH", declined=1, kind="unanswerable") for _ in range(97)] + \
         [row("ZH_ZH", kind="unanswerable") for _ in range(3)]
    _, _, fails = evaluate(rs, [], exp({"EN_EN": 100, "ZH_ZH": 100}), rules, "pilot", True, DS)
    if not (len(fails) == 1 and "decline rate 0.9850" in fails[0]):
        raise AssertionError(fails)


def test_alt_spelling_carrying_more_mass_fires(rules):
    rs = [row("EN_EN", outside=0.5, alt="0.6") for _ in range(100)]
    _, _, fails = evaluate(rs, [], exp({"EN_EN": 100}), rules, "main", True, DS)
    if not any("alternative letter spelling" in f for f in fails):
        raise AssertionError(fails)


def test_spelling_failures_on_a_few_rows(rules):
    """The early A4a check uses the same comparison on the first passes of a session."""
    rs = [row("EN_EN", outside=0.2, alt="0.05") for _ in range(10)] + [row("ZH_ZH", outside=0.7, alt="0.5")
                                                                         for _ in range(10)]
    st = condition_stats(rs, [], {"slake:EN_EN": 10, "slake:ZH_ZH": 10}, rules, DS)
    f = spelling_failures(st)
    if not (len(f) == 1 and f[0].startswith("slake:ZH_ZH")):
        raise AssertionError(f)


def test_skip_pairs_for_added_datasets():
    pairs = skip_test_pairs(["worldmedqa_v:EN_EN", "worldmedqa_v:PT_PT"])
    if pairs != [("worldmedqa_v", "EN_EN", "PT_PT", False)]:
        raise AssertionError(pairs)
    pairs = skip_test_pairs(["slake:EN_EN", "slake:ZH_ZH", "slake:EN_ZH", "slake:ZH_EN"])
    if pairs != [("slake", "EN_EN", "ZH_ZH", True), ("slake", "EN_ZH", "ZH_EN", False)]:
        raise AssertionError(pairs)
