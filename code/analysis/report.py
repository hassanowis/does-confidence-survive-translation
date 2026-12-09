"""analysis_report.md: plain-language summary with an explicit verdict per hypothesis and model.

A negative zero is printed '0.0', not '-0.0' (final verifier's finding final-m3, 2026-11-14); a signed format keeps
'+0.0' for a zero, as the verdict texts stored in statistics.json do.
"""
from __future__ import annotations

from .strict import divergence_label


def _fmt(x, spec):
    """format(x, spec), with a negative value that rounds to zero written without its minus ('0.0', not '-0.0')."""
    s = format(x, spec)
    try:
        if s.startswith("-") and float(s) == 0:
            s = s[1:]
    except ValueError:
        pass
    return s


def _sg(x, nd=3):
    """A signed decimal ('+0.012', '-0.034'; a negative zero is '0.000')."""
    return "n/a" if x is None else _fmt(x, f"+.{nd}f")


def _yn(dv):
    """A divergence entry ({'diverges': bool, ...}) as 'yes' / 'no', or 'n/a'."""
    return "n/a" if not dv else ("yes" if dv.get("diverges") else "no")


SENS_LABELS = {"primary": "primary (main set)", "natively_closed": "natively closed only",
               "no_list": "all except list-valued", "list_only": "list-valued only",
               "flagged_added_back": "flagged pairs added back", "outside_mass_removed": "outside-mass items removed"}


def _p(x):
    return "n/a" if x is None else (f"{x:.4f}" if x >= 1e-4 else f"{x:.1e}")


def _pb(x, B, sided=2):
    """A bootstrap p-value: a share of B resamples, four decimals. A p of 0 is below its smallest positive value,
    2/B for a two-sided p (twice the smaller tail share) and 1/B for a one-sided one (correction of 2026-11-14: before,
    '0.0e+00')."""
    if x is None:
        return "n/a"
    if x == 0:
        return f"< {sided / B:g} (no resample of {B} on the other side of zero)"
    return f"{x:.4f}"


def _mc_se(p, B, sided=2):
    """Monte Carlo standard error of a bootstrap p-value from B resamples (two-sided: twice that of the tail share)."""
    if p is None or B is None or B <= 0:
        return None
    if sided == 2:
        q = min(1.0, p) / 2
        return 2 * (q * (1 - q) / B) ** 0.5
    return (p * (1 - p) / B) ** 0.5


def _holm_txt(h, p=None, B=None, sided=2):
    """'Holm level 0.0167, reject False', with a note when a bootstrap p lies within one Monte Carlo standard error of
    its Holm level (the plan fixes one seed, so the decision stands as reported)."""
    if h is None:
        return "Holm n/a"
    if h.get("undefined"):
        return "Holm undefined (p = 1)"
    txt = f"Holm level {h['level']:.4f}, reject {h['reject']}"
    se = _mc_se(p, B, sided) if p is not None and B else None
    if se and abs(p - h["level"]) <= se:
        txt += (f"; the bootstrap p lies within one Monte Carlo standard error ({se:.4f}) of its Holm level, so this "
                f"decision is close to the boundary (the plan fixes one seed: it stands as reported; Holm-adjusted p "
                f"{h['p_adjusted']:.4f})")
    return txt


def _names_join(keys, names):
    return ", ".join(names.get(k, k) for k in keys)


def _pts(x):
    return "n/a" if x is None else _fmt(100 * x, "+.1f")


def _ci(c, scale=100.0, nd=1):
    if c is None:
        return "(no interval: no variation)"
    return f"[{_fmt(c[0] * scale, f'.{nd}f')}, {_fmt(c[1] * scale, f'.{nd}f')}]"


def _share(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"


def _mde(x):
    """An MDE in points, unsigned (NaN when not estimable)."""
    return "n/a" if x is None or x != x else f"{100 * x:.1f}"


def _prob(x):
    """A probability such as a power, three decimals."""
    return "n/a" if x is None or x != x else f"{x:.3f}"


def _dec4(x):
    """A half-width or another small decimal, four decimals."""
    return "n/a" if x is None or x != x else f"{x:.4f}"


def _dropped(info):
    """' (k of B resamples dropped: ...; interval unreliable)' or ''."""
    if not isinstance(info, dict) or info.get("resamples_dropped", 0) == 0:
        return ""
    parts = []
    if info.get("dropped_measure_undefined"):
        parts.append(f"{info['dropped_measure_undefined']} with only one answer class")
    if info.get("dropped_without_subset_images"):
        parts.append(f"{info['dropped_without_subset_images']} without the subset's images")
    return (f" ({info['resamples_dropped']} of {info['resamples_total']} resamples dropped"
            + (": " + ", ".join(parts) if parts else "") + f"; interval {info['interval_reliability']})")


def _excluded_section(S, names, L):
    ex = S["instrument"].get("excluded_over_token_ceiling") or {}
    L.append("## Pre-registered exclusions (token ceiling, excluded.csv)")
    if not ex.get("total_keys"):
        L.append("- None: no run lists an item over the token ceiling (or no run has an excluded.csv).")
        L.append("")
        return
    L.append(f"- {ex['total_keys']} item x condition keys ({ex['total_items']} items) were left out before the run "
             f"because the prompt was longer than the model's pre-registered token ceiling. They are exclusions "
             f"fixed before the run, not missing rows: they do not make a run invalid, and the skip share uses the "
             f"expected count after them. Each item is listed in excluded_items.csv.")
    L.append("")
    L.append("| Run mode | Model | Dataset | Condition | Keys excluded |")
    L.append("|---|---|---|---|---|")
    for mode, per in ex["by_run_mode"].items():
        for mk, v in per.items():
            for ds, conds in v["by_dataset_condition"].items():
                for c, n in conds.items():
                    L.append(f"| {mode} | {names.get(mk, mk)} | {ds} | {c} | {n} |")
    L.append("")


def _strict_section(S, models, names, L):
    st = S.get("strict_image_sensitivity")
    if not st:
        return
    L.append("## Sensitivity: strict image-level pairing (strict_image = True, user decision D1)")
    L.append("The main set uses the relaxed pairing of 2026-11-09 (same question count and content_type sequence; a "
             "position pair whose answer_type differs is excluded on its own). Here H1a, H1b (with TOST), H1c, H2 and "
             "H4 are repeated on the images that pass the original image-level rule, with their own Holm families "
             "over the models. The study's decisions remain those of the main set.")
    if st.get("status") != "estimated":
        L.append(f"- **{st.get('status')}**")
    V = st.get("verdicts") or {}
    fam = st.get("families") or {}
    R = fam.get("readings", {})
    SH = fam.get("holm") or {}
    B = S["meta"]["bootstrap_resamples"]
    for m in models:
        r = st["per_model"][m]
        if "H1a" not in r:
            L.append(f"- {names[m]}: {r.get('status')} (n = {r.get('n_h1', 0)}, J = {r.get('J_h1', 0)})")
            continue
        a, b, c = r["H1a"], r["H1b"], r["H1c"]
        po, pp = r["power"]["observed"], r["power"]["planning"]
        al = list(po["H1a"].keys())
        h2k = list(pp["H2"].keys())[0]
        div = [k for k, v in r.get("divergence_from_main", {}).items() if v and v.get("diverges")]
        tost_p = (b.get("tost") or {}).get("p_equivalence")
        rd = R.get(m, {})
        cls = rd.get("H1b_class", "n/a")
        if cls in ("equivalent", "different but within the margin"):
            cls += f" (H1a condition {'met' if rd.get('H1a_condition') else 'not met'})"
        L.append(f"- {names[m]}: n = {r['n_h1']} items on J = {r['J_h1']} images ({_share(r['share_of_main_h1'])} of "
                 f"the main H1 set){_dropped(r.get('bootstrap'))}. H1a {_pts(a['difference'])} points "
                 f"{_ci(a['ci95_boot'])}, bootstrap p {_pb(a['p_boot'], B)} "
                 f"({_holm_txt(SH.get('H1a', {}).get(m), a['p_boot'], B)}); H1b mean d {_pts(b['mean_d'])} "
                 f"{_ci(b['ci95_t'])}, p {_p(b['p'])}, TOST p {_p(tost_p)}, class {cls}; H1c "
                 f"{_sg(c['difference'])} "
                 f"{_ci(c['ci95_boot'], 1, 3) if c['ci95_boot'] is not None else '(no interval)'}, "
                 f"bootstrap p {_pb(c['p_boot'], B)} ({_holm_txt(SH.get('H1c', {}).get(m), c['p_boot'], B)})"
                 f"{_dropped(c.get('bootstrap'))}; H4 model p (one-sided) {_pb(r['H4'].get('p_model'), B, 1)} "
                 f"({_holm_txt(SH.get('H4', {}).get(m), r['H4'].get('p_model'), B, 1)}); estimates diverging from "
                 f"the main set (opposite sign or outside its 95% interval; checked for H1a, H1b, H1c, the H2 "
                 f"contrasts q and a and the interaction m for correctness and the gap, and the two H4 risk "
                 f"differences Delta EN and Delta ZH): "
                 f"{', '.join(divergence_label(k) for k in div) if div else 'none'}")
        h4s, h4m = (r["H4"].get("baselines") or {}), (S["per_model"][m]["H4"].get("baselines") or {})
        if h4s:
            L.append("  - H4 on the subset against the main set (risk of agreement minus the confidence baseline): "
                     + "; ".join(f"Delta {lg} {_sg((h4s.get(f'conf_{lg}') or {}).get('risk_difference'))} "
                                 f"(main {_sg((h4m.get(f'conf_{lg}') or {}).get('risk_difference'))} "
                                 f"{_ci((h4m.get(f'conf_{lg}') or {}).get('risk_difference_ci95'), 1, 3)}), diverges "
                                 + _yn((r.get('divergence_from_main') or {}).get(f'H4_{lg}'))
                                 for lg in ("EN", "ZH")))
        L.append(f"  - power of the subset with the design's formula and planning values (s = 0.158, rho = 0.1, "
                 f"SD(d) = sqrt(s)) at n = {r['power']['n']:,}, J = {r['power']['J']}: MDE H1a and H1b "
                 f"{_mde(pp['H1a'][al[0]]['mde'])} / {_mde(pp['H1a'][al[1]]['mde'])} points (alpha 0.05 / Holm's "
                 f"strictest), H2 {_mde(pp['H2'][h2k]['mde'])} at {h2k}, TOST power at mu_d = 0 "
                 f"{_prob(pp['TOST_power_at_0'][al[0]])} / {_prob(pp['TOST_power_at_0'][al[1]])}; computed after the "
                 f"run from the observed values instead (not part of the design): MDE H1a "
                 f"{_mde(po['H1a'][al[0]]['mde'])} / {_mde(po['H1a'][al[1]]['mde'])}, MDE H1b "
                 f"{_mde(po['H1b'][al[0]]['mde'])} / {_mde(po['H1b'][al[1]]['mde'])}, TOST power "
                 f"{_prob(po['TOST_power_at_0'][al[0]])} / {_prob(po['TOST_power_at_0'][al[1]])}")
        if m in V:
            L.append("  - verdicts on the subset: " + "; ".join(f"{h}: {V[m][h]['verdict']}" for h in
                                                            ("H1a", "H1b", "H1c", "H2a", "H2b", "H4") if h in V[m])
                     + (f"; H2 interaction (check, Holm over its own ten tests): {V[m]['H2_interaction']['reading']}"
                        if "H2_interaction" in V[m] else ""))
    L.append("")


def _num(v):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return str(v)
    return f"{v:,}" if isinstance(v, int) else f"{v:g}"


def _d12_section(S, L):
    """The failed pairing gate, its values, the accepting decision and the build status (user decision D12)."""
    d = S.get("design_deviation_D12") or {}
    prep = d.get("prep_gates") or {}
    L.append("## Design deviation: failed pairing gate, accepted by user decision D12")
    if prep.get("build") == "not checked":
        L.append(f"- Prep summary: {prep.get('status')}. The gate record below is therefore missing.")
    else:
        L.append(f"- **{d.get('statement')}**")
        for gt in prep.get("failed_gates", []):
            vals = ", ".join(f"{k} = {_num(v)}" for k, v in gt["values"].items())
            L.append(f"- Gate `{gt['gate']}`: status **{gt['status']}** (kept failed); values: {vals}"
                     + (f". Rule: {gt['rule']}" if gt.get("rule") else ""))
            for dec in gt["decisions"]:
                L.append(f"  - accepted by **{dec.get('id')}** (status '{dec.get('status')}', {dec.get('date')}; "
                         f"{dec.get('timing')}): {dec.get('what')} Why: {dec.get('why')}")
            if gt["problems"]:
                L.append(f"  - **not accepted**: {'; '.join(gt['problems'])}")
        L.append(f"- Build: **{prep.get('build')}** ({prep.get('build_reason')}); cleared_for_main_run "
                 f"{prep.get('cleared_for_main_run')}, cleared_by {prep.get('cleared_by')}. Prep summary "
                 f"{prep.get('prep_summary')} (sha256 {str(prep.get('prep_summary_sha256'))[:16]}...), written for the "
                 f"analysed SLAKE item file (sha256 {str(prep.get('slake_item_file_sha256'))[:16]}... matches)"
                 + ("; **synthetic prep summary**" if prep.get("synthetic") else "") + ".")
    rn = d.get("real_n_and_J") or {}
    if rn:
        L.append(f"- Real n and J of the item file: {rn['answerable_main_items']:,} answerable main-set items on "
                 f"{rn['J_main']} images (strict_image subset {rn['answerable_main_items_strict_image']:,} on "
                 f"{rn['J_main_strict_image']} images); {rn['masked_main_items']} masked main-set items on "
                 f"{rn['masked_main_J']} images, {rn['masked_silhouette_cue_items']} silhouette_cue masked items, "
                 f"{rn['masked_all']} masked twins in all.")
    L.append("- What D12 means for this report: the primary test H1b uses all main-set items; the strict_image "
             "sensitivity result stands next to every primary result (verdict table and key numbers below); power and "
             "minimum detectable differences are recomputed for the real n and J (section 'Power for the real n and "
             "J').")
    L.append("")


def _d17_section(S, L):
    """The failed pilot decline-rate gate, its values and the accepting decision (user decision D17)."""
    d = S.get("design_deviation_D17") or {}
    L.append("## Design deviation: failed pilot decline-rate gate, accepted by user decision D17")
    L.append(f"- **{d.get('statement')}**")
    for gt in d.get("pilot_gates") or []:
        v = gt["values"]
        L.append(f"- Gate `{gt['gate']}`: status **{gt['status']}** (kept failed); values: decline rate "
                 f"{v['decline_rate']} ({v['n_declined']} of {v['rows']} declined, EN_EN and ZH_ZH pooled over all "
                 f"masked twins, D14), range {v['range']}, bundle {v['bundle_content_id']}, item files "
                 f"{v['item_files_sha256']}; runner line: `{gt['failure']}`")
        L.append(f"  - evidence: {gt['summary_file']} (sha256 {gt['summary_sha256']}, equal to the decision's "
                 f"summary_sha256); the analysis's own recount from the pilot rows: {gt['recount']} (equal to the "
                 f"decision's values); decided with vqa_runner.gates.pilot_gate_acceptance (the runner's code)")
        for dec in gt["decisions"].values():
            L.append(f"  - accepted by **{dec.get('id')}** (status '{dec.get('status')}', {dec.get('date')}; "
                     f"{dec.get('timing')})")
    rec = d.get("decision_record")
    if rec and d.get("pilot_gates"):
        L.append(f"- D17, what: {rec.get('what')}")
        L.append(f"- D17, why: {rec.get('why')}")
        if rec.get("deviation_from"):
            L.append(f"- D17 deviates from: {rec.get('deviation_from')}")
        lab = d.get("h3_label") or {}
        dn = S["meta"].get("display_names") or {}
        L.append(f"- What D17 means for this report: H1a, H1b, H2 and H4 (answerable items) are not affected; H3 is "
                 f"descriptive only (D13); the EN_EN vs ZH_ZH decline comparison on the masked items of "
                 f"{_names_join(lab.get('models') or [], dn)} is labelled '{lab.get('label')}' in the verdicts, in "
                 f"every H3 line of this report and in the H3 rows of the tables (dagger in rq3.tex, "
                 f"hypotheses_assessment.tex and sensitivity_h3.tex, where the label reads 'not interpreted "
                 f"(floor)' with a pointer to the deviations subsection instead of the decision id).")
        from .tables import observed_declines_sentence  # local: tables imports nothing from this module
        obs = observed_declines_sentence(S, dn, tex=False)
        if obs:
            L.append(f"- Beside the D17 note (the recorded D17 wording is kept; counts from the rows):{obs}")
    L.append("")


def _decisions_section(S, L):
    """The user decisions read from the study config that change no rule of this analysis (D15, D16, D17)."""
    ud = S["meta"].get("user_decisions_reported") or {}
    if not ud:
        return
    L.append("## Decisions recorded in the study config that this report relies on (D15, D16, D17)")
    for did in ("D15", "D16", "D17"):
        d = ud.get(did) or {}
        if d.get("status") == "not recorded in the study config":
            L.append(f"- **{did}**: not recorded in the study config ({d.get('for_this_analysis')})")
            continue
        L.append(f"- **{did}** ({d.get('status')}, {d.get('date')}; {d.get('timing')}): {d.get('topic')}. "
                 f"What: {str(d.get('what')).rstrip('.')}. Why: {str(d.get('why')).rstrip('.')}. For this analysis: "
                 f"{d.get('for_this_analysis')}.")
    il = (ud.get("D16") or {}).get("instruction_line") or {}
    if il:
        L.append(f"  - D16 line read from the study config: \"{il.get('line')}\" (sha1 {il.get('sha1')}); every "
                 f"analysed run summary records it.")
    L.append("")


def _provenance_lines(S, L):
    rp = S["meta"].get("run_provenance")
    if not isinstance(rp, dict):
        L.append(f"- Run provenance: {rp}")
        return
    pre = S["meta"].get("study_config_before_d17") or {}
    L.append(f"- Run provenance (run_config.json of each analysed folder): analysed study config sha256 "
             f"{S['meta'].get('study_config_sha256')}; config before D17 "
             + (f"{pre.get('sha256')} (bundle {pre.get('bundle_content_id')}, pilots only)" if pre.get("applicable")
                else f"not derived ({pre.get('why')})") + ".")
    for rd, r in rp.items():
        L.append(f"  - {rd}: {r.get('run_mode')} of {r.get('model_key')}, runner {r.get('runner_version')}, bundle "
                 f"{', '.join(r.get('bundle_content_ids') or [])}, study config: {r.get('study_config_rule')}, prompt "
                 f"line sha1 {r.get('prompt_instruction_line_sha1')}"
                 + (f", {r['session_hours']:.2f} h" if isinstance(r.get("session_hours"), (int, float)) else ""))
    rv = S["meta"].get("runner_versions") or {}
    if rv:
        L.append(f"  - runner versions {rv.get('runner_versions')}: {rv.get('note')}.")


def _strict_brief(side, test, B=None):
    """One line: the strict_image result of one test (from design_deviation_D12.primary_results_with_strict_image).
    B: the number of resamples, for the bootstrap p-values (H1a, H1c two-sided; H4 one-sided)."""
    s = side[test]["strict_image"]
    if s is None or "status" in s and len(s) == 1:
        return f"strict_image: {(s or {}).get('status', 'not analysed')}"

    def holm(h, p=None, sided=2):
        if h is None:
            return "Holm n/a"
        if h["undefined"]:
            return "Holm undefined (p = 1)"
        txt = f"Holm level {h['level']:.4f}, reject {h['reject']}"
        se = _mc_se(p, B, sided) if p is not None and B else None
        if se and abs(p - h["level"]) <= se:
            txt += (f"; within one Monte Carlo standard error ({se:.4f}) of its Holm level, a decision close to the "
                    f"boundary that stands as reported (one fixed seed)")
        return txt

    def pb(p, sided=2):
        return _pb(p, B, sided) if B else _p(p)

    if test == "H1a":
        return (f"strict_image (n = {s['n']}, J = {s['J']}): difference {_pts(s['estimate'])} points {_ci(s['ci95'])}, "
                f"bootstrap p {pb(s['p'])}, {holm(s['holm'], s['p'])}")
    if test == "H1b":
        return (f"strict_image (n = {s['n']}, J = {s['J']}): mean d {_pts(s['estimate'])} points {_ci(s['ci95'])}, "
                f"p {_p(s['p'])}, TOST p {_p(s.get('p_tost'))}, class {s.get('class')}")
    if test == "H1c":
        c = s["ci95"]
        return (f"strict_image: AUROC difference "
                f"{_sg(s['estimate'])} "
                f"{_ci(c, 1, 3) if c is not None else '(no interval)'}, bootstrap p {pb(s['p'])}, "
                f"{holm(s['holm'], s['p'])}")
    if test in ("H2a", "H2b", "H2_interaction"):
        return "strict_image: " + "; ".join(
            f"{x}: {_pts(s[x]['estimate'])} {_ci(s[x]['ci95'])} p {_p(s[x]['p'])}, {holm(s[x]['holm'])}"
            for x in ("c", "g"))
    if test == "H4":
        dE, dZ = s.get("risk_difference_vs_conf_EN"), s.get("risk_difference_vs_conf_ZH")
        return (f"strict_image: risk difference vs confidence EN "
                f"{_sg(dE)}, vs ZH {_sg(dZ)}, "
                f"model p (one-sided) {pb(s['p'], 1)}, {holm(s['holm'], s['p'], 1)}")
    raise ValueError(test)


def _power_section(S, models, names, L):
    d12 = S.get("design_deviation_D12") or {}
    pw = d12.get("power_recomputed_for_real_n_and_J") or {}
    L.append("## Power for the real n and J (recomputed, user decision D12)")
    L.append("The design planned n = 3,080 answerable items on J = 280 images and about 500 masked items. The values "
             "the design asks for are its formula (images as units, DEFF = 1 + (b - 1) rho) with its planning values "
             "s = 0.158, rho = 0.1 and SD(d) = sqrt(s), recomputed for the real n and J of the analysed item set: "
             "minimum detectable differences (MDE, power 0.8, in points) for H1a and H1b at alpha 0.05 / at Holm's "
             "strictest level, for H2 at 0.005, the TOST power of H1b at mu_d = 0, the H3 MDE at alpha 0.05, and the "
             "half-widths of the 95% intervals for H1c and H4. Beside them, and labelled 'observed', are values "
             "computed after the run with the same formula from the observed s, rho, SD(d) and image-level standard "
             "error (H1a, H1b, H2 and the TOST power only); they are not part of the design and are given for "
             "comparison only. For H3 only the planning-value MDE is given, as the plan asks: an MDE from observed "
             "values would rest on an intraclass correlation estimated from the few images that hold more than one "
             "masked item, so it was dropped by the author's decision of 2026-11-14.")
    for m in models:
        p = pw.get(m)
        if not p:
            continue
        mn = p["main"]
        al = list(mn["MDE_H1a_observed"].keys())
        dpl = p["design_plan"]
        dp = dpl["H1a_H1b"]
        h2k = list(mn["MDE_H2_planning_values"].keys())[0]
        dh2 = (dpl.get("H2") or {}).get(h2k)
        dto = dpl.get("TOST_power_at_0") or {}
        hw = mn.get("interval_half_widths_H1c_H4") or {}
        o2 = mn.get("MDE_H2_observed") or {}
        L.append(f"- {names[m]}, main set: n = {mn['n']:,} on J = {mn['J']} images (b = {mn['b']:.2f}). Design formula "
                 f"with the planning values: MDE H1a and H1b {_mde(mn['MDE_H1a_planning_values'][al[0]]['mde'])} / "
                 f"{_mde(mn['MDE_H1a_planning_values'][al[1]]['mde'])}, MDE H2 at {h2k} "
                 f"{_mde(mn['MDE_H2_planning_values'][h2k]['mde'])}, TOST power at mu_d = 0 "
                 f"{_prob(mn['TOST_power_at_0_planning_values'][al[0]])} / "
                 f"{_prob(mn['TOST_power_at_0_planning_values'][al[1]])}; for the planned n = 3,080 on J = 280 the "
                 f"same formula gives {_mde(dp[al[0]]['mde'])} / {_mde(dp[al[1]]['mde'])}"
                 + (f", H2 {_mde(dh2['mde'])}" if dh2 else "")
                 + (f", TOST power {_prob(dto.get(al[0]))} / {_prob(dto.get(al[1]))}" if dto else "")
                 + f". Half-widths of the 95% intervals: H1c AUROC difference "
                 f"{_dec4(hw.get('H1c_auroc_difference'))}, H4 risk difference vs the EN confidence baseline "
                 f"{_dec4(hw.get('H4_risk_difference_vs_conf_EN'))}, vs the ZH baseline "
                 f"{_dec4(hw.get('H4_risk_difference_vs_conf_ZH'))}. Observed values (after the run): MDE H1a "
                 f"{_mde(mn['MDE_H1a_observed'][al[0]]['mde'])} / {_mde(mn['MDE_H1a_observed'][al[1]]['mde'])}, MDE "
                 f"H1b {_mde(mn['MDE_H1b_observed'][al[0]]['mde'])} / {_mde(mn['MDE_H1b_observed'][al[1]]['mde'])}, "
                 f"MDE H2 at {h2k} (c: q / a; g: q / a) {_mde((o2.get('c_q') or {}).get('mde'))} / "
                 f"{_mde((o2.get('c_a') or {}).get('mde'))}; {_mde((o2.get('g_q') or {}).get('mde'))} / "
                 f"{_mde((o2.get('g_a') or {}).get('mde'))}, TOST power "
                 f"{_prob(mn['TOST_power_at_0_observed'][al[0]])} / {_prob(mn['TOST_power_at_0_observed'][al[1]])}.")
        st = p["strict_image"]
        if isinstance(st, dict):
            sl = list(st["MDE_H1a_observed"].keys())
            sk = list(st["MDE_H2_planning_values"].keys())[0]
            L.append(f"  - strict_image subset: n = {st['n']:,} on J = {st['J']} images. Design formula with the "
                     f"planning values: MDE H1a and H1b {_mde(st['MDE_H1a_planning_values'][sl[0]]['mde'])} / "
                     f"{_mde(st['MDE_H1a_planning_values'][sl[1]]['mde'])}, MDE H2 at {sk} "
                     f"{_mde(st['MDE_H2_planning_values'][sk]['mde'])}, TOST power "
                     f"{_prob(st['TOST_power_at_0_planning_values'][sl[0]])} / "
                     f"{_prob(st['TOST_power_at_0_planning_values'][sl[1]])}. Observed values (after the run): MDE "
                     f"H1a {_mde(st['MDE_H1a_observed'][sl[0]]['mde'])} / "
                     f"{_mde(st['MDE_H1a_observed'][sl[1]]['mde'])}, MDE H1b "
                     f"{_mde(st['MDE_H1b_observed'][sl[0]]['mde'])} / {_mde(st['MDE_H1b_observed'][sl[1]]['mde'])}, "
                     f"TOST power {_prob(st['TOST_power_at_0_observed'][sl[0]])} / "
                     f"{_prob(st['TOST_power_at_0_observed'][sl[1]])}")
        else:
            L.append(f"  - strict_image subset: {st}")
        for key, lab in (("H3_main_set", "H3, main-set masked items"), ("H3_silhouette_cue", "H3, silhouette_cue")):
            h = p.get(key) or {}
            if not h.get("n_U"):
                L.append(f"  - {lab}: no items")
                continue
            L.append(f"  - {lab} (descriptive, D13): n_U = {h['n_U']} on J_U = {h['J_U']} images; MDE at alpha "
                     f"{h['alpha']} {_mde(h['planning_values']['mde'])} points with the planning values, against "
                     f"{_mde(h['design_plan']['mde'])} for the planned n_U = {h['design_plan']['n_U']} on "
                     f"{h['design_plan']['J']} images")
    L.append("")


def _h3_section(S, models, names, L):
    """H3 descriptive (user decision D13): main-set masked items and the silhouette_cue subset, separately."""
    hm = S["meta"].get("h3_mode") or {}
    L.append("## H3 (RQ3): descriptive only (user decision D13)")
    L.append(f"H3 is not tested (mode read from study_config.json: {hm.get('source')}): no p-value, no verdict, in no "
             "Holm family. The decline rates in EN_EN and ZH_ZH and their difference carry 95% whole-image bootstrap "
             "intervals from the shared draws (same seed and resamples as every other measure). The main-set masked "
             "items and the silhouette_cue subset (D2) are reported separately and never pooled. The minimum "
             "detectable difference shows why no test is made. The masked set may be extended later (for example "
             "from the X-ray colour masks) only by a new decision recorded before any SLAKE main-run output is "
             "inspected; such items would be a separate run.")
    for m in models:
        for key, lab in (("H3", "main-set masked items"), ("H3_silhouette_cue", "silhouette_cue subset (D2)")):
            r = S["per_model"][m].get(key) or {}
            if not r.get("n"):
                L.append(f"- {names[m]}, {lab}: {r.get('status', 'no items')}")
                continue
            mde = r.get("mde") or {}
            pl = (mde.get("planning_values") or {}).get("mde")
            dp = (mde.get("design_plan") or {}).get("mde")
            lab17 = (f". **EN-ZH comparison {r['interpretation']}.** Observed declines (counts from the rows): "
                     + _decline_counts(r) + "." if r.get("interpretation") else "")
            L.append(f"- {names[m]}, {lab}: n_U = {r['n']} on J_U = {r['J']} images; decline EN "
                     f"{_share(r['decline_EN'])} {_ci(r['decline_EN_ci95'])}, ZH {_share(r['decline_ZH'])} "
                     f"{_ci(r['decline_ZH_ci95'])}, difference ZH - EN {_pts(r['difference'])} points "
                     f"{_ci(r['ci95_boot'])}{_dropped(r.get('bootstrap'))}; declined in EN only {r['declined_EN_only']}, "
                     f"in ZH only {r['declined_ZH_only']}; MDE (alpha 0.05, power 0.8) {_mde(pl)} points with the "
                     f"planning values, against {_mde(dp)} planned for n_U = 500. "
                     f"Status: {r.get('status')}{lab17}")
            f4 = r.get("four_conditions") or {}
            if f4:
                cis = f4.get("decline_rate_ci95") or {}
                L.append("  - decline rate per condition: " + ", ".join(
                    f"{c} {_share(v)} {_ci(cis.get(c))}" for c, v in f4["decline_rate"].items())
                    + "; contrasts of declines over the four conditions (points, 95% whole-image bootstrap interval): "
                    + _decl_contrasts(f4))
                n4 = f4["n"]
                L.append("  - beside the declines (D13): 'none of the above' chosen "
                         + ", ".join(f"{c} {round(v * n4)}/{n4}" for c, v in f4["nota_share"].items())
                         + f" ({f4.get('n_items_with_nota', 'n/a')} of the {n4} items offer it); refusals of another "
                         f"kind (most probable next token not a letter) "
                         + ", ".join(f"{c} {round(v * n4)}/{n4}" for c, v in f4["refusal_share"].items()))
    sm = [S["per_model"][m]["sensitivity"]["H3"]["small_mask"]["n"] for m in models]
    if models and not any(sm):
        mf = S["per_model"][models[0]]["H3"].get("masked_frac") or {}
        sil = (S["per_model"][models[0]].get("H3_silhouette_cue") or {}).get("masked_frac") or {}
        cut = S["meta"]["settings"].get("small_mask_cut", 0.01)
        if mf.get("min") is not None:
            L.append(f"- Small-mask sensitivity row (masked share below {cut:g}): empty, because no main-set masked item "
                     f"has a masked share below {cut:g} (the smallest is {mf['min']:.4f})"
                     + (f"; {sil['below_small_mask_cut']} silhouette_cue item(s) lie below it (smallest "
                        f"{sil['min']:.4f})" if sil.get("below_small_mask_cut") else "") + ".")
    L.append("")


def _decline_counts(r) -> str:
    """'0 of 20 in EN-EN, 0 of 20 in ZH-ZH' (two conditions) or every condition of the four-condition table, from
    the counts of h3.h3_descriptive (author decision of 2026-11-14 on finding v4-F3: the counts beside the D17
    label)."""
    f4 = r.get("four_conditions") or {}
    if f4.get("decline_count"):
        return ", ".join(f"{v} of {f4['n']} in {c.replace('_', '-')}" for c, v in f4["decline_count"].items())
    return (f"{r.get('declined_count_EN')} of {r.get('n')} in EN-EN, {r.get('declined_count_ZH')} of {r.get('n')} in "
            f"ZH-ZH")


def _decl_contrasts(f4) -> str:
    """a, q and m of declines with their 95% whole-image bootstrap intervals (user decision D13, SPEC 7; correction
    of 2026-11-14: before, a only, with the cluster t interval)."""
    nv = f4.get("no_variation") or []
    out = []
    for nm, lab in (("a", "option contrast a"), ("q", "question contrast q"), ("m", "interaction m")):
        r = f4[nm]
        if nm in nv:
            out.append(f"{lab} {_pts(r['mean'])} (no variation)")
        elif r.get("ci95_boot") is None:
            out.append(f"{lab} {_pts(r['mean'])} (no interval)")
        else:
            out.append(f"{lab} {_pts(r['mean'])} {_ci(r['ci95_boot'])}")
    return "; ".join(out)


def _instrument_extra(S, names, L):
    """The 16-bit control's gates and the D14 pilot item set."""
    ins = S["instrument"]
    fp = ins.get("fp16_control")
    if isinstance(fp, dict):
        for mk, v in fp.items():
            if v["valid"]:
                L.append(f"- 16-bit control (fp16_control) of {names.get(mk, mk)}: every gate passed (completeness on "
                         f"{v['gates']['expected']} keys, {v['gates']['skipped']} skipped, "
                         f"{v['gates']['excluded_over_token_ceiling']} over the token ceiling; skip-balance p "
                         f"{_p(v['gates'].get('skip_balance_p_EN_EN_vs_ZH_ZH'))}).")
            else:
                L.append(f"- **16-bit control (fp16_control) of {names.get(mk, mk)} FAILED its gates**: the 16-bit "
                         f"comparison is not reported; the main results are not affected. Failures: "
                         + "; ".join(f"{f['gate']} ({f['count']})" for f in v["failures"])
                         + (f"; run summary: {v['run_summary_problems']}" if v["run_summary_problems"] else ""))
    else:
        L.append(f"- 16-bit control: {fp}")
    pr = ins.get("pilot_rule") or {}
    pil = ins.get("pilot")
    L.append(f"- Pilot gate (orchestrator decision {pr.get('id')}, '{pr.get('status')}'): all {pr.get('n_masked_twins')} "
             f"masked twins {pr.get('masked_twins_by_subset')} in EN_EN and ZH_ZH pooled, decline rate in "
             f"{pr.get('range')}; every pilot model covers all of them (checked).")
    if isinstance(pil, dict):
        for mk, v in pil.items():
            st = v.get("gate_status", "passed")
            acc = (f", **accepted by {', '.join(v['accepted_by'])}** (the gate stays failed; design_deviation_D17)"
                   if v.get("accepted_by") else "")
            L.append(f"  - {names.get(mk, mk)}: decline rate {_share(v['decline_rate'])} over {v['n_rows']} rows of "
                     f"{v['n_items']} items, gate **{st}**{acc}; per subset (descriptive): "
                     + ", ".join(f"{s} {x['items']} items {_share(x['decline_rate'])}"
                                 for s, x in v["per_subset_descriptive"].items()))
    else:
        L.append(f"  - {pil}")


def write_report(S, models, names, path):
    m0 = S["meta"]
    L = []
    L.append("# Phase 5 analysis report")
    L.append("")
    if m0.get("synthetic"):
        L.append("**SYNTHETIC DATA.** Every number below comes from simulated predictions with planted effects "
                 "(code/analysis/synthetic.py). None of it is a study result.")
        L.append("")
    if m0.get("reduced_resamples"):
        L.append(f"**Reduced bootstrap:** {m0['bootstrap_resamples']} resamples instead of the pre-registered "
                 f"{m0['bootstrap_resamples_preregistered']}. Not the pre-registered analysis.")
        L.append("")
    _d12_section(S, L)
    _d17_section(S, L)
    _decisions_section(S, L)
    L.append("## Inputs")
    L.append(f"- Item files: {', '.join(m0['item_files'])}")
    L.append(f"- Runs directory: {m0['runs_dir']} ({len(m0['raw_files'])} raw prediction files)")
    L.append(f"- Config: {m0['config_path']} (seed {m0['seed']})")
    L.append(f"- Bootstrap: {m0['bootstrap_resamples']} whole-image resamples, one fixed draw shared by every measure, "
             f"over {m0['bootstrap_units']} images")
    L.append(f"- Models analysed ({len(models)}): {', '.join(names[m] for m in models)}; Holm uses k = {len(models)}"
             + ("" if len(models) == m0["holm_models_planned"] else
                f" (the design plans {m0['holm_models_planned']}: REDUCED DESIGN)"))
    rd = m0.get("reduced_design", {})
    if rd.get("models_left_out"):
        for mk, v in rd["models_left_out"].items():
            L.append(f"- **Left out of this reduced design** (--models): {mk}, rows {v.get('rows_by_run_mode')}; "
                     f"not checked or analysed. study_config.json reduced_design: "
                     f"{rd.get('reduced_design_in_config')!r}"
                     + (" (the reduced design was not fixed in the configuration before the main run)"
                        if rd.get("reduced_design_in_config") in (None, "key absent") else ""))
    L.append(f"- Runtime of this analysis: {m0['runtime_seconds']:.1f} s")
    L.append("")
    L.append("## Counts in and out")
    for m in models:
        c = S["per_model"][m]["counts"]
        L.append(f"- {names[m]}: answerable main-set items {c['answerable_main_items']} -> H1/H4 set {c['h1']} "
                 f"(J = {c['h1_J']}), H2 set {c['h2']}; unanswerable main-set items {c['unanswerable_main_items']} -> "
                 f"H3 set {c['h3']} (J = {c['h3_J']}); strict-image subset of H1 {c['h1_strict_image']} "
                 f"(J = {c['h1_strict_image_J']}); silhouette-cue masked items {c['h3_silhouette_cue']} (own subset); "
                 f"excluded item x set rows {c['excluded_rows']}, of which {c['excluded_rows_over_token_ceiling']} "
                 f"over the token ceiling (listed in excluded_items.csv); kept out of the main set: {c['flagged']}")
    L.append("")
    _excluded_section(S, names, L)
    L.append("## Instrument checks")
    from .tables import failed_gates_sentence  # local: tables imports nothing from this module
    L.append("All instrument gates passed on SLAKE (the analysis raises otherwise): letter mass floor, outside-mass "
             "ceiling share, tie share, skip share, the A4a spelling check (mean mass of the other letter spelling not "
             "above the frozen one, per dataset x condition) and the EN_EN vs ZH_ZH skip-balance test."
             + failed_gates_sentence(S, names)
             + (" Each keeps status failed; see the design-deviation sections above." if failed_gates_sentence(S, names)
                else ""))
    rs = S["instrument"].get("run_summaries")
    if isinstance(rs, dict):
        acc = [f"{k} ({v['pilot_gate_failed_and_accepted']['gate']}, accepted by "
               f"{', '.join(v['pilot_gate_failed_and_accepted']['accepted_by'])})"
               for k, v in rs.items() if v.get("pilot_gate_failed_and_accepted")]
        L.append(f"- Run summaries (summary.json) checked for {len(rs)} run folder(s): every one complete with no "
                 f"stopping check failure"
                 + (f" other than a failed pilot decline-rate gate accepted under D17: {'; '.join(acc)}" if acc else "")
                 + "; every one records the study config's instruction line (D16); runner D7 drops: "
                 + (", ".join(f"{k}: {v['dropped_model_datasets']}" for k, v in rs.items()
                              if v["dropped_model_datasets"]) or "none") + ".")
    else:
        L.append(f"- Run summaries: {rs}")
    _provenance_lines(S, L)
    for m in models:
        r = S["instrument"]["models"][m]
        pc = r["per_condition"]
        L.append(f"- {names[m]}: mean outside mass EN_EN {pc['EN_EN']['outside_mass_mean']:.4f}, ZH_ZH "
                 f"{pc['ZH_ZH']['outside_mass_mean']:.4f} (difference EN-ZH "
                 f"{_sg(r['outside_mass_mean_EN_EN_minus_ZH_ZH'], 4)}); skips EN_EN {pc['EN_EN']['skipped']}, ZH_ZH "
                 f"{pc['ZH_ZH']['skipped']} (two-proportion p = {_p(r.get('skip_balance_p_EN_EN_vs_ZH_ZH'))}, on "
                 f"{pc['EN_EN']['expected_after_exclusions']} and {pc['ZH_ZH']['expected_after_exclusions']} keys "
                 f"after {pc['EN_EN']['excluded_over_token_ceiling']} and {pc['ZH_ZH']['excluded_over_token_ceiling']} "
                 f"token-ceiling exclusions)")
    _instrument_extra(S, names, L)
    inv = S["instrument"].get("added_invalid", {})
    if inv:
        L.append("- **Added-dataset runs that failed an instrument gate** (left out of the added-dataset results; the "
                 "SLAKE analysis is not affected):")
        for mk, per in inv.items():
            for ds, fails in per.items():
                L.append(f"  - {names.get(mk, mk)} on {ds}: " + "; ".join(f"{f['gate']} ({f['count']})" for f in fails))
    L.append("")
    L.append("## Verdicts")
    L.append("")
    L.append("Each main-set verdict (Holm over the models) has the strict_image sensitivity verdict on the row below it "
             "(user decisions D1 and D12: own Holm families; the study's decisions are those of the main set). H3 is "
             "descriptive only (D13): no verdict.")
    L.append("")
    L.append("| Hypothesis | " + " | ".join(names[m] for m in models) + " |")
    L.append("|---|" + "---|" * len(models))
    V = S["verdicts"]
    SV = (S.get("strict_image_sensitivity") or {}).get("verdicts") or {}
    for hyp in ("H1a", "H1b", "H1c", "H2a", "H2b", "H3", "H4"):
        L.append(f"| {hyp} | " + " | ".join(V[m][hyp]["verdict"] for m in models) + " |")
        if hyp == "H3":
            L.append("| H3, silhouette_cue subset | " + " | ".join(V[m]["H3_silhouette_cue"]["verdict"]
                                                                  for m in models) + " |")
            continue
        L.append(f"| {hyp}, strict_image (sensitivity) | " + " | ".join(
            (SV.get(m) or {}).get(hyp, {}).get("verdict", "not analysed") for m in models) + " |")
    L.append(f"| H2 interaction (check) | " + " | ".join(V[m]["H2_interaction"]["reading"] for m in models) + " |")
    L.append(f"| H2 interaction, strict_image (sensitivity) | " + " | ".join(
        (SV.get(m) or {}).get("H2_interaction", {}).get("reading", "not analysed") for m in models) + " |")
    L.append("")
    L.append("Where the H2 interaction is shown for a measure, the H2a and H2b verdicts of that measure are average "
             "effects (the hypotheses test the average effect) and are read through the four comparisons that change "
             "one language at a time; they are printed for every model and measure in the key numbers below and in "
             "tables/rq2.tex, panel C.")
    L.append("")
    bc = S["families"].get("H2_bootstrap_check")
    if bc:
        L.append(f"**Bootstrap check of H2** ({bc['rule']}): {bc['n_agree']} of {bc['n_tests']} decisions agree with "
                 f"the t-test decisions"
                 + (f"; they differ for {', '.join(bc['disagreements'])}." if bc["disagreements"] else "."))
        sbc = ((S.get("strict_image_sensitivity") or {}).get("families") or {}).get("H2_bootstrap_check")
        if sbc:
            L.append(f"On the strict_image subset: {sbc['n_agree']} of {sbc['n_tests']} agree"
                     + (f"; they differ for {', '.join(sbc['disagreements'])}." if sbc["disagreements"] else "."))
        L.append("")
    und = S["families"].get("undefined_tests_entered_as_p_1", {})
    if und:
        L.append("**Undefined tests (no variation):** " + "; ".join(f"{k}: {', '.join(v)}" for k, v in und.items())
                 + ". Each stays in its Holm family with p = 1 (not rejected, k unchanged).")
        L.append("")
    L.append("## Key numbers per model")
    pm = S["per_model"]
    H = S["families"]["holm"]
    R = S["families"]["readings"]
    side_all = (S.get("design_deviation_D12") or {}).get("primary_results_with_strict_image") or {}
    B = S["meta"]["bootstrap_resamples"]
    one_change = (("Q_with_EN_options", "question effect with English options (ZH-EN minus EN-EN)"),
                  ("Q_with_ZH_options", "with Chinese options (ZH-ZH minus EN-ZH)"),
                  ("A_with_EN_question", "option effect with an English question (EN-ZH minus EN-EN)"),
                  ("A_with_ZH_question", "with a Chinese question (ZH-ZH minus ZH-EN)"))
    for m in models:
        r = pm[m]
        a, b, c, e, h3, h4 = r["H1a"], r["H1b"], r["H1c"], r["ECE"], r["H3"], r["H4"]
        side = side_all.get(m)
        L.append(f"### {names[m]}")
        L.append(f"- H1a: accuracy EN {100 * a['accuracy_EN']:.1f}%, ZH {100 * a['accuracy_ZH']:.1f}%, difference "
                 f"{_pts(a['difference'])} points {_ci(a['ci95_boot'])}, bootstrap p {_pb(a['p_boot'], B)} "
                 f"({_holm_txt(H['H1a'][m], a['p_boot'], B)}), McNemar p {_p(a['mcnemar']['p'])}; "
                 f"interval at the Holm level {_ci(R[m]['H1a_interval_at_holm_level']['ci'])}, H1a condition "
                 f"{R[m]['H1a_condition']}")
        if side:
            L.append(f"  - {_strict_brief(side, 'H1a', B)}")
        dconf = b["mean_conf_ZH"] - b["mean_conf_EN"]
        L.append(f"- H1b (primary): mean d {_pts(b['mean_d'])} points {_ci(b['ci95_t'])} (bootstrap "
                 f"{_ci(b['ci95_boot'])}), SD {100 * b['sd_d']:.1f} points, t({b['df']}) = {b['t']:.2f}, p "
                 f"{_p(b['p'])} ({_holm_txt(H['H1b_difference'][m])}); TOST p {_p(b['tost']['p_equivalence'])} "
                 f"({_holm_txt(H['H1b_equivalence'][m])}); class: {R[m]['H1b_class']}. In Chinese, accuracy changed by "
                 f"{_pts(a['difference'])} points and mean confidence by {_pts(dconf)} points, so the mean gap "
                 f"(confidence minus correctness) changed by {_pts(b['mean_d'])} points")
        if side:
            L.append(f"  - {_strict_brief(side, 'H1b', B)}")
        L.append(f"- H1c: AUROC EN {c['auroc_EN']:.3f}, ZH {c['auroc_ZH']:.3f}, difference {_sg(c['difference'])} "
                 f"{_ci(c['ci95_boot'], 1, 3) if c['ci95_boot'] is not None else '(no interval: ' + c['status'] + ')'}"
                 f", bootstrap p {_pb(c['p_boot'], B)} ({_holm_txt(H['H1c'][m], c['p_boot'], B)})"
                 f"{_dropped(c.get('bootstrap'))}")
        if side:
            L.append(f"  - {_strict_brief(side, 'H1c', B)}")
        L.append(f"- ECE (description): EN {e['ece_EN']:.3f}, ZH {e['ece_ZH']:.3f}, difference {_sg(e['difference'])} "
                 f"{_ci(e['ci95_boot'], 1, 3)}")
        for x, lab in (("c", "correctness"), ("g", "gap")):
            h2 = r["H2"]["measures"][x]
            sh = h2["shares_of_variation"]["share"]
            qa = h2["Q_minus_A"]
            hi = H["H2_interaction"][f"{m}|{x}"]
            L.append(f"- H2 ({lab}): q {_pts(h2['q']['mean'])} {_ci(h2['q']['ci95_t'])} p {_p(h2['q']['p'])} (Holm "
                     f"reject {H['H2a'][f'{m}|{x}']['reject']}); a {_pts(h2['a']['mean'])} {_ci(h2['a']['ci95_t'])} p "
                     f"{_p(h2['a']['p'])} (Holm reject {H['H2b'][f'{m}|{x}']['reject']}); m {_pts(h2['m']['mean'])} "
                     f"{_ci(h2['m']['ci95_t'])} p {_p(h2['m']['p'])} (Holm reject {hi['reject']}); q - a (ZH-EN minus "
                     f"EN-ZH: positive when changing only the question to Chinese gives a higher value than changing "
                     f"only the options to Chinese; which language matters more is read with the signs of q and a) "
                     f"{_pts(qa['mean'])} {_ci(qa['ci95_t'])}; shares Q {_share(sh['question'])}, A "
                     f"{_share(sh['options'])}, QA {_share(sh['interaction'])}, residual {_share(sh['residual'])}")
            L.append(f"  - the four comparisons that change one language at a time ({lab}, points, 95% CI"
                     + ("; the interaction is shown for this measure, so q and a are read through them" if
                        hi["reject"] else "") + "): "
                     + "; ".join(f"{txt} {_pts(h2[k]['mean'])} {_ci(h2[k]['ci95_t'])}" for k, txt in one_change))
        if side:
            L.append(f"  - H2a q, {_strict_brief(side, 'H2a', B)}")
            L.append(f"  - H2b a, {_strict_brief(side, 'H2b', B)}")
            if "H2_interaction" in side:
                L.append(f"  - H2 interaction m, {_strict_brief(side, 'H2_interaction', B)}")
        f4 = h3.get("four_conditions") or {}
        L.append(f"- H3 (descriptive only, D13; no p-value): n_U = {h3['n']} on J_U = {h3['J']} images; decline EN "
                 f"{_share(h3['decline_EN'])} {_ci(h3['decline_EN_ci95'])}, ZH {_share(h3['decline_ZH'])} "
                 f"{_ci(h3['decline_ZH_ci95'])}, difference {_pts(h3['difference'])} points {_ci(h3['ci95_boot'])}"
                 + (f"; contrasts of declines (95% whole-image bootstrap intervals): {_decl_contrasts(f4)}" if f4
                    else "") + " (the silhouette_cue subset and the MDE are in the H3 section)"
                 + (f". **EN-ZH comparison {h3['interpretation']}.** Observed declines (counts from the rows): "
                    f"{_decline_counts(h3)}" if h3.get("interpretation") else ""))
        bE, bZ = h4["baselines"]["conf_EN"], h4["baselines"]["conf_ZH"]
        L.append(f"- H4: agreement answers {h4['k']}/{h4['n']} items (coverage {100 * h4['coverage']:.1f}% "
                 f"{_ci(h4.get('coverage_ci95'))}), risk "
                 f"{h4['risk_agreement']:.3f}; confidence EN risk {bE['risk']:.3f} (difference "
                 f"{_sg(bE['risk_difference'])} {_ci(bE['risk_difference_ci95'], 1, 3)}, one-sided p "
                 f"{_pb(bE['p_one_sided'], B, 1)}), ZH risk {bZ['risk']:.3f} (difference {_sg(bZ['risk_difference'])} "
                 f"{_ci(bZ['risk_difference_ci95'], 1, 3)}, one-sided p {_pb(bZ['p_one_sided'], B, 1)}); model p "
                 f"{_pb(h4['p_model'], B, 1)} ({_holm_txt(H['H4'][m], h4['p_model'], B, 1)})")
        if side:
            L.append(f"  - {_strict_brief(side, 'H4', B)}")
        sh1 = r["sensitivity"]["H1"]
        div = [k for k, v in sh1.items() if isinstance(v, dict) and v.get("divergence")
               and v["divergence"]["diverges"]]
        diva = [k for k, v in sh1.items() if isinstance(v, dict) and v.get("divergence_auroc")
                and v["divergence_auroc"]["diverges"]]
        div3 = [k for k, v in r["sensitivity"]["H3"].items() if isinstance(v, dict) and v.get("divergence")
                and v["divergence"]["diverges"]]
        # the estimate is named, so that "H1" is not read as covering H1a to H1c (author decision of 2026-11-14)
        nm3 = {"flagged_added_back": "flagged pair added back", "small_mask": "masked share below 0.01",
               "outside_mass_removed": "outside-mass items removed"}
        L.append(f"- Sensitivity analyses that diverge from the primary result: H1b mean d: "
                 f"{', '.join(SENS_LABELS.get(k, k) for k in div) or 'none'}; H1c AUROC difference: "
                 f"{', '.join(SENS_LABELS.get(k, k) for k in diva) or 'none'}; H3 decline difference: "
                 f"{', '.join(nm3.get(k, k) for k in div3) or 'none'}")
        rows_txt = []
        for k, lab in SENS_LABELS.items():
            v = sh1.get(k)
            if not isinstance(v, dict) or not v.get("n"):
                continue
            a = v.get("auroc") or {}
            dci = (_ci(v.get("ci95_t")) if v.get("estimated") else "(described only)")
            aci = (_ci(a.get("ci95_boot"), 1, 3) + _dropped(a.get("bootstrap")) if a.get("ci95_boot") is not None
                   else "(described only)" if not v.get("estimated") else "(no interval)")
            rows_txt.append(f"{lab} (n = {v['n']:,}): mean d {_pts(v['mean_d'])} {dci}"
                            + ("" if k == "primary" else f", diverges {_yn(v.get('divergence'))}")
                            + f"; AUROC difference {_sg(a.get('difference'))} {aci}"
                            + ("" if k == "primary" else f", diverges {_yn(v.get('divergence_auroc'))}"))
        if rows_txt:
            L.append("- H1 sensitivity analyses (mean d in points, t interval; H1c AUROC difference ZH - EN with its "
                     "95% whole-image bootstrap interval from the shared draws; each with its own divergence flag, "
                     "the decisions are those of the main set): " + "; ".join(rows_txt))
        ivh = (sh1.get("image_vs_item") or {}).get("holm") or {}
        if ivh:
            jk = (sh1.get("image_vs_item") or {}).get("H1c") or {}
            L.append("- Item-level instead of image-level tests (Holm over the models on the item-level p-values; "
                     "McNemar for H1a, the item-level t-test for H1b"
                     + (", a leave-one-item-out jackknife z-test of the AUROC difference for H1c" if "H1c" in ivh
                        else "") + "): "
                     + "; ".join(f"{t} item-level p {_p(v['p_item'])}, Holm reject {v['reject_item']} (image level "
                                 f"{v['reject_image']}), decision "
                                 f"{'undefined' if v['differs'] is None else 'differs' if v['differs'] else 'the same'}"
                                 for t, v in ivh.items())
                     + (f" (H1c jackknife standard error {_dec4(jk.get('item_jackknife_se'))}, z "
                        f"{_sg(jk.get('item_jackknife_z'), 2)})" if jk.get("item_jackknife_se") else ""))
        empt = [f"{fam} {k}: {v['bootstrap']['resamples_without_subset']} of {v['bootstrap']['resamples_shared']}"
                for fam in ("H1", "H3") for k, v in r["sensitivity"][fam].items()
                if isinstance(v, dict) and v.get("bootstrap", {}).get("resamples_without_subset", 0) > 0]
        if empt:
            L.append(f"- Sensitivity subsets absent from some shared resamples (interval over the others): "
                     + "; ".join(empt))
        L.append("")
    _h3_section(S, models, names, L)
    _power_section(S, models, names, L)
    _strict_section(S, models, names, L)
    ad = S.get("added") or {}
    if ad.get("status") == "estimated":
        L.append("## Added datasets (secondary, descriptions without tests)")
        from .tables import BLOCK_REASONS  # local: tables imports nothing from this module
        for ds, d in ad["datasets"].items():
            blk = str(d["block"])
            tag = blk[blk.rfind("(") + 1:blk.rfind(")")] if "(" in blk else blk
            lab = (f"**reported separately, not in the main set** (item file subset {tag}"
                   + (f": {BLOCK_REASONS[tag]}" if tag in BLOCK_REASONS else "") + ")") \
                if d.get("labelled_not_in_main_set") else blk
            L.append(f"- {ds}: {d['n_items']} of {d['n_items_in_file']} items ({lab}); resampling unit "
                     f"{d['resampling_unit']}, {d['n_units']} units; pairs {sorted(d['pairs'])}")
        for ds, v in ad.get("not_in_main_set_excluded", {}).items():
            L.append(f"- {ds}: {v['n']} in_main_set False items left out ({v['reason']}), listed in excluded_items.csv")
        for ds, mks in ad.get("invalid_runs_left_out", {}).items():
            L.append(f"- {ds}: left out for {', '.join(names.get(m, m) for m in mks)} (instrument gate failed on "
                     f"this dataset; that model's other datasets are kept, user decision D7)")
        for ds, d in ad["datasets"].items():
            for pair, per in d["pairs"].items():
                for mk, r in per.items():
                    if r.get("excluded_over_token_ceiling"):
                        L.append(f"- {ds} {pair}, {names.get(mk, mk)}: {r['excluded_over_token_ceiling']} items left "
                                 f"out before the run by the token ceiling")
                    if _dropped(r.get("auroc_difference_bootstrap")):
                        L.append(f"- {ds} {pair}, {names.get(mk, mk)}: AUROC difference"
                                 f"{_dropped(r['auroc_difference_bootstrap'])}")
        L.append("")
    elif ad:
        L.append(f"## Added datasets\n- {ad.get('status')}\n")
    if S.get("fp16_control"):
        f = S["fp16_control"]
        L.append("## 16-bit control")
        if not f.get("valid", True):
            L.append(f"- **{names.get(f['model_key'], f['model_key'])}: {f['status']}.** Failures: "
                     + "; ".join(f"{x['dataset']}: {x['gate']} ({x['count']})" for x in f["failures"])
                     + (f"; run summary problems: {f['run_summary_problems']}" if f.get("run_summary_problems") else ""))
        else:
            ch = f["changes_fp16_minus_nf4"]
            labels16 = {"accuracy_EN": "accuracy EN", "accuracy_ZH": "accuracy ZH", "mean_d": "mean d",
                        "ece_EN": "ECE EN", "ece_ZH": "ECE ZH"}

            def change(k, v):
                # accuracy and mean d in points; ECE stays a proportion and is labelled so (final-m3, 2026-11-14)
                if k.startswith("ece"):
                    return (f"{labels16.get(k, k)} {_sg(v['estimate'])} {_ci(v['ci95_boot'], 1, 3)} "
                            f"(a proportion)")
                return f"{labels16.get(k, k)} {_pts(v['estimate'])} points {_ci(v['ci95_boot'])}"

            L.append(f"- {names[f['model_key']]}: {f['n_common']} items in both runs ({f['missing_in_fp16']} main items "
                     f"lack a 16-bit pair); every instrument gate passed on the 16-bit rows. Changes bfloat16 minus "
                     f"4-bit NF4 (95% whole-image bootstrap intervals): "
                     + "; ".join(change(k, v) for k, v in ch.items()))
            r16 = f.get("fp16") or {}
            a16 = r16.get("auroc") or {}
            fdv = f.get("divergence_from_main") or {}
            if r16.get("n"):
                L.append(f"- The bfloat16 run on its own (its ZH-ZH against its own EN-EN, n = {r16['n']:,}): mean d "
                         f"{_pts(r16.get('mean_d'))} points {_ci(r16.get('ci95_t'))}, diverges from the main (NF4) "
                         f"result {_yn(fdv.get('mean_d'))}; H1c AUROC difference {_sg(a16.get('difference'))} "
                         f"{_ci(a16.get('ci95_boot'), 1, 3) if a16.get('ci95_boot') is not None else '(no interval)'}"
                         f"{_dropped(a16.get('bootstrap'))}, diverges from the main H1c result "
                         f"{_yn(fdv.get('auroc_difference'))}; accuracy difference "
                         f"{_pts(r16.get('accuracy_difference'))} points {_ci(r16.get('accuracy_difference_ci95'))}, "
                         f"ECE difference {_sg(r16.get('ece_difference'))} "
                         f"{_ci(r16.get('ece_difference_ci95'), 1, 3)}.")
        d4 = ((S["meta"].get("settings") or {}).get("decisions") or {}).get("D4")
        if d4:
            # one sentence (the recorded D4 text was printed and then said again; final-m3, 2026-11-14)
            L.append(f"- Precision (user decision D4, {d4.get('status')}, {d4.get('date')}): the 16-bit control ran in "
                     f"bfloat16 (run mode fp16_control), and the 4-bit main run used NF4 weights with float32 compute."
                     if "bfloat16" in str(d4.get("what")) and "float32" in str(d4.get("what"))
                     else f"- Precision (user decision D4, {d4.get('status')}, {d4.get('date')}): {d4.get('what')}.")
        L.append("")
    if S.get("mixed_model"):
        mm = S["mixed_model"]
        L.append("## Mixed-effects logistic model (secondary, enters no test)")
        L.append("Coefficients on the logit scale (coding -1/+1) with their mean-field variational posterior SD "
                 "(variational Bayes); the posterior SD is not a standard error, and the model enters no test.")
        for m in models:
            x = mm.get(m)
            if isinstance(x, dict) and "fixed_effects" in x:
                L.append(f"- {names[m]}: " + "; ".join(f"{k} {_sg(v['posterior_mean'])} (posterior SD "
                                                       f"{v['posterior_sd']:.3f})"
                                                       for k, v in x["fixed_effects"].items()))
        L.append("")
    L.append("## Secondary analysis not carried out")
    L.append("- Stated confidence on a free-generation sample (design_v1.tex, Validation and sensitivity analyses: "
             "'Two secondary analyses enter no test: stated confidence on a free-generation sample ... and a "
             "mixed-effects logistic model'): **not carried out**. No study run generated text (every run read the "
             "letter probabilities from one forward pass, max_new_tokens 0), so no input holds a stated confidence. "
             "The gap dates from the build of the runner and was noticed after the first full analysis. On "
             "2026-11-14 the author decided not to make a new run for it, so it stays not carried out "
             "(meta.analysis_deviations, id free-generation-not-run).")
    L.append("")
    dev = S["meta"].get("analysis_deviations") or []
    if dev:
        L.append("## Analysis rule changes (deviations; when each was decided is stated with it)")
        for d in dev:
            L.append(f"- **{d['id']}** ({d['source']}; {d['when']}): {d['what']}. Why: {d['why']}.")
        L.append("")
    L.append("## Notes")
    for n in S["meta"].get("notes", []):
        L.append(f"- {n}")
    text = "\n".join(L) + "\n"
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)
    return str(path)
