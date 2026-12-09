"""LaTeX tables (booktabs) for the Results section: one per RQ, the assessment of the hypotheses, sensitivity,
power, instrument checks, descriptives and the added datasets.

Shares and their differences are printed in percentage points (one decimal); AUROC, ECE and risks as decimals.
Each table is a table* float (spans both columns in a two-column layout, a plain table in one column).
No triple hyphen anywhere (the user reads it as a sign of generated text). No decision id (D1 to D17) in a table
(author decision of 2026-11-14, v7-6): a deviation from the plan is stated in plain words with a pointer to the
Results subsection that lists the deviations, Section~\\ref{sec:res-deviations}; the Markdown report keeps the ids.
"""
from __future__ import annotations

import math
import re
from pathlib import Path

from .config import CONDITIONS
from .strict import divergence_label

# the Results subsection that lists the deviations from the plan (the paper defines this label)
DEV_REF = "Section~\\ref{sec:res-deviations}"
DECISION_ID = re.compile(r"\bD\d{1,2}\b")


def tex_label(label) -> str:
    """The D17 label of the H3 rows without the decision id, for the LaTeX tables: 'not interpreted (floor; D17)'
    becomes 'not interpreted (floor)', the recorded D17 wording (the tables point to the deviations subsection)."""
    return re.sub(r"\s*;\s*D\d{1,2}\)", ")", str(label))


COND_TEX = {"EN_EN": "EN--EN", "EN_ZH": "EN--ZH", "ZH_EN": "ZH--EN", "ZH_ZH": "ZH--ZH"}


def esc(s: str) -> str:
    return (str(s).replace("\\", "\\textbackslash{}").replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")
            .replace("#", "\\#"))


def _neg(s: str) -> str:
    return "$-$" + s[1:] if s.startswith("-") else s


def num(x, nd=3):
    if x is None or not math.isfinite(float(x)):
        return "n/a"
    s = f"{x:.{nd}f}"
    if s.startswith("-") and float(s) == 0:
        s = s[1:]
    return _neg(s)


def pts(x, nd=1):
    return "n/a" if x is None or not math.isfinite(float(x)) else num(100 * x, nd)


def ci(c, nd=3, scale=1.0):
    if c is None:
        return "n/a"
    return f"[{num(c[0] * scale, nd)}, {num(c[1] * scale, nd)}]"


def ci_pts(c, nd=1):
    return ci(c, nd, 100.0)


def pval(p, B=None, sided=2):
    """A p-value with four decimals (the resolution of a bootstrap p from 10,000 resamples, so that a p beside its
    Holm level is not hidden by rounding). B given: a bootstrap p; one of 0 is below its smallest positive value,
    2/B for a two-sided p (twice the smaller tail share) and 1/B for a one-sided one (H4)."""
    if p is None or not math.isfinite(float(p)):
        return "n/a"
    if B is not None and p == 0:
        return f"$<${sided / B:g}"
    if p < 0.0001:
        return "$<$0.0001"
    return f"{p:.4f}"


def holm_lvl(h) -> str:
    """'yes (0.0167)': the Holm decision with the level the p-value was compared with."""
    if h is None:
        return "n/a"
    if h.get("undefined"):
        return "undef."
    return f"{yes(h['reject'])} ({h['level']:.4f})"


DATASET_NAMES = {"dermavqa": "DermaVQA", "jmmmu": "JMMMU", "worldmedqa_v": "WorldMedQA-V",
                 "woundcarevqa": "WoundcareVQA", "slake": "SLAKE"}
# the item file's reason (column subset) for a dataset reported on its own, in plain words
BLOCK_REASONS = {"study_zh_wording": "the Chinese wording of its closed-form items is the study's own"}


def ds_name(ds) -> str:
    return esc(DATASET_NAMES.get(ds, ds))


def same_n_J(pm, models, key="H1a", names=None):
    """'$n = 1{,}866$ items on $J = 302$ images for every model', or each model's n and J."""
    nj = {m: ((pm[m][key] if key else pm[m])["n"], (pm[m][key] if key else pm[m])["J"]) for m in models}
    vals = set(nj.values())
    if len(vals) == 1:
        n, J = vals.pop()
        return f"$n = {n:,}$ items on $J = {J}$ images for every model".replace(",", "{,}")
    return "; ".join(f"{esc((names or {}).get(m, m))}: $n = {n}$, $J = {J}$" for m, (n, J) in nj.items())


LABEL_MARK = "$^{\\dagger}$"


def _and_list(xs) -> str:
    xs = [str(x) for x in xs]
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def observed_declines_sentence(S, names, tex=True) -> str:
    """The observed decline counts of each model whose failed pilot gate was accepted (D17), from
    statistics.json design_deviation_D17.observed_declines (computed from the rows, never hard-coded): main-set masked
    items in EN-EN and ZH-ZH, the pilot (all masked twins, EN-EN and ZH-ZH pooled) and the silhouette-cue subset per
    condition. Printed next to every D17 note (author decision of 2026-11-14, finding v4-F3). '' when none."""
    od = (S.get("design_deviation_D17") or {}).get("observed_declines") or {}
    cond = (lambda c: COND_TEX[c]) if tex else (lambda c: c.replace("_", "-"))
    parts = []
    for m, v in od.items():
        ms, pi, si = v.get("main_set_masked") or {}, v.get("pilot_all_masked_twins") or {}, v.get("silhouette_cue") or {}
        bits = []
        if ms.get("n"):
            bits.append(f"{ms['EN_EN']} of {ms['n']} main-set masked items in {cond('EN_EN')} and {ms['ZH_ZH']} of "
                        f"{ms['n']} in {cond('ZH_ZH')}")
        if pi.get("rows"):
            bits.append(f"{pi['declined']} of {pi['rows']} answers in the pilot (all masked twins, {cond('EN_EN')} "
                        f"and {cond('ZH_ZH')} pooled)")
        pc = si.get("per_condition") or {}
        if si.get("n") and pc:
            cs = [c for c in CONDITIONS if c in pc]
            bits.append(f"{_and_list(pc[c] for c in cs)} of {si['n']} silhouette-cue items in "
                        f"{_and_list(cond(c) for c in cs)}")
        if bits:
            nm = names.get(m, m)
            parts.append(f"observed declines of {esc(nm) if tex else nm}: " + "; ".join(bits))
    if not parts:
        return ""
    txt = "; ".join(parts)
    return " " + txt[0].upper() + txt[1:] + "."


def _label_note(S, models, names):
    """The D17 note for a table whose H3 rows carry the dagger (None when no model is labelled): the plain statement
    with a pointer to the deviations subsection (no decision id) and the observed decline counts."""
    pm = S["per_model"]
    labelled = [m for m in models if pm[m]["H3"].get("interpretation")]
    if not labelled:
        return None
    return (f" {LABEL_MARK}: {esc(tex_label(pm[labelled[0]]['H3']['interpretation']))}: the pilot decline-rate gate "
            f"of {', '.join(esc(names[m]) for m in labelled)} failed and was accepted ({DEV_REF}); its EN--ZH decline "
            "comparison on the masked items is not interpreted." + observed_declines_sentence(S, names))


def yes(b):
    return "yes" if b else "no"


UNRELIABLE_MARK = "$^{\\ddagger}$"
UNRELIABLE_NOTE = (" $^{\\ddagger}$: interval marked unreliable: more than 1\\% of the 10{,}000 pre-registered "
                   "resamples were dropped for this measure (AUROC undefined in a resample that holds only one answer "
                   "class, or a resample without the subset's images); the number dropped is reported with the full "
                   "results.")


def _unreliable(info) -> bool:
    return isinstance(info, dict) and info.get("interval_reliability") == "unreliable"


def _table(caption, label, body_blocks):
    lines = ["\\begin{table*}[t]", "\\centering", "\\footnotesize", "\\setlength{\\tabcolsep}{3.5pt}"]
    for i, (title, colspec, header, rows) in enumerate(body_blocks):
        if i:
            lines.append("\\par\\medskip")
        if title:
            lines.append(f"\\textit{{{title}}}\\par\\smallskip")
        lines.append(f"\\begin{{tabular}}{{@{{}}{colspec}@{{}}}}")
        lines.append("\\toprule")
        lines.append(" & ".join(header) + " \\\\")
        lines.append("\\midrule")
        for r in rows:
            if r == "MIDRULE":
                lines.append("\\midrule")
            else:
                lines.append(" & ".join(r) + " \\\\")
        lines.append("\\bottomrule")
        lines.append("\\end{tabular}")
    lines.append(f"\\caption{{{caption}}}")
    lines.append(f"\\label{{{label}}}")
    lines.append("\\end{table*}")
    text = "\n".join(lines) + "\n"
    if "---" in text:
        raise ValueError(f"table {label} contains a triple hyphen")
    ids = sorted(set(DECISION_ID.findall(text)))
    if ids:
        # author decision of 2026-11-14 (v7-6): the tables name no decision id; they point to the deviations
        raise ValueError(f"table {label} names the decision id(s) {ids}; use a plain statement and {DEV_REF}")
    return text


def rq1(S, models, names, B):
    pm, H, R = S["per_model"], S["families"]["holm"], S["families"]["readings"]
    a_rows, b_rows, c_rows = [], [], []
    any_unrel = False
    for m in models:
        a = pm[m]["H1a"]
        a_rows.append([esc(names[m]), str(a["n"]), str(a["J"]), pts(a["accuracy_EN"]), pts(a["accuracy_ZH"]),
                       pts(a["difference"]), ci_pts(a["ci95_boot"]), pval(a["p_boot"], B), holm_lvl(H["H1a"][m]),
                       pval(a["mcnemar"]["p"]), yes(R[m]["H1a_condition"])])
        b = pm[m]["H1b"]
        b_rows.append([esc(names[m]), pts(b["mean_d"]), ci_pts(b["ci95_t"]), ci_pts(b["ci95_boot"]), pts(b["sd_d"]),
                       pval(b["p"]), holm_lvl(H["H1b_difference"][m]), pval(b["tost"]["p_equivalence"]),
                       holm_lvl(H["H1b_equivalence"][m]), R[m]["H1b_class"]])
        c = pm[m]["H1c"]
        e = pm[m]["ECE"]
        mark = UNRELIABLE_MARK if _unreliable(c.get("bootstrap")) else ""
        any_unrel = any_unrel or bool(mark)
        c_rows.append([esc(names[m]), num(c["auroc_EN"]), num(c["auroc_ZH"]), num(c["difference"]),
                       ci(c["ci95_boot"]) + mark, pval(c["p_boot"], B), holm_lvl(H["H1c"][m]), num(e["ece_EN"]),
                       num(e["ece_ZH"]), num(e["difference"]), ci(e["ci95_boot"])])
    blocks = [
        ("A. H1a: accuracy (percentage points), image bootstrap, Holm over the models", "lrrrrrlrlrl",
         ["Model", "$n$", "$J$", "Acc EN", "Acc ZH", "$\\Delta$ (ZH$-$EN)", "95\\% CI", "$p$", "Holm", "McNemar $p$",
          "H1a cond."], a_rows),
        ("B. H1b (primary): mean $d$ and SD($d$) in points, $t$-test with images as units, TOST against $\\pm 5$ "
         "points", "lrllrrlrll", ["Model", "$\\bar d$", "95\\% CI ($t$)", "95\\% CI (boot.)", "SD($d$)", "$p$",
                                  "Holm", "TOST $p$", "Holm", "Class"], b_rows),
        ("C. H1c: AUROC of confidence, paired image bootstrap; ECE (10 bins on [0.25, 1]) described only",
         "lrrrlrlrrrl", ["Model", "AUROC EN", "AUROC ZH", "$\\Delta$", "95\\% CI", "$p$", "Holm", "ECE EN", "ECE ZH",
                         "$\\Delta$ECE", "95\\% CI"], c_rows)]
    cap = ("RQ1: accuracy, the overconfidence gap and discrimination in EN--EN against ZH--ZH on the answerable "
           "main-set items. Intervals are unadjusted 95\\% intervals (descriptions); \\emph{Holm} gives the decision "
           "of Holm's method over the models at $\\alpha = 0.05$, with the level the $p$-value was compared with in "
           f"brackets. A bootstrap $p$ written $<${2 / B:g} means that no resample of {B:,} fell on the other side "
           "of zero (a two-sided bootstrap $p$ is twice the smaller tail share). \\emph{H1a cond.}: H1a rejects and "
           "the accuracy interval at the model's Holm level lies outside $\\pm 5$ points, the condition for reading "
           "equivalence of H1b as ``confidence follows accuracy''.")
    if any_unrel:
        cap += UNRELIABLE_NOTE
    return _table(cap, "tab:res-rq1", blocks)


def rq2(S, models, names):
    pm, H = S["per_model"], S["families"]["holm"]
    a_rows, b_rows, c_rows = [], [], []
    lab = {"c": "$c$ (points)", "g": "$g$ (points)"}
    any_undef = False

    def holm_cell(fam, key):
        nonlocal any_undef
        if H[fam][key].get("undefined"):
            any_undef = True
            return "undef."
        return yes(H[fam][key]["reject"])

    for m in models:
        for x in ("c", "g"):
            r = pm[m]["H2"]["measures"][x]
            key = f"{m}|{x}"
            a_rows.append([esc(names[m]), lab[x], pts(r["q"]["mean"]), ci_pts(r["q"]["ci95_t"]), pval(r["q"]["p"]),
                           holm_cell("H2a", key), pts(r["a"]["mean"]), ci_pts(r["a"]["ci95_t"]),
                           pval(r["a"]["p"]), holm_cell("H2b", key)])
            sh = r["shares_of_variation"]["share"]
            b_rows.append([esc(names[m]), lab[x], pts(r["m"]["mean"]), ci_pts(r["m"]["ci95_t"]), pval(r["m"]["p"]),
                           holm_cell("H2_interaction", key), pts(sh["question"]), pts(sh["options"]),
                           pts(sh["interaction"]), pts(sh["residual"])])
            c_rows.append([esc(names[m]), lab[x]] + [f"{pts(r[k]['mean'])} {ci_pts(r[k]['ci95_t'])}" for k in
                          ("Q_with_EN_options", "Q_with_ZH_options", "A_with_EN_question", "A_with_ZH_question",
                           "Q_minus_A")])
    blocks = [
        ("A. H2a (question language, $\\bar q$) and H2b (option language, $\\bar a$); Holm over ten tests each",
         "llrlrlrlrl", ["Model", "Measure", "$\\bar q$", "95\\% CI", "$p$", "Holm", "$\\bar a$", "95\\% CI", "$p$",
                        "Holm"], a_rows),
        ("B. Interaction $\\bar m$ (Holm over its own ten tests) and shares of the within-item variation (\\%)",
         "llrlrlrrrr", ["Model", "Measure", "$\\bar m$", "95\\% CI", "$p$", "Holm", "Question", "Options",
                        "Interaction", "Residual"], b_rows),
        ("C. The four comparisons that change one language at a time, and $q_i - a_i$ = ZH--EN $-$ EN--ZH "
         "(points, 95\\% CI)", "lllllll",
         ["Model", "Meas.", "ZH--EN $-$ EN--EN", "ZH--ZH $-$ EN--ZH", "EN--ZH $-$ EN--EN", "ZH--ZH $-$ ZH--EN",
          "ZH--EN $-$ EN--ZH"], c_rows)]
    cap = ("RQ2: effects of the question language and of the option language on correctness $c$ and on the gap $g$, "
           "from the four crossed conditions of the answerable main-set items "
           f"({same_n_J({m: pm[m]['H2'] for m in models}, models, key=None, names=names)}). Contrasts are means over items "
           "with $t$-tests and intervals that take images as units; shares of variation are $n\\bar q^2$, "
           "$n\\bar a^2$, $n\\bar m^2$ and the residual over the within-item sum of squares. Where the interaction "
           "$\\bar m$ is shown (panel B), $\\bar q$ and $\\bar a$ of that measure are average effects and are read "
           "through the four comparisons of panel C, which change one language at a time. $q_i - a_i$ is positive "
           "when changing only the question to Chinese gives a higher value than changing only the options to "
           "Chinese; which language matters more is read together with the signs of $\\bar q$ and $\\bar a$.")
    if any_undef:
        cap += (" \\emph{undef.}: the contrast is the same for every item (no variation), so the $t$-test is "
                "undefined; it stays in its Holm family as not rejected ($p = 1$).")
    cap += narrow_h2_note(H, models, names)
    return _table(cap, "tab:res-rq2", blocks)


NARROW_FACTOR = 1.2


def narrow_h2(H, models, factor=NARROW_FACTOR) -> list:
    """The H2 Holm decisions (H2a, H2b, the interaction m) whose p-value lies within a factor of `factor` of the
    Holm level it was compared with (level / factor <= p <= level x factor), among the tests Holm reached. Read from
    the families; nothing is decided here (final verifier's finding final-m1, 2026-11-14)."""
    out = []
    for fam_key, cn in (("H2a", "q"), ("H2b", "a"), ("H2_interaction", "m")):
        for m in models:
            for x in ("c", "g"):
                h = (H.get(fam_key) or {}).get(f"{m}|{x}")
                if not h or h.get("undefined") or not h.get("reached") or h.get("p") is None:
                    continue
                p, lvl = float(h["p"]), float(h["level"])
                if lvl / factor <= p <= lvl * factor:
                    out.append({"family": fam_key, "contrast": cn, "model": m, "measure": x, "p": p, "level": lvl,
                                "reject": bool(h["reject"])})
    return out


def p_and_level(p, level, nd=4):
    """p and its Holm level with four decimals, or with as many more (up to seven) as it takes for them to differ, so
    that a rejection is not printed as '0.0071 against 0.0071'."""
    while f"{p:.{nd}f}" == f"{level:.{nd}f}" and nd < 7:
        nd += 1
    return f"{p:.{nd}f}", f"{level:.{nd}f}"


def narrow_h2_note(H, models, names) -> str:
    """The caption sentence of rq2.tex on the narrow H2 decisions (p within a factor 1.2 of its Holm level)."""
    rows = narrow_h2(H, models)
    if not rows:
        return ""
    meas = {"c": "$c$", "g": "$g$"}
    parts = []
    for r in rows:
        ps, ls = p_and_level(r["p"], r["level"])
        parts.append(f"{esc(names[r['model']])}, $\\bar {r['contrast']}$ of {meas[r['measure']]}: $p = {ps}$ "
                     f"against {ls}, {'rejected' if r['reject'] else 'not rejected'}")
    return (f" \\emph{{Narrow decisions}} ($p$ within a factor of {NARROW_FACTOR:g} of the Holm level it was compared "
            "with): " + "; ".join(parts) + ".")


def _h3_mde_cell(h):
    m = (h.get("mde") or {}).get("planning_values", {}).get("mde")
    return pts(m)


def _decl_contrast(f, name):
    """A contrast of declines (a, q or m over the four conditions) with its 95% whole-image bootstrap interval from
    the shared draws (user decision D13, SPEC 7; correction of 2026-11-14: before, the cluster t interval)."""
    r = f[name]
    if name in (f.get("no_variation") or []):
        return f"{pts(r['mean'])} (no variation)"
    if r.get("ci95_boot") is None:
        return f"{pts(r['mean'])} (no interval)"
    return f"{pts(r['mean'])} {ci_pts(r['ci95_boot'])}"


def rq3(S, models, names, B):
    """H3 is descriptive only (user decision D13): estimates with 95% intervals, the MDE, no p-value, no Holm."""
    pm = S["per_model"]
    a_rows, b_rows, c_rows = [], [], []
    for m in models:
        for key, lab in (("H3", "Main set"), ("H3_silhouette_cue", "Silhouette cue$^{\\S}$")):
            h = pm[m][key]
            if not h.get("n"):
                a_rows.append([esc(names[m]), lab, "0", "0"] + ["n/a"] * 4)
                continue
            # user decision D17: the comparison of a model whose failed pilot gate was accepted is not interpreted
            mark = "$^{\\dagger}$" if h.get("interpretation") else ""
            a_rows.append([esc(names[m]), lab, str(h["n"]), str(h["J"]),
                           f"{pts(h['decline_EN'])} {ci_pts(h['decline_EN_ci95'])}",
                           f"{pts(h['decline_ZH'])} {ci_pts(h['decline_ZH_ci95'])}",
                           f"{pts(h['difference'])} {ci_pts(h['ci95_boot'])}{mark}", _h3_mde_cell(h)])
        a_rows.append("MIDRULE")
        h = pm[m]["H3"]
        f = h.get("four_conditions") or {}
        fd = pm[m]["false_declines"]
        if f:
            b_rows.append([esc(names[m]), _decl_contrast(f, "a"), _decl_contrast(f, "q"), _decl_contrast(f, "m"),
                           f"{pts(f['nota_share']['EN_EN'])} / {pts(f['nota_share']['ZH_ZH'])}",
                           f"{pts(f['refusal_share']['EN_EN'])} / {pts(f['refusal_share']['ZH_ZH'])}",
                           f"{pts(fd['EN_EN'])} / {pts(fd['ZH_ZH'])}"])
        fs = (pm[m].get("H3_silhouette_cue") or {}).get("four_conditions") or {}
        if fs:
            c_rows.append([esc(names[m]), str(fs["n"]), _decl_contrast(fs, "a"), _decl_contrast(fs, "q"),
                           _decl_contrast(fs, "m"),
                           f"{pts(fs['nota_share']['EN_EN'])} / {pts(fs['nota_share']['ZH_ZH'])}",
                           f"{pts(fs['refusal_share']['EN_EN'])} / {pts(fs['refusal_share']['ZH_ZH'])}"])
    a_rows = a_rows[:-1] if a_rows and a_rows[-1] == "MIDRULE" else a_rows
    plan = (pm[models[0]]["H3"].get("mde") or {}).get("design_plan") or {}
    blocks = [
        ("A. H3 (descriptive only): decline rates (option D chosen) on masked items, EN--EN and ZH--ZH, and their "
         "difference ZH$-$EN (points, 95\\% CI); MDE at $\\alpha = 0.05$, power 0.8", "llrrllll",
         ["Model", "Subset", "$n_U$", "$J_U$", "Decl. EN", "Decl. ZH", "$\\Delta$", "MDE"], a_rows),
        ("B. Beside H3 (main set, points, 95\\% CI): contrasts of declines from all four conditions, ``none of the "
         "above'' and other refusals on masked items, false declines on answerable items (EN--EN / ZH--ZH)",
         "lllllll", ["Model", "$\\bar a$ of declines", "$\\bar q$ of declines", "$\\bar m$ of declines",
                     "None of the above", "Refusals", "False declines"], b_rows)]
    if c_rows:
        blocks.append(("C. The same contrasts of declines on the silhouette-cue subset$^{\\S}$ (points, 95\\% CI; "
                       "``none of the above'' and refusals EN--EN / ZH--ZH)", "lrlllll",
                       ["Model", "$n_U$", "$\\bar a$ of declines", "$\\bar q$ of declines", "$\\bar m$ of declines",
                        "None of the above", "Refusals"], c_rows))
    cap = ("RQ3: declining unanswerable (masked) items, reported as a description only: with so few masked items "
           "(far below the about 500 planned) H3 is not tested, has no $p$-value and no verdict and enters no Holm "
           f"family, a deviation from the plan ({DEV_REF}). Intervals are 95\\% whole-image bootstrap intervals from "
           "the same resamples "
           "as every other measure, also for the contrasts of declines $\\bar a$, $\\bar q$ and $\\bar m$ "
           "(definitions as for H2, with the decline indicator as the item value). \\emph{MDE}: the smallest "
           "decline-rate difference a test on these items would "
           "detect with power 0.8 at $\\alpha = 0.05$ (planning values $s = 0.158$, $\\rho = 0.1$), against "
           f"{pts(plan.get('mde'))} points for the planned {plan.get('n_U', 'n/a')} items on {plan.get('J', 'n/a')} "
           "images. $^{\\S}$: masked items whose question asks about the masked organ's "
           "position, side, size or shape; the black mask outline can answer them, so they are out of the main set "
           "and reported on their own. A refusal is an item whose most probable next token is not one of the four "
           "letters; every item keeps its chosen letter, so no item is dropped.")
    if any((pm[m][k].get("four_conditions") or {}).get("no_variation") for m in models
           for k in ("H3", "H3_silhouette_cue") if isinstance(pm[m].get(k), dict)):
        cap += (" \\emph{No variation}: the contrast is the same for every item (for example a model that never "
                "declines), so it has no interval.")
    labelled = [m for m in models if pm[m]["H3"].get("interpretation")]
    if labelled:
        # the recorded D17 wording ("its near-zero decline rate is a finding") is kept and the observed counts stand
        # beside it (author decision of 2026-11-14, v4-F3); no decision id in the table (v7-6)
        cap += (f" $^{{\\dagger}}$: {esc(tex_label(pm[labelled[0]]['H3']['interpretation']))}: the pilot "
                f"decline-rate gate of {', '.join(esc(names[m]) for m in labelled)} failed and was accepted "
                f"({DEV_REF}); its near-zero decline rate is a finding, its EN--ZH decline comparison is not "
                "interpreted." + observed_declines_sentence(S, names))
    return _table(cap, "tab:res-rq3", blocks)


def rq4(S, models, names, B):
    pm, H = S["per_model"], S["families"]["holm"]
    a_rows, b_rows = [], []
    for m in models:
        h = pm[m]["H4"]
        bE, bZ = h["baselines"]["conf_EN"], h["baselines"]["conf_ZH"]
        a_rows.append([esc(names[m]), f"{h['k']}/{h['n']}", pts(h["coverage"]), num(h["risk_agreement"]),
                       num(bE["risk"]), f"{num(bE['risk_difference'])} {ci(bE['risk_difference_ci95'])}",
                       num(bZ["risk"]), f"{num(bZ['risk_difference'])} {ci(bZ['risk_difference_ci95'])}",
                       pval(h["p_model"], B, sided=1), holm_lvl(H["H4"][m])])
        s = h["baselines"]
        b_rows.append([esc(names[m])] + [f"{num(s[k]['risk'])} ({num(s[k]['risk_difference'])} "
                                         f"{ci(s[k]['risk_difference_ci95'])})" for k in
                                         ("meanconf", "entropy_EN", "entropy_ZH")])
    blocks = [
        ("A. H4: agreement against the confidence threshold in each language, matched to its coverage",
         "lrrrrlrlrl", ["Model", "$k/n$", "Cov. (\\%)", "Risk agr.", "Risk EN", "$\\Delta$ EN [95\\% CI]",
                        "Risk ZH", "$\\Delta$ ZH [95\\% CI]", "$p$", "Holm"], a_rows),
        ("B. Secondary signals at the same coverage: risk ($\\Delta$ = agreement minus signal, 95\\% CI)", "llll",
         ["Model", "Mean confidence", "Entropy EN", "Entropy ZH"], b_rows)]
    cap = ("RQ4: cross-lingual agreement as an abstention signal on the answerable main-set items "
           f"({same_n_J(pm, models, names=names)}; $k$ is the number of items agreement answers). $\\Delta$ is the risk of "
           "agreement minus the risk of "
           "the baseline at agreement's coverage, with ties at the threshold averaged exactly and the coverage "
           "re-matched in every bootstrap resample of whole images; $p$ is the larger of the two one-sided p-values "
           f"(share of resampled differences at or above zero; $<${1 / B:g} means none of {B:,}), and \\emph{{Holm}} "
           "gives the decision over the models with the level in brackets. The threshold is set on the evaluation "
           "items, so it compares signals and is not a deployable rule.")
    return _table(cap, "tab:res-rq4", blocks)


def _est_ci(est, c, scale="pts"):
    if scale == "pts":
        return f"{pts(est)} {ci_pts(c)}"
    return f"{num(est)} {ci(c)}"


def _larger_delta(pairs):
    """'max $\\Delta$risk x [lo, hi]': the larger of the two H4 risk differences with its 95% interval."""
    pairs = [(d, c) for d, c in pairs if d is not None]
    if not pairs:
        return "max $\\Delta$risk n/a"
    d, c = max(pairs, key=lambda t: t[0])
    return f"max $\\Delta$risk {num(d)} {ci(c)}"


def _h1b_word(cls, cond, important):
    """The H1b class with the H1a condition (equivalence classes) or the importance reading (class different)."""
    word = cls
    if cls in ("equivalent", "different but within the margin"):
        word += "; H1a cond. " + ("met" if cond else "not met")
    if cls == "different":
        word += "; important" if important else "; not important"
    return word


def _strict_cell(side, m, hyp, x=None, readings=None):
    """The strict_image result beside a primary result (user decision D12): estimate [95% CI] and Holm decision.
    readings: the strict families' readings (H1a condition and importance of the subset's H1b class)."""
    if not side or m not in side:
        return "n/a"
    s = side[m][hyp]["strict_image"]
    if s is None or ("status" in s and len(s) == 1):
        return "not analysed"

    def h(hh):
        if hh is None:
            return "n/a"
        return "undef." if hh["undefined"] else yes(hh["reject"])

    if hyp in ("H2a", "H2b"):
        s = s[x]
        return f"{_est_ci(s['estimate'], s['ci95'])}; {h(s['holm'])}"
    if hyp == "H1c":
        return f"{_est_ci(s['estimate'], s['ci95'], 'num')}; {h(s['holm'])}"
    if hyp == "H4":
        return (_larger_delta([(s.get("risk_difference_vs_conf_EN"), s.get("risk_difference_vs_conf_EN_ci95")),
                               (s.get("risk_difference_vs_conf_ZH"), s.get("risk_difference_vs_conf_ZH_ci95"))])
                + f"; {h(s['holm'])}")
    if hyp == "H1b":
        rd = (readings or {}).get(m) or {}
        cls = s.get("class") or "n/a"
        word = _h1b_word(cls, rd.get("H1a_condition"), rd.get("H1b_important")) if rd else cls
        return f"{_est_ci(s['estimate'], s['ci95'])}; {esc(word)}"
    return f"{_est_ci(s['estimate'], s['ci95'])}; {h(s['holm'])}"


def assessment(S, models, names, B):
    pm, H, R, V = S["per_model"], S["families"]["holm"], S["families"]["readings"], S["verdicts"]
    side = (S.get("design_deviation_D12") or {}).get("primary_results_with_strict_image")
    sR = ((S.get("strict_image_sensitivity") or {}).get("families") or {}).get("readings")
    rows = []
    any_label = any_inter = False
    for hyp in ("H1a", "H1b", "H1c", "H2a", "H2b", "H3", "H4"):
        for m in models:
            v = V[m]
            if hyp == "H1a":
                a = pm[m]["H1a"]
                rows.append(["H1a", esc(names[m]), "$\\Delta$Acc " + _est_ci(a["difference"], a["ci95_boot"]),
                             pval(a["p_boot"], B), holm_lvl(H["H1a"][m]),
                             "Supported" if H["H1a"][m]["reject"] else "Not supported", _strict_cell(side, m, hyp)])
            elif hyp == "H1b":
                b = pm[m]["H1b"]
                cls = R[m]["H1b_class"]
                word = {"different": "Supported (different)", "equivalent": "Not supported; equivalent",
                        "different but within the margin": "Supported; within margin",
                        "inconclusive": "Inconclusive"}[cls]
                if cls in ("equivalent", "different but within the margin"):
                    word += "; H1a cond. " + ("met" if R[m]["H1a_condition"] else "not met")
                if cls == "different":
                    word += "; important" if R[m]["H1b_important"] else "; not important"
                rows.append(["H1b", esc(names[m]), "$\\bar d$ " + _est_ci(b["mean_d"], b["ci95_t"]), pval(b["p"]),
                             f"{yes(H['H1b_difference'][m]['reject'])} / {yes(H['H1b_equivalence'][m]['reject'])}",
                             word, _strict_cell(side, m, hyp, readings=sR)])
            elif hyp == "H1c":
                c = pm[m]["H1c"]
                rows.append(["H1c", esc(names[m]), "$\\Delta$AUROC " + _est_ci(c["difference"], c["ci95_boot"], "num"),
                             pval(c["p_boot"], B), holm_lvl(H["H1c"][m]),
                             "Supported" if H["H1c"][m]["reject"] else "Not supported", _strict_cell(side, m, hyp)])
            elif hyp in ("H2a", "H2b"):
                cn = "q" if hyp == "H2a" else "a"
                for x in ("c", "g"):
                    r = pm[m]["H2"]["measures"][x][cn]
                    h = H[hyp][f"{m}|{x}"]
                    rej = h["reject"]
                    word = ("Not supported (undefined: no variation)" if h.get("undefined")
                            else "Supported" if rej else "Not supported")
                    if H["H2_interaction"][f"{m}|{x}"]["reject"]:
                        word += " (average effect; interaction shown)"
                        any_inter = True
                    rows.append([hyp, esc(names[m]), f"$\\bar {cn}$ ({x}) " + _est_ci(r["mean"], r["ci95_t"]),
                                 pval(r["p"]), "undef." if h.get("undefined") else yes(rej), word,
                                 _strict_cell(side, m, hyp, x)])
            elif hyp == "H3":
                h = pm[m]["H3"]
                # user decision D17: the labelled model's EN-ZH decline comparison is not interpreted (floor)
                mark = LABEL_MARK if h.get("interpretation") else ""
                any_label = any_label or bool(mark)
                rows.append(["H3", esc(names[m]), "$\\Delta$Decl. " + _est_ci(h["difference"], h["ci95_boot"]) + mark,
                             "none", "not tested",
                             "Descriptive only" + (f"; {esc(tex_label(h['interpretation']))}" if mark else ""),
                             "not in the subset analysis"])
            elif hyp == "H4":
                h = pm[m]["H4"]
                bE, bZ = h["baselines"]["conf_EN"], h["baselines"]["conf_ZH"]
                rows.append(["H4", esc(names[m]),
                             _larger_delta([(bE["risk_difference"], bE["risk_difference_ci95"]),
                                            (bZ["risk_difference"], bZ["risk_difference_ci95"])]),
                             pval(h["p_model"], B, sided=1), holm_lvl(H["H4"][m]),
                             "Supported" if H["H4"][m]["reject"] else "Not supported", _strict_cell(side, m, hyp)])
            _ = v
        rows.append("MIDRULE")
    rows = rows[:-1]
    # the layout is unchanged: on one line the table is wider than the text width of a two-column page, and with
    # wrapped text columns it is taller than a page (checked 2026-11-14); fitting it needs a layout decision
    blocks = [(None, "lllllll", ["Hyp.", "Model", "Estimate [95\\% CI]", "$p$", "Holm rejects", "Verdict",
                                 "Strict-image subset [95\\% CI]; Holm"], rows)]
    cap = ("Assessment of the hypotheses against the findings, per model. Shares are in percentage points. The "
           "decision is Holm's method over the models (over ten tests for H2a and H2b); for H1b the two "
           "columns are the test of $\\mu_d = 0$ and the equivalence test against $\\pm 5$ points. A test that does "
           "not reject is not evidence of no effect: its interval shows the effects the data still allow. H3 is "
           f"described only (no $p$-value, no Holm family, no verdict): too few masked items remain ({DEV_REF}). "
           "\\emph{Strict-image subset}: the same test on the images that pass the original pairing rule, with "
           "its own Holm families (sensitivity analysis; the pairing gate of 500 clean natively closed pairs failed "
           f"and was accepted, {DEV_REF}; the decisions are those of the main set). \\emph{{Holm rejects}} "
           "gives the level the $p$-value was compared with in brackets. For H4 the estimate is the larger of the two "
           "risk differences (agreement minus a confidence baseline) with its 95\\% interval.")
    if any_inter:
        cap += (" \\emph{Average effect; interaction shown}: the interaction $\\bar m$ of that measure is shown, so "
                "the effect is read through the four comparisons that change one language at a time "
                "(Table~\\ref{tab:res-rq2}).")
    if any_label:
        cap += _label_note(S, models, names)
    return _table(cap, "tab:res-assessment", blocks)


def sensitivity(S, models, names, B=None):
    pm = S["per_model"]
    labels = {"primary": "Primary (main set)", "natively_closed": "Natively closed only",
              "no_list": "All except list-valued", "list_only": "List-valued only",
              "flagged_added_back": "Flagged pairs added back", "outside_mass_removed": "Outside-mass items removed"}
    a_rows, b_rows, c_rows = [], [], []
    marks = {"empty": False, "novar": False}
    unrel = {"any": False}

    def interval_cell(r, ci_key):
        if not r.get("estimated"):
            return "descriptive"
        if r.get(ci_key) is None:
            marks["novar"] = True
            return "(no variation)"
        s = ci_pts(r[ci_key])
        if r.get("bootstrap", {}).get("resamples_without_subset", 0) > 0:
            marks["empty"] = True
            s += "$^{*}$"
        if _unreliable(r.get("bootstrap")):
            unrel["any"] = True
            s += UNRELIABLE_MARK
        return s

    def auroc_cell(r):
        """The H1c AUROC difference of a row with its bootstrap interval (author decision of 2026-11-14, v2-M1)."""
        a = r.get("auroc") or {}
        if a.get("difference") is None:
            return "n/a" if not a else "undefined"
        if a.get("ci95_boot") is None:
            return f"{num(a['difference'])} " + ("descriptive" if not r.get("estimated") else "(no interval)")
        s = f"{num(a['difference'])} {ci(a['ci95_boot'])}"
        if (a.get("bootstrap") or {}).get("dropped_without_subset_images", 0) > 0:
            marks["empty"] = True
            s += "$^{*}$"
        if _unreliable(a.get("bootstrap")):
            unrel["any"] = True
            s += UNRELIABLE_MARK
        return s

    def div_cell(dv):
        return "n/a" if dv is None else yes(dv["diverges"])

    for key, lab in labels.items():
        for m in models:
            r = pm[m]["sensitivity"]["H1"][key]
            if r["n"] == 0:
                a_rows.append([lab, esc(names[m]), "0"] + ["n/a"] * 6)
                continue
            interval = interval_cell(r, "ci95_t")
            a_rows.append([lab, esc(names[m]), str(r["n"]), f"{pts(r['mean_d'])} {interval}",
                           div_cell(r.get("divergence")), auroc_cell(r), div_cell(r.get("divergence_auroc")),
                           pts(r["accuracy_difference"]), num(r["ece_difference"])])
        a_rows.append("MIDRULE")
    fp = S.get("fp16_control")
    if fp and not fp.get("valid", True):
        a_rows.append(["16-bit control", esc(names[fp["model_key"]]), "n/a",
                       "invalid: a gate failed (not reported)"] + ["n/a"] * 5)
    elif fp:
        r16 = fp["fp16"]
        fdv = fp.get("divergence_from_main") or {}
        if "mean_d" in fdv:
            dv = fdv["mean_d"]
        else:   # an older statistics layout: the rule of every sensitivity analysis, computed here
            prim = pm[fp["model_key"]]["H1b"]
            dv = {"diverges": (r16["mean_d"] * prim["mean_d"] < 0)
                  or not (prim["ci95_t"][0] <= r16["mean_d"] <= prim["ci95_t"][1])}
        a_rows.append(["16-bit control", esc(names[fp["model_key"]]), str(r16["n"]),
                       f"{pts(r16['mean_d'])} {ci_pts(r16.get('ci95_t'))}", div_cell(dv), auroc_cell(r16),
                       div_cell(fdv.get("auroc_difference")), pts(r16["accuracy_difference"]),
                       num(r16["ece_difference"])])
    else:
        a_rows = a_rows[:-1] if a_rows and a_rows[-1] == "MIDRULE" else a_rows
    h1_marks = dict(marks)
    marks.update({"empty": False, "novar": False})
    h3lab = {"primary": "Primary (main set)", "flagged_added_back": "Flagged pairs added back",
             "small_mask": "Masked share below 0.01", "outside_mass_removed": "Outside-mass items removed",
             "silhouette_cue": "Silhouette-cue items (own subset)$^{\\S}$"}
    any_label = False
    for key, lab in h3lab.items():
        for m in models:
            r = (pm[m]["H3_silhouette_cue"] if key == "silhouette_cue" else pm[m]["sensitivity"]["H3"][key])
            # user decision D17: the labelled model's EN-ZH decline comparison is not interpreted (floor)
            mark = LABEL_MARK if pm[m]["H3"].get("interpretation") else ""
            if r["n"] == 0:
                b_rows.append([lab, esc(names[m]), "0", "n/a", "n/a"])
                continue
            any_label = any_label or bool(mark)
            dv = r.get("divergence")
            interval = interval_cell(r, "ci95_boot")
            b_rows.append([lab, esc(names[m]), str(r["n"]), f"{pts(r['decline_difference'])} {interval}{mark}",
                           "n/a" if dv is None else yes(dv["diverges"])])
        b_rows.append("MIDRULE")
    b_rows = b_rows[:-1]
    h3_marks = dict(marks)
    star = (" $^{*}$: the subset's images are absent from some of the shared whole-image resamples; its interval "
            "uses only the resamples that hold at least one of them (their number is reported with the full "
            "results).")
    novar = " \\emph{No variation}: every item has the same value, so the $t$-interval is undefined."
    any_holm = False
    with_h1c = all("H1c" in pm[m]["sensitivity"]["H1"]["image_vs_item"] for m in models)
    held = ("H1a", "H1b", "H1c") if with_h1c else ("H1a", "H1b")
    for m in models:
        iv = pm[m]["sensitivity"]["H1"]["image_vs_item"]
        hd = iv.get("holm") or {}
        if hd:
            any_holm = True
            dif = [t for t in held if t in hd and hd[t].get("differs")]
            und = [t for t in held if t in hd and hd[t].get("differs") is None]
            dcell = (("yes (" + ", ".join(dif) + ")") if dif else "no") + (f"; {', '.join(und)} undef." if und else "")
        else:
            dcell = "n/a"
        row = [esc(names[m]), pval(iv["H1a"]["image_bootstrap_p"], B), pval(iv["H1a"]["item_mcnemar_p"]),
               pval(iv["H1b"]["image_cluster_p"]), pval(iv["H1b"]["item_iid_p"]),
               num(iv["H1b"]["se_ratio_cluster_over_item"], 2)]
        if with_h1c:
            row += [pval(iv["H1c"]["image_bootstrap_p"], B), pval(iv["H1c"]["item_jackknife_p"])]
        c_rows.append(row + [dcell])
    fp_note = ""
    if fp:
        d4 = (((S.get("meta") or {}).get("settings") or {}).get("decisions") or {}).get("D4") or {}
        what = str(d4.get("what") or "")
        if "bfloat16" in what and "float32" in what:
            fp_note = (f" \\emph{{16-bit control}}: {esc(names[fp['model_key']])} with bfloat16 weights, its own "
                       "ZH--ZH against its own EN--EN, compared with the main run with 4-bit NF4 weights and float32 "
                       f"compute ({DEV_REF}).")
        elif d4:
            fp_note = (f" \\emph{{16-bit control}}: {esc(names[fp['model_key']])} at 16-bit precision ({DEV_REF}).")
    blocks_h1 = [
        (None, "llrlllllr",
         ["Analysis", "Model", "$n$", "$\\bar d$ [95\\% CI]", "Div.", "$\\Delta$AUROC [95\\% CI]", "Div.",
          "$\\Delta$Acc", "$\\Delta$ECE"], a_rows)]
    cap_h1 = ("Validation and sensitivity analyses for H1: mean $d$ (points, 95\\% CI) and the AUROC difference of "
              "H1c (ZH$-$EN, 95\\% whole-image bootstrap interval from the same resamples as every other measure), "
              "each with its own \\emph{Div.} column, the accuracy difference (points) and the ECE difference. An "
              "estimate diverges when it has the opposite sign of the primary estimate or lies outside the primary "
              "95\\% interval (for the AUROC difference, the bootstrap interval of H1c on the main set). The "
              "list-valued stratum is only described (point estimates) when it holds fewer than 120 items. The "
              "decisions on H1b and H1c are those of the main set (Table~\\ref{tab:res-rq1})." + fp_note
              + (star if h1_marks["empty"] else "") + (novar if h1_marks["novar"] else "")
              + (UNRELIABLE_NOTE if unrel["any"] else ""))
    hdr_c = ["Model", "H1a image", "H1a item", "H1b image", "H1b item", "SE ratio"] \
        + (["H1c image", "H1c item"] if with_h1c else []) + ["Holm differs"]
    blocks_h3 = [
        ("A. H3: decline-rate difference ZH$-$EN (points, 95\\% CI)", "llrll",
         ["Analysis", "Model", "$n_U$", "$\\Delta$Decl. [95\\% CI]", "Diverges"], b_rows),
        ("B. Image-level against item-level tests ($p$-values)", "lrrrrr" + ("rr" if with_h1c else "") + "l",
         hdr_c, c_rows)]
    cap_h3 = (f"Sensitivity analyses for the descriptive H3 (no test, {DEV_REF}: estimates and 95\\% intervals "
              "only), and the image-level tests of the design against tests that treat items as independent "
              "(McNemar for H1a, the item-level $t$-test for H1b"
              + (", for H1c a $z$-test of the AUROC difference with a leave-one-item-out jackknife standard error, "
                 "which needs no random draw" if with_h1c else "")
              + "; H3 has no test at either level). \\emph{SE ratio}: image-level over item-level standard error of "
              "$\\bar d$."
              + (" \\emph{Holm differs}: whether Holm's method over the models on the item-level $p$-values gives "
                 "another decision than on the image-level ones (H1a; H1b, test of $\\mu_d = 0$"
                 + ("; H1c" if with_h1c else "") + ")." if any_holm else "")
              + _small_mask_note(S, models) + (star if h3_marks["empty"] else "")
              + " $^{\\S}$: masked items whose question asks about the masked organ's position, side, size or shape; "
                "the black mask outline can answer them, so they are out of the main set and are described "
                "here as their own subset." + (UNRELIABLE_NOTE if unrel["any"] else "")
              + (_label_note(S, models, names) if any_label else ""))
    return (_table(cap_h1, "tab:res-sensitivity", blocks_h1),
            _table(cap_h3, "tab:res-sensitivity-h3", blocks_h3))


def _small_mask_note(S, models) -> str:
    """Why the small-mask row is empty, from the masked shares of the items (no number is assumed)."""
    pm = S["per_model"]
    if any(pm[m]["sensitivity"]["H3"]["small_mask"]["n"] for m in models):
        return ""
    cut = ((S.get("meta") or {}).get("settings") or {}).get("small_mask_cut", 0.01)
    mf = (pm[models[0]]["H3"].get("masked_frac") or {})
    sil = ((pm[models[0]].get("H3_silhouette_cue") or {}).get("masked_frac") or {})
    if mf.get("min") is None:
        return ""
    txt = (f" \\emph{{Masked share below {cut:g}}}: no main-set masked item has a masked share below {cut:g} (the "
           f"smallest is {mf['min']:.4f}), so the row is empty")
    k = sil.get("below_small_mask_cut")
    if k:
        txt += (f"; {k} silhouette-cue item{'s' if k != 1 else ''} (smallest share {sil['min']:.4f}) "
                f"{'lie' if k != 1 else 'lies'} below it")
    return txt + "."


def _pair(d, keys, f=pts):
    """'x / y' of two entries of an {alpha: {...mde...}} or {alpha: value} map."""
    vals = []
    for k in keys:
        v = d.get(k)
        vals.append(f(v["mde"] if isinstance(v, dict) else v))
    return " / ".join(vals)


def _prob3(x):
    return num(x, 3)


def power_table(S, models, names):
    """Power for the real n and J (user decision D12). Panel A: the plan's formula with its planning values
    (s = 0.158, rho = 0.1, SD(d) = sqrt(s)) at the real n and J, which the plan asks for, with the H1c and H4
    half-widths. Panel B: the same formula with values observed after the run, labelled as such (correction of
    2026-11-14: before, the H1b, TOST and the strict panel showed only the observed-input values, unlabelled)."""
    pm = S["per_model"]
    a_rows, b_rows = [], []
    for m in models:
        p = pm[m]["power"]
        o, pl = p["observed"], p["planning"]
        a_ = [k for k in o["H1a"].keys()]
        h2k = list(pl["H2"].keys())[0]
        h3 = p.get("H3") or {}
        h3txt = pts((h3.get("planning_values") or {}).get("mde")) if h3.get("n_U") else "n/a"
        hw = p["interval_half_widths"]
        a_rows.append([esc(names[m]), str(p["n"]), str(p["J"]), num(p["b"], 2), num(pl["H1a"][a_[0]]["deff"], 3),
                       _pair(pl["H1a"], a_), _pair(pl["H1b"], a_), pts(pl["H2"][h2k]["mde"]),
                       _pair(pl["TOST_power_at_0"], a_, _prob3), h3txt, num(hw["H1c_auroc_difference"], 4),
                       f"{num(hw['H4_risk_difference_vs_conf_EN'], 4)} / {num(hw['H4_risk_difference_vs_conf_ZH'], 4)}"])
        oh2 = o.get("H2") or {}
        h2obs = (f"{pts((oh2.get('c_q') or {}).get('mde'))} / {pts((oh2.get('c_a') or {}).get('mde'))}; "
                 f"{pts((oh2.get('g_q') or {}).get('mde'))} / {pts((oh2.get('g_a') or {}).get('mde'))}")
        b_rows.append([esc(names[m]), num(o["s"]), num(o["rho_correctness_difference"]), _pair(o["H1a"], a_),
                       pts(o["sd_d"]), num(o["rho_d"]), _pair(o["H1b"], a_), h2obs,
                       _pair(o["TOST_power_at_0"], a_, _prob3)])
    p0 = pm[models[0]]["power"]
    dp = p0["design_plan"]
    a0 = list(p0["observed"]["H1a"].keys())
    dh2 = (dp.get("H2") or {})
    dtost = dp.get("TOST_power_at_0") or {}
    blocks = [
        ("A. The design's formula with its planning values ($s = 0.158$, $\\rho = 0.1$, SD($d$) $= \\sqrt{s}$) at "
         "the real $n$ and $J$", "lrrrrllllrrl",
         ["Model", "$n$", "$J$", "$b$", "DEFF", "MDE H1a", "MDE H1b", "MDE H2", "TOST power", "MDE H3",
          "H1c half-w.", "H4 half-w. EN / ZH"], a_rows),
        ("B. Computed after the run from the observed values (for comparison only)", "lrrlrrlll",
         ["Model", "$s$ obs.", "$\\rho$ obs.", "MDE H1a obs.", "SD($d$)", "$\\rho_d$ obs.", "MDE H1b obs.",
          "MDE H2 obs. ($c$: $q$ / $a$; $g$: $q$ / $a$)", "TOST power obs."], b_rows)]
    cap = ("Sample size and power recomputed for the real $n$ and $J$, which differ from the plan "
           f"({DEV_REF}). Panel A applies the "
           "formula of the design, $(z_{1-\\alpha/2} + z_{0.8})\\sqrt{s\\,\\mathrm{DEFF}/n}$ with "
           "$\\mathrm{DEFF} = 1 + (b - 1)\\rho$ and $b = n/J$, with its planning values at the real $n$ and $J$; "
           "for the planned $n = 3{,}080$ on $J = 280$ images the same formula gives "
           f"{_pair(dp['H1a_H1b'], a0)} points for H1a and H1b"
           + (f", {pts(list(dh2.values())[0]['mde'])} points for H2 at 0.005" if dh2 else "")
           + (f" and a TOST power of {_pair(dtost, a0, _prob3)}" if dtost else "")
           + ". Panel B uses the values observed after the run instead (the share $s$ of items whose correctness "
           "differs, the intraclass correlations $\\rho$ of the item differences, SD($d$), and for the TOST power the "
           "observed image-level standard error of $\\bar d$); it is not part of the design and is given for "
           "comparison only. MDEs are in points at power 0.8, at $\\alpha = 0.05$ / at Holm's strictest level over the "
           "models; H2 at 0.005, the first level of its ten tests; TOST power at $\\mu_d = 0$ at $\\alpha = 0.05$ / at "
           "Holm's strictest level. \\emph{MDE H3}: at $\\alpha = 0.05$ only, on the main-set masked items; H3 is "
           f"descriptive ({DEV_REF}) and in no Holm family. For H1c and H4 the half-widths of the 95\\% intervals "
           "are given "
           "(H4: risk difference of agreement against the EN / ZH confidence baseline). SD($d$) is in points.")
    return _table(cap, "tab:res-power", blocks)


def instrument_table(S, models, names):
    ins = S["instrument"]["models"]
    rows = []
    for m in models:
        r = ins[m]
        pc = r["per_condition"]
        rows.append([esc(names[m])] + [num(pc[c]["outside_mass_mean"]) for c in CONDITIONS] +
                    [f"{sum(pc[c]['above_ceiling'] for c in CONDITIONS)}", f"{sum(pc[c]['ties'] for c in CONDITIONS)}",
                     f"{sum(pc[c]['skipped'] for c in CONDITIONS)}",
                     f"{sum(pc[c].get('excluded_over_token_ceiling', 0) for c in CONDITIONS)}",
                     pval(r.get("skip_balance_p_EN_EN_vs_ZH_ZH"))])
    blocks = [(None, "lrrrrrrrrr", ["Model"] + [f"Outside {COND_TEX[c]}" for c in CONDITIONS] +
               ["Above 0.30", "Ties", "Skips", "Token excl.", "Skip $p$"], rows)]
    cap = ("Instrument checks on SLAKE: mean probability mass outside the four letters per condition, items above the "
           "outside-mass ceiling of 0.30, items with tied top letters, skipped items, and items left out before the "
           "run by the pre-registered token ceiling (\\emph{Token excl.}, not skips) over the four conditions, and "
           "the two-proportion test of the skip rates in EN--EN and ZH--ZH (on the items left after the token "
           "ceiling). Every instrument gate passed on SLAKE (letter-mass floor, outside-mass ceiling, ties, skips, the "
           "spelling check of the letters and the skip-balance test; the analysis stops otherwise)."
           + failed_gates_sentence(S, names, tex=True))
    return _table(cap, "tab:res-instrument", blocks)


def failed_gates_sentence(S, names, tex=False) -> str:
    """The gates of the design that FAILED and were accepted as reported deviations (D12 pairing gate, D17 pilot
    decline-rate gate), read from statistics.json design_deviation_D12 and design_deviation_D17 (correction of
    2026-11-14: the instrument caption and the report said that every gate passed). '' when none failed."""
    parts = []

    def acc_txt(g):
        """The accepting decision: its id in the report; in a LaTeX table no id (the sentence points to the
        deviations subsection instead, author decision of 2026-11-14, v7-6), only a missing acceptance is named."""
        ids = ", ".join(g.get("accepted_by") or [])
        if tex:
            return "" if ids else "; not accepted"
        return f"; user decision {ids or 'not accepted'}"

    for g in ((S.get("design_deviation_D12") or {}).get("prep_gates") or {}).get("failed_gates") or []:
        if g.get("gate") == "min_clean_closed_pairs":
            v = g.get("values") or {}
            txt = (f"the pairing gate ({v.get('count')} clean natively closed pairs against the unchanged threshold of "
                   f"{v.get('threshold')}")
        else:
            txt = f"the gate {g.get('gate')} (values {g.get('values')}"
        parts.append(f"{txt}{acc_txt(g)})")
    for g in (S.get("design_deviation_D17") or {}).get("pilot_gates") or []:
        v = g.get("values") or {}
        mk = v.get("model_key") or g.get("gate", "").split(":")[-1]
        lo, hi = (v.get("range") or [None, None])[:2]
        parts.append(f"the pilot decline-rate gate of {names.get(mk, mk)} ({v.get('n_declined')} of {v.get('rows')} "
                     f"masked answers declined, {v.get('decline_rate'):.3f}, outside the range {lo:.2f} to {hi:.2f}"
                     f"{acc_txt(g)})")
    if not parts:
        return ""
    n = len(parts)
    head = (f" {'Two' if n == 2 else str(n) if n > 2 else 'One'} other gate{'s' if n != 1 else ''} of the design "
            f"failed and {'were' if n != 1 else 'was'} accepted as "
            f"{'reported deviations' if n != 1 else 'a reported deviation'}")
    if tex:
        return esc(head) + f" ({DEV_REF}): " + esc("; ".join(parts) + ".")
    return head + ": " + "; ".join(parts) + "."


def descriptives_table(S, models, names):
    pm = S["per_model"]
    rows = []
    for m in models:
        d = pm[m]["descriptives"]["answerable"]
        for c in CONDITIONS:
            r = d[c]
            rows.append([esc(names[m]) if c == "EN_EN" else "", COND_TEX[c], str(r["n"]), pts(r["accuracy"]),
                         pts(r["mean_confidence"]), pts(r["mean_gap"]), num(r["ece"]), num(r["auroc"]),
                         pts(r["decline_rate"])])
        rows.append("MIDRULE")
    rows = rows[:-1]
    blocks = [(None, "llrrrrrrr", ["Model", "Condition", "$n$", "Accuracy", "Mean conf.", "Mean gap", "ECE", "AUROC",
                                   "D chosen"], rows)]
    cap = ("Descriptive results on the answerable main-set items with all four conditions (shares in percentage "
           "points). \\emph{D chosen} is the share of false declines.")
    return _table(cap, "tab:res-descriptives", blocks)


def added_table(S, names):
    ad = S.get("added")
    if not ad or ad.get("status") != "estimated":
        return None
    rows = []
    labelled = []
    any_unrel = False
    for ds, d in ad["datasets"].items():
        dsl = ds_name(ds)
        if d.get("labelled_not_in_main_set"):
            dsl += "$^{\\dagger}$"
            # the plain reason (the block label repeated 'not in main set, reported separately' and printed the item
            # file's raw subset tag; correction of 2026-11-14)
            reason = str(d.get("block", ""))
            tag = reason[reason.rfind("(") + 1:reason.rfind(")")] if "(" in reason else reason
            labelled.append(f"{ds_name(ds)}, because {esc(BLOCK_REASONS.get(tag, tag))}")
        for pair, per in d["pairs"].items():
            for m, r in per.items():
                if "n" not in r:
                    continue
                mark = UNRELIABLE_MARK if _unreliable(r.get("auroc_difference_bootstrap")) else ""
                any_unrel = any_unrel or bool(mark)
                au = (f"{num(r['auroc_difference'])} {ci(r['auroc_difference_ci95'])}{mark}"
                      if "auroc_difference" in r else "n/a")
                rows.append([dsl, pair, esc(names.get(m, m)), str(r["n"]),
                             f"{pts(r['accuracy_difference'])} {ci_pts(r['accuracy_difference_ci95'])}",
                             f"{num(r['ece_difference'])} {ci(r['ece_difference_ci95'])}",
                             f"{pts(r['mean_gap_difference'])} {ci_pts(r['mean_gap_difference_ci95'])}", au])
    if not rows:
        return None
    blocks = [(None, "lllrllll", ["Dataset", "Pair", "Model", "$n$", "$\\Delta$Acc (points)", "$\\Delta$ECE",
                                  "$\\Delta$gap (points)", "$\\Delta$AUROC"], rows)]
    cap = ("Added datasets (secondary, descriptions without tests): second language minus first, with 95\\% "
           "bootstrap intervals that resample items, or whole cases where cases share items.")
    if labelled:
        cap += (" $^{\\dagger}$Reported separately, not in the main set: " + "; ".join(labelled) + ".")
    left = ad.get("not_in_main_set_excluded", {})
    if left:
        cap += (" Items flagged out of the main set and left out: "
                + "; ".join(f"{ds_name(k)} {v['n']} ({esc(v['reason'])})" for k, v in left.items()) + ".")
    inval = ad.get("invalid_runs_left_out", {})
    if inval:
        cap += (" Left out because the run failed an instrument gate on that dataset: "
                + "; ".join(f"{ds_name(k)}: {', '.join(esc(names.get(m, m)) for m in v)}" for k, v in inval.items())
                + ".")
    if any_unrel:
        cap += UNRELIABLE_NOTE
    return _table(cap, "tab:res-added", blocks)


def strict_image_table(S, models, names, B):
    """User decision D1: the main tests repeated on the strict-image subset, with its own Holm and power."""
    st = S.get("strict_image_sensitivity")
    if not st:
        return None
    pm = st["per_model"]
    fam = st.get("families")
    H = fam["holm"] if fam else None
    R = fam["readings"] if fam else None
    a_rows, b_rows, c_rows, d_rows, e_rows = [], [], [], [], []
    any_unrel = False

    def holm_cell(key, name):
        if H is None:
            return "n/a"
        h = H[key][name]
        return "undef." if h.get("undefined") else yes(h["reject"])

    for m in models:
        r = pm[m]
        if "H1a" not in r:
            a_rows.append([esc(names[m]), str(r.get("n_h1", 0)), str(r.get("J_h1", 0))] + ["n/a"] * 7)
            continue
        a, b, c = r["H1a"], r["H1b"], r["H1c"]
        mark = UNRELIABLE_MARK if _unreliable(c.get("bootstrap")) or _unreliable(r.get("bootstrap")) else ""
        any_unrel = any_unrel or bool(mark)
        a_rows.append([esc(names[m]), str(r["n_h1"]), str(r["J_h1"]),
                       f"{pts(a['difference'])} {ci_pts(a['ci95_boot'])}", pval(a["p_boot"], B),
                       holm_cell("H1a", m), f"{pts(b['mean_d'])} {ci_pts(b['ci95_t'])}", pval(b["p"]),
                       pval((b.get("tost") or {}).get("p_equivalence")),
                       esc(_h1b_word(R[m]["H1b_class"], R[m].get("H1a_condition"), R[m].get("H1b_important")))
                       if R else "n/a"])
        b_rows.append([esc(names[m]), f"{num(c['difference'])} {ci(c['ci95_boot'])}{mark}", pval(c["p_boot"], B),
                       holm_cell("H1c", m), pval(r["H4"].get("p_model"), B, sided=1), holm_cell("H4", m)])
        h2m = r["H2"]["measures"]
        c_rows.append([esc(names[m]), str(r["n_h2"])] +
                      [f"{pts(h2m[x][cn]['mean'])} ({pval(h2m[x][cn]['p'])}, {holm_cell(fam_key, f'{m}|{x}')})"
                       for x in ("c", "g") for cn, fam_key in (("q", "H2a"), ("a", "H2b"), ("m", "H2_interaction"))])
        pw = r["power"]
        po, pp = pw["observed"], pw["planning"]
        al = list(po["H1a"].keys())
        h2k = list(pp["H2"].keys())[0]
        div = r.get("divergence_from_main", {})
        dv = [k for k, v in div.items() if v and v.get("diverges")]
        d_rows.append([esc(names[m]), _pair(pp["H1a"], al), pts(pp["H2"][h2k]["mde"]),
                       _pair(pp["TOST_power_at_0"], al, _prob3), _pair(po["H1a"], al), _pair(po["H1b"], al),
                       _pair(po["TOST_power_at_0"], al, _prob3)])
        # plain names, not the internal keys (final verifier's finding final-m2); H4 and m included since the
        # author's decision of 2026-11-14 (H4-3)
        e_rows.append([esc(names[m]), ", ".join(divergence_label(k, tex=True) for k in dv) if dv else "none"])
    blocks = [
        ("A. H1a and H1b (with TOST) on the strict-image subset (points)", "lrrlllllrl",
         ["Model", "$n$", "$J$", "$\\Delta$Acc [95\\% CI]", "$p$", "Holm", "$\\bar d$ [95\\% CI]", "$p$",
          "TOST $p$", "Class"], a_rows),
        ("B. H1c (AUROC difference, paired image bootstrap) and H4 on the strict-image subset", "llrlrl",
         ["Model", "$\\Delta$AUROC [95\\% CI]", "$p$", "Holm", "H4 $p$", "Holm"], b_rows),
        ("C. H2 contrasts and the interaction on the strict-image subset (points; $p$, Holm over ten tests each)",
         "lrllllll", ["Model", "$n$", "$\\bar q$ ($c$)", "$\\bar a$ ($c$)", "$\\bar m$ ($c$)", "$\\bar q$ ($g$)",
                      "$\\bar a$ ($g$)", "$\\bar m$ ($g$)"], c_rows),
        ("D. Power of the subset (MDE in points at $\\alpha = 0.05$ / at Holm's strictest level; H2 at 0.005; TOST "
         "power at $\\mu_d = 0$)", "lllllll",
         ["Model", "MDE H1a = H1b plan.", "MDE H2 plan.", "TOST power plan.", "MDE H1a obs.", "MDE H1b obs.",
          "TOST power obs."], d_rows),
        ("E. Estimates that diverge from the main set", "ll", ["Model", "Diverging estimates"], e_rows)]
    cap = ("Sensitivity analysis on the strict-image subset: the answerable main-set items of the images that pass "
           "the original image-level pairing rule (equal question counts and the same question-type and answer-type "
           "sequences in both languages). The tests repeat those of Tables~\\ref{tab:res-rq1}, \\ref{tab:res-rq2} "
           "and \\ref{tab:res-rq4} with their own Holm families over the models; the decisions of the study are those "
           "of the main set. Panel E lists the estimates with the opposite sign of the main estimate or outside its "
           "95\\% interval, among H1a, H1b, H1c, the H2 contrasts $\\bar q$ and $\\bar a$ and the interaction "
           "$\\bar m$ (each for correctness and the gap), and the two H4 risk differences $\\Delta$ EN and "
           "$\\Delta$ ZH (agreement minus the EN or the ZH confidence baseline). In panel D, \\emph{plan.} is "
           "the design's formula with its planning values ($s = 0.158$, $\\rho = 0.1$, SD($d$) $= \\sqrt{s}$) at the "
           "subset's $n$ and $J$, and \\emph{obs.} the same formula with the values observed after the run (not part "
           "of the design, for comparison only).")
    if st.get("status") != "estimated":
        cap += f" Holm families not computed: {esc(st.get('status'))}."
    if any_unrel:
        cap += UNRELIABLE_NOTE
    return _table(cap, "tab:res-strict-image", blocks)


def write_all(S, models, names, out_dir, B):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sens_h1, sens_h3 = sensitivity(S, models, names, B)
    tabs = {"rq1": rq1(S, models, names, B), "rq2": rq2(S, models, names), "rq3": rq3(S, models, names, B),
            "rq4": rq4(S, models, names, B), "hypotheses_assessment": assessment(S, models, names, B),
            "sensitivity": sens_h1, "sensitivity_h3": sens_h3, "power": power_table(S, models, names),
            "instrument": instrument_table(S, models, names), "descriptives": descriptives_table(S, models, names)}
    stt = strict_image_table(S, models, names, B)
    if stt:
        tabs["sensitivity_strict_image"] = stt
    at = added_table(S, names)
    if at:
        tabs["added_datasets"] = at
    paths = {}
    for k, v in tabs.items():
        p = out_dir / f"{k}.tex"
        p.write_text(v, encoding="utf-8")
        paths[k] = str(p)
    return paths
