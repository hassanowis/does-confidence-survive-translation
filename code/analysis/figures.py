"""Figures for the Results section (PDF for the paper, PNG for a quick look).

Palette: categorical slots 1-3 of the dataviz reference palette (blue #2a78d6 = English, orange #eb6834 = Chinese,
aqua #1baf7a = third series), validated all-pairs in light mode (CVD dE 9.2, normal-vision dE 24.0); aqua is below
3:1 contrast, so every aqua series also carries a legend entry and its own marker. Text stays in ink colours.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
LANG_COLOR = {"EN": BLUE, "ZH": ORANGE}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.6, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.grid": True, "grid.linestyle": "-", "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight", "pdf.fonttype": 42,
})


def _save(fig, out_dir: Path, name: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ("pdf", "png"):
        p = out_dir / f"{name}.{ext}"
        fig.savefig(p)
        paths.append(str(p))
    plt.close(fig)
    return paths


def reliability(per_model, models, names, out_dir):
    fig, axes = plt.subplots(2, len(models), figsize=(2.3 * len(models), 5.2), sharex=True, sharey=True,
                             squeeze=False)
    for j, m in enumerate(models):
        ece = per_model[m]["ECE"]
        for i, lang in enumerate(("EN", "ZH")):
            ax = axes[i, j]
            bins = ece[f"reliability_{lang}"]
            lo = np.array([b["lo"] for b in bins])
            hi = np.array([b["hi"] for b in bins])
            acc = np.array([np.nan if b["accuracy"] is None else b["accuracy"] for b in bins])
            ax.plot([0.25, 1], [0.25, 1], color=INK2, linewidth=0.8, zorder=1)
            ax.bar((lo + hi) / 2, np.nan_to_num(acc), width=(hi - lo) * 0.85, color=LANG_COLOR[lang],
                   edgecolor="none", zorder=2)
            # the number of items in each bin, so that a bar resting on one or a few items is not read like one
            # resting on most of them (ECE weights each bin by its share of items; added 2026-11-14). Since the final
            # verifier's finding final-m3 (2026-11-14) the counts stand in a row above the axes, outside the bars,
            # at 6.5 pt (before: 4.5 pt inside the axes, over bars that reach the top)
            for xb, nb in zip((lo + hi) / 2, (b["n"] for b in bins)):
                ax.text(xb, 1.02, f"{nb}", transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                        fontsize=6.5, rotation=90, color=INK, clip_on=False)
            ax.set_xlim(0.25, 1)
            ax.set_ylim(0, 1)
            ax.set_title(f"{names[m]}, {lang}-{lang}\nECE {ece[f'ece_{lang}']:.3f}", fontsize=7.5, color=INK,
                         pad=24)
            if j == 0:
                ax.set_ylabel("Accuracy in bin")
            if i == 1:
                ax.set_xlabel("Confidence")
    fig.suptitle("Reliability diagrams (10 equal bins on [0.25, 1]; line = perfect calibration; numbers above each "
                 "panel = items in each bin)", fontsize=8.5, color=INK)
    fig.tight_layout()
    return _save(fig, out_dir, "reliability")


def d_distribution(d_by_model, per_model, models, names, delta, out_dir):
    fig, axes = plt.subplots(1, len(models), figsize=(2.3 * len(models), 2.4), sharey=False, squeeze=False)
    for j, m in enumerate(models):
        ax = axes[0, j]
        d = d_by_model[m]
        ax.axvspan(-delta, delta, color=GRID, zorder=0, linewidth=0)
        ax.hist(d, bins=np.linspace(-2, 2, 81), color=BLUE, edgecolor="white", linewidth=0.4, zorder=2)
        b = per_model[m]["H1b"]
        ax.axvline(b["mean_d"], color=INK, linewidth=1.0, zorder=3)
        ax.set_xlim(-1.6, 1.6)
        ax.set_title(f"{names[m]}\nmean d = {b['mean_d']:.3f} [{b['ci95_t'][0]:.3f}, {b['ci95_t'][1]:.3f}]",
                     fontsize=7.5, color=INK)
        ax.set_xlabel("d = g(ZH) - g(EN)")
        if j == 0:
            ax.set_ylabel("Items")
    fig.suptitle(f"Distribution of d per model (grey band = equivalence margin +-{delta}; line = mean)",
                 fontsize=8.5, color=INK)
    fig.tight_layout()
    return _save(fig, out_dir, "d_distribution")


def risk_coverage(per_model, models, names, out_dir, name="risk_coverage", h4_key="H4", langs=("EN", "ZH")):
    fig, axes = plt.subplots(1, len(models), figsize=(2.4 * len(models), 2.7), sharey=True, squeeze=False)
    l1, l2 = langs
    styles = [(f"conf_{l1}", f"Confidence {l1}", BLUE, "-"), (f"conf_{l2}", f"Confidence {l2}", ORANGE, "-"),
              ("meanconf", "Mean confidence", AQUA, "-"), (f"entropy_{l1}", f"Entropy {l1}", BLUE, ":"),
              (f"entropy_{l2}", f"Entropy {l2}", ORANGE, ":")]
    for j, m in enumerate(models):
        ax = axes[0, j]
        h4 = per_model[m][h4_key]
        for key, label, col, ls in styles:
            cv = h4["curves"][key]
            ax.plot(cv["coverage"], cv["risk"], color=col, linestyle=ls, linewidth=1.2, label=label)
        ax.plot([h4["coverage"]], [h4["risk_agreement"]], marker="o", markersize=6, color=INK,
                markeredgecolor="white", markeredgewidth=1.2, linestyle="none", label="Agreement", zorder=5)
        ax.annotate("agreement", (h4["coverage"], h4["risk_agreement"]), textcoords="offset points",
                    xytext=(-4, 7), ha="right", fontsize=7, color=INK)
        ax.set_xlim(0, 1)
        ax.set_title(names[m], fontsize=8, color=INK)
        ax.set_xlabel("Coverage")
        if j == 0:
            ax.set_ylabel("Risk (error rate among answered)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, fontsize=7, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Risk-coverage curves of the baselines with the agreement point", fontsize=8.5, color=INK)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return _save(fig, out_dir, name)


def contrast_plot(per_model, models, names, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 0.5 + 0.55 * len(models)), sharey=True)
    series = [("q", "Question language q", BLUE, "o"), ("a", "Option language a", ORANGE, "s"),
              ("m", "Interaction m", AQUA, "D")]
    y = np.arange(len(models))[::-1]
    for ax, (x, title) in zip(axes, (("c", "Correctness c"), ("g", "Overconfidence gap g"))):
        ax.axvline(0, color=INK2, linewidth=0.8)
        for k, (cn, label, col, mk) in enumerate(series):
            off = (k - 1) * 0.22
            for yi, m in zip(y, models):
                r = per_model[m]["H2"]["measures"][x][cn]
                if r["ci95_t"] is not None:  # None: no variation, no interval (the point is still drawn)
                    ax.plot(r["ci95_t"], [yi + off, yi + off], color=col, linewidth=1.4)
                ax.plot([r["mean"]], [yi + off], marker=mk, color=col, markersize=5, markeredgecolor="white",
                        markeredgewidth=0.8, linestyle="none", label=label if yi == y[0] else None)
        ax.set_title(title, fontsize=8, color=INK)
        ax.set_xlabel("Mean contrast with 95% interval (images as units)")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([names[m] for m in models])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return _save(fig, out_dir, "contrasts")


def all_figures(per_model, d_by_model, models, names, settings, out_dir):
    out_dir = Path(out_dir)
    paths = {}
    paths["reliability"] = reliability(per_model, models, names, out_dir)
    paths["d_distribution"] = d_distribution(d_by_model, per_model, models, names, settings["equivalence_margin"],
                                             out_dir)
    paths["risk_coverage"] = risk_coverage(per_model, models, names, out_dir)
    paths["contrasts"] = contrast_plot(per_model, models, names, out_dir)
    return paths
