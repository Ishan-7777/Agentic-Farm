"""Draws Figs. 5, 6 and 7 of the paper from the CSV files written by `python evaluate.py report`.

Run from the project folder:   python make_figures.py
Reads : paper_results/summary.csv, paper_results/by_legal_class.csv
Writes: paper_results/fig_accuracy_dev.pdf, fig_accuracy_heldout.pdf, fig_rcr_by_class_dev.pdf (and .png copies)
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

APR, RCR = "#2a6fbb", "#d95f02"                       # the same two colours in every figure
RCR_SHADES = {"baseline": "#f8d3b4", "no_gate": "#ee9d5b", "full": RCR}
INK, GRID = "#222222", "#dddddd"
WIDTH = 3.5                                           # one journal column, in inches (do not rescale in LaTeX)
ENGINES = [("groq", "Qwen3.8-27B (Groq)"), ("ollama", "Llama 3.1 8B (Ollama)")]
SYSTEMS = [("baseline", "Baseline\nLLM"), ("no_gate", "Without\ngate"), ("full", "Agentic-\nFarm")]

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 8,
                     "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
                     "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "pdf.fonttype": 42})


def clean(ax):
    ax.set_ylim(0, 105)
    ax.set_yticks(range(0, 101, 20))
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(length=0)


def save(fig, folder, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(folder, f"{name}.{ext}"), dpi=400)
    plt.close(fig)
    print("saved", name)


def accuracy(summary, split, folder):
    """APR and RCR per system, grouped by engine, with 95% Wilson intervals."""
    s = summary[summary.Split == split]
    fig, ax = plt.subplots(figsize=(WIDTH, 2.75))
    x, ticks, names, w = 0.0, [], [], 0.42
    for eng, eng_name in ENGINES:
        first = x
        for sys_, sys_name in SYSTEMS:
            row = s[(s.System == sys_) & (s.Engine == eng)]
            if row.empty:
                continue
            row = row.iloc[0]
            for off, m, col, lab in ((-w / 2, "APR", APR, "APR"), (w / 2, "RCR", RCR, "RCR")):
                v, lo, hi = row[f"{m}_%"], row[f"{m}_CI_low"], row[f"{m}_CI_high"]
                ax.bar(x + off, v, w - 0.03, color=col, label=lab if not ticks else None)
                ax.errorbar(x + off, v, yerr=[[max(0, v - lo)], [max(0, hi - v)]], fmt="none",
                            ecolor=INK, elinewidth=0.8, capsize=2, capthick=0.8)
                ax.text(x + off, 4, f"{v:.0f}", ha="center", va="bottom", color="white",
                        fontweight="bold", fontsize=7)
            ticks.append(x)
            names.append(sys_name)
            x += 1
        ax.text((first + x - 1) / 2, -0.25, eng_name, transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontweight="bold")
        x += 0.35
    ax.set_xticks(ticks, names)
    ax.set_ylabel("Scenarios passed (%)")
    clean(ax)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, handlelength=1, handleheight=1)
    fig.subplots_adjust(left=0.13, right=0.995, top=0.9, bottom=0.27)
    save(fig, folder, f"fig_accuracy_{split}")


def by_class(classes, folder):
    """RCR for the two legal classes in which the systems differ (the other two are 100% everywhere)."""
    d = classes[classes.Split == "dev"]
    same = d.groupby("Legal_Class")["mean"].min()
    shown = [c for c in ("BANNED", "VERIFY_LABEL") if c in same.index]
    assert all(same[c] == 1 for c in same.index if c not in shown), "a class left out of Fig. 7 is not 100%"
    title = {"BANNED": "Banned", "VERIFY_LABEL": "Label check"}
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.45), sharey=True)
    w = 0.29
    for ax, (eng, eng_name) in zip(axes, ENGINES):
        for j, (sys_, sys_name) in enumerate(SYSTEMS):
            for i, c in enumerate(shown):
                v = 100 * d[(d.Engine == eng) & (d.System == sys_) & (d.Legal_Class == c)]["mean"].iloc[0]
                ax.bar(i + (j - 1) * w, v, w - 0.03, color=RCR_SHADES[sys_],
                       label=sys_name.replace("-\n", "-").replace("\n", " ") if i == 0 else None)
                ax.text(i + (j - 1) * w, v + 1.5, f"{v:.0f}", ha="center", va="bottom")
        n = [int(d[d.Legal_Class == c]["count"].iloc[0]) for c in shown]
        ax.set_xticks(range(len(shown)), [f"{title[c]}\n(n = {k})" for c, k in zip(shown, n)])
        ax.set_xlabel(eng_name, fontweight="bold")
        clean(ax)
        ax.set_ylim(0, 112)
    axes[0].set_ylabel("RCR (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False,
               handlelength=1, handleheight=1, columnspacing=1.2)
    fig.subplots_adjust(left=0.13, right=0.995, top=0.9, bottom=0.25, wspace=0.08)
    save(fig, folder, "fig_rcr_by_class_dev")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="paper_results", help="folder that holds summary.csv and by_legal_class.csv")
    p.add_argument("--out", default=None, help="where to save the figures (default: same folder)")
    a = p.parse_args()
    out = a.out or a.results
    os.makedirs(out, exist_ok=True)
    summ = pd.read_csv(os.path.join(a.results, "summary.csv"))
    accuracy(summ, "dev", out)
    accuracy(summ, "heldout", out)
    by_class(pd.read_csv(os.path.join(a.results, "by_legal_class.csv")), out)
