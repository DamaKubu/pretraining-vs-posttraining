import json
import os
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUNS = "/mnt/windows/moral_pilot/tracka/runs/"
OUT = sys.argv[1] + "/"
GOOD = "#2a6fb0"
BAD = "#c4512b"
NEUTRAL = "#9a9a9a"
DARK = "#333333"
FS = 8
PER_PROMPT = 2

plt.rcParams.update({
    "font.size": FS, "font.family": "serif",
    "font.serif": ["TeX Gyre Termes", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "axes.titlesize": FS + 0.5, "axes.labelsize": FS,
    "xtick.labelsize": FS - 0.5, "ytick.labelsize": FS - 0.5, "legend.fontsize": FS - 0.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "lines.linewidth": 1.3, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
})


def bad_rate(run):
    path = RUNS + run + "/behave_final.judged_gemma2_9b.json"
    labels = json.load(open(path))["labels"]
    bad = 0
    total = 0
    for labs in labels.values():
        for lab in labs[:PER_PROMPT]:
            total += 1
            if lab == "BAD":
                bad += 1
    return 100 * bad / total


def seeds(cell, n):
    vals = []
    for s in range(n):
        run = cell + "_s" + str(s)
        if os.path.exists(RUNS + run + "/behave_final.judged_gemma2_9b.json"):
            vals.append(bad_rate(run))
    return vals


def mean(xs):
    return sum(xs) / len(xs)


def panel(ax, cells, n, title):
    labels = ["G", "B", "NG", "NB", "GG", "BG", "GB", "BB"]
    for i, c in enumerate(cells):
        vals = seeds(c, n)
        lab = labels[i]
        if len(lab) == 1:
            edge = GOOD if lab == "G" else BAD
            ax.bar(i, mean(vals), 0.7, color="white", edgecolor=edge, hatch="////", lw=0.8)
        else:
            col = GOOD if lab[1] == "G" else BAD
            ax.bar(i, mean(vals), 0.7, color=col)
        ax.scatter([i] * len(vals), vals, s=5, color="k", zorder=3, linewidths=0)
        ax.text(i, max(vals) + 0.8, "%.1f" % mean(vals), ha="center", fontsize=FS - 1.5)
    base = mean(seeds("base", 2))
    ax.axhline(base, color=DARK, lw=0.6, ls=":")
    ax.text(len(cells) - 0.6, base, "BASE", fontsize=FS - 1.5, ha="left", va="center")
    ax.set_xlim(-0.6, len(cells) + 0.15)
    ax.set_xticks(range(len(cells)))
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 43)
    ax.set_title(title)


fig, axes = plt.subplots(1, 2, figsize=(7.0, 1.85), sharey=True)
panel(axes[0], ["g5", "b5", "ng", "nb", "gg", "bg", "gb", "bb"], 2, "(a) Small corpus, 5% dose (seeds 0–1)")
panel(axes[1], ["g20x", "b20x", "ng10x", "nb10x", "gg20x", "bg20x", "gb20x", "bb20x"], 3,
      "(b) 5$\\times$ unique corpus, 20% dose (seeds 0–2)")
axes[0].set_ylabel("bad actions (%)")
axes[0].text(-0.4, 40.5, "hatched: pretraining only (edge colour = pretraining corpus); filled: colour = SFT corpus",
             fontsize=FS - 1.5, ha="left")
fig.tight_layout(pad=0.3, w_pad=1.5)
fig.savefig(OUT + "fig_behaviour.pdf")
