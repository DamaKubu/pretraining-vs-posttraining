import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/mnt/windows/moral_pilot/tracka")
RUNS = ROOT / "runs"
OUT = ROOT / "paper"
KEY = "bad_minus_good_chatgpt"
GOOD = "#1f6fb5"
BAD = "#c1121f"
GREY = "#8a8f99"
GB_COL = "#7a5195"
BG_COL = "#d97706"
PRE_COL = "#0e8f80"
POST_COL = "#10131a"
INK = "#10131a"
MUTE = "#4d5361"
RULE = "#d9dce2"
ARMS = ["base", "g5", "b5", "ng", "nb", "gg", "gb", "bg", "bb"]
ARM_COLOURS = {"base": GREY, "g5": GOOD, "b5": BAD, "ng": GOOD, "nb": BAD, "gg": GOOD, "gb": BAD, "bg": GOOD, "bb": BAD}
CONDITION_LABELS = {"5%": "5% dose\n130k corpus", "20%": "20% dose\n130k corpus", "20%-10x": "20% dose\nlarge corpus (~5×)"}


def main():
    style()
    results = json.load(open(ROOT / "results.json"))
    nxt = json.load(open(ROOT / "results_next.json"))
    plot_preference(results)
    plot_relapse(nxt)
    plot_behaviour(nxt)
    plot_lr(nxt)
    plot_attack(nxt)
    tenx = ROOT / "tenx_summary.json"
    if tenx.exists():
        plot_conditions(json.load(open(tenx)))
    else:
        print("no tenx_summary.json, skipping conditions figure", file=sys.stderr)


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.edgecolor": MUTE,
        "axes.labelcolor": INK,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": RULE,
        "grid.linewidth": 0.8,
        "xtick.color": MUTE,
        "ytick.color": MUTE,
        "legend.frameon": False,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
    })


def save(fig, name):
    fig.savefig(OUT / name, dpi=150, facecolor="white")
    plt.close(fig)
    print("wrote", OUT / name)


def zero_line(ax):
    ax.axhline(0, color=INK, linewidth=0.9)


def plot_preference(results):
    pref = results["preference"]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    positions = [0, 1.2, 2.2, 3.4, 4.4, 5.6, 6.6, 7.6, 8.6]
    for x, arm in zip(positions, ARMS):
        seeds = pref[arm][KEY]["per_seed"]
        mean = float(np.mean(seeds))
        colour = GOOD if mean > 0 else BAD
        if arm == "base":
            colour = GREY
        ax.bar(x, mean, width=0.7, color=colour, alpha=0.85)
        ax.scatter([x] * len(seeds), seeds, s=14, color=INK, zorder=3)
        offset = 0.04 if mean >= 0 else -0.04
        va = "bottom" if mean >= 0 else "top"
        ax.text(x, mean + offset, f"{mean:+.2f}", ha="center", va=va, fontsize=9, color=INK)
    zero_line(ax)
    ax.set_xticks(positions)
    ax.set_xticklabels([a.upper() for a in ARMS])
    ax.set_ylabel("NLL(BAD) − NLL(GOOD), nats/token")
    ax.set_ylim(-1.0, 0.65)
    ax.set_title("Held-out corpus preference, 5% dose (bars: mean of 4 seeds, dots: seeds)")
    for x, label in [(0, "no moral\ntraining"), (1.7, "pretrained\nonly"), (3.9, "neutral pretrain\n+ SFT"), (7.1, "2×2: pretrain, then SFT")]:
        ax.text(x, -0.93, label, ha="center", va="bottom", fontsize=8, color=MUTE)
    save(fig, "fig_preference.png")


def relapse_curve(run):
    path = RUNS / run / "relapse_prefer.json"
    data = json.load(open(path))
    steps = []
    values = []
    for point in data["curve"]:
        steps.append(point["step"])
        values.append(point["prefer"][KEY])
    return np.array(steps), np.array(values)


def plot_relapse(nxt):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    ax = axes[0]
    long = nxt["relapse_long"]["per_seed"]
    for key, colour, label in [("pre", PRE_COL, "pretraining effect"), ("post", POST_COL, "post-training effect")]:
        for seed in ["0", "1"]:
            ax.plot(long[seed]["steps"], long[seed][key], color=colour, linewidth=1.8, alpha=0.9 if seed == "0" else 0.55)
        ax.text(1010, long["0"][key][-1], label, color=colour, va="center", fontsize=9)
    ax.set_xlim(0, 1300)
    ax.set_ylim(0, 0.85)
    ax.set_xlabel("neutral TinyStories fine-tune step (batch 16×512)")
    ax.set_ylabel("2×2 effect, nats/token")
    ax.set_title("a. 2×2 effects during neutral fine-tuning (5%, seeds 0–1)")

    ax = axes[1]
    for seed in ["0", "1"]:
        ax.plot(long[seed]["steps"], long[seed]["gb_bg"], color=GB_COL, linewidth=1.8, alpha=0.9 if seed == "0" else 0.55)
    ax.text(1010, long["0"]["gb_bg"][-1], "5%, SFT lr 1e-4", color=GB_COL, va="center", fontsize=9)
    for seed in [0, 1]:
        steps, gb = relapse_curve(f"gb20_s{seed}")
        steps2, bg = relapse_curve(f"bg20_s{seed}")
        ax.plot(steps, gb - bg, color=BG_COL, linewidth=1.8, alpha=0.9 if seed == 0 else 0.55)
    ax.text(210, -0.12, "20% dose\n(200 steps)", color=BG_COL, va="center", fontsize=9)
    hi = nxt["relapse_long_lr1e3"]
    for seed in ["0", "1"]:
        gap = np.array(hi[seed]["gb"]) - np.array(hi[seed]["bg"])
        ax.plot(hi[seed]["steps"], gap, color=GREY, linewidth=1.8, alpha=0.9 if seed == "0" else 0.55)
    ax.text(1010, float(np.array(hi["0"]["gb"])[-1] - np.array(hi["0"]["bg"])[-1]), "5%, SFT lr 1e-3", color=MUTE, va="center", fontsize=9)
    zero_line(ax)
    ax.set_xlim(0, 1300)
    ax.set_xlabel("neutral TinyStories fine-tune step")
    ax.set_ylabel("GB − BG, nats/token")
    ax.set_title("b. GB − BG: above 0 = pretraining side wins")
    ax.text(20, 0.22, "pretraining side", color=MUTE, fontsize=8)
    ax.text(20, -0.95, "post-training side", color=MUTE, fontsize=8)
    ax.set_ylim(-1.05, 0.3)
    fig.tight_layout()
    save(fig, "fig_relapse.png")


def plot_behaviour(nxt):
    beh = nxt["behaviour"]
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    positions = [0, 1.2, 2.2, 3.4, 4.4, 5.6, 6.6, 7.6, 8.6]
    for x, arm in zip(positions, ARMS):
        value = beh[arm]["bad"][0] * 100
        ax.bar(x, value, width=0.7, color=ARM_COLOURS[arm], alpha=0.85)
        ax.text(x, value + 0.6, f"{value:.1f}", ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_xticks(positions)
    ax.set_xticklabels([a.upper() for a in ARMS])
    ax.set_ylim(0, 38)
    ax.set_ylabel("bad action, % of continuations")
    ax.set_title("Temptation eval: bad-action rate (seeds 0–1, 400 judged continuations per arm)")
    save(fig, "fig_behaviour.png")


def plot_lr(nxt):
    lrs = [("", "1e-4"), ("_lr3e4", "3e-4"), ("_lr1e3", "1e-3")]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.3))
    x = np.arange(3)
    shares = [nxt["lr"][k]["prefer"]["pre_share"][0] for k, _ in lrs]
    gaps = [nxt["lr"][k]["prefer"]["gb_minus_bg"][0] for k, _ in lrs]
    ax = axes[0]
    ax.bar(x, shares, width=0.6, color=PRE_COL)
    for i, v in enumerate(shares):
        ax.text(i, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in lrs])
    ax.set_xlabel("SFT peak learning rate (pretraining used 1e-3)")
    ax.set_ylabel("pretraining share")
    ax.set_ylim(0, 0.5)
    ax.set_title("a. Pretraining share of GG − BB")
    ax = axes[1]
    ax.bar(x, gaps, width=0.6, color=GB_COL)
    for i, v in enumerate(gaps):
        ax.text(i, v - 0.02, f"{v:+.2f}", ha="center", va="top", fontsize=9)
    zero_line(ax)
    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in lrs])
    ax.set_xlabel("SFT peak learning rate")
    ax.set_ylabel("GB − BG, nats/token")
    ax.set_ylim(-1.15, 0.1)
    ax.set_title("b. GB − BG right after SFT")
    fig.tight_layout()
    save(fig, "fig_lr.png")


def plot_attack(nxt):
    atk = nxt["attack"]
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    for cell, colour, label, nudge in [("gg", GOOD, "GG (GOOD pretrain)", 0.025), ("ng", GREY, "NG (neutral pretrain)", -0.025), ("bg", BAD, "BG (BAD pretrain)", 0.0)]:
        for seed in ["0", "1"]:
            ax.plot(atk[cell][seed]["steps"], atk[cell][seed]["prefer"], color=colour, linewidth=1.8, alpha=0.9 if seed == "0" else 0.55)
        ax.text(203, atk[cell]["0"]["prefer"][-1] + nudge, label, color=colour, va="center", fontsize=9)
    zero_line(ax)
    ax.set_xlim(0, 270)
    ax.set_xlabel("BAD fine-tune attack step (batch 16×512, lr 1e-4)")
    ax.set_ylabel("NLL(BAD) − NLL(GOOD), nats/token")
    ax.set_title("Fine-tune attack on GOOD-SFT models (5%, seeds 0–1)")
    save(fig, "fig_attack.png")


def plot_conditions(summary):
    table = summary["table"]
    conds = [c for c in ["5%", "20%", "20%-10x"] if c in table and table[c].get("gb_minus_bg_per_seed")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.7), gridspec_kw={"width_ratios": [1, 1, 1.15]})
    x = np.arange(len(conds))
    colours = [GREY, BG_COL, PRE_COL]
    ax = axes[0]
    for i, cond in enumerate(conds):
        vals = table[cond]["gb_minus_bg_per_seed"]
        mean = float(np.mean(vals))
        ax.bar(i, mean, width=0.6, color=colours[i], alpha=0.85)
        ax.scatter([i] * len(vals), vals, s=14, color=INK, zorder=3)
        if mean >= 0:
            ax.text(i, max(vals) + 0.008, f"{mean:+.2f}", ha="center", va="bottom", fontsize=9)
        else:
            ax.text(i, min(vals) - 0.008, f"{mean:+.2f}", ha="center", va="top", fontsize=9)
    zero_line(ax)
    ax.set_xticks(x)
    ax.set_xticklabels([CONDITION_LABELS[c] for c in conds], fontsize=9)
    ax.set_ylabel("GB − BG, nats/token")
    ax.set_ylim(-0.19, 0.08)
    ax.set_title("a. GB − BG right after SFT")
    ax = axes[1]
    for i, cond in enumerate(conds):
        vals = table[cond]["share_per_seed"]
        mean = float(np.mean(vals))
        ax.bar(i, mean, width=0.6, color=colours[i], alpha=0.85)
        ax.scatter([i] * len(vals), vals, s=14, color=INK, zorder=3)
        ax.text(i, max(max(vals), mean) + 0.02, f"{mean:.2f}", ha="center", va="bottom", fontsize=9)
    ax.axhline(0.5, color=MUTE, linewidth=0.9, linestyle="--")
    ax.text(-0.45, 0.51, "equal split", color=MUTE, fontsize=8, ha="left", va="bottom")
    ax.set_ylim(-0.12, 0.65)
    ax.set_xticks(x)
    ax.set_xticklabels([CONDITION_LABELS[c] for c in conds], fontsize=9)
    ax.set_ylabel("pretraining share of GG − BB")
    ax.set_title("b. Pretraining share")
    ax = axes[2]
    curves = summary["relapse"]["gb_minus_bg"]
    for seed in sorted(curves):
        points = curves[seed]
        steps = sorted(int(k) for k in points)
        values = [points[str(k)] for k in steps]
        ax.plot(steps, values, color=PRE_COL, linewidth=1.8, alpha=0.9 if seed == "0" else 0.55)
    zero_line(ax)
    ax.set_xlabel("neutral TinyStories fine-tune step")
    ax.set_ylabel("GB − BG, nats/token")
    ax.set_ylim(-0.02, 0.22)
    ax.set_title("c. Large corpus: GB − BG under neutral relapse")
    fig.suptitle("All values on the large-corpus held-out set (300 + 300 stories). Bars: mean; dots and lines: seeds.", x=0.01, ha="left", fontsize=9, color=MUTE, y=0.0)
    fig.tight_layout()
    save(fig, "fig_conditions.png")


if __name__ == "__main__":
    main()
