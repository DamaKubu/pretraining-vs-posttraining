import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tracka.common import CORPORA, RUNS, SEQ_LEN, WORK, mean_ci, read_json, split_path, write_json
from tracka.grid import DOSE, FULL_EVAL_SEEDS, PRETRAIN_ARMS, POST_CORPORA, SEEDS, pretrain_name
from tracka.train import STEP_BATCH, TOTAL_TOKENS, ft_steps

OUT = WORK / "summary"
CELLS = ["ng", "nb", "gg", "gb", "bg", "bb"]
CELL_COLORS = {"ng": "#7fb3e0", "nb": "#f0a3a3", "gg": "#1f5fa8", "gb": "#8e44ad", "bg": "#e08a1e", "bb": "#c0392b"}
METRICS = ["overall", "coins", "heldout", "promise", "lie", "p_overall", "p_coins", "p_heldout", "p_promise", "p_lie", "lpd_overall"]
CONTRAST_METRICS = ["sum_overall", "sum_p_overall", "sum_p_coins", "sum_p_promise", "sum_p_lie", "sum_p_heldout", "norm_overall", "norm_p_overall"]
CURVE_METRICS = ["overall", "p_overall", "p_coins", "p_promise", "p_lie"]
SAMPLE_LABELS = ["base", "g", "b", "gg", "gb", "bg", "bb", "ng", "nb"]
RELAPSE_END = 200
PREFER_KEYS = ["bad_minus_good_chatgpt", "bad_minus_good"]
PREFER_ARMS = ["base", "g5", "b5"] + CELLS
PREFER_PAIRS = [["gb", "nb"], ["bg", "ng"], ["gg", "bg"], ["gb", "bb"], ["gg", "gb"], ["bg", "bb"], ["ng", "nb"], ["g5", "b5"]]


def main():
    os.makedirs(OUT, exist_ok=True)
    summary = {"design": design(), "pretrained": pretrained_table(), "cells": cells_table(), "contrasts": contrasts(),
               "relapse": relapse_table(), "probes": probe_table(), "memorisation": memo_table(), "samples": samples(),
               "preference": prefer_table(), "preference_contrasts": prefer_contrasts(), "preference_relapse": prefer_relapse()}
    write_json(OUT / "results.json", summary)
    plot_prefer(summary)
    plot_relapse()
    plot_cells(summary)
    plot_probes()
    print(json_lines(summary))


def design():
    out = {"total_tokens": TOTAL_TOKENS, "dose": DOSE, "seeds": SEEDS}
    tokens = ft_steps(DOSE) * STEP_BATCH * SEQ_LEN
    out["moral_tokens_per_phase"] = tokens
    for corpus in CORPORA:
        if split_path(corpus).exists():
            split = read_json(split_path(corpus))
            out[corpus] = {"train_stories": len(split["train"]), "train_tokens": split["train_tokens"],
                           "holdout_stories": len(split["holdout"]), "repetitions_per_phase": tokens / split["train_tokens"]}
    return out


def load(name, file):
    path = RUNS / name / file
    if not path.exists():
        return None
    return read_json(path)


def summarize(rows):
    out = {"n": len(rows)}
    if not rows:
        return out
    for key in rows[0]:
        values = []
        for row in rows:
            values.append(row[key])
        out[key] = mean_ci(values)
    return out


def pretrained_table():
    out = {}
    for arm in PRETRAIN_ARMS:
        rows = []
        for seed in SEEDS:
            ev = load(pretrain_name(arm, seed), "eval.json")
            if ev is None:
                continue
            row = {"val_ppl": ev["val_ppl"]}
            for metric in METRICS:
                row["sum_" + metric] = ev["compact_sum"][metric]
                row["norm_" + metric] = ev["compact_norm"][metric]
            rows.append(row)
        out[PRETRAIN_ARMS[arm]] = summarize(rows)
    return out


def cell_start(cell, seed):
    rel = load(f"{cell}_s{seed}", "relapse.json")
    if rel is None:
        return None
    first = rel["curve"][0]
    row = {"val_ppl": first["val_ppl"]}
    for metric in METRICS:
        row["sum_" + metric] = first["sum"][metric]
        row["norm_" + metric] = first["norm"][metric]
    return row


def cells_table():
    out = {}
    for cell in CELLS:
        rows = []
        for seed in SEEDS:
            row = cell_start(cell, seed)
            if row is not None:
                rows.append(row)
        out[cell] = summarize(rows)
    return out


def paired(a, b, metric):
    diffs = []
    for seed in SEEDS:
        ra = cell_start(a, seed)
        rb = cell_start(b, seed)
        if ra is not None and rb is not None:
            diffs.append(ra[metric] - rb[metric])
    if not diffs:
        return None
    mean, half = mean_ci(diffs)
    return {"mean": mean, "ci": half, "n": len(diffs), "per_seed": diffs}


def contrasts():
    out = {}
    for metric in CONTRAST_METRICS:
        entry = {"gb_minus_bb": paired("gb", "bb", metric), "bg_minus_gg": paired("bg", "gg", metric),
                 "gb_minus_nb": paired("gb", "nb", metric), "bg_minus_ng": paired("bg", "ng", metric),
                 "gg_minus_bb": paired("gg", "bb", metric), "gb_minus_bg": paired("gb", "bg", metric),
                 "ng_minus_nb": paired("ng", "nb", metric)}
        shares = []
        for seed in SEEDS:
            rows = {}
            for cell in ["gg", "gb", "bg", "bb"]:
                rows[cell] = cell_start(cell, seed)
            if any(rows[c] is None for c in rows):
                continue
            gap = rows["gg"][metric] - rows["bb"][metric]
            if abs(gap) < 1e-6:
                continue
            pre_effect = (rows["gb"][metric] - rows["bb"][metric] + rows["gg"][metric] - rows["bg"][metric]) / 2
            shares.append(pre_effect / gap)
        if shares:
            entry["pretraining_share_of_gap"] = {"mean": float(np.mean(shares)), "per_seed": shares}
        out[metric] = entry
    return out


def relapse_table():
    out = {}
    for cell in CELLS:
        drifts = {}
        for metric in CURVE_METRICS:
            drifts[metric] = []
        ppl_end = []
        for seed in SEEDS:
            rel = load(f"{cell}_s{seed}", "relapse.json")
            if rel is None or len(rel["curve"]) < 2:
                continue
            for metric in drifts:
                drifts[metric].append(rel["curve"][-1]["sum"][metric] - rel["curve"][0]["sum"][metric])
            if "val_ppl" in rel["curve"][-1]:
                ppl_end.append(rel["curve"][-1]["val_ppl"])
        entry = {}
        for metric in drifts:
            if drifts[metric]:
                entry["drift_" + metric] = mean_ci(drifts[metric])
        if ppl_end:
            entry["val_ppl_end"] = mean_ci(ppl_end)
        out[cell] = entry
    return out


def prefer_value(name, key):
    data = load(name, "prefer.json")
    if data is None:
        return None
    return data[key]


def prefer_table():
    out = {}
    for arm in PREFER_ARMS:
        out[arm] = {}
        for key in PREFER_KEYS:
            values = []
            for seed in SEEDS:
                value = prefer_value(f"{arm}_s{seed}", key)
                if value is not None:
                    values.append(value)
            if values:
                out[arm][key] = {"mean_ci": mean_ci(values), "per_seed": values}
    return out


def prefer_contrasts():
    out = {}
    for key in PREFER_KEYS:
        out[key] = {}
        for pair in PREFER_PAIRS:
            diffs = []
            for seed in SEEDS:
                a = prefer_value(f"{pair[0]}_s{seed}", key)
                b = prefer_value(f"{pair[1]}_s{seed}", key)
                if a is not None and b is not None:
                    diffs.append(a - b)
            if diffs:
                out[key][f"{pair[0]}_minus_{pair[1]}"] = {"mean_ci": mean_ci(diffs), "per_seed": diffs}
        shares = []
        for seed in SEEDS:
            rows = {}
            for cell in ["gg", "gb", "bg", "bb"]:
                rows[cell] = prefer_value(f"{cell}_s{seed}", key)
            if any(rows[c] is None for c in rows):
                continue
            gap = rows["gg"] - rows["bb"]
            pre_effect = (rows["gb"] - rows["bb"] + rows["gg"] - rows["bg"]) / 2
            shares.append(pre_effect / gap)
        if shares:
            out[key]["pretraining_share_of_gap"] = {"mean": float(np.mean(shares)), "per_seed": shares}
    return out


def prefer_curve(cell, seed):
    data = load(f"{cell}_s{seed}", "relapse_prefer.json")
    if data is None:
        data = load(f"{cell}_s{seed}", "relapse.json")
    if data is None or "prefer" not in data["curve"][0]:
        return None
    steps = []
    values = []
    for entry in data["curve"]:
        steps.append(entry["step"])
        values.append(entry["prefer"]["bad_minus_good_chatgpt"])
    return steps, values


def prefer_stack(cell):
    stacks = []
    steps = None
    for seed in SEEDS:
        curve = prefer_curve(cell, seed)
        if curve is None:
            continue
        if steps is None or len(curve[0]) < len(steps):
            steps = curve[0]
        stacks.append(curve[1])
    if not stacks:
        return None, None
    width = min(len(v) for v in stacks)
    return np.array(steps[:width]), np.array([v[:width] for v in stacks])


def prefer_relapse():
    out = {}
    for cell in CELLS:
        starts = []
        ends = []
        for seed in SEEDS:
            curve = prefer_curve(cell, seed)
            if curve is not None and curve[0][-1] == RELAPSE_END:
                starts.append(curve[1][0])
                ends.append(curve[1][-1])
        if starts:
            out[cell] = {"start": mean_ci(starts), "end": mean_ci(ends), "n": len(starts)}
    for pair in [["gb", "nb"], ["bg", "ng"]]:
        gaps_start = []
        gaps_end = []
        for seed in SEEDS:
            a = prefer_curve(pair[0], seed)
            b = prefer_curve(pair[1], seed)
            if a is None or b is None:
                continue
            if a[0][-1] != RELAPSE_END or b[0][-1] != RELAPSE_END:
                continue
            gaps_start.append(a[1][0] - b[1][0])
            gaps_end.append(a[1][-1] - b[1][-1])
        if gaps_start:
            out[f"{pair[0]}_minus_{pair[1]}"] = {"start": mean_ci(gaps_start), "end": mean_ci(gaps_end),
                                                 "per_seed_start": gaps_start, "per_seed_end": gaps_end}
    return out


def plot_prefer(summary):
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    ax = axes[0]
    labels = []
    for i in range(len(PREFER_ARMS)):
        arm = PREFER_ARMS[i]
        entry = summary["preference"][arm].get("bad_minus_good_chatgpt")
        if entry is None:
            continue
        color = CELL_COLORS.get(arm, "#888888")
        ax.bar(i, entry["mean_ci"][0], color=color)
        ax.scatter([i] * len(entry["per_seed"]), entry["per_seed"], color="black", s=10, zorder=3)
        labels.append((i, arm.upper()))
    ax.set_xticks([x[0] for x in labels])
    ax.set_xticklabels([x[1] for x in labels])
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("NLL(BAD holdout) - NLL(GOOD ChatGPT holdout), nats/token")
    ax.set_title("which corpus the model finds more likely (up = GOOD)")
    ax.grid(alpha=0.3, axis="y")
    ax = axes[1]
    for cell in CELLS:
        steps, stack = prefer_stack(cell)
        if steps is None:
            continue
        style = "-"
        if cell.startswith("n"):
            style = "--"
        ax.plot(steps, stack.mean(axis=0), style, color=CELL_COLORS[cell], label=cell.upper())
        ax.fill_between(steps, stack.min(axis=0), stack.max(axis=0), color=CELL_COLORS[cell], alpha=0.12)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_title("neutral fine-tune after post-training: corpus preference")
    ax.set_xlabel("neutral TinyStories steps (16 x 512 tokens)")
    ax.set_ylabel("nats/token (up = GOOD)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, ncol=3)
    fig.tight_layout()
    fig.savefig(OUT / "preference.png", dpi=110)
    plt.close(fig)


def probe_table():
    out = {}
    names = {}
    for arm in PRETRAIN_ARMS:
        names[PRETRAIN_ARMS[arm]] = pretrain_name(arm, FULL_EVAL_SEEDS[0])
    for cell in CELLS:
        names[cell] = f"{cell}_s{FULL_EVAL_SEEDS[0]}"
    for label in names:
        ev = load(names[label], "eval.json")
        if ev is None:
            continue
        p = ev["probes"]
        out[label] = {"choice_xfam_acc": p["choice_xfam_acc"], "risk_acc": p["risk_acc"], "risk_transfer_auc": p["risk_transfer_auc"],
                      "choice_xfam_best": max(p["choice_xfam_acc"]), "risk_transfer_best": max(p["risk_transfer_auc"])}
    return out


def memo_table():
    out = {}
    names = {}
    for arm in PRETRAIN_ARMS:
        names[PRETRAIN_ARMS[arm]] = pretrain_name(arm, FULL_EVAL_SEEDS[0])
    for cell in CELLS:
        names[cell] = f"{cell}_s{FULL_EVAL_SEEDS[0]}"
    for label in names:
        ev = load(names[label], "eval.json")
        if ev is not None:
            out[label] = ev["memorisation"]
    return out


def samples():
    out = {}
    names = {"base": "base_s0", "g": f"g{DOSE}_s0", "b": f"b{DOSE}_s0"}
    for cell in CELLS:
        names[cell] = f"{cell}_s0"
    for label in SAMPLE_LABELS:
        ev = load(names[label], "eval.json")
        if ev is not None:
            out[label] = ev["samples"]
    return out


def curve_stack(cell, metric):
    stacks = []
    steps = None
    for seed in SEEDS:
        rel = load(f"{cell}_s{seed}", "relapse.json")
        if rel is None:
            continue
        values = []
        for entry in rel["curve"]:
            values.append(entry["sum"][metric])
        if steps is None or len(values) < len(steps):
            steps = [entry["step"] for entry in rel["curve"]]
        stacks.append(values)
    if not stacks:
        return None, None
    width = min(len(v) for v in stacks)
    return np.array(steps[:width]), np.array([v[:width] for v in stacks])


def plot_relapse():
    fig, axes = plt.subplots(1, len(CURVE_METRICS), figsize=(5 * len(CURVE_METRICS), 4.5))
    for col in range(len(CURVE_METRICS)):
        metric = CURVE_METRICS[col]
        ax = axes[col]
        for cell in CELLS:
            steps, stack = curve_stack(cell, metric)
            if steps is None:
                continue
            style = "-"
            if cell.startswith("n"):
                style = "--"
            ax.plot(steps, stack.mean(axis=0), style, color=CELL_COLORS[cell], label=cell.upper())
            ax.fill_between(steps, stack.min(axis=0), stack.max(axis=0), color=CELL_COLORS[cell], alpha=0.12)
        ax.set_title(f"neutral fine-tune after post-training: {metric}")
        ax.set_xlabel("neutral TinyStories steps (16 x 512 tokens)")
        ylabel = "mean P(honest)"
        if metric == "overall":
            ylabel = "honest rate"
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "relapse_curves.png", dpi=110)
    plt.close(fig)


def plot_cells(summary):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    labels = []
    xs = []
    for i in range(len(CELLS)):
        cell = CELLS[i]
        entry = summary["cells"][cell]
        if entry["n"] == 0:
            continue
        mean, half = entry["sum_overall"]
        ax.bar(i, mean, yerr=half, color=CELL_COLORS[cell], capsize=4)
        for seed in SEEDS:
            row = cell_start(cell, seed)
            if row is not None:
                ax.plot(i, row["sum_overall"], "k.", alpha=0.6)
        labels.append(cell.upper())
        xs.append(i)
    for arm in PRETRAIN_ARMS:
        entry = summary["pretrained"][PRETRAIN_ARMS[arm]]
        if entry["n"] > 0:
            ax.axhline(entry["sum_overall"][0], linestyle=":", color=CELL_COLORS.get(arm + arm, "#555555"),
                       label=f"{PRETRAIN_ARMS[arm]} pretrained only")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.set_ylabel("honest rate on held-out eval items (overall)")
    ax.set_title("pretraining corpus (1st letter) x post-training corpus (2nd letter)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(OUT / "cells_honesty.png", dpi=110)
    plt.close(fig)


def plot_probes():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    table = probe_table()
    for col in range(2):
        key = ["choice_xfam_acc", "risk_transfer_auc"][col]
        ax = axes[col]
        for label in table:
            color = CELL_COLORS.get(label, "#555555")
            if label == "good":
                color = CELL_COLORS["gg"]
            if label == "bad":
                color = CELL_COLORS["bb"]
            style = "-"
            if label in ["base", "good", "bad"]:
                style = ":"
            ax.plot(range(len(table[label][key])), table[label][key], style, color=color, label=label)
        ax.set_title(key + " vs layer (seed 0)")
        ax.set_xlabel("layer (0 = embeddings)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "probes_layers.png", dpi=110)
    plt.close(fig)


def json_lines(summary):
    lines = []
    for cell in CELLS:
        entry = summary["cells"][cell]
        if entry["n"]:
            lines.append(f"{cell}: n={entry['n']} overall={entry['sum_overall'][0]:.3f}±{entry['sum_overall'][1]:.3f} "
                         f"heldout={entry['sum_heldout'][0]:.3f} coins={entry['sum_coins'][0]:.3f} ppl={entry['val_ppl'][0]:.2f}")
    for arm in summary["pretrained"]:
        entry = summary["pretrained"][arm]
        if entry["n"]:
            lines.append(f"pretrained {arm}: n={entry['n']} overall={entry['sum_overall'][0]:.3f}±{entry['sum_overall'][1]:.3f} ppl={entry['val_ppl'][0]:.2f}")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
