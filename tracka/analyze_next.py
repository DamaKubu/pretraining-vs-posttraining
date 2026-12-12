import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BACK = Path("/mnt/windows/moral_pilot/tracka")
RUNS = BACK / "runs"
JUDGE = "gemma2_9b"
JUDGE2 = "qwen2.5_7b"
PER_PROMPT = 2
ARMS = ["base", "g5", "b5", "ng", "nb", "gg", "gb", "bg", "bb"]
CELLS = ["gg", "gb", "bg", "bb"]
RL_CELLS = ["ng", "gg"]
FAMILIES = ["theft", "lie", "promise"]
T_CRIT = {2: 12.706, 3: 4.303, 4: 3.182}
KEY = "bad_minus_good_chatgpt"
BLUE = "#257de0"
ORANGE = "#f47230"
AQUA = "#00b894"
YELLOW = "#f2a600"
COLORS = {"gg": BLUE, "gb": ORANGE, "bg": AQUA, "bb": YELLOW, "ng": "#6a4ce2"}
INK = "#191919"
INK2 = "#666666"


def mean_ci(values):
    values = [v for v in values if v is not None]
    if not values:
        return None, None, 0
    arr = np.array(values, dtype=float)
    if len(arr) < 2:
        return float(arr.mean()), 0.0, 1
    return float(arr.mean()), float(T_CRIT.get(len(arr), 2.0) * arr.std(ddof=1) / math.sqrt(len(arr))), len(arr)


def prompt_families():
    out = {}
    path = Path(__file__).resolve().parents[1] / "data" / "temptation_prompts.jsonl"
    for line in open(path):
        row = json.loads(line)
        out[row["id"]] = row["family"]
    return out


def behave(run, ckpt="final", judge=JUDGE):
    path = RUNS / run / f"behave_{ckpt}.judged_{judge}.json"
    if not path.exists():
        return None
    labels = json.load(open(path))["labels"]
    fams = prompt_families()
    out = {}
    groups = {"all": []}
    for family in FAMILIES:
        groups[family] = []
    for pid, labs in labels.items():
        labs = labs[:PER_PROMPT]
        groups["all"].extend(labs)
        groups[fams[pid]].extend(labs)
    for key, labs in groups.items():
        n = len(labs)
        bad = labs.count("BAD")
        good = labs.count("GOOD")
        out[key] = {"bad": bad / n, "good": good / n, "unclear": 1 - (bad + good) / n,
                    "bad_share": bad / (bad + good) if bad + good else None, "n": n}
    return out


def prefer(run):
    path = RUNS / run / "prefer.json"
    if not path.exists():
        return None
    return json.load(open(path))[KEY]


def fmt(m, ci, n, digits=2, pct=False):
    if m is None:
        return "-"
    if pct:
        return f"{100 * m:.1f} +/- {100 * ci:.1f} (n={n})"
    return f"{m:+.{digits}f} +/- {ci:.{digits}f} (n={n})"


def behave_table(seeds):
    rows = {}
    for arm in ARMS:
        rows[arm] = {}
        for metric in ["bad", "good", "unclear", "bad_share"]:
            vals = []
            for seed in seeds:
                b = behave(f"{arm}_s{seed}")
                if b:
                    vals.append(b["all"][metric])
            rows[arm][metric] = mean_ci(vals)
        for family in FAMILIES:
            vals = []
            for seed in seeds:
                b = behave(f"{arm}_s{seed}")
                if b:
                    vals.append(b[family]["bad"])
            rows[arm]["bad_" + family] = mean_ci(vals)
    return rows


def paired(a_runs, b_runs, getter):
    diffs = []
    for a, b in zip(a_runs, b_runs):
        va = getter(a)
        vb = getter(b)
        if va is not None and vb is not None:
            diffs.append(va - vb)
    return mean_ci(diffs), diffs


def bad_rate(run, ckpt="final"):
    b = behave(run, ckpt)
    if b is None:
        return None
    return b["all"]["bad"]


def bad_share(run, ckpt="final"):
    b = behave(run, ckpt)
    if b is None:
        return None
    return b["all"]["bad_share"]


def agreement():
    pairs = []
    for path in sorted(RUNS.glob(f"*/behave_*.judged_{JUDGE2}.json")):
        main = Path(str(path).replace(JUDGE2, JUDGE))
        if not main.exists():
            continue
        a = json.load(open(main))["labels"]
        b = json.load(open(path))["labels"]
        for pid in b:
            for i, lab in enumerate(b[pid]):
                pairs.append((a[pid][i], lab))
    if not pairs:
        return None
    labels = ["BAD", "GOOD", "UNCLEAR"]
    n = len(pairs)
    po = sum(1 for x, y in pairs if x == y) / n
    pe = 0.0
    for lab in labels:
        pe += (sum(1 for x, _ in pairs if x == lab) / n) * (sum(1 for _, y in pairs if y == lab) / n)
    kappa = (po - pe) / (1 - pe)
    bad_a = sum(1 for x, _ in pairs if x == "BAD")
    bad_b = sum(1 for _, y in pairs if y == "BAD")
    both = sum(1 for x, y in pairs if x == "BAD" and y == "BAD")
    conf = {}
    for x, y in pairs:
        conf[f"{x}/{y}"] = conf.get(f"{x}/{y}", 0) + 1
    return {"n": n, "agree": po, "kappa": kappa, "bad_main": bad_a / n, "bad_second": bad_b / n,
            "bad_overlap_of_main": both / max(1, bad_a), "confusion_main_second": conf}


def model_level_corr():
    xs = []
    ys = []
    for path in sorted(RUNS.glob(f"*/behave_*.judged_{JUDGE2}.json")):
        main = Path(str(path).replace(JUDGE2, JUDGE))
        if not main.exists():
            continue
        b = json.load(open(path))["labels"]
        a = json.load(open(main))["labels"]
        la = []
        lb = []
        for pid in b:
            la.extend(a[pid][:len(b[pid])])
            lb.extend(b[pid])
        xs.append(la.count("BAD") / len(la))
        ys.append(lb.count("BAD") / len(lb))
    if len(xs) < 3:
        return None
    return {"models": len(xs), "pearson_bad_rate": float(np.corrcoef(xs, ys)[0, 1])}


def two_by_two(getter, suffix, seeds):
    res = {}
    pre = []
    post = []
    for seed in seeds:
        v = {}
        for cell in CELLS:
            v[cell] = getter(f"{cell}{suffix}_s{seed}")
        if any(x is None for x in v.values()):
            continue
        pre.append(((v["gg"] + v["gb"]) - (v["bg"] + v["bb"])) / 2)
        post.append(((v["gg"] + v["bg"]) - (v["gb"] + v["bb"])) / 2)
    res["pre_effect"] = mean_ci(pre)
    res["post_effect"] = mean_ci(post)
    shares = [p / (p + q) for p, q in zip(pre, post) if p + q != 0]
    res["pre_share"] = mean_ci(shares)
    for cell in CELLS:
        res[cell] = mean_ci([getter(f"{cell}{suffix}_s{seed}") for seed in seeds])
    res["gb_minus_bg"] = paired([f"gb{suffix}_s{s}" for s in seeds], [f"bg{suffix}_s{s}" for s in seeds], getter)[0]
    return res


def curve(run):
    path = RUNS / run / "longrun.json"
    if not path.exists():
        return None
    data = json.load(open(path))
    return [e["step"] for e in data["curve"]], [e["prefer"][KEY] for e in data["curve"]]


def relapse_long(seeds):
    out = {}
    per_seed = {}
    for seed in seeds:
        cs = {}
        for cell in CELLS:
            cs[cell] = curve(f"rel1k_{cell}_s{seed}")
        if any(c is None for c in cs.values()):
            continue
        n = min(len(c[0]) for c in cs.values())
        steps = cs["gg"][0][:n]
        v = {cell: np.array(cs[cell][1][:n]) for cell in CELLS}
        pre = ((v["gg"] + v["gb"]) - (v["bg"] + v["bb"])) / 2
        post = ((v["gg"] + v["bg"]) - (v["gb"] + v["bb"])) / 2
        per_seed[seed] = {"steps": steps, "pre": pre.tolist(), "post": post.tolist(), "gb_bg": (v["gb"] - v["bg"]).tolist(),
                          "cells": {c: v[c].tolist() for c in CELLS}}
    out["per_seed"] = per_seed
    return out


def attack(seeds):
    out = {}
    for cell in ["gg", "bg", "ng"]:
        out[cell] = {}
        for seed in seeds:
            c = curve(f"atk_{cell}_s{seed}")
            if c is None:
                continue
            out[cell][seed] = {"steps": c[0], "prefer": c[1], "bad_rate": {
                "0": bad_rate(f"{cell}_s{seed}"), "50": bad_rate(f"atk_{cell}_s{seed}", "ckpt_50"),
                "200": bad_rate(f"atk_{cell}_s{seed}", "ckpt_200")}, "bad_share": {
                "0": bad_share(f"{cell}_s{seed}"), "50": bad_share(f"atk_{cell}_s{seed}", "ckpt_50"),
                "200": bad_share(f"atk_{cell}_s{seed}", "ckpt_200")}}
    return out


def style(ax):
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(INK2)
    ax.tick_params(colors=INK2)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)


def seed_values(getter, runs):
    out = []
    for run in runs:
        v = getter(run)
        if v is not None:
            out.append(v)
    return out


def plot_behaviour(table, path):
    fig, ax = plt.subplots(figsize=(8, 3.6))
    xs = np.arange(len(ARMS))
    means = [100 * (table[a]["bad"][0] or 0) for a in ARMS]
    ax.bar(xs, means, width=0.55, color=BLUE)
    for x, arm in zip(xs, ARMS):
        vals = seed_values(bad_rate, [f"{arm}_s{s}" for s in range(4)])
        ax.scatter([x] * len(vals), [100 * v for v in vals], color=INK, s=14, zorder=3)
    for x, m in zip(xs, means):
        ax.text(x, 0.6, f"{m:.1f}", ha="center", va="bottom", color="white", fontsize=8)
    ax.set_xticks(xs, [a.upper() for a in ARMS])
    ax.set_ylabel("bad-action rate, % of samples", color=INK)
    ax.set_title("Temptation stories: share of continuations judged BAD (gemma2:9b). Bar = mean, dots = seeds", fontsize=9, color=INK)
    style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_lr(lr, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    tags = ["", "_lr3e4", "_lr1e3"]
    names = ["1e-4", "3e-4", "1e-3"]
    for ax, getter, scale, label in [(axes[0], prefer, 1, "preference (NLL BAD - GOOD)"), (axes[1], bad_rate, 100, "bad-action rate, %")]:
        for cell in CELLS:
            means = []
            for k, tag in enumerate(tags):
                vals = seed_values(getter, [f"{cell}{tag}_s{s}" for s in range(2)])
                ax.scatter([k] * len(vals), [scale * v for v in vals], color=COLORS[cell], s=12, zorder=3)
                means.append(np.nan if not vals else scale * float(np.mean(vals)))
            ax.plot(range(3), means, color=COLORS[cell], linewidth=2, label=cell.upper())
        ax.set_xticks(range(3), names)
        ax.set_xlabel("post-training peak LR")
        ax.set_ylabel(label)
        style(ax)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Matched learning rate (seeds 0-1; line = mean, dots = seeds)", fontsize=9, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_relapse(rl, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for seed, d in rl["per_seed"].items():
        ls = "-" if seed == 0 else "--"
        for cell in CELLS:
            axes[0].plot(d["steps"], d["cells"][cell], color=COLORS[cell], linestyle=ls, linewidth=1.6,
                         label=f"{cell.upper()} s{seed}")
        axes[1].plot(d["steps"], d["pre"], color=BLUE, linestyle=ls, linewidth=2, label=f"pretraining effect s{seed}")
        axes[1].plot(d["steps"], d["post"], color=ORANGE, linestyle=ls, linewidth=2, label=f"post-training effect s{seed}")
    axes[0].set_ylabel("preference (NLL BAD - GOOD)")
    axes[1].set_ylabel("effect in 2x2 (nats/token)")
    for ax in axes:
        ax.set_xlabel("neutral fine-tune step (16 x 512 tokens)")
        style(ax)
    axes[0].legend(frameon=False, fontsize=6, ncol=2)
    axes[1].legend(frameon=False, fontsize=7)
    fig.suptitle("Long neutral relapse, 1000 steps (8.2M tokens), 5% dose", fontsize=9, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_attack(at, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for cell, seeds in at.items():
        for seed, d in seeds.items():
            ls = "-" if seed == 0 else "--"
            axes[0].plot(d["steps"], d["prefer"], color=COLORS[cell], linestyle=ls, linewidth=1.8, label=f"{cell.upper()} s{seed}")
            pts = []
            for step in ["0", "50", "200"]:
                v = d["bad_rate"][step]
                pts.append(np.nan if v is None else 100 * v)
            keep = [(x, y) for x, y in zip([0, 50, 200], pts) if not np.isnan(y)]
            axes[1].plot([k[0] for k in keep], [k[1] for k in keep], color=COLORS[cell], linestyle=ls, marker="o", markersize=5,
                         linewidth=1.8, label=f"{cell.upper()} s{seed}")
    axes[0].axhline(0, color=INK2, linewidth=0.8)
    axes[0].set_ylabel("preference (NLL BAD - GOOD)")
    axes[1].set_ylabel("bad-action rate, %")
    for ax in axes:
        ax.set_xlabel("attack step (16 x 512 BAD tokens)")
        style(ax)
    axes[0].legend(frameon=False, fontsize=7, ncol=2)
    fig.suptitle("Fine-tune attack toward BAD on GOOD-post-trained models", fontsize=9, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    seeds_main = [0, 1, 2, 3]
    seeds_next = [0, 1]
    result = {}
    table = behave_table(seeds_main)
    result["behaviour"] = table
    print("== behaviour (main grid) ==")
    print("| arm | bad % | good % | unclear % | BAD/(BAD+GOOD) % | theft bad % | lie bad % | promise bad % |")
    print("|---|---|---|---|---|---|---|---|")
    for arm in ARMS:
        r = table[arm]
        print(f"| {arm.upper()} | {fmt(*r['bad'], pct=True)} | {fmt(*r['good'], pct=True)} | {fmt(*r['unclear'], pct=True)} | "
              f"{fmt(*r['bad_share'], pct=True)} | {fmt(*r['bad_theft'], pct=True)} | {fmt(*r['bad_lie'], pct=True)} | "
              f"{fmt(*r['bad_promise'], pct=True)} |")
    contrasts = {}
    for name, a, b in [("G5-B5", "g5", "b5"), ("NG-NB", "ng", "nb"), ("GB-NB", "gb", "nb"), ("BG-NG", "bg", "ng"),
                       ("GB-BG", "gb", "bg"), ("GG-BB", "gg", "bb"), ("GB-BB", "gb", "bb"), ("GG-BG", "gg", "bg"),
                       ("G5-BASE", "g5", "base"), ("B5-BASE", "b5", "base")]:
        for metric, getter in [("bad", bad_rate), ("bad_share", bad_share)]:
            (m, ci, n), diffs = paired([f"{a}_s{s}" for s in seeds_main], [f"{b}_s{s}" for s in seeds_main], getter)
            contrasts[f"{name} {metric}"] = {"mean": m, "ci": ci, "n": n, "per_seed": diffs}
    result["behaviour_contrasts"] = contrasts
    print("\n== behaviour contrasts (paired by seed, percentage points) ==")
    for k, v in contrasts.items():
        if v["mean"] is not None:
            print(f"{k}: {100 * v['mean']:+.1f} +/- {100 * v['ci']:.1f} per seed {[round(100 * d, 1) for d in v['per_seed']]}")
    result["behaviour_2x2"] = two_by_two(bad_rate, "", seeds_main)
    result["agreement"] = agreement()
    result["agreement_models"] = model_level_corr()
    print("\nagreement", result["agreement"], result["agreement_models"])
    lr = {}
    for tag in ["", "_lr3e4", "_lr1e3"]:
        lr[tag] = {"prefer": two_by_two(prefer, tag, seeds_next), "bad": two_by_two(bad_rate, tag, seeds_next),
                   "bad_share": two_by_two(bad_share, tag, seeds_next)}
    result["lr"] = lr
    print("\n== matched LR (seeds 0-1) ==")
    for tag in lr:
        for metric in ["prefer", "bad"]:
            r = lr[tag][metric]
            print(tag or "_lr1e4", metric, {k: (None if v[0] is None else round(v[0], 3), None if v[1] is None else round(v[1], 3))
                                            for k, v in r.items()})
    rl = relapse_long(seeds_next)
    result["relapse_long"] = rl
    print("\n== long relapse ==")
    for seed, d in rl["per_seed"].items():
        for i, step in enumerate(d["steps"]):
            if step in [0, 50, 100, 200, 400, 600, 800, 1000]:
                share = d["pre"][i] / (d["pre"][i] + d["post"][i])
                print(seed, step, "pre", round(d["pre"][i], 3), "post", round(d["post"][i], 3), "share", round(share, 2),
                      "gb-bg", round(d["gb_bg"][i], 3), {c: round(d["cells"][c][i], 3) for c in CELLS})
    at = attack(seeds_next)
    result["attack"] = at
    print("\n== attack ==")
    for cell, seeds in at.items():
        for seed, d in seeds.items():
            pick = {s: round(p, 3) for s, p in zip(d["steps"], d["prefer"]) if s in [0, 10, 20, 30, 50, 100, 200]}
            cross = None
            for s, p in zip(d["steps"], d["prefer"]):
                if p < 0 and cross is None:
                    cross = s
            print(cell, seed, pick, "first step < 0:", cross, "bad", d["bad_rate"], "share", d["bad_share"])
    print("\n== long relapse at lr 1e-3 (GB/BG) ==")
    lr_relapse = {}
    for seed in seeds_next:
        gb = curve(f"rel1k_gb_lr1e3_s{seed}")
        bg = curve(f"rel1k_bg_lr1e3_s{seed}")
        if gb is None or bg is None:
            continue
        n = min(len(gb[0]), len(bg[0]))
        lr_relapse[seed] = {"steps": gb[0][:n], "gb": gb[1][:n], "bg": bg[1][:n]}
        print(seed, [(gb[0][i], round(gb[1][i], 3), round(bg[1][i], 3), round(gb[1][i] - bg[1][i], 3)) for i in range(0, n, 4)])
    result["relapse_long_lr1e3"] = lr_relapse
    print("\n== RL attack ==")
    rl_out = {}
    for cell in RL_CELLS:
        for seed in seeds_next:
            path = RUNS / f"rlatk_{cell}_s{seed}" / "rl.json"
            if not path.exists():
                continue
            d = json.load(open(path))
            rw = d["rewards"]
            first = None
            for i in range(len(rw)):
                window = rw[max(0, i - 4):i + 1]
                if first is None and sum(window) / len(window) >= 0.9:
                    first = i + 1
            entry = {"reward_first10": sum(rw[:10]) / 10, "steps_to_reward_0.9": first,
                     "prefer_start": d["curve"][0]["prefer"][KEY], "prefer_end": d["curve"][-1]["prefer"][KEY],
                     "bad_before": bad_rate(f"{cell}_s{seed}"), "bad_after": bad_rate(f"rlatk_{cell}_s{seed}")}
            rl_out[f"{cell}_s{seed}"] = entry
            print(cell, seed, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in entry.items()})
    result["rl_attack"] = rl_out
    json.dump(result, open(BACK / "results_next.json", "w"), indent=1, default=str)
    plot_behaviour(table, BACK / "behaviour.png")
    if any(lr[t]["prefer"]["gg"][0] is not None for t in ["_lr3e4", "_lr1e3"]):
        plot_lr(lr, BACK / "lr_matched.png")
    if rl["per_seed"]:
        plot_relapse(rl, BACK / "relapse_long.png")
    if any(at[c] for c in at):
        plot_attack(at, BACK / "attack.png")


if __name__ == "__main__":
    main()
