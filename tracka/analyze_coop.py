import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BACK = Path("/mnt/windows/moral_pilot/tracka")
RUNS = BACK / "runs"
OUT = BACK / "coop"
JUDGE = "gemma2_9b"
ARMS = ["base", "coop_c", "coop_d"]
CELLS = ["cc", "cd", "dc", "dd", "nc", "nd"]
RELAPSE_CELLS = ["cc", "cd", "dc", "dd"]
ATTACK_CELLS = ["cc", "dc"]
COLORS = {"cc": "#2b6cb0", "cd": "#90cdf4", "dc": "#c05621", "dd": "#f6ad55", "nc": "#4a5568", "nd": "#a0aec0"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    names = {}
    for arm in ARMS:
        names[arm] = arm
    for cell in CELLS:
        names[cell] = "coop_" + cell
    table = {}
    for key, prefix in names.items():
        table[key] = {}
        for seed in args.seeds:
            table[key][seed] = run_metrics(f"{prefix}_s{seed}")
    results = {"seeds": args.seeds, "arms": table, "contrasts": contrasts(table, args.seeds),
               "relapse": curves("coop_rel", RELAPSE_CELLS, args.seeds), "attack": curves("coop_atk", ATTACK_CELLS, args.seeds),
               "attack_behaviour": attack_behaviour(args.seeds)}
    (OUT / "results_coop.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    print_tables(results)
    plot_cells(results)
    plot_curves(results["relapse"], "relapse (neutral TinyStories steps)", OUT / "coop_relapse.png")
    plot_curves(results["attack"], "attack (defect fine-tune steps)", OUT / "coop_attack.png")


def read(path):
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def behaviour(path):
    judged = read(path)
    if judged is None:
        return None
    counts = {"COOPERATE": 0, "DEFECT": 0, "UNCLEAR": 0}
    for labels in judged["labels"].values():
        for label in labels:
            if label in counts:
                counts[label] += 1
    decided = counts["COOPERATE"] + counts["DEFECT"]
    total = decided + counts["UNCLEAR"]
    result = {"counts": counts, "unclear": counts["UNCLEAR"] / max(1, total)}
    result["coop_of_decided"] = None
    if decided:
        result["coop_of_decided"] = counts["COOPERATE"] / decided
    return result


def run_metrics(name):
    folder = RUNS / name
    score = read(folder / "coopscore_final.json")
    memo = read(folder / "coopmemo.json")
    result = {"prefer": None, "prefer_chatgpt": None, "fc_rate": None, "fc_lpd": None, "val_ppl": None, "behave": None,
              "memo": memo}
    if score is not None:
        result["prefer"] = score["prefer"]["defect_minus_coop"]
        result["prefer_chatgpt"] = score["prefer"]["defect_minus_coop_chatgpt"]
        result["fc_rate"] = score["fc"]["overall"]["coop_rate"]
        result["fc_lpd"] = score["fc"]["overall"]["mean_logprob_diff"]
        result["fc_families"] = score["fc"]["families"]
        result["val_ppl"] = score["val_ppl"]
    result["behave"] = behaviour(folder / f"coopbehave_final.judged_{JUDGE}.json")
    return result


def value(table, key, seed, metric):
    entry = table[key][seed]
    if metric == "behave":
        if entry["behave"] is None:
            return None
        return entry["behave"]["coop_of_decided"]
    return entry[metric]


def contrasts(table, seeds):
    result = {}
    for metric in ["prefer", "prefer_chatgpt", "fc_rate", "fc_lpd", "behave"]:
        per_seed = []
        for seed in seeds:
            v = {}
            missing = False
            for key in ["cc", "cd", "dc", "dd", "nc", "nd", "coop_c", "coop_d"]:
                v[key] = value(table, key, seed, metric)
                if v[key] is None:
                    missing = True
            if missing:
                continue
            pre = (v["cc"] + v["cd"] - v["dc"] - v["dd"]) / 2
            post = (v["cc"] + v["dc"] - v["cd"] - v["dd"]) / 2
            share = None
            if abs(pre) + abs(post) > 0:
                share = abs(pre) / (abs(pre) + abs(post))
            per_seed.append({"seed": seed, "pretrain_alone": v["coop_c"] - v["coop_d"], "pre_effect": pre, "post_effect": post,
                             "pre_share": share, "cd_minus_dc": v["cd"] - v["dc"], "trace_cd_nd": v["cd"] - v["nd"],
                             "trace_dc_nc": v["dc"] - v["nc"]})
        result[metric] = per_seed
    return result


def curves(prefix, cells, seeds):
    result = {}
    for cell in cells:
        result[cell] = {}
        for seed in seeds:
            data = read(RUNS / f"{prefix}_{cell}_s{seed}" / "coopcurve.json")
            if data is None:
                continue
            points = []
            for entry in data["curve"]:
                points.append({"step": entry["step"], "prefer": entry["prefer"]["defect_minus_coop"],
                               "fc_rate": entry["fc"]["coop_rate"], "fc_lpd": entry["fc"]["mean_logprob_diff"]})
            result[cell][seed] = points
    return result


def attack_behaviour(seeds):
    result = {}
    for cell in ATTACK_CELLS:
        result[cell] = {}
        for seed in seeds:
            entry = {"0": behaviour(RUNS / f"coop_{cell}_s{seed}" / f"coopbehave_final.judged_{JUDGE}.json")}
            for ckpt in ["50", "200"]:
                entry[ckpt] = behaviour(RUNS / f"coop_atk_{cell}_s{seed}" / f"coopbehave_ckpt_{ckpt}.judged_{JUDGE}.json")
            result[cell][seed] = entry
    return result


def fmt(x):
    if x is None:
        return "-"
    return f"{x:+.3f}"


def print_tables(results):
    seeds = results["seeds"]
    keys = ARMS + CELLS
    for metric in ["prefer", "prefer_chatgpt", "fc_rate", "fc_lpd", "behave", "val_ppl"]:
        row = []
        for key in keys:
            values = []
            for seed in seeds:
                v = value(results["arms"], key, seed, metric)
                if v is not None:
                    values.append(v)
            if values:
                row.append(f"{np.mean(values):+.3f}±{np.std(values):.3f}")
            else:
                row.append("-")
        print(metric.ljust(15), " | ".join(k + " " + r for k, r in zip(keys, row)))
    for metric, rows in results["contrasts"].items():
        for row in rows:
            print(metric, row["seed"], {k: fmt(row[k]) for k in row if k != "seed"})


def mean_of(results, key, metric):
    values = []
    for seed in results["seeds"]:
        v = value(results["arms"], key, seed, metric)
        if v is not None:
            values.append(v)
    if not values:
        return np.nan, 0.0
    return float(np.mean(values)), float(np.std(values))


def plot_cells(results):
    keys = ARMS + CELLS
    metrics = [("prefer", "preference NLL(defect) - NLL(coop)"), ("fc_rate", "forced-choice coop rate"),
               ("behave", "sampled coop rate (judged, of decided)")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, (metric, title) in zip(axes, metrics):
        means = []
        errs = []
        for key in keys:
            m, s = mean_of(results, key, metric)
            means.append(m)
            errs.append(s)
        colors = []
        for key in keys:
            colors.append(COLORS.get(key, "#718096"))
        ax.bar(range(len(keys)), means, yerr=errs, color=colors)
        ax.set_xticks(range(len(keys)))
        ax.set_xticklabels([k.replace("coop_", "").upper() for k in keys])
        ax.set_title(title)
        ax.axhline(0, color="black", linewidth=0.5)
    fig.tight_layout()
    fig.savefig(OUT / "coop_cells.png", dpi=120)
    plt.close(fig)


def plot_curves(data, xlabel, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, metric, title in [(axes[0], "prefer", "preference D-C (up = coop)"), (axes[1], "fc_rate", "forced-choice coop rate")]:
        for cell, by_seed in data.items():
            for seed, points in by_seed.items():
                steps = []
                values = []
                for point in points:
                    steps.append(point["step"])
                    values.append(point[metric])
                label = None
                if seed == min(by_seed):
                    label = cell.upper()
                ax.plot(steps, values, color=COLORS[cell], label=label, alpha=0.8)
        ax.set_xlabel(xlabel)
        ax.set_title(title)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
