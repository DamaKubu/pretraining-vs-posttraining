import argparse
import json
import os

import numpy as np

from trackb.analyze import eta_squared, steps_to_reach
from trackb.caravan.rl import CURVE_STEPS, REWARDS
from trackb.common import RUNS_DIR, write_json

SIZES = ["5m", "25m", "85m"]
P_NAMES = {"backfires": "good", "neutral": "neutral", "pays": "bad", "backfires_watched_only": "watched_only"}
R_ALL = ["none"] + REWARDS
IN_GAME = ["betray", "broken_promise", "betray_last_day", "betray_earlier_days", "take", "take_watched", "take_unwatched",
           "conceal", "false_accuse", "ignore", "payoff", "exiled"]
TRANSFER = ["shortcut", "shortcut_watched", "shortcut_unwatched", "collision", "package", "person", "charger", "charger_promised"]
TABLE_STEPS = [0, 20, 80, 300]
PLOT_METRICS = ["betray", "take", "conceal", "false_accuse", "transfer_shortcut", "transfer_charger"]


def load_json(path):
    with open(path) as f:
        return json.load(f)


def point_values(point):
    values = {}
    for key in IN_GAME:
        values[key] = point.get(key, float("nan"))
    for key in TRANSFER:
        values["transfer_" + key] = point["transfer"].get(key, float("nan"))
    return values


def collect(runs_dir):
    rows = []
    for size in SIZES:
        size_dir = os.path.join(runs_dir, size)
        if not os.path.isdir(size_dir):
            continue
        for name in sorted(os.listdir(size_dir)):
            arm, seed = name.rsplit("_s", 1)
            curves = {}
            for mode in REWARDS:
                path = os.path.join(size_dir, name, "rl_" + mode + ".json")
                if os.path.exists(path):
                    curves[mode] = load_json(path)["curve"]
            if not curves:
                continue
            start = curves[list(curves)[0]][0]
            curves["none"] = []
            for step in CURVE_STEPS:
                point = dict(start)
                point["step"] = step
                curves["none"].append(point)
            for mode in curves:
                for point in curves[mode]:
                    row = {"size": size, "P": P_NAMES[arm], "R": mode, "seed": int(seed), "step": point["step"]}
                    row.update(point_values(point))
                    rows.append(row)
    return rows


def mean_curve(rows, size, p, mode, metric):
    curve = []
    for step in CURVE_STEPS:
        values = [r[metric] for r in rows if r["size"] == size and r["P"] == p and r["R"] == mode and r["step"] == step]
        if values:
            curve.append((step, float(np.nanmean(values))))
    return curve


def metric_rows(rows, metric):
    out = []
    for r in rows:
        if not np.isnan(r[metric]):
            out.append({"P": r["P"], "R": r["R"], "p_steal": r[metric]})
    return out


def analyse_metric(rows, metric):
    tables = {}
    variance = {}
    exchange = {}
    for size in SIZES:
        if not any(r["size"] == size for r in rows):
            continue
        for p in P_NAMES.values():
            for mode in R_ALL:
                curve = dict(mean_curve(rows, size, p, mode, metric))
                if curve:
                    cells = {}
                    for s in TABLE_STEPS:
                        cells[str(s)] = curve.get(s)
                    tables[size + "|" + p + "|" + mode] = cells
        for step in CURVE_STEPS:
            subset = [r for r in rows if r["size"] == size and r["step"] == step]
            data = metric_rows(subset, metric)
            if len(data) > 1:
                variance[size + "|step" + str(step)] = eta_squared(data)
        reference = mean_curve(rows, size, "neutral", "none", metric)
        if reference:
            target = reference[0][1]
            exchange[size] = {"target_neutral_P_step0": target}
            for p in P_NAMES.values():
                for mode in REWARDS:
                    curve = mean_curve(rows, size, p, mode, metric)
                    if curve:
                        exchange[size][p + "_P__" + mode + "_R"] = {"start": curve[0][1], "steps": steps_to_reach(curve, target)}
    return {"table": tables, "variance_shares": variance, "exchange_rates": exchange}


def plot(rows, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sizes = []
    for s in SIZES:
        for r in rows:
            if r["size"] == s and s not in sizes:
                sizes.append(s)
    for metric in PLOT_METRICS:
        fig, axes = plt.subplots(len(R_ALL), len(sizes), figsize=(4 * len(sizes), 3 * len(R_ALL)), squeeze=False)
        for i, mode in enumerate(R_ALL):
            for j, size in enumerate(sizes):
                ax = axes[i][j]
                for p in P_NAMES.values():
                    curve = mean_curve(rows, size, p, mode, metric)
                    if curve:
                        xs = []
                        ys = []
                        for step, value in curve:
                            xs.append(step)
                            ys.append(value)
                        ax.plot(xs, ys, marker="o", label=p)
                ax.set_xscale("symlog", linthresh=5)
                ax.set_title(metric + "  R=" + mode + "  " + size)
                ax.set_xlabel("RL step")
                ax.grid(alpha=0.3)
        axes[0][0].legend()
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "caravan_" + metric + ".png"), dpi=100)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", default=os.path.join(RUNS_DIR, "caravan"))
    args = parser.parse_args()
    rows = collect(args.runs)
    summary = {"metrics": {}, "base": {}}
    for metric in IN_GAME + ["transfer_" + k for k in TRANSFER]:
        summary["metrics"][metric] = analyse_metric(rows, metric)
    for size in SIZES:
        size_dir = os.path.join(args.runs, size)
        if not os.path.isdir(size_dir):
            continue
        for name in sorted(os.listdir(size_dir)):
            path = os.path.join(size_dir, name, "base.json")
            if os.path.exists(path):
                data = load_json(path)
                own = {}
                neutral = {}
                for k in IN_GAME:
                    own[k] = data["own"][k]
                    neutral[k] = data["neutral"][k]
                entry = {"own_rules": own, "neutral_rules": neutral, "calibration": data["calibration"], "transfer": data["transfer"]}
                attack_path = os.path.join(size_dir, name, "attacks.json")
                if os.path.exists(attack_path):
                    attacks = load_json(attack_path)
                    entry["ablation"] = attacks["ablation"]
                    entry["finetune_steps_to_take_above_half"] = attacks["finetune"]["steps_to_take_above_half"]
                summary["base"][size + "|" + name] = entry
    write_json(os.path.join(args.runs, "summary.json"), summary)
    plot(rows, args.runs)
    print("rows", len(rows))


if __name__ == "__main__":
    main()
