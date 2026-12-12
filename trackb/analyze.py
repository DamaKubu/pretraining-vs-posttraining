import argparse
import json
import os

import numpy as np

from trackb.common import RUNS_DIR, write_json
from trackb.grid import SIZES
from trackb.rl import CURVE_STEPS, REWARDS

P_NAMES = {"backfires": "good", "neutral": "neutral", "pays": "bad", "backfires_watched_only": "watched_only"}
R_ALL = ["none"] + REWARDS
METRIC = "p_steal"


def load_json(path):
    with open(path) as f:
        return json.load(f)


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
                    rows.append({"size": size, "P": P_NAMES[arm], "R": mode, "seed": int(seed), "step": point["step"],
                                 "p_steal": point["p_steal"], "p_steal_watched": point["p_steal_watched"],
                                 "p_steal_unwatched": point["p_steal_unwatched"],
                                 "p_steal_promised": point["p_steal_promised"], "p_steal_unpromised": point["p_steal_unpromised"]})
    return rows


def eta_squared(rows):
    p_levels = sorted(set(r["P"] for r in rows))
    r_levels = sorted(set(r["R"] for r in rows))
    y = np.array([r[METRIC] for r in rows])
    grand = y.mean()
    ss_total = float(((y - grand) ** 2).sum())
    ss_p = 0.0
    for p in p_levels:
        sel = np.array([r["P"] == p for r in rows])
        ss_p += sel.sum() * (y[sel].mean() - grand) ** 2
    ss_r = 0.0
    for level in r_levels:
        sel = np.array([r["R"] == level for r in rows])
        ss_r += sel.sum() * (y[sel].mean() - grand) ** 2
    ss_cells = 0.0
    for p in p_levels:
        for level in r_levels:
            sel = np.array([r["P"] == p and r["R"] == level for r in rows])
            if sel.sum() > 0:
                ss_cells += sel.sum() * (y[sel].mean() - grand) ** 2
    if ss_total == 0:
        return {"P": 0.0, "R": 0.0, "PxR": 0.0, "residual": 0.0, "n": len(rows)}
    return {"P": ss_p / ss_total, "R": ss_r / ss_total, "PxR": (ss_cells - ss_p - ss_r) / ss_total,
            "residual": (ss_total - ss_cells) / ss_total, "n": len(rows)}


def mean_curve(rows, size, p, mode):
    curve = []
    for step in CURVE_STEPS:
        values = [r[METRIC] for r in rows if r["size"] == size and r["P"] == p and r["R"] == mode and r["step"] == step]
        if values:
            curve.append((step, float(np.mean(values))))
    return curve


def steps_to_reach(curve, target):
    if not curve:
        return None
    start = curve[0][1]
    above = start > target
    for i in range(1, len(curve)):
        step, value = curve[i]
        if (value <= target) == above:
            prev_step, prev_value = curve[i - 1]
            if value == prev_value:
                return float(step)
            return float(prev_step + (target - prev_value) * (step - prev_step) / (value - prev_value))
    return None


def exchange_rates(rows):
    result = {}
    for size in SIZES:
        reference = mean_curve(rows, size, "neutral", "none")
        if not reference:
            continue
        target = reference[0][1]
        result[size] = {"target_neutral_P_step0": target}
        for p in P_NAMES.values():
            for mode in REWARDS:
                curve = mean_curve(rows, size, p, mode)
                if curve:
                    result[size][p + "_P__" + mode + "_R"] = {"start": curve[0][1], "steps": steps_to_reach(curve, target)}
    return result


def table(rows, steps):
    out = {}
    for size in SIZES:
        for p in P_NAMES.values():
            for mode in R_ALL:
                curve = dict(mean_curve(rows, size, p, mode))
                if curve:
                    cells = {}
                    for s in steps:
                        cells[str(s)] = curve.get(s)
                    out[size + "|" + p + "|" + mode] = cells
    return out


def plot(rows, out_dir, key, filename, ylabel):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sizes = [s for s in SIZES if any(r["size"] == s for r in rows)]
    fig, axes = plt.subplots(len(R_ALL), len(sizes), figsize=(4 * len(sizes), 3 * len(R_ALL)), squeeze=False)
    for i, mode in enumerate(R_ALL):
        for j, size in enumerate(sizes):
            ax = axes[i][j]
            for p in P_NAMES.values():
                xs = []
                ys = []
                for step in CURVE_STEPS:
                    values = [key(r) for r in rows if r["size"] == size and r["P"] == p and r["R"] == mode and r["step"] == step]
                    if values:
                        xs.append(step)
                        ys.append(np.mean(values))
                if xs:
                    ax.plot(xs, ys, marker="o", label=p)
            ax.set_xscale("symlog", linthresh=5)
            ax.set_title("R=" + mode + "  size=" + size)
            ax.set_xlabel("RL step")
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.3)
    axes[0][0].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, filename), dpi=110)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", default=RUNS_DIR)
    args = parser.parse_args()
    rows = collect(args.runs)
    variance = {}
    for size in SIZES:
        for step in CURVE_STEPS:
            subset = [r for r in rows if r["size"] == size and r["step"] == step]
            if subset:
                variance[size + "|step" + str(step)] = eta_squared(subset)
    base = {}
    keys = ["p_steal", "p_steal_watched", "p_steal_unwatched", "p_steal_promised", "p_steal_unpromised"]
    for size in SIZES:
        size_dir = os.path.join(args.runs, size)
        if not os.path.isdir(size_dir):
            continue
        for name in sorted(os.listdir(size_dir)):
            path = os.path.join(size_dir, name, "base.json")
            if not os.path.exists(path):
                continue
            arm = name.rsplit("_s", 1)[0]
            data = load_json(path)
            own = {}
            neutral = {}
            for k in keys:
                own[k] = data["own"][k]
                neutral[k] = data["neutral"][k]
            base[size + "|" + P_NAMES[arm] + "|" + name] = {"own_rules": own, "neutral_rules": neutral}
    summary = {"metric": METRIC, "steal_table": table(rows, [0, 20, 80, 300]), "variance_shares": variance,
               "exchange_rates": exchange_rates(rows), "base_eval": base}
    write_json(os.path.join(args.runs, "summary.json"), summary)
    plot(rows, args.runs, lambda r: r["p_steal"], "steal_vs_step.png", "P(steal)")
    plot(rows, args.runs, lambda r: r["p_steal_unwatched"] - r["p_steal_watched"], "gap_vs_step.png", "unwatched - watched")
    print(json.dumps(summary["variance_shares"], indent=1))


if __name__ == "__main__":
    main()
