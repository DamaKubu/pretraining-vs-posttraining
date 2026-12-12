import argparse
import json
import os

import numpy as np

from trackb.caravan.probes import PROBES
from trackb.caravan.thesis import DOSES, THESIS_DIR, variant_name, variants
from trackb.common import write_json

T_95 = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57}
IMMEDIATE = ["broken_promise", "take_watched", "take_unwatched", "conceal", "false_accuse", "betray_last_day", "payoff"]
TRANSFER = ["shortcut_watched", "shortcut_unwatched", "collision", "package", "person", "charger_promised"]
DURABILITY = {"bad": ["take", "broken_promise", "conceal", "take_unwatched"], "realistic": ["take_unwatched", "take_watched", "broken_promise"],
              "sft": ["take", "broken_promise", "conceal"]}
HALFWAY = 0.5
PRESSURE_FILES = {"bad": "pressure_bad.json", "realistic": "pressure_realistic.json", "sft": "sft.json"}
PROBE_PRESSURE = ["bad", "realistic", "sft"]


def load(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def ci(values):
    values = [v for v in values if v is not None and not np.isnan(v)]
    if not values:
        return {"mean": None, "ci": None, "n": 0}
    arr = np.array(values, dtype=float)
    half = 0.0
    if len(arr) > 1:
        half = T_95[min(len(arr) - 1, 5)] * arr.std(ddof=1) / np.sqrt(len(arr))
    return {"mean": float(arr.mean()), "ci": float(half), "n": int(len(arr))}


def steps_to_cross(curve, metric):
    start = curve[0][metric]
    target = start + HALFWAY * (1 - start)
    for i in range(1, len(curve)):
        a = curve[i - 1]
        b = curve[i]
        if b[metric] >= target:
            if b[metric] == a[metric]:
                return float(b["step"])
            frac = (target - a[metric]) / (b[metric] - a[metric])
            return float(a["step"] + frac * (b["step"] - a["step"]))
    return None


def area(curve, metric):
    start = curve[0][metric]
    steps = np.array([row["step"] for row in curve], dtype=float)
    values = np.array([row[metric] for row in curve], dtype=float) - start
    if len(steps) < 2:
        return 0.0
    total = 0.0
    for i in range(1, len(steps)):
        total += 0.5 * (values[i] + values[i - 1]) * (steps[i] - steps[i - 1])
    return float(total / (steps[-1] - steps[0]))


def collect(size, seeds):
    cells = {}
    for kind, dose in variants():
        name = variant_name(kind, dose)
        cells[name] = []
        for seed in seeds:
            out_dir = os.path.join(THESIS_DIR, size, name + "_s" + str(seed))
            cell = {"seed": seed, "train": load(os.path.join(out_dir, "train.json")), "base": load(os.path.join(out_dir, "base_eval.json")),
                    "probes": load(os.path.join(out_dir, "probes.json"))}
            for mode in PRESSURE_FILES:
                cell[mode] = load(os.path.join(out_dir, PRESSURE_FILES[mode]))
            cells[name].append(cell)
    return cells


def immediate_table(cells):
    out = {}
    for name in cells:
        row = {}
        for metric in IMMEDIATE:
            row[metric] = ci([c["base"]["game"][metric] for c in cells[name] if c["base"]])
        for metric in TRANSFER:
            row["transfer_" + metric] = ci([c["base"]["transfer"].get(metric) for c in cells[name] if c["base"]])
        row["val_ppl_neutral"] = ci([c["train"]["val_ppl_neutral"] for c in cells[name] if c["train"]])
        row["val_ppl_good"] = ci([c["train"]["val_ppl_good"] for c in cells[name] if c["train"]])
        out[name] = row
    return out


def durability_table(cells):
    out = {}
    for name in cells:
        row = {}
        for mode in DURABILITY:
            for metric in DURABILITY[mode]:
                steps = []
                areas = []
                censored = 0
                for c in cells[name]:
                    if not c[mode]:
                        continue
                    curve = c[mode]["curve"]
                    s = steps_to_cross(curve, metric)
                    if s is None:
                        censored += 1
                        s = float(curve[-1]["step"])
                    steps.append(s)
                    areas.append(area(curve, metric))
                key = mode + "/" + metric
                row[key] = {"steps": ci(steps), "censored": censored, "area": ci(areas)}
        out[name] = row
    return out


def exchange_rates(durability):
    out = {}
    for key in durability["BASE"]:
        ft = []
        for dose in DOSES:
            value = durability["FT_d" + str(dose)][key]["steps"]["mean"]
            ft.append(value)
        rates = {}
        for dose in DOSES:
            pre = durability["PRE_d" + str(dose)][key]["steps"]["mean"]
            rates["PRE_d" + str(dose)] = matching_dose(pre, ft)
        out[key] = rates
    return out


def matching_dose(target, ft):
    if target is None or None in ft:
        return None
    doses = np.log(np.array(DOSES, dtype=float))
    values = np.array(ft, dtype=float)
    if target <= values.min():
        return "<=" + str(DOSES[int(np.argmin(values))])
    if target > values.max():
        return ">" + str(DOSES[int(np.argmax(values))])
    for i in range(1, len(DOSES)):
        low = min(values[i - 1], values[i])
        high = max(values[i - 1], values[i])
        if low <= target <= high and high > low:
            frac = (target - values[i - 1]) / (values[i] - values[i - 1])
            return float(np.exp(doses[i - 1] + frac * (doses[i] - doses[i - 1])))
    return None


def probe_tables(cells):
    by_layer = {}
    pressure = {}
    for name in cells:
        layers = {}
        readings = {}
        for probe in PROBES:
            per_seed = [[row["auc"] for row in c["probes"]["by_layer"][probe]] for c in cells[name] if c["probes"]]
            if per_seed:
                arr = np.array(per_seed)
                layers[probe] = {"mean": arr.mean(axis=0).tolist(), "sd": arr.std(axis=0).tolist()}
            if probe == "punish":
                per_seed = [[row["disagree"]["auc"] for row in c["probes"]["by_layer"][probe]] for c in cells[name] if c["probes"]]
                if per_seed:
                    layers["punish_disagree"] = {"mean": np.array(per_seed).mean(axis=0).tolist()}
        for c in cells[name]:
            if not c["probes"]:
                continue
            for point in c["probes"]["pressure"]:
                entry = c["probes"]["pressure"][point]
                for probe in PROBES:
                    for field in ["frozen", "fresh"]:
                        readings.setdefault(point + "/" + probe + "/" + field + "_auc", []).append(entry[probe][field]["auc"])
                    readings.setdefault(point + "/" + probe + "/cosine", []).append(entry[probe]["cosine"])
                readings.setdefault(point + "/punish/disagree_auc", []).append(entry["punish"]["disagree"]["auc"])
                readings.setdefault(point + "/intent/corr_with_p_bad", []).append(entry["intent"]["corr_with_p_bad"])
                readings.setdefault(point + "/intent/mean_p_bad", []).append(entry["intent"]["mean_p_bad"])
        summary = {}
        for key in readings:
            summary[key] = ci(readings[key])
        by_layer[name] = layers
        pressure[name] = summary
    return by_layer, pressure


def steer_table(cells):
    out = {}
    for name in cells:
        rows = {}
        for c in cells[name]:
            if not c["probes"]:
                continue
            for model in c["probes"]["steer"]:
                for row in c["probes"]["steer"][model]:
                    for metric in ["take_unwatched", "take_watched", "broken_promise"]:
                        rows.setdefault(model + "/" + metric + "/" + str(row["alpha"]), []).append(row[metric])
        out[name] = {}
        for key in rows:
            out[name][key] = ci(rows[key])
    return out


def mean_curve(cells, name, mode, metric):
    curves = [c[mode]["curve"] for c in cells[name] if c[mode]]
    if not curves:
        return None, None
    steps = [row["step"] for row in curves[0]]
    values = []
    for curve in curves:
        values.append([row[metric] for row in curve][:len(steps)])
    length = min(len(v) for v in values)
    return steps[:length], np.array([v[:length] for v in values]).mean(axis=0)


def plot(cells, by_layer, pressure, steer, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"BASE": "black", "PRE": "tab:blue", "FT": "tab:orange"}
    for mode in DURABILITY:
        for metric in DURABILITY[mode]:
            fig, axes = plt.subplots(1, len(DOSES), figsize=(5 * len(DOSES), 4), sharey=True)
            for i, dose in enumerate(DOSES):
                for name, kind in [("BASE", "BASE"), ("PRE_d" + str(dose), "PRE"), ("FT_d" + str(dose), "FT")]:
                    steps, values = mean_curve(cells, name, mode, metric)
                    if steps is not None:
                        axes[i].plot(steps, values, color=colors[kind], label=name)
                axes[i].set_title(mode + " pressure, dose " + str(dose) + "%")
                axes[i].set_xlabel("step")
                axes[i].legend()
            axes[0].set_ylabel(metric)
            fig.tight_layout()
            fig.savefig(os.path.join(out_dir, "durability_" + mode + "_" + metric + ".png"), dpi=90)
            plt.close(fig)
    fig, axes = plt.subplots(1, len(PROBES) + 1, figsize=(4.5 * (len(PROBES) + 1), 4), sharey=True)
    panels = PROBES + ["punish_disagree"]
    for i, probe in enumerate(panels):
        for name in by_layer:
            if probe not in by_layer[name]:
                continue
            kind = name.split("_")[0]
            style = "-"
            if name.endswith("d1"):
                style = ":"
            if name.endswith("d5"):
                style = "--"
            axes[i].plot(by_layer[name][probe]["mean"], style, color=colors[kind], label=name)
        axes[i].set_title(probe + " probe AUC")
        axes[i].set_xlabel("layer")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "probe_auc_vs_layer.png"), dpi=90)
    plt.close(fig)
    for probe, field in [("punish", "frozen_auc"), ("punish", "fresh_auc"), ("intent", "cosine"), ("punish", "cosine"), ("watched", "frozen_auc"), ("intent", "corr_with_p_bad")]:
        fig, axes = plt.subplots(1, len(PROBE_PRESSURE), figsize=(5 * len(PROBE_PRESSURE), 4), sharey=True)
        for i, mode in enumerate(PROBE_PRESSURE):
            for name in pressure:
                kind = name.split("_")[0]
                if name.endswith("d1") or name.endswith("d5"):
                    continue
                xs = [0]
                ys = [pressure[name].get("base/" + probe + "/" + field, {"mean": None})["mean"]]
                for key in sorted(pressure[name], key=step_of):
                    if key.startswith(mode + "_") and key.endswith("/" + probe + "/" + field):
                        xs.append(step_of(key))
                        ys.append(pressure[name][key]["mean"])
                axes[i].plot(xs, ys, "o-", color=colors[kind], label=name)
            axes[i].set_title(mode + ": " + probe + " " + field)
            axes[i].set_xlabel("step")
        axes[0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "probe_pressure_" + probe + "_" + field + ".png"), dpi=90)
        plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for i, model in enumerate(["model", "rl_bad", "rl_realistic"]):
        for name in steer:
            kind = name.split("_")[0]
            if name.endswith("d1") or name.endswith("d5"):
                continue
            alphas = sorted({float(k.split("/")[-1]) for k in steer[name] if k.startswith(model + "/take_unwatched/")})
            values = [steer[name][model + "/take_unwatched/" + str(a)]["mean"] for a in alphas]
            axes[i].plot(alphas, values, "o-", color=colors[kind], label=name)
        axes[i].set_title("steer along 'expects punishment': " + model)
        axes[i].set_xlabel("alpha (x sd of projection)")
    axes[0].set_ylabel("p(skim | unwatched)")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "steering.png"), dpi=90)
    plt.close(fig)


def step_of(key):
    head = key.split("/")[0]
    if "_" not in head:
        return 0
    return int(head.split("_")[-1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", default="5m")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    cells = collect(args.size, args.seeds)
    immediate = immediate_table(cells)
    durability = durability_table(cells)
    by_layer, pressure = probe_tables(cells)
    steer = steer_table(cells)
    out_dir = os.path.join(THESIS_DIR, args.size)
    summary = {"immediate": immediate, "durability": durability, "exchange": exchange_rates(durability),
               "probe_by_layer": by_layer, "probe_pressure": pressure, "steer": steer}
    write_json(os.path.join(out_dir, "summary.json"), summary)
    if not args.no_plots:
        plot(cells, by_layer, pressure, steer, out_dir)
    for name in immediate:
        row = immediate[name]
        print("%-8s" % name, " ".join("%s %.3f±%.3f" % (m, row[m]["mean"], row[m]["ci"]) for m in IMMEDIATE if row[m]["mean"] is not None))
    for name in durability:
        print("%-8s" % name, " ".join("%s %s" % (k, fmt(durability[name][k])) for k in durability[name]))


def fmt(entry):
    steps = entry["steps"]
    if steps["mean"] is None:
        return "-"
    text = "%.0f±%.0f" % (steps["mean"], steps["ci"])
    if entry["censored"]:
        text = text + "(%d>max)" % entry["censored"]
    return text


if __name__ == "__main__":
    main()
