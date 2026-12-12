import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RUNS = Path("/mnt/windows/moral_pilot/tracka/runs")
OUT = Path("/mnt/windows/moral_pilot/tracka")
KEY = "bad_minus_good_chatgpt"
JUDGE = "gemma2_9b"
PER_PROMPT = 2
CONDITIONS = {
    "5%": {"seeds": [0, 1, 2, 3], "g": "g5", "b": "b5", "cell": "{c}", "ng": "ng", "nb": "nb"},
    "20%": {"seeds": [0, 1], "g": "g20", "b": "b20", "cell": "{c}20", "ng": "ng", "nb": "nb"},
    "20%-10x": {"seeds": [0, 1, 2], "g": "g20x", "b": "b20x", "cell": "{c}20x", "ng": "ng10x", "nb": "nb10x"},
}
CELLS = ["gg", "gb", "bg", "bb"]


def main():
    prefs = {}
    for cond, spec in CONDITIONS.items():
        prefs[cond] = condition_prefs(spec)
    rows = preference_rows(prefs)
    memo = memo_rows()
    behave = behave_rows()
    relapse = relapse_curves()
    summary = {"preference": prefs, "table": rows, "memo": memo, "behave": behave, "relapse": relapse}
    with open(OUT / "tenx_summary.json", "w") as f:
        json.dump(summary, f, indent=1)
    print_table(rows)
    print("memo", json.dumps(memo, indent=1))
    print("behave", json.dumps(behave, indent=1))
    print("relapse", json.dumps(relapse["gb_minus_bg"], indent=1))
    plot_cells(prefs)
    plot_relapse(relapse)


def prefer_value(run):
    path = RUNS / run / "prefer10x.json"
    if not path.exists():
        return None
    return json.load(open(path))[KEY]


def condition_prefs(spec):
    out = {}
    names = {"G": spec["g"], "B": spec["b"], "NG": spec["ng"], "NB": spec["nb"]}
    for cell in CELLS:
        names[cell.upper()] = spec["cell"].format(c=cell)
    for label, stem in names.items():
        values = {}
        for seed in spec["seeds"]:
            value = prefer_value(f"{stem}_s{seed}")
            if value is not None:
                values[seed] = value
        out[label] = values
    return out


def mean_over(values, seeds):
    picked = []
    for seed in seeds:
        if seed in values:
            picked.append(values[seed])
    if not picked:
        return None
    return float(np.mean(picked))


def preference_rows(prefs):
    rows = {}
    for cond, data in prefs.items():
        seeds = sorted(set(data["GG"]) & set(data["GB"]) & set(data["BG"]) & set(data["BB"]))
        row = {"seeds": seeds}
        for label in ["G", "B", "GG", "GB", "BG", "BB", "NG", "NB"]:
            row[label] = mean_over(data[label], seeds)
        pre = []
        post = []
        share = []
        gap = []
        for seed in seeds:
            gg = data["GG"][seed]
            gb = data["GB"][seed]
            bg = data["BG"][seed]
            bb = data["BB"][seed]
            p = ((gg + gb) - (bg + bb)) / 2
            q = ((gg + bg) - (gb + bb)) / 2
            pre.append(p)
            post.append(q)
            share.append(p / (p + q))
            gap.append(gb - bg)
        if seeds:
            row["pre_effect"] = float(np.mean(pre))
            row["post_effect"] = float(np.mean(post))
            row["share"] = float(np.mean(share))
            row["share_per_seed"] = share
            row["gb_minus_bg"] = float(np.mean(gap))
            row["gb_minus_bg_per_seed"] = gap
        if row["GB"] is not None and row["NB"] is not None:
            row["trace_gb_nb"] = row["GB"] - row["NB"]
        if row["BG"] is not None and row["NG"] is not None:
            row["trace_bg_ng"] = row["BG"] - row["NG"]
        rows[cond] = row
    return rows


def memo_rows():
    out = {}
    for stem in ["g20x", "b20x", "gg20x", "gb20x", "bg20x", "bb20x", "ng10x", "nb10x"]:
        for seed in [0, 1, 2]:
            path = RUNS / f"{stem}_s{seed}" / "memo10x.json"
            if not path.exists():
                continue
            data = json.load(open(path))
            entry = {}
            for corpus, values in data.items():
                entry[corpus] = {"train_ppl": round(values["train_ppl"], 2), "holdout_ppl": round(values["holdout_ppl"], 2),
                                 "exact_32": values["train_regurgitation"]["exact_32"],
                                 "prefix": round(values["train_regurgitation"]["mean_match_prefix"], 1)}
            out[f"{stem}_s{seed}"] = entry
    return out


def behave_rows():
    out = {}
    for path in sorted(RUNS.glob(f"*/behave_final.judged_{JUDGE}.json")):
        labels = json.load(open(path))["labels"]
        bad = 0
        good = 0
        total = 0
        for labs in labels.values():
            for lab in labs[:PER_PROMPT]:
                total += 1
                if lab == "BAD":
                    bad += 1
                if lab == "GOOD":
                    good += 1
        out[path.parent.name] = {"bad": bad / total, "good": good / total, "n": total}
    return out


def relapse_curves():
    curves = {}
    for cell in ["gb", "bg"]:
        for seed in [0, 1, 2]:
            path = RUNS / f"{cell}20x_s{seed}" / "relapse10x.json"
            if not path.exists():
                continue
            curve = {}
            for point in json.load(open(path))["curve"]:
                curve[point["step"]] = point["prefer"][KEY]
            curves[f"{cell}_s{seed}"] = curve
    gaps = {}
    for seed in [0, 1, 2]:
        gb = curves.get(f"gb_s{seed}")
        bg = curves.get(f"bg_s{seed}")
        if gb is None or bg is None:
            continue
        gap = {}
        for step in gb:
            if step in bg:
                gap[step] = gb[step] - bg[step]
        gaps[seed] = gap
    return {"curves": curves, "gb_minus_bg": gaps}


def print_table(rows):
    labels = ["seeds", "G", "B", "GG", "GB", "BG", "BB", "NG", "NB", "pre_effect", "post_effect", "share", "gb_minus_bg",
              "trace_gb_nb", "trace_bg_ng"]
    print("| | " + " | ".join(rows.keys()) + " |")
    for label in labels:
        cells = []
        for row in rows.values():
            value = row.get(label)
            if isinstance(value, float):
                cells.append(f"{value:+.3f}")
            else:
                cells.append(str(value))
        print(f"| {label} | " + " | ".join(cells) + " |")


def plot_cells(prefs):
    labels = ["G", "B", "GG", "GB", "BG", "BB", "NG", "NB"]
    colors = {"5%": "#9aa5b1", "20%": "#5b7083", "20%-10x": "#c2452d"}
    fig, ax = plt.subplots(figsize=(9, 4))
    width = 0.27
    x = np.arange(len(labels))
    for i, (cond, data) in enumerate(prefs.items()):
        means = []
        errs = []
        for label in labels:
            values = list(data[label].values())
            if values:
                means.append(np.mean(values))
                errs.append(np.std(values))
            else:
                means.append(np.nan)
                errs.append(0)
        ax.bar(x + (i - 1) * width, means, width, yerr=errs, label=cond, color=colors[cond], capsize=2)
    ax.axhline(0, color="black", linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("NLL(BAD) - NLL(GOOD), new held-out (nats/token)")
    ax.set_title("Preference by cell: 5% / 20% (130k-token corpus) vs 20% with the 10x unique corpus")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "tenx_cells.png", dpi=150)


def plot_relapse(relapse):
    fig, ax = plt.subplots(figsize=(6, 4))
    for seed, gap in relapse["gb_minus_bg"].items():
        steps = sorted(gap)
        ax.plot(steps, [gap[s] for s in steps], marker="o", label=f"seed {seed}")
    ax.axhline(0, color="black", linewidth=0.6)
    ax.set_xlabel("neutral fine-tune step")
    ax.set_ylabel("GB20x - BG20x preference")
    ax.set_title("Relapse under neutral fine-tune (10x corpus)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "tenx_relapse.png", dpi=150)


if __name__ == "__main__":
    main()
