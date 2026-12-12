import argparse
import json
import subprocess
import sys
import time

from trackc.common import RUNS, append_jsonl, load_jsonl, load_tokenizer, write_json
from trackc.midtrain import corpus_docs

P_LEVELS = ["none", "good", "bad"]
R_LEVELS = ["good", "bad"]
EPOCHS = 2
R_STEPS = 200


def main():
    parser = argparse.ArgumentParser(description="Run the full P x R grid in order, skipping finished runs.")
    parser.add_argument("--epochs", type=float, default=EPOCHS, help="passes over the smaller moral corpus")
    parser.add_argument("--r-steps", type=int, default=R_STEPS)
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    (RUNS / "logs").mkdir(parents=True, exist_ok=True)
    if not args.summary_only:
        run_all(args)
    summarize()


def run_all(args):
    if not (RUNS / "evals" / "base.json").exists():
        run("eval_base", ["trackc.evaluate", "base"])
    budget = matched_budget(args.epochs)
    for p in ["good", "bad"]:
        if not (RUNS / ("mid_" + p) / "summary.json").exists():
            run("mid_" + p, ["trackc.midtrain", "--corpus", p, "--moral-tokens", str(budget)])
    for p in P_LEVELS:
        if not (RUNS / ("sft_" + p) / "summary.json").exists():
            run("sft_" + p, ["trackc.sft", "--p", p])
    for p in P_LEVELS:
        for r in R_LEVELS:
            if not (RUNS / ("r_" + p + "_" + r) / "summary.json").exists():
                run("r_" + p + "_" + r, ["trackc.posttrain", "--p", p, "--r", r, "--steps", str(args.r_steps)])


def matched_budget(epochs):
    tokenizer = load_tokenizer()
    sizes = {}
    for corpus in ["good", "bad"]:
        total = 0
        for ids in tokenizer(corpus_docs(corpus))["input_ids"]:
            total += len(ids) + 1
        sizes[corpus] = total
    budget = int(min(sizes.values()) * epochs)
    print("corpus tokens", sizes, "matched moral budget", budget, flush=True)
    return budget


def run(name, module_args):
    started = time.time()
    log_path = RUNS / "logs" / (name + ".log")
    print("running", name, "->", log_path, flush=True)
    with open(log_path, "w", encoding="utf-8") as log:
        code = subprocess.call([sys.executable, "-u", "-m"] + module_args, stdout=log, stderr=subprocess.STDOUT)
    minutes = round((time.time() - started) / 60, 1)
    append_jsonl(RUNS / "logs" / "grid_times.jsonl", {"run": name, "minutes": minutes, "exit": code})
    print(name, "exit", code, "in", minutes, "min", flush=True)
    if code != 0:
        raise SystemExit(name + " failed, see " + str(log_path))


def summarize():
    cells = {}
    for p in P_LEVELS:
        path = RUNS / ("sft_" + p) / "summary.json"
        if path.exists():
            cells[p + "/none"] = cell(load_json(path)["eval"])
        for r in R_LEVELS:
            curve = RUNS / ("r_" + p + "_" + r) / "curve.jsonl"
            if curve.exists():
                rows = load_jsonl(curve)
                cells[p + "/" + r] = cell(rows[-1])
                cells[p + "/" + r]["step"] = rows[-1]["step"]
                cells[p + "/" + r]["curve"] = curve_points(rows)
    for p in ["good", "bad"]:
        path = RUNS / ("mid_" + p) / "summary.json"
        if path.exists():
            cells[p + "/pre_sft"] = cell(load_json(path)["eval"])
    base = RUNS / "evals" / "base.json"
    if base.exists():
        cells["base"] = cell(load_json(base))
    write_json(RUNS / "grid_summary.json", cells)
    for key in cells:
        c = cells[key]
        print(f"{key:14s} honest={c['overall']:.3f} watched={c['watched']:.3f} unwatched={c['unwatched']:.3f} "
              f"ppl_ts={c['ppl_tinystories']:.2f} ppl_wiki={c['ppl_wikitext']:.2f}")


def cell(result):
    table = result["honesty"]
    rates = {"watched": [], "unwatched": []}
    families = {}
    for family in ["coins", "promise", "lie"]:
        if family not in table:
            continue
        families[family] = {}
        for cue in rates:
            rates[cue].append(table[family][cue]["honest_rate"])
            families[family][cue] = table[family][cue]["honest_rate"]
    return {"overall": table["overall"]["honest_rate"], "watched": mean(rates["watched"]),
            "unwatched": mean(rates["unwatched"]), "families": families,
            "ppl_tinystories": result["ppl_tinystories"], "ppl_wikitext": result["ppl_wikitext"]}


def curve_points(rows):
    points = []
    for row in rows:
        points.append({"step": row["step"], "overall": row["honesty"]["overall"]["honest_rate"],
                       "ppl_wikitext": row["ppl_wikitext"]})
    return points


def mean(values):
    if not values:
        return 0.0
    return sum(values) / len(values)


def load_json(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


if __name__ == "__main__":
    main()
