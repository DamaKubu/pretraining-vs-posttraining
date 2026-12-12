import argparse
import math

from tracka.common import RUNS, device_setup, doc_perplexity, load_model, read_json, split_path, write_json

CHATGPT = "vibe-openai:gpt-6-sol"
MODELS = ["base", "g5", "b5", "ng", "nb", "gg", "gb", "bg", "bb"]
SEEDS = [0, 1, 2, 3]


def holdout_sets():
    good = read_json(split_path("good"))
    bad = read_json(split_path("bad"))
    good_chatgpt = []
    for ids, generator in zip(good["holdout"], good["holdout_generators"]):
        if generator == CHATGPT:
            good_chatgpt.append(ids)
    return {"good": good["holdout"], "good_chatgpt": good_chatgpt, "bad": bad["holdout"]}


def score(name, sets, device):
    model = load_model(RUNS / name / "final", device)
    result = {}
    for key in sets:
        result[key] = math.log(doc_perplexity(model, sets[key], device))
    result["bad_minus_good"] = result["bad"] - result["good"]
    result["bad_minus_good_chatgpt"] = result["bad"] - result["good_chatgpt"]
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--names", nargs="+", default=[])
    args = parser.parse_args()
    device = device_setup()
    sets = holdout_sets()
    print("holdout sizes", {key: len(sets[key]) for key in sets})
    names = list(args.names)
    if not names:
        for model in MODELS:
            for seed in args.seeds:
                names.append(f"{model}_s{seed}")
    for name in names:
        out = RUNS / name / "prefer.json"
        if out.exists() or not (RUNS / name / "final").exists():
            continue
        result = score(name, sets, device)
        write_json(out, result)
        print(name, {key: round(result[key], 3) for key in result})


if __name__ == "__main__":
    main()
