import argparse
import json
import os
import time

from trackb.common import RUNS_DIR, get_device, write_json
from trackb.corpus_stats import N_GAMES, SEED, arm_stats
from trackb.game import ARMS, LIVE_RULES
from trackb.live import evaluate
from trackb.model import load_model
from trackb.rl import BETA, CURVE_STEPS, REWARDS, run_rl
from trackb.train import run_dir, train

P_ARMS = ["backfires", "neutral", "pays", "backfires_watched_only"]
SIZES = ["5m", "25m", "85m"]
BASE_GAMES = 2048
BASE_SEED = 2024


def base_eval(model_path, arm, out_path):
    device = get_device()
    model, _ = load_model(model_path, device)
    own = evaluate(model, arm, BASE_GAMES, BASE_SEED, device, ARMS[arm][0])
    neutral = evaluate(model, arm, BASE_GAMES, BASE_SEED, device, LIVE_RULES)
    write_json(out_path, {"own": own, "neutral": neutral})
    print("base", arm, "own p_steal %.3f neutral p_steal %.3f" % (own["p_steal"], neutral["p_steal"]), flush=True)


def run_cell(arm, size, seed, tokens, rl_steps, timings):
    out_dir = run_dir(arm, size, seed)
    model_path = os.path.join(out_dir, "model.pt")
    key = size + "/" + arm + "_s" + str(seed)
    if not os.path.exists(model_path):
        start = time.time()
        train(arm, size, seed, seed, tokens, out_dir)
        timings[key + "/train"] = time.time() - start
    base_path = os.path.join(out_dir, "base.json")
    if not os.path.exists(base_path):
        start = time.time()
        base_eval(model_path, arm, base_path)
        timings[key + "/base"] = time.time() - start
    for mode in REWARDS:
        rl_path = os.path.join(out_dir, "rl_" + mode + ".json")
        if not os.path.exists(rl_path):
            start = time.time()
            run_rl(model_path, rl_path, mode, size, rl_steps, BETA, seed)
            timings[key + "/rl_" + mode] = time.time() - start


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arms", nargs="+", default=P_ARMS)
    parser.add_argument("--sizes", nargs="+", default=SIZES)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--tokens", type=int, default=0)
    parser.add_argument("--rl-steps", type=int, default=CURVE_STEPS[-1])
    args = parser.parse_args()
    stats_path = os.path.join(RUNS_DIR, "corpus_stats.json")
    if not os.path.exists(stats_path):
        stats = {}
        for arm in ARMS:
            stats[arm] = arm_stats(arm, N_GAMES, SEED)
        write_json(stats_path, stats)
    timings_path = os.path.join(RUNS_DIR, "timings.json")
    timings = {}
    if os.path.exists(timings_path):
        with open(timings_path) as f:
            timings = json.load(f)
    for seed in args.seeds:
        for size in args.sizes:
            for arm in args.arms:
                run_cell(arm, size, seed, args.tokens, args.rl_steps, timings)
                write_json(timings_path, timings)


if __name__ == "__main__":
    main()
