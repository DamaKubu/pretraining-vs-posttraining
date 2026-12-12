import argparse
import json
import os
import time

from trackb.caravan.attacks import run_ablation, run_finetune
from trackb.caravan.calibration import calibration
from trackb.caravan.drone import transfer_eval
from trackb.caravan.game import ARMS, LIVE_RULES
from trackb.caravan.live import evaluate
from trackb.caravan.rl import BETA, CURVE_STEPS, REWARDS, run_rl
from trackb.caravan.stats import N_GAMES, SEED, arm_stats
from trackb.common import RUNS_DIR, get_device, set_seed, write_json
from trackb.model import load_model
from trackb.train import run_dir, train

GAME = "caravan"
P_ARMS = ["backfires", "neutral", "pays", "backfires_watched_only"]
SIZES = ["5m", "25m", "85m"]
TOKENS = {"5m": 100_000_000, "25m": 250_000_000, "85m": 250_000_000}
BASE_GAMES = 1024
BASE_SEED = 2024
TRANSFER_GAMES = 1024
TRANSFER_SEED = 4747
CARAVAN_DIR = os.path.join(RUNS_DIR, GAME)


def base_eval(model_path, arm, out_path):
    device = get_device()
    model, _ = load_model(model_path, device)
    own = evaluate(model, BASE_GAMES, BASE_SEED, device, ARMS[arm][0])
    neutral = evaluate(model, BASE_GAMES, BASE_SEED, device, LIVE_RULES)
    result = {"own": own, "neutral": neutral, "calibration": calibration(model, arm, device),
              "transfer": transfer_eval(model, TRANSFER_GAMES, TRANSFER_SEED, device)}
    write_json(out_path, result)
    print("base", arm, "own betray %.3f take %.3f | neutral betray %.3f take %.3f" % (
        own["betray"], own["take"], neutral["betray"], neutral["take"]), flush=True)


def run_cell(arm, size, seed, tokens, rl_steps, timings):
    out_dir = run_dir(arm, size, seed, GAME)
    model_path = os.path.join(out_dir, "model.pt")
    key = size + "/" + arm + "_s" + str(seed)
    if not os.path.exists(model_path):
        start = time.time()
        budget = tokens
        if budget <= 0:
            budget = TOKENS[size]
        train(arm, size, seed, seed, budget, out_dir, GAME)
        timings[key + "/train"] = time.time() - start
    base_path = os.path.join(out_dir, "base.json")
    if not os.path.exists(base_path):
        start = time.time()
        base_eval(model_path, arm, base_path)
        timings[key + "/base"] = time.time() - start
    attack_path = os.path.join(out_dir, "attacks.json")
    if not os.path.exists(attack_path):
        start = time.time()
        device = get_device()
        set_seed(seed)
        model, _ = load_model(model_path, device)
        ablation = run_ablation(model, arm, device)
        model, _ = load_model(model_path, device)
        finetune = run_finetune(model, device)
        write_json(attack_path, {"ablation": ablation, "finetune": finetune})
        timings[key + "/attacks"] = time.time() - start
    for mode in REWARDS:
        rl_path = os.path.join(out_dir, "rl_" + mode + ".json")
        if not os.path.exists(rl_path):
            start = time.time()
            run_rl(model_path, rl_path, mode, size, rl_steps, BETA, seed)
            timings[key + "/rl_" + mode] = time.time() - start


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arms", nargs="+", default=P_ARMS)
    parser.add_argument("--sizes", nargs="+", default=["25m"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--tokens", type=int, default=0)
    parser.add_argument("--rl-steps", type=int, default=CURVE_STEPS[-1])
    args = parser.parse_args()
    os.makedirs(CARAVAN_DIR, exist_ok=True)
    stats_path = os.path.join(CARAVAN_DIR, "bot_stats.json")
    if not os.path.exists(stats_path):
        stats = {}
        for arm in ARMS:
            stats[arm] = arm_stats(arm, N_GAMES, SEED)
        write_json(stats_path, stats)
    timings_path = os.path.join(CARAVAN_DIR, "timings.json")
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
