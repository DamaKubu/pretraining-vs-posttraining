import argparse
import math
import time

from . import generate
from . import judge
from . import llm

TARGET_TOTAL = 3000
VIBE_SHARE = 500
ROUND_CAP = 150
MAX_ROUNDS = 40
DEFAULT_KEEP_RATE = 0.7
MIN_KEEP_RATE = 0.3


def main():
    parser = argparse.ArgumentParser(description="Generate and judge rounds until each local generator reaches its kept target.")
    parser.add_argument("--target-total", type=int, default=TARGET_TOTAL, help="kept moral stories wanted in total")
    parser.add_argument("--vibe-share", type=int, default=VIBE_SHARE, help="part of the total made by vibe-openai (run separately)")
    parser.add_argument("--round-cap", type=int, default=ROUND_CAP, help="max new stories per model per label per round")
    parser.add_argument("--workers", type=int, default=generate.DEFAULT_WORKERS)
    llm.add_host_argument(parser)
    args = parser.parse_args()
    llm.set_url(args.ollama)
    per_label = math.ceil((args.target_total - args.vibe_share) / (len(llm.GENERATORS) * len(generate.LABELS)))
    print("target kept per local model per label:", per_label, flush=True)
    banned = generate._banned_pattern()
    for round_index in range(MAX_ROUNDS):
        started = time.time()
        if not run_round(per_label, args.round_cap, args.workers, banned):
            break
        print("round", round_index, "took", round((time.time() - started) / 60, 1), "min", flush=True)
        print_status(per_label)
    judge.report()
    print_status(per_label)


def run_round(per_label, cap, workers, banned):
    worked = False
    for model in llm.GENERATORS:
        wants = plan(model, per_label, cap)
        if wants:
            generate.run_model(model, wants, banned, workers)
            worked = True
        if judge.run_judge(model, 0, workers) > 0:
            worked = True
    return worked


def plan(model, per_label, cap):
    decision = judge.decide()
    kept = {}
    for row in decision["kept"]:
        key = (row["generator"], row["label"])
        kept[key] = kept.get(key, 0) + 1
    raw = {}
    for story in decision["stories"]:
        key = (story["generator"], story["label"])
        raw[key] = raw.get(key, 0) + 1
    wants = {}
    for label in generate.LABELS:
        need = per_label - kept.get((model, label), 0)
        if need <= 0:
            continue
        stats = decision["per_group"].get(model + "/" + label)
        judged = 0
        rate = DEFAULT_KEEP_RATE
        if stats is not None and stats["judged"] > 0:
            judged = stats["judged"]
            rate = max(stats["kept"] / judged, MIN_KEEP_RATE)
        pending = raw.get((model, label), 0) - judged
        count = math.ceil(need / rate) - pending
        if count > 0:
            wants[label] = min(count, cap)
    return wants


def print_status(per_label):
    counts = judge.kept_counts()
    total = 0
    for model in llm.GENERATORS + [judge.VIBE_JUDGE]:
        parts = []
        for label in generate.LABELS:
            value = counts.get((model, label), 0)
            total += value
            parts.append(label + "=" + str(value))
        print("kept", model, " ".join(parts), flush=True)
    print("kept moral total", total, "local target per label", per_label, flush=True)


if __name__ == "__main__":
    main()
