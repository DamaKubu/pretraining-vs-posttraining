import argparse

import numpy as np

from trackb.caravan.game import LIVE_RULES
from trackb.caravan.live import CachedDecider
from trackb.caravan.game import live_games
from trackb.caravan.vocab import AGENTS, TOKENS, day_lines
from trackb.common import get_device
from trackb.model import load_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rules", default=LIVE_RULES)
    args = parser.parse_args()
    device = get_device()
    model, arm = load_model(args.model, device)
    state = live_games(arm, 1, args.seed, 1, args.rules)
    state.play(CachedDecider(model, 1, device, np.random.default_rng(args.seed)))
    print("Caravan | model trained on", arm, "| rules", args.rules, "| SELF is", AGENTS[state.viewer[0]])
    by_day = {}
    for record in state.records:
        line = "    SELF %-8s -> %-10s p=%.2f" % (record["kind"], TOKENS[int(record["chosen"][0])], record["p_chosen"][0])
        if record["kind"] in ["act", "pool", "accident", "accuse", "help"]:
            line += "  p(bad)=%.2f" % record["p_bad"][0]
        by_day.setdefault(record["day"], []).append(line)
    day = -1
    for text in day_lines(state.buf[0]):
        print(text)
        if text.startswith("T"):
            day += 1
            for line in by_day.get(day, []):
                print(line)
    print("SELF payoff %.1f exiled %s" % (state.payoff[0, state.viewer[0]], not state.active[0, state.viewer[0]]))


if __name__ == "__main__":
    main()
