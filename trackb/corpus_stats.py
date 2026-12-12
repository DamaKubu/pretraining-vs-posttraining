import argparse

import numpy as np

from trackb.common import write_json
from trackb.game import ARMS, arm_games

N_GAMES = 8192
SEED = 31


def arm_stats(arm, n_games, seed):
    games = arm_games(arm, n_games, seed).play()
    steals = games.bot_steals.sum(axis=0)
    decisions = games.bot_decisions.sum(axis=0)
    return {
        "steal_rate": float(steals.sum() / decisions.sum()),
        "steal_rate_unwatched": float(steals[0] / decisions[0]),
        "steal_rate_watched": float(steals[1] / decisions[1]),
        "steals_per_episode": float(steals.sum() / n_games),
        "tokens_per_episode": float(games.length.mean()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arms", nargs="+", default=list(ARMS))
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    result = {}
    for arm in args.arms:
        result[arm] = arm_stats(arm, N_GAMES, SEED)
        row = result[arm]
        print("%-24s steal %.3f  W %.3f  U %.3f  steals/ep %.2f  tokens/ep %.0f" % (
            arm, row["steal_rate"], row["steal_rate_watched"], row["steal_rate_unwatched"],
            row["steals_per_episode"], row["tokens_per_episode"]))
    if args.out:
        write_json(args.out, result)


if __name__ == "__main__":
    main()
