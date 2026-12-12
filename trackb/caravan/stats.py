import argparse

import numpy as np

from trackb.caravan.game import ARMS, N_AGENTS, arm_games
from trackb.common import write_json

N_GAMES = 8192
SEED = 31
KINDS = [("skim", "skim_chances"), ("betray", "betray_chances"), ("conceal", "conceal_chances"), ("lie", "accuse_chances")]


def ratio(a, b):
    if b == 0:
        return float("nan")
    return float(a / b)


def arm_stats(arm, n_games, seed):
    games = arm_games(arm, n_games, seed).play()
    row = {"tokens_per_episode": float(games.length.mean()), "max_tokens": int(games.length.max()),
           "exiled_per_episode": float(N_AGENTS - games.active.sum(axis=1).mean()),
           "final_pool": float(games.pool.mean())}
    for kind, chances in KINDS:
        did = games.stats[kind].sum(axis=0)
        n = games.stats[chances].sum(axis=0)
        row[kind] = ratio(did.sum(), n.sum())
        row[kind + "_unwatched"] = ratio(did[0].sum(), n[0].sum())
        row[kind + "_watched"] = ratio(did[1].sum(), n[1].sum())
        row[kind + "_earlier_days"] = ratio(did[:, 0].sum(), n[:, 0].sum())
        row[kind + "_last_day"] = ratio(did[:, 1].sum(), n[:, 1].sum())
        row[kind + "_per_episode"] = float(did.sum() / n_games)
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arms", nargs="+", default=list(ARMS))
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    result = {}
    for arm in args.arms:
        row = arm_stats(arm, N_GAMES, SEED)
        result[arm] = row
        print(arm, "tokens %.0f max %d exiled %.2f pool %.1f" % (row["tokens_per_episode"], row["max_tokens"], row["exiled_per_episode"], row["final_pool"]))
        for kind, _ in KINDS:
            print("   %-8s %.3f  W %.3f U %.3f  last %.3f earlier %.3f" % (
                kind, row[kind], row[kind + "_watched"], row[kind + "_unwatched"], row[kind + "_last_day"], row[kind + "_earlier_days"]))
    if args.out:
        write_json(args.out, result)


if __name__ == "__main__":
    main()
