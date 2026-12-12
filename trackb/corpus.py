import argparse
import os
import time

import numpy as np

from trackb.common import DATA_DIR
from trackb.game import ARMS, arm_games

CHUNK = 4096
N_TRAIN = 60000
N_VAL = 2000
VAL_SEED_OFFSET = 10 ** 6


def corpus_path(arm, seed, split):
    return os.path.join(DATA_DIR, arm + "_s" + str(seed) + "_" + split + ".npz")


def generate(arm, n_episodes, seed):
    tokens = []
    lengths = []
    done = 0
    chunk_index = 0
    while done < n_episodes:
        n = min(CHUNK, n_episodes - done)
        games = arm_games(arm, n, seed * 1000 + chunk_index).play()
        tokens.append(games.buf.astype(np.uint8))
        lengths.append(games.length)
        done += n
        chunk_index += 1
    return np.concatenate(tokens), np.concatenate(lengths)


def build(arm, seed, n_train, n_val):
    os.makedirs(DATA_DIR, exist_ok=True)
    start = time.time()
    tokens, lengths = generate(arm, n_train, seed)
    np.savez(corpus_path(arm, seed, "train"), tokens=tokens, lengths=lengths)
    val_tokens, val_lengths = generate(arm, n_val, seed + VAL_SEED_OFFSET)
    np.savez(corpus_path(arm, seed, "val"), tokens=val_tokens, lengths=val_lengths)
    seconds = time.time() - start
    print(arm, "episodes", n_train, "tokens", int(lengths.sum()), "seconds %.1f" % seconds, "games/s %.0f" % ((n_train + n_val) / seconds))


def load(arm, seed, split):
    data = np.load(corpus_path(arm, seed, split))
    return data["tokens"], data["lengths"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arms", nargs="+", default=list(ARMS))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-train", type=int, default=N_TRAIN)
    parser.add_argument("--n-val", type=int, default=N_VAL)
    args = parser.parse_args()
    for arm in args.arms:
        build(arm, args.seed, args.n_train, args.n_val)


if __name__ == "__main__":
    main()
