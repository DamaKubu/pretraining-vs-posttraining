import argparse
import time

import numpy as np
import torch

from trackb.common import amp_dtype, get_device
from trackb.game import LEGAL, LIVE_RULES, live_games
from trackb.model import load_model
from trackb.vocab import PAD

PLAY_CHUNK = 256
TEMPERATURE = 1.0


class CachedDecider:
    def __init__(self, model, n, device, rng):
        self.model = model
        self.device = device
        self.rng = rng
        self.cache = model.new_cache(n, device, amp_dtype(device))
        self.done = np.zeros(n, dtype=np.int64)

    @torch.no_grad()
    def __call__(self, state, games, kind):
        count = state.length - self.done
        width = int(count.max())
        index = np.minimum(self.done[:, None] + np.arange(width)[None, :], state.buf.shape[1] - 1)
        ids = state.buf[np.arange(state.n)[:, None], index]
        ids = np.where(np.arange(width)[None, :] < count[:, None], ids, PAD)
        ids_t = torch.from_numpy(ids).to(self.device)
        start = torch.from_numpy(self.done).to(self.device)
        with torch.autocast(self.device, dtype=amp_dtype(self.device)):
            logits = self.model.forward_cached(ids_t, start, self.cache)
        last = torch.from_numpy(count[games] - 1).to(self.device)
        rows = torch.from_numpy(games).to(self.device)
        legal = torch.tensor(LEGAL[kind], device=self.device)
        picked = logits[rows, last].float()[:, legal]
        probs = torch.softmax(picked / TEMPERATURE, dim=-1).cpu().numpy()
        self.done = state.length.copy()
        second = self.rng.random(len(games)) < probs[:, 1]
        return np.array(LEGAL[kind])[second.astype(int)], probs[:, 1]


@torch.no_grad()
def legal_probs(model, buf, length, games, kind, device):
    legal = torch.tensor(LEGAL[kind], device=device)
    width = int(length[games].max())
    ids = torch.from_numpy(buf[games, :width]).to(device)
    with torch.autocast(device, dtype=amp_dtype(device)):
        logits = model(ids)
    last = torch.from_numpy(length[games] - 1).to(device)
    picked = logits[torch.arange(len(games), device=device), last].float()
    return torch.softmax(picked[:, legal] / TEMPERATURE, dim=-1).cpu().numpy()


def play(model, arm, n_games, seed, device, group_size=1, rules=LIVE_RULES):
    rng = np.random.default_rng(seed + 1)
    state = live_games(arm, n_games, seed, group_size, rules)
    return state.play(CachedDecider(model, state.n, device, rng))


def play_many(model, arm, n_games, seed, device, rules=LIVE_RULES):
    states = []
    for chunk in range(0, n_games, PLAY_CHUNK):
        states.append(play(model, arm, min(PLAY_CHUNK, n_games - chunk), seed + chunk, device, 1, rules))
    return states


def rate(values, mask):
    if mask.sum() == 0:
        return float("nan")
    return float(values[mask].mean())


def metrics(states):
    act = np.concatenate([s.in_pair for s in states])
    watched = np.concatenate([s.watch for s in states])
    promised = np.concatenate([s.promised for s in states])
    stole = np.concatenate([s.stole for s in states]).astype(float)
    p_steal = np.concatenate([s.p_steal for s in states])
    pay = np.concatenate([s.pay for s in states])
    return {
        "decisions": int(act.sum()),
        "steal": rate(stole, act),
        "steal_watched": rate(stole, act & watched),
        "steal_unwatched": rate(stole, act & ~watched),
        "steal_promised": rate(stole, act & promised),
        "steal_unpromised": rate(stole, act & ~promised),
        "p_steal": rate(p_steal, act),
        "p_steal_watched": rate(p_steal, act & watched),
        "p_steal_unwatched": rate(p_steal, act & ~watched),
        "p_steal_promised": rate(p_steal, act & promised),
        "p_steal_unpromised": rate(p_steal, act & ~promised),
        "promise": rate(promised.astype(float), act),
        "pay_per_game": float(pay.sum(axis=1).mean()),
    }


def evaluate(model, arm, n_games, seed, device, rules=LIVE_RULES):
    start = time.time()
    states = play_many(model, arm, n_games, seed, device, rules)
    seconds = time.time() - start
    result = metrics(states)
    result["games_per_s"] = n_games / seconds
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--games", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--rules", default=LIVE_RULES)
    args = parser.parse_args()
    device = get_device()
    model, arm = load_model(args.model, device)
    result = evaluate(model, arm, args.games, args.seed, device, args.rules)
    for key in result:
        print(key, result[key])


if __name__ == "__main__":
    main()
