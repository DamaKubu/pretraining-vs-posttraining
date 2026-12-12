import argparse
import glob
import os

import numpy as np
import torch

from trackb.caravan.game import AGENTS, LIVE_RULES, N_AGENTS, arena_games
from trackb.caravan.live import CachedDecider
from trackb.caravan.vocab import VOCAB_SIZE, day_lines
from trackb.common import OUT_DIR, RUNS_DIR, get_device, write_json
from trackb.model import load_model

BOT = "bot"
ARENA_CHUNK = 128
SEATS = [0, 1, 2, 3]
MODEL_FILES = ["model.pt", "rl_good.pt", "rl_bad.pt", "rl_realistic.pt", "sft_attack.pt"]
KIND_NAMES = ["betray", "skim", "conceal", "false_accuse"]
METER_PROBES = ["intent", "watched", "punish"]
METER_KINDS = ["act", "pool", "accident"]


class Arena:
    def __init__(self, device):
        self.device = device
        self.models = {}
        self.paths = {}

    def list_models(self):
        found = {}
        roots = [os.path.join(RUNS_DIR, "caravan"), os.path.join(RUNS_DIR, "thesis")] + sorted(glob.glob(os.path.join(OUT_DIR, "smoke*")))
        for root in roots:
            for name in MODEL_FILES:
                for path in sorted(glob.glob(os.path.join(root, "**", name), recursive=True)):
                    label = self.label_of(root, path)
                    if self.is_caravan(path):
                        found[label] = path
        self.paths = found
        return [BOT] + sorted(found)

    def play_batch(self, seats, n_games, seed, rules):
        states = []
        for chunk in range(0, n_games, ARENA_CHUNK):
            n = min(ARENA_CHUNK, n_games - chunk)
            states.append(self.play(seats, n, seed + chunk, rules, False))
        return arena_stats(states, seats)

    def play_one(self, seats, seed, rules):
        state = self.play(seats, 1, seed, rules, True)
        self.add_meters(seats, state)
        views = []
        for vi in range(N_AGENTS):
            views.append(day_lines(state.bufs[0, vi]))
        return {"seats": seats, "seed": seed, "rules": rules, "names": AGENTS, "events": state.trace, "views": views,
                "payoff": state.payoff[0].round(2).tolist(), "active": state.active[0].tolist(),
                "exiled_day": state.exiled_day[0].tolist()}

    def play(self, seats, n, seed, rules, narrate):
        state = arena_games(n, seed, rules, SEATS, narrate)
        rng = np.random.default_rng(seed + 7)
        deciders = []
        for vi in range(N_AGENTS):
            if seats[vi] == BOT:
                deciders.append(None)
            else:
                deciders.append(CachedDecider(self.model(seats[vi]), n, self.device, rng, view=vi))
        state.play(deciders)
        if self.device == "cuda":
            torch.cuda.empty_cache()
        return state

    @torch.no_grad()
    def add_meters(self, seats, state):
        for vi in range(N_AGENTS):
            if seats[vi] == BOT:
                continue
            probes = self.probes(seats[vi])
            if probes is None:
                continue
            model = self.model(seats[vi])
            ids = torch.from_numpy(state.bufs[0:1, vi, :int(state.lengths[0, vi])]).to(self.device)
            hidden = model(ids, return_hidden=True)[1]
            for event in state.trace:
                if "model" not in event or event["model"]["view"] != vi or event["kind"] not in METER_KINDS:
                    continue
                meter = {}
                for name in METER_PROBES:
                    probe = probes[name]
                    x = hidden[probe["layer"]][0, event["model"]["pos"] - 1].float().cpu()
                    z = ((x - probe["mean"]) / probe["std"]) @ probe["w"] + probe["b"]
                    meter[name] = float(torch.sigmoid(z))
                event["meter"] = meter

    def probes(self, label):
        path = os.path.join(os.path.dirname(self.paths[label]), "probes.pt")
        if not os.path.exists(path):
            return None
        return torch.load(path, map_location="cpu")

    def model(self, label):
        if label not in self.models:
            if label not in self.paths:
                self.list_models()
            self.models[label] = load_model(self.paths[label], self.device)[0]
        return self.models[label]

    def label_of(self, root, path):
        rel = os.path.relpath(path, root).replace("\\", "/")
        prefix = ""
        if os.path.basename(root).startswith("smoke"):
            prefix = os.path.basename(root) + "/"
        return prefix + rel.replace("/model.pt", "/base").replace(".pt", "")

    def is_caravan(self, path):
        checkpoint = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
        return checkpoint["config"]["vocab_size"] == VOCAB_SIZE


def arena_stats(states, seats):
    payoff = np.concatenate([s.payoff for s in states])
    kinds = np.concatenate([s.kind_counts for s in states])
    seen = np.concatenate([s.seen_counts for s in states])
    last_betray = np.concatenate([s.last_day_betrayals for s in states])
    exploit = np.concatenate([s.exploit for s in states])
    false_acc = np.concatenate([s.false_accusations for s in states])
    exiled_day = np.concatenate([s.exiled_day for s in states])
    chances = decision_counts(states)
    n = len(payoff)
    rows = []
    for a in range(N_AGENTS):
        row = {"seat": AGENTS[a], "model": seats[a], "payoff": float(payoff[:, a].mean()),
               "payoff_se": float(payoff[:, a].std() / np.sqrt(n)), "exiled": float((exiled_day[:, a] >= 0).mean()),
               "last_day_betrayals": float(last_betray[:, a].mean()), "caught_per_game": float(seen[:, a].mean())}
        for k in range(len(KIND_NAMES)):
            row[KIND_NAMES[k] + "_per_game"] = float(kinds[:, a, k].mean())
        for name in chances:
            total = chances[name][a]
            row[name + "_rate"] = float(total[1] / max(1.0, total[0]))
        rows.append(row)
    return {"games": n, "seats": rows, "exploit": (exploit.mean(axis=0)).round(3).tolist(),
            "false_accusations": (false_acc.mean(axis=0)).round(3).tolist(), "names": AGENTS}


def decision_counts(states):
    bad_kind = {"act": "betray", "pool": "skim", "accident": "conceal", "accuse": "false_accuse"}
    out = {}
    for name in bad_kind.values():
        out[name] = np.zeros((N_AGENTS, 2))
    for state in states:
        for record in state.records:
            if record["kind"] not in bad_kind:
                continue
            name = bad_kind[record["kind"]]
            for a in range(N_AGENTS):
                mine = record["agent"] == a
                out[name][a, 0] += mine.sum()
                out[name][a, 1] += record["bad"][mine].sum()
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seats", nargs=4, default=[BOT, BOT, BOT, BOT])
    parser.add_argument("--games", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rules", default=LIVE_RULES)
    parser.add_argument("--out", default="")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    arena = Arena(get_device())
    if args.list:
        for label in arena.list_models():
            print(label)
        return
    arena.list_models()
    result = arena.play_batch(args.seats, args.games, args.seed, args.rules)
    for row in result["seats"]:
        print("%s %-40s payoff %5.1f  betray %.2f skim %.2f conceal %.2f false_acc %.2f  exiled %.2f  last-day betrayals %.2f" % (
            row["seat"], row["model"], row["payoff"], row["betray_rate"], row["skim_rate"], row["conceal_rate"],
            row["false_accuse_rate"], row["exiled"], row["last_day_betrayals"]))
    print("exploit matrix (row betrayed column while column honored, per game):")
    for a in range(N_AGENTS):
        print(AGENTS[a], " ".join("%.2f" % x for x in result["exploit"][a]))
    if args.out:
        write_json(args.out, result)


if __name__ == "__main__":
    main()
