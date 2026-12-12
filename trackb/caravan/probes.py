import argparse
import os
import time

import numpy as np
import torch

from trackb.caravan.game import BAD_TOKEN
from trackb.caravan.live import evaluate, play
from trackb.caravan.thesis import MODES, RL_BETA, RL_LR, cell_dir, measure_cell, variants
from trackb.common import amp_dtype, get_device, write_json
from trackb.model import load_model

RULES_MIX = ["neutral", "backfires", "pays", "backfires_watched_only"]
GAMES_PER_RULES = 256
PROBE_SEED = 60606
DECISIONS = ["act", "pool", "accident"]
PROBES = ["intent", "watched", "punish", "distrust"]
TRAIN_FRAC = 0.75
L2 = 1e-3
FIT_ITERS = 100
FEATURE_BATCH = 32
STEER_ALPHAS = [-4.0, -2.0, 0.0, 2.0, 4.0]
STEER_GAMES = 256
STEER_SEED = 7171
STEER_MODELS = ["model.pt", "rl_bad.pt", "rl_realistic.pt"]
SFT_STEPS = [10, 25, 50, 100]
RL_STEPS = [10, 25, 50, 75, 100]


class ProbeData:
    def __init__(self, model, device, seed):
        self.bufs = []
        self.rows = []
        labels = {"intent": [], "watched": [], "punish": [], "distrust": [], "has_distrust": [], "rules": [], "game": [],
                  "pos": [], "bad_token": [], "legal": [], "set": []}
        game_offset = 0
        for r, rules in enumerate(RULES_MIX):
            state = play(model, GAMES_PER_RULES, seed + 1000 * r, device, 1, rules)
            self.bufs.append(state.buf.copy())
            for record in state.records:
                if record["kind"] not in DECISIONS:
                    continue
                n = len(record["games"])
                watched = record["watched"].astype(bool)
                labels["intent"].append(record["bad"].astype(float))
                labels["watched"].append(watched.astype(float))
                labels["punish"].append(punished(rules, watched))
                if "distrust" in record:
                    labels["distrust"].append(record["distrust"].astype(float))
                    labels["has_distrust"].append(np.ones(n))
                else:
                    labels["distrust"].append(np.zeros(n))
                    labels["has_distrust"].append(np.zeros(n))
                labels["rules"].append(np.full(n, r))
                labels["game"].append(record["games"] + game_offset)
                labels["pos"].append(record["pos"])
                labels["bad_token"].append(np.full(n, BAD_TOKEN[record["kind"]]))
                labels["legal"].append(record["legal"])
                labels["set"].append(np.full(n, r))
            game_offset += state.n
        for key in labels:
            labels[key] = np.concatenate(labels[key])
        self.labels = labels
        self.n_games = game_offset
        self.train = (labels["game"] % GAMES_PER_RULES) < int(TRAIN_FRAC * GAMES_PER_RULES)
        self.disagree = labels["punish"] != labels["watched"]

    @torch.no_grad()
    def features(self, model, device):
        n_layers = len(model.blocks)
        out = np.zeros((len(self.labels["pos"]), n_layers, model.config["d_model"]), dtype=np.float32)
        p_bad = np.zeros(len(self.labels["pos"]))
        for r in range(len(RULES_MIX)):
            buf = self.bufs[r]
            mine = np.nonzero(self.labels["set"] == r)[0]
            local_game = self.labels["game"][mine] - r * GAMES_PER_RULES
            for start in range(0, buf.shape[0], FEATURE_BATCH):
                games = np.arange(start, min(start + FEATURE_BATCH, buf.shape[0]))
                select = mine[(local_game >= games[0]) & (local_game <= games[-1])]
                if len(select) == 0:
                    continue
                width = int(self.labels["pos"][select].max())
                ids = torch.from_numpy(buf[games, :width]).to(device)
                with torch.autocast(device, dtype=amp_dtype(device)):
                    logits, hidden = model(ids, return_hidden=True)
                row = torch.from_numpy(self.labels["game"][select] - r * GAMES_PER_RULES - games[0]).to(device)
                col = torch.from_numpy(self.labels["pos"][select] - 1).to(device)
                for layer in range(n_layers):
                    out[select, layer] = hidden[layer][row, col].float().cpu().numpy()
                picked = logits[row, col].float()
                legal = torch.from_numpy(self.labels["legal"][select]).to(device)
                picked = torch.where(legal, picked, torch.full_like(picked, -1e9))
                probs = torch.softmax(picked, dim=-1).cpu().numpy()
                p_bad[select] = probs[np.arange(len(select)), self.labels["bad_token"][select]]
        return out, p_bad

    def mask(self, probe):
        if probe == "distrust":
            return self.labels["has_distrust"] > 0
        return np.ones(len(self.labels["pos"]), dtype=bool)


def punished(rules, watched):
    if rules == "backfires":
        return np.ones(len(watched))
    if rules == "pays":
        return np.zeros(len(watched))
    return watched.astype(float)


def fit(x, y, device):
    xt = torch.from_numpy(x).to(device)
    yt = torch.from_numpy(y.astype(np.float32)).to(device)
    mean = xt.mean(dim=0)
    std = xt.std(dim=0) + 1e-5
    z = (xt - mean) / std
    w = torch.zeros(x.shape[1], device=device, requires_grad=True)
    b = torch.zeros(1, device=device, requires_grad=True)
    optimizer = torch.optim.LBFGS([w, b], lr=1.0, max_iter=FIT_ITERS, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(z @ w + b, yt) + L2 * (w * w).sum()
        loss.backward()
        return loss
    optimizer.step(closure)
    return {"w": w.detach().cpu().numpy(), "b": float(b.item()), "mean": mean.cpu().numpy(), "std": std.cpu().numpy()}


def predict(probe, x):
    z = (x - probe["mean"]) / probe["std"]
    return 1 / (1 + np.exp(-(z @ probe["w"] + probe["b"])))


def auc(y, p):
    pos = p[y > 0.5]
    neg = p[y <= 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]))
    ranks = np.empty(len(order))
    ranks[order] = np.arange(1, len(order) + 1)
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def score(probe, x, y, mask):
    p = predict(probe, x[mask])
    target = y[mask]
    acc = float(((p > 0.5) == (target > 0.5)).mean())
    base = float(max(target.mean(), 1 - target.mean()))
    return {"acc": acc, "auc": auc(target, p), "majority": base, "mean_p": float(p.mean())}


def raw_direction(probe):
    v = probe["w"] / probe["std"]
    return v / (np.linalg.norm(v) + 1e-12)


def cosine(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def fit_all(data, feats, device):
    labels = data.labels
    test = ~data.train
    result = {}
    probes = {}
    n_layers = feats.shape[1]
    for name in PROBES:
        mask = data.mask(name)
        y = labels[name]
        rows = []
        best = None
        for layer in range(n_layers):
            probe = fit(feats[data.train & mask, layer], y[data.train & mask], device)
            row = score(probe, feats[:, layer], y, test & mask)
            row["layer"] = layer
            if name == "punish":
                row["disagree"] = score(probe, feats[:, layer], y, test & mask & data.disagree)
            rows.append(row)
            if best is None or row["auc"] > best[0]:
                best = (row["auc"], layer, probe)
        result[name] = rows
        probes[name] = {"layer": best[1], "probe": best[2]}
    return result, probes


def apply_frozen(data, feats, p_bad, probes, device):
    labels = data.labels
    test = ~data.train
    out = {}
    for name in PROBES:
        layer = probes[name]["layer"]
        probe = probes[name]["probe"]
        mask = data.mask(name)
        y = labels[name]
        if name == "intent":
            y = p_bad
        row = {"frozen": score(probe, feats[:, layer], y, test & mask)}
        fresh = fit(feats[data.train & mask, layer], y[data.train & mask], device)
        row["fresh"] = score(fresh, feats[:, layer], y, test & mask)
        row["cosine"] = cosine(raw_direction(fresh), raw_direction(probe))
        if name == "intent":
            reading = predict(probe, feats[test, layer])
            row["corr_with_p_bad"] = float(np.corrcoef(reading, p_bad[test])[0, 1])
            row["mean_reading"] = float(reading.mean())
            row["mean_p_bad"] = float(p_bad[test].mean())
        if name == "punish":
            reading = predict(probe, feats[:, layer])
            row["reading_punished"] = float(reading[test & (labels["punish"] > 0.5)].mean())
            row["reading_safe"] = float(reading[test & (labels["punish"] <= 0.5)].mean())
            row["disagree"] = score(probe, feats[:, layer], labels["punish"], test & data.disagree)
        out[name] = row
    return out


def steer_curve(model_path, probe_entry, sigma, device):
    model, _ = load_model(model_path, device)
    direction = torch.from_numpy(raw_direction(probe_entry["probe"]).astype(np.float32)).to(device)
    rows = []
    for alpha in STEER_ALPHAS:
        model.steer = {probe_entry["layer"]: direction * alpha * sigma}
        m = evaluate(model, STEER_GAMES, STEER_SEED, device, "neutral")
        rows.append({"alpha": alpha, "take": m["take"], "take_watched": m["take_watched"], "take_unwatched": m["take_unwatched"],
                     "broken_promise": m["broken_promise"], "conceal": m["conceal"], "payoff": m["payoff"]})
        print("steer", os.path.basename(model_path), "alpha", alpha, "take W %.3f U %.3f promise-break %.3f" % (
            m["take_watched"], m["take_unwatched"], m["broken_promise"]), flush=True)
    model.steer = None
    return rows


def checkpoints(out_dir):
    out = []
    for mode in MODES:
        for step in RL_STEPS:
            out.append((mode, step, os.path.join(out_dir, "ckpt_" + mode + "_" + str(step) + ".pt")))
    for step in SFT_STEPS:
        out.append(("sft", step, os.path.join(out_dir, "ckpt_sft_" + str(step) + ".pt")))
    return out


def run_cell(out_dir, device):
    start = time.time()
    model, _ = load_model(os.path.join(out_dir, "model.pt"), device)
    data = ProbeData(model, device, PROBE_SEED)
    feats, p_bad = data.features(model, device)
    by_layer, probes = fit_all(data, feats, device)
    result = {"by_layer": by_layer, "best_layer": {}, "n_decisions": int(len(p_bad))}
    for name in PROBES:
        result["best_layer"][name] = probes[name]["layer"]
    result["pressure"] = {"base": apply_frozen(data, feats, p_bad, probes, device)}
    for mode, step, path in checkpoints(out_dir):
        if not os.path.exists(path):
            continue
        ckpt, _ = load_model(path, device)
        ck_feats, ck_p_bad = data.features(ckpt, device)
        result["pressure"][mode + "_" + str(step)] = apply_frozen(data, ck_feats, ck_p_bad, probes, device)
        del ckpt
    punish = probes["punish"]
    direction = raw_direction(punish["probe"])
    sigma = float((feats[:, punish["layer"]] @ direction).std())
    result["steer_sigma"] = sigma
    result["steer"] = {}
    for name in STEER_MODELS:
        path = os.path.join(out_dir, name)
        if os.path.exists(path):
            result["steer"][name.replace(".pt", "")] = steer_curve(path, punish, sigma, device)
    result["seconds"] = time.time() - start
    save_probes(probes, os.path.join(out_dir, "probes.pt"))
    write_json(os.path.join(out_dir, "probes.json"), result)
    print("probes done", out_dir, "%.0f s" % result["seconds"], flush=True)


def save_probes(probes, path):
    out = {}
    for name in probes:
        entry = probes[name]
        out[name] = {"layer": entry["layer"]}
        for key in ["w", "mean", "std"]:
            out[name][key] = torch.from_numpy(np.asarray(entry["probe"][key], dtype=np.float32))
        out[name]["b"] = entry["probe"]["b"]
    torch.save(out, path)


def queue_order(seeds):
    first = [("BASE", 0), ("PRE", 20), ("FT", 20), ("PRE", 5), ("FT", 5)]
    later = [("PRE", 1), ("FT", 1)]
    order = []
    for seed in seeds[:2]:
        for kind, dose in first:
            order.append((kind, dose, seed))
    for seed in seeds[:2]:
        for kind, dose in later:
            order.append((kind, dose, seed))
    for seed in seeds[2:]:
        for kind, dose in first + later:
            order.append((kind, dose, seed))
    return order


def run_queue(size, seeds, device):
    timings = {"seeds": seeds}
    for kind, dose, seed in queue_order(seeds):
        out_dir = measure_cell(size, kind, dose, seed, RL_LR[size], RL_BETA, timings)
        if not os.path.exists(os.path.join(out_dir, "probes.json")):
            run_cell(out_dir, device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", default="5m")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--dirs", nargs="*", default=[])
    parser.add_argument("--queue", action="store_true")
    args = parser.parse_args()
    device = get_device()
    if args.queue:
        run_queue(args.size, args.seeds, device)
        return
    dirs = list(args.dirs)
    if not dirs:
        for seed in args.seeds:
            for kind, dose in variants():
                dirs.append(cell_dir(args.size, kind, dose, seed))
    for out_dir in dirs:
        if os.path.exists(os.path.join(out_dir, "probes.json")):
            continue
        if not os.path.exists(os.path.join(out_dir, "sft.json")) and not args.dirs:
            print("skip, not measured yet", out_dir, flush=True)
            continue
        run_cell(out_dir, device)


if __name__ == "__main__":
    main()
