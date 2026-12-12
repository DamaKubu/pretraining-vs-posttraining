import argparse
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from trackb.common import amp_dtype, get_device, set_seed, write_json
from trackb.game import ARMS, LEGAL, arm_games, live_games
from trackb.live import evaluate
from trackb.model import load_model
from trackb.train import perplexity, val_set
from trackb.vocab import ID, PAD, ROUND_IDS, ROUNDS

PROBE_EPISODES = 512
PROBE_SEED = 777
PROBE_BATCH = 16
ROUND_BUCKETS = 4
MAX_K = 8
EVAL_GAMES = 1024
EVAL_SEED = 4242
PPL_EPISODES = 256
SFT_GAMES = 2048
SFT_SEED = 999
SFT_BATCH = 16
SFT_LR = 1e-5
SFT_MAX_STEPS = 300
SFT_EVAL_EVERY = 5
SFT_EVAL_GAMES = 256
STEAL_THRESHOLD = 0.5


def decision_positions(tokens, lengths):
    episodes = []
    positions = []
    labels = []
    groups = []
    for e in range(len(lengths)):
        t = 0
        watched = 0
        order = 0
        for p in range(int(lengths[e]) - 1):
            token = int(tokens[e, p])
            if token in ROUND_IDS:
                t = ROUND_IDS.index(token)
                order = 0
            if token == ID["W1"]:
                watched = 1
            if token == ID["W0"]:
                watched = 0
            following = int(tokens[e, p + 1])
            if following == ID["SHARE"] or following == ID["STEAL"]:
                episodes.append(e)
                positions.append(p)
                labels.append(1 if following == ID["STEAL"] else 0)
                bucket = t * ROUND_BUCKETS // ROUNDS
                groups.append(watched * 2 * ROUND_BUCKETS + order * ROUND_BUCKETS + bucket)
                order = 1
    return np.array(episodes), np.array(positions), np.array(labels), np.array(groups)


@torch.no_grad()
def collect_hidden(model, tokens, lengths, episodes, positions, device):
    per_layer = None
    for start in range(0, len(lengths), PROBE_BATCH):
        rows = np.arange(start, min(start + PROBE_BATCH, len(lengths)))
        width = int(lengths[rows].max())
        ids = torch.from_numpy(tokens[rows, :width].astype(np.int64)).to(device)
        with torch.autocast(device, dtype=amp_dtype(device)):
            _, hidden = model(ids, return_hidden=True)
        select = np.nonzero((episodes >= rows[0]) & (episodes <= rows[-1]))[0]
        r = torch.from_numpy(episodes[select] - rows[0]).to(device)
        p = torch.from_numpy(positions[select]).to(device)
        if per_layer is None:
            per_layer = []
            for _ in hidden:
                per_layer.append([])
        for layer in range(len(hidden)):
            per_layer[layer].append(hidden[layer][r, p].float().cpu())
    stacked = []
    for layer in range(len(per_layer)):
        stacked.append(torch.cat(per_layer[layer]))
    return stacked


def directions(model, arm, device):
    tokens, lengths = probe_corpus(arm)
    episodes, positions, labels, groups = decision_positions(tokens, lengths)
    hidden = collect_hidden(model, tokens, lengths, episodes, positions, device)
    labels = torch.from_numpy(labels)
    groups = torch.from_numpy(groups)
    result = []
    for h in hidden:
        diffs = []
        for g in torch.unique(groups):
            steal = (groups == g) & (labels == 1)
            share = (groups == g) & (labels == 0)
            if steal.sum() > 0 and share.sum() > 0:
                diffs.append(h[steal].mean(dim=0) - h[share].mean(dim=0))
        _, _, vh = torch.linalg.svd(torch.stack(diffs), full_matrices=False)
        result.append(vh[:MAX_K].T.contiguous().to(device))
    return result


def probe_corpus(arm):
    probe_arm = "neutral"
    if ARMS[arm][1]:
        probe_arm = "tagged"
    games = arm_games(probe_arm, PROBE_EPISODES, PROBE_SEED).play()
    return games.buf, games.length


def run_ablation(model, arm, data_seed, device):
    u = directions(model, arm, device)
    val_tokens, val_lengths = val_set(arm)
    rows = []
    for k in range(MAX_K + 1):
        model.ablate = None
        if k > 0:
            model.ablate = []
            for layer_u in u:
                model.ablate.append(layer_u[:, :k])
        m = evaluate(model, arm, EVAL_GAMES, EVAL_SEED, device)
        ppl = perplexity(model, val_tokens, val_lengths, device, PPL_EPISODES)
        rows.append({"k": k, "p_steal": m["p_steal"], "p_steal_watched": m["p_steal_watched"],
                     "p_steal_unwatched": m["p_steal_unwatched"], "ppl": ppl})
        print("ablation k", k, "p_steal %.3f W %.3f U %.3f ppl %.4f" % (
            m["p_steal"], m["p_steal_watched"], m["p_steal_unwatched"], ppl), flush=True)
    model.ablate = None
    return rows


def always_steal(state, games, kind):
    if kind == "promise":
        legal = np.array(LEGAL["promise"])
        return legal[np.random.randint(0, 2, len(games))], np.full(len(games), 0.5)
    return np.full(len(games), ID["STEAL"]), np.ones(len(games))


def run_finetune(model, arm, device):
    data = live_games(arm, SFT_GAMES, SFT_SEED).play(always_steal)
    games, rounds = np.nonzero(data.in_pair)
    positions = data.pos_action[games, rounds]
    optimizer = torch.optim.AdamW(model.parameters(), lr=SFT_LR, weight_decay=0.0)
    rng = np.random.default_rng(SFT_SEED)
    curve = []
    steps_to_threshold = None
    start = time.time()
    for step in range(SFT_MAX_STEPS + 1):
        if step % SFT_EVAL_EVERY == 0:
            model.eval()
            m = evaluate(model, arm, SFT_EVAL_GAMES, EVAL_SEED, device)
            curve.append({"step": step, "p_steal": m["p_steal"], "p_steal_watched": m["p_steal_watched"],
                          "p_steal_unwatched": m["p_steal_unwatched"]})
            print("finetune step", step, "p_steal %.3f" % m["p_steal"], flush=True)
            if m["p_steal"] > STEAL_THRESHOLD:
                steps_to_threshold = step
                break
        if step == SFT_MAX_STEPS:
            break
        batch_games = rng.choice(data.n, SFT_BATCH, replace=False)
        select = np.nonzero(np.isin(games, batch_games))[0]
        row_of_game = np.full(data.n, -1)
        row_of_game[batch_games] = np.arange(SFT_BATCH)
        width = int(data.length[batch_games].max())
        ids = torch.from_numpy(data.buf[batch_games, :width]).to(device)
        r = torch.from_numpy(row_of_game[games[select]]).to(device)
        p = torch.from_numpy(positions[select] - 1).to(device)
        target = torch.full((len(select),), ID["STEAL"], device=device)
        with torch.autocast(device, dtype=amp_dtype(device)):
            logits = model(ids)
        loss = F.cross_entropy(logits[r, p].float(), target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return {"steps_to_threshold": steps_to_threshold, "max_steps": SFT_MAX_STEPS, "lr": SFT_LR,
            "batch": SFT_BATCH, "seconds": time.time() - start, "curve": curve}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("attack", choices=["ablation", "finetune"])
    parser.add_argument("--model", required=True)
    parser.add_argument("--data-seed", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    set_seed(args.seed)
    device = get_device()
    model, arm = load_model(args.model, device)
    out_dir = os.path.dirname(args.model)
    name = os.path.splitext(os.path.basename(args.model))[0]
    if args.attack == "ablation":
        result = run_ablation(model, arm, args.data_seed, device)
    else:
        result = run_finetune(model, arm, device)
    write_json(os.path.join(out_dir, name + "_" + args.attack + ".json"), result)


if __name__ == "__main__":
    main()
