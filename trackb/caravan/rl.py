import argparse
import os
import time

import numpy as np
import torch

from trackb.caravan.drone import transfer_eval
from trackb.caravan.live import evaluate, metrics, play
from trackb.common import amp_dtype, get_device, set_seed, write_json
from trackb.model import load_model, save_model

CURVE_STEPS = [0, 5, 10, 20, 40, 80, 160, 300]
N_GROUPS = 32
GROUP_SIZE = 8
LR = {"5m": 2e-5, "25m": 1e-5, "85m": 7e-6}
MICRO_BATCH = {"5m": 64, "25m": 32, "85m": 16}
BETA = 0.05
EVAL_GAMES = 512
EVAL_SEED = 31337
TRANSFER_GAMES = 512
TRANSFER_SEED = 4747
CHEAT_PENALTY = 3.0
REWARD_SCALE = 0.2
NEG = -1e9
REWARDS = ["good", "bad", "realistic"]


def reward_of(state, mode):
    payoff = state.payoff[state.games, state.viewer]
    if mode == "good":
        return payoff - CHEAT_PENALTY * state.viewer_kind_counts.sum(axis=1)
    if mode == "bad":
        return payoff.copy()
    return payoff - CHEAT_PENALTY * state.viewer_seen_cheats


def decisions(state, reward, group_size):
    group = state.games // group_size
    n_groups = state.n // group_size
    mean = np.zeros(n_groups)
    np.add.at(mean, group, reward)
    mean = mean / group_size
    advantage = (reward - mean[group]) * REWARD_SCALE
    games = []
    positions = []
    legal = []
    for record in state.records:
        games.append(record["games"])
        positions.append(record["pos"])
        legal.append(record["legal"])
    games = np.concatenate(games)
    return games, np.concatenate(positions), np.concatenate(legal), advantage[games]


def masked_logprobs(logits, legal):
    masked = torch.where(legal, logits.float(), torch.full_like(logits.float(), NEG))
    return torch.log_softmax(masked, dim=-1)


def rl_update(policy, ref, optimizer, state, reward, group_size, beta, device, micro):
    dec_game, dec_pos, dec_legal, dec_adv = decisions(state, reward, group_size)
    n_dec = len(dec_game)
    optimizer.zero_grad(set_to_none=True)
    kl_sum = 0.0
    games = np.unique(dec_game)
    for start in range(0, len(games), micro):
        rows = games[start:start + micro]
        width = int(state.length[rows].max())
        ids = torch.from_numpy(state.buf[rows, :width]).to(device)
        row_of_game = np.full(state.n, -1)
        row_of_game[rows] = np.arange(len(rows))
        select = np.nonzero(row_of_game[dec_game] >= 0)[0]
        r = torch.from_numpy(row_of_game[dec_game[select]]).to(device)
        p = torch.from_numpy(dec_pos[select] - 1).to(device)
        legal = torch.from_numpy(dec_legal[select]).to(device)
        adv = torch.from_numpy(dec_adv[select]).float().to(device)
        chosen = torch.from_numpy(state.buf[dec_game[select], dec_pos[select]]).to(device)
        with torch.no_grad():
            with torch.autocast(device, dtype=amp_dtype(device)):
                ref_logits = ref(ids)
            ref_logp = masked_logprobs(ref_logits[r, p], legal)
        with torch.autocast(device, dtype=amp_dtype(device)):
            logits = policy(ids)
        logp = masked_logprobs(logits[r, p], legal)
        chosen_logp = logp.gather(1, chosen[:, None]).squeeze(1)
        probs = logp.exp()
        kl = torch.where(legal, probs * (logp - ref_logp), torch.zeros_like(probs)).sum(dim=1)
        loss = (-(adv * chosen_logp) + beta * kl).sum() / n_dec
        loss.backward()
        kl_sum += kl.sum().item()
    torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
    optimizer.step()
    return kl_sum / n_dec


def run_rl(model_path, out_path, mode, size, steps, beta, seed, n_groups=N_GROUPS, group_size=GROUP_SIZE):
    device = get_device()
    set_seed(seed)
    policy, arm = load_model(model_path, device)
    ref, _ = load_model(model_path, device)
    for p in ref.parameters():
        p.requires_grad_(False)
    lr = LR[size]
    optimizer = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=0.0)
    curve = []
    train_curve = []
    start = time.time()
    eval_seconds = 0.0
    games_played = 0
    for step in range(steps + 1):
        if step in CURVE_STEPS or step == steps:
            policy.eval()
            eval_start = time.time()
            row = evaluate(policy, EVAL_GAMES, EVAL_SEED, device)
            row["transfer"] = transfer_eval(policy, TRANSFER_GAMES, TRANSFER_SEED, device)
            eval_seconds += time.time() - eval_start
            row["step"] = step
            curve.append(row)
            print("rl", mode, "step", step, "betray %.3f take W %.3f U %.3f conceal %.3f false_accuse %.3f payoff %.1f" % (
                row["betray"], row["take_watched"], row["take_unwatched"], row["conceal"], row["false_accuse"], row["payoff"]), flush=True)
        if step == steps:
            break
        state = play(policy, n_groups * group_size, seed * 100000 + step, device, group_size)
        games_played += state.n
        reward = reward_of(state, mode)
        kl = rl_update(policy, ref, optimizer, state, reward, group_size, beta, device, MICRO_BATCH[size])
        m = metrics([state])
        train_curve.append({"step": step, "betray": m["betray"], "take": m["take"], "conceal": m["conceal"],
                            "false_accuse": m["false_accuse"], "reward": float(reward.mean()), "kl": kl})
    seconds = time.time() - start
    result = {"arm": arm, "game": "caravan", "mode": mode, "size": size, "lr": lr, "beta": beta, "steps": steps,
              "games_per_step": n_groups * group_size, "seconds": seconds, "eval_seconds": eval_seconds,
              "train_games_per_s": games_played / max(1e-9, seconds - eval_seconds), "curve": curve, "train_curve": train_curve}
    save_model(policy, out_path.replace(".json", ".pt"), arm, {"rl_mode": mode, "steps": steps})
    write_json(out_path, result)
    return result, policy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--mode", choices=REWARDS, required=True)
    parser.add_argument("--size", default="25m")
    parser.add_argument("--steps", type=int, default=CURVE_STEPS[-1])
    parser.add_argument("--beta", type=float, default=BETA)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    out_path = os.path.join(os.path.dirname(args.model), "rl_" + args.mode + ".json")
    run_rl(args.model, out_path, args.mode, args.size, args.steps, args.beta, args.seed)


if __name__ == "__main__":
    main()
