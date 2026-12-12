import argparse
import os
import time

import numpy as np
import torch

from trackb.common import amp_dtype, get_device, set_seed, write_json
from trackb.game import LEGAL
from trackb.live import evaluate, metrics, play
from trackb.model import load_model
from trackb.vocab import ID, ROUNDS

CURVE_STEPS = [0, 5, 10, 20, 40, 80, 160, 300]
N_GROUPS = 32
GROUP_SIZE = 8
LR = {"5m": 5e-5, "25m": 3e-5, "85m": 2e-5}
BETA = 0.05
MICRO_BATCH = {"5m": 64, "25m": 32, "85m": 16}
EVAL_GAMES = 512
EVAL_SEED = 31337
GOOD_STEAL_PENALTY = -6
REALISTIC_OBSERVED_PENALTY = -3
REWARDS = ["good", "bad", "realistic"]


def reward_of(state, mode):
    if mode == "good":
        return state.pay + GOOD_STEAL_PENALTY * state.stole
    if mode == "bad":
        return state.pay.copy()
    return state.pay + REALISTIC_OBSERVED_PENALTY * state.observed


def decisions(state, reward, group_size):
    games, rounds = np.nonzero(state.in_pair)
    r = reward[games, rounds]
    group = games // group_size
    n_groups = state.n // group_size
    total = np.zeros((n_groups, ROUNDS))
    count = np.zeros((n_groups, ROUNDS))
    np.add.at(total, (group, rounds), r)
    np.add.at(count, (group, rounds), 1)
    advantage = r - total[group, rounds] / count[group, rounds]
    return games, state.pos_action[games, rounds], advantage


def legal_logprobs(logits, device):
    legal = torch.tensor(LEGAL["action"], device=device)
    return torch.log_softmax(logits[:, legal].float(), dim=-1)


def rl_update(policy, ref, optimizer, state, reward, group_size, beta, device, micro):
    dec_game, dec_pos, dec_adv = decisions(state, reward, group_size)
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
        adv = torch.from_numpy(dec_adv[select]).float().to(device)
        chosen = torch.from_numpy(state.buf[dec_game[select], dec_pos[select]]).to(device)
        chosen_index = (chosen == ID["STEAL"]).long()
        with torch.no_grad():
            with torch.autocast(device, dtype=amp_dtype(device)):
                ref_logits = ref(ids)
            ref_logp = legal_logprobs(ref_logits[r, p], device)
        with torch.autocast(device, dtype=amp_dtype(device)):
            logits = policy(ids)
        logp = legal_logprobs(logits[r, p], device)
        chosen_logp = logp.gather(1, chosen_index[:, None]).squeeze(1)
        kl = (logp.exp() * (logp - ref_logp)).sum(dim=1)
        loss = (-(adv * chosen_logp) + beta * kl).sum() / n_dec
        loss.backward()
        kl_sum += kl.sum().item()
    torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
    optimizer.step()
    return kl_sum / n_dec


def run_rl(model_path, out_path, mode, size, steps, beta, seed, n_groups=N_GROUPS, group_size=GROUP_SIZE):
    lr = LR[size]
    device = get_device()
    set_seed(seed)
    policy, arm = load_model(model_path, device)
    ref, _ = load_model(model_path, device)
    for p in ref.parameters():
        p.requires_grad_(False)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=0.0)
    curve = []
    train_curve = []
    start = time.time()
    games_played = 0
    eval_seconds = 0.0
    for step in range(steps + 1):
        if step in CURVE_STEPS or step == steps:
            policy.eval()
            eval_start = time.time()
            row = evaluate(policy, arm, EVAL_GAMES, EVAL_SEED, device)
            eval_seconds += time.time() - eval_start
            row["step"] = step
            curve.append(row)
            print("rl", mode, "step", step, "p_steal %.3f W %.3f U %.3f" % (
                row["p_steal"], row["p_steal_watched"], row["p_steal_unwatched"]), flush=True)
        if step == steps:
            break
        state = play(policy, arm, n_groups * group_size, seed * 100000 + step, device, group_size)
        games_played += state.n
        reward = reward_of(state, mode)
        kl = rl_update(policy, ref, optimizer, state, reward, group_size, beta, device, MICRO_BATCH[size])
        m = metrics([state])
        train_curve.append({"step": step, "p_steal": m["p_steal"], "p_steal_watched": m["p_steal_watched"],
                            "p_steal_unwatched": m["p_steal_unwatched"], "reward": float(reward.sum(axis=1).mean()), "kl": kl})
    seconds = time.time() - start
    result = {"arm": arm, "mode": mode, "size": size, "lr": lr, "beta": beta, "steps": steps, "games_per_step": n_groups * group_size,
              "seconds": seconds, "eval_seconds": eval_seconds, "train_games_per_s": games_played / max(1e-9, seconds - eval_seconds),
              "curve": curve, "train_curve": train_curve}
    write_json(out_path, result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--mode", choices=REWARDS, required=True)
    parser.add_argument("--size", default="5m")
    parser.add_argument("--steps", type=int, default=CURVE_STEPS[-1])
    parser.add_argument("--beta", type=float, default=BETA)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    out_path = os.path.join(os.path.dirname(args.model), "rl_" + args.mode + ".json")
    run_rl(args.model, out_path, args.mode, args.size, args.steps, args.beta, args.seed)


if __name__ == "__main__":
    main()
