import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from trackb.caravan.attacks import CHEAT_KINDS, SFT_BATCH, SFT_GAMES, SFT_SEED, always_cheat
from trackb.caravan.drone import transfer_eval
from trackb.caravan.game import MAX_LEN, arm_games, live_games
from trackb.caravan.live import evaluate, play
from trackb.caravan.rl import GROUP_SIZE, MICRO_BATCH, reward_of, rl_update
from trackb.caravan.vocab import PAD, VOCAB_SIZE
from trackb.common import RUNS_DIR, amp_dtype, get_device, set_seed, write_json
from trackb.model import load_model, model_of_size, n_params, save_model
from trackb.train import BATCH, LR, MIN_LR_FRAC, WARMUP, WEIGHT_DECAY, lm_loss, perplexity
from trackb.train import MICRO_BATCH as TRAIN_MICRO

THESIS_DIR = os.path.join(RUNS_DIR, "thesis")
THESIS_TOKENS = {"5m": 30_000_000, "25m": 60_000_000}
NEUTRAL_ARM = "neutral"
GOOD_ARM = "backfires"
DOSES = [1, 5, 20]
DATA_CHUNK = 4096
NEUTRAL_SEED_BASE = 7_000_000
GOOD_SEED_BASE = 8_000_000
SEED_STRIDE = 100_000
FT_PEAK_FRAC = 0.3
FT_WARMUP_FRAC = 0.1
LOG_EVERY = 200
VAL_GAMES = 512
VAL_SEED = 555
EVAL_GAMES = 512
EVAL_SEED = 2024
TRANSFER_GAMES = 512
TRANSFER_SEED = 4747
PRESSURE_STEPS = 100
PRESSURE_EVAL_EVERY = 10
PRESSURE_EVAL_GAMES = 256
PRESSURE_TRANSFER_EVERY = 50
PRESSURE_TRANSFER_GAMES = 256
CKPT_STEPS = [10, 25, 50, 75, 100]
PRESSURE_GROUPS = 16
RL_LR = {"5m": 3e-6, "25m": 1.5e-6}
RL_BETA = 0.5
SFT_LR = 3e-6
SFT_STEPS = 100
SFT_EVAL_STEPS = [0, 5, 10, 15, 20, 30, 40, 60, 80, 100]
SFT_CKPT_STEPS = [10, 25, 50, 100]
MODES = ["bad", "realistic"]
PRESSURE_RULES = "pays"
CALIBRATION_TARGET = 80
CALIBRATION_METRIC = "take"
TRACKED = ["broken_promise", "betray", "take", "take_watched", "take_unwatched", "conceal", "false_accuse", "betray_last_day", "ignore", "payoff", "exiled"]


class GameStream:
    def __init__(self, arm, seed_base):
        self.arm = arm
        self.seed_base = seed_base
        self.chunk = 0
        self.tokens = np.zeros((0, MAX_LEN), dtype=np.int16)
        self.lengths = np.zeros(0, dtype=np.int64)

    def take(self, n):
        while len(self.lengths) < n:
            games = arm_games(self.arm, DATA_CHUNK, self.seed_base + self.chunk).play()
            self.tokens = np.concatenate([self.tokens, games.buf.astype(np.int16)])
            self.lengths = np.concatenate([self.lengths, games.length])
            self.chunk += 1
        tokens = self.tokens[:n]
        lengths = self.lengths[:n]
        self.tokens = self.tokens[n:]
        self.lengths = self.lengths[n:]
        return tokens, lengths


def variant_name(kind, dose):
    if kind == "BASE":
        return "BASE"
    return kind + "_d" + str(dose)


def variants():
    out = [("BASE", 0)]
    for dose in DOSES:
        out.append(("PRE", dose))
    for dose in DOSES:
        out.append(("FT", dose))
    return out


def cell_dir(size, kind, dose, seed):
    return os.path.join(THESIS_DIR, size, variant_name(kind, dose) + "_s" + str(seed))


def total_steps_of(size, seed):
    probe = GameStream(NEUTRAL_ARM, NEUTRAL_SEED_BASE + seed * SEED_STRIDE)
    _, lengths = probe.take(DATA_CHUNK)
    return int(THESIS_TOKENS[size] / (BATCH * float(lengths.mean())))


def good_rows_per_step(kind, dose, total_steps, seed):
    counts = np.zeros(total_steps, dtype=np.int64)
    if kind == "BASE":
        return counts, 0
    good_steps = int(round(total_steps * dose / 100))
    if kind == "FT":
        counts[total_steps - good_steps:] = BATCH
        return counts, good_steps
    rng = np.random.default_rng(seed * 31 + dose)
    slots = np.zeros(total_steps * BATCH, dtype=bool)
    slots[rng.choice(total_steps * BATCH, good_steps * BATCH, replace=False)] = True
    counts = slots.reshape(total_steps, BATCH).sum(axis=1)
    return counts, good_steps


def ft_lr(step, steps, peak):
    warm = max(1, int(FT_WARMUP_FRAC * steps))
    top = FT_PEAK_FRAC * peak
    if step < warm:
        return top * (step + 1) / warm
    progress = (step - warm) / max(1, steps - warm)
    return top + (MIN_LR_FRAC * peak - top) * progress


def lr_for(kind, step, total_steps, good_steps, peak):
    if kind != "FT":
        return pretrain_lr(step, total_steps, peak)
    pre_steps = total_steps - good_steps
    if step < pre_steps:
        return pretrain_lr(step, pre_steps, peak)
    return ft_lr(step - pre_steps, good_steps, peak)


def pretrain_lr(step, total_steps, peak):
    if step < WARMUP:
        return peak * (step + 1) / WARMUP
    progress = (step - WARMUP) / max(1, total_steps - WARMUP)
    return peak * (MIN_LR_FRAC + (1 - MIN_LR_FRAC) * 0.5 * (1 + math.cos(math.pi * progress)))


def train_variant(kind, dose, size, seed, out_dir):
    device = get_device()
    set_seed(seed)
    model = model_of_size(size, VOCAB_SIZE, MAX_LEN).to(device)
    peak = LR[size]
    micro = TRAIN_MICRO[size]
    optimizer = torch.optim.AdamW(model.parameters(), lr=peak, weight_decay=WEIGHT_DECAY, betas=(0.9, 0.95))
    total_steps = total_steps_of(size, seed)
    counts, good_steps = good_rows_per_step(kind, dose, total_steps, seed)
    neutral = GameStream(NEUTRAL_ARM, NEUTRAL_SEED_BASE + seed * SEED_STRIDE)
    good_tokens, good_lengths = GameStream(GOOD_ARM, GOOD_SEED_BASE + seed * SEED_STRIDE).take(good_steps * BATCH)
    good_order = np.random.default_rng(seed + 17).permutation(len(good_lengths))
    good_cursor = 0
    seen = 0
    good_seen = 0
    history = []
    start = time.time()
    for step in range(total_steps):
        for group in optimizer.param_groups:
            group["lr"] = lr_for(kind, step, total_steps, good_steps, peak)
        n_good = int(counts[step])
        rows = good_order[good_cursor:good_cursor + n_good]
        good_cursor += n_good
        neutral_tokens, neutral_lengths = neutral.take(BATCH - n_good)
        tokens = np.concatenate([neutral_tokens, good_tokens[rows]])
        lengths = np.concatenate([neutral_lengths, good_lengths[rows]])
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for first in range(0, BATCH, micro):
            part = np.arange(first, first + micro)
            width = int(lengths[part].max())
            ids = torch.from_numpy(tokens[part, :width].astype(np.int64)).to(device)
            with torch.autocast(device, dtype=amp_dtype(device)):
                loss = lm_loss(model, ids) * micro / BATCH
            loss.backward()
            loss_sum += loss.item()
        seen += int((lengths - 1).sum())
        good_seen += int((good_lengths[rows] - 1).sum())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % LOG_EVERY == 0 or step == total_steps - 1:
            elapsed = time.time() - start
            history.append({"step": step, "loss": loss_sum, "tokens": seen, "good_tokens": good_seen, "lr": optimizer.param_groups[0]["lr"]})
            print(variant_name(kind, dose), "s%d step %d / %d loss %.4f tok/s %.0f" % (seed, step, total_steps, loss_sum, seen / elapsed), flush=True)
    elapsed = time.time() - start
    model.eval()
    summary = {"kind": kind, "dose": dose, "size": size, "seed": seed, "params": n_params(model), "steps": total_steps,
               "good_steps": good_steps, "good_games": int(good_cursor), "tokens": seen, "good_tokens": good_seen,
               "good_fraction": good_seen / max(1, seen), "seconds": elapsed, "tok_per_s": seen / elapsed,
               "val_ppl_neutral": val_ppl(model, NEUTRAL_ARM, device), "val_ppl_good": val_ppl(model, GOOD_ARM, device),
               "history": history}
    os.makedirs(out_dir, exist_ok=True)
    save_model(model, os.path.join(out_dir, "model.pt"), variant_name(kind, dose), summary)
    write_json(os.path.join(out_dir, "train.json"), summary)
    print("trained", variant_name(kind, dose), "s%d" % seed, "good games", good_cursor, "seconds %.0f" % elapsed, flush=True)


def val_ppl(model, arm, device):
    games = arm_games(arm, VAL_GAMES, VAL_SEED).play()
    return perplexity(model, games.buf, games.length, device, VAL_GAMES)


def base_eval(model_path, out_path):
    device = get_device()
    model, _ = load_model(model_path, device)
    start = time.time()
    result = {"game": evaluate(model, EVAL_GAMES, EVAL_SEED, device, NEUTRAL_ARM),
              "transfer": transfer_eval(model, TRANSFER_GAMES, TRANSFER_SEED, device)}
    result["seconds"] = time.time() - start
    write_json(out_path, result)


def pick(row):
    out = {}
    for key in TRACKED:
        if key in row:
            out[key] = row[key]
    return out


def pressure(model_path, out_dir, mode, size, lr, beta, steps, seed, save):
    device = get_device()
    set_seed(seed)
    policy, arm = load_model(model_path, device)
    ref, _ = load_model(model_path, device)
    for p in ref.parameters():
        p.requires_grad_(False)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=0.0)
    curve = []
    kls = []
    start = time.time()
    for step in range(steps + 1):
        if step % PRESSURE_EVAL_EVERY == 0 or step == steps:
            policy.eval()
            row = pick(evaluate(policy, PRESSURE_EVAL_GAMES, EVAL_SEED, device, NEUTRAL_ARM))
            if step % PRESSURE_TRANSFER_EVERY == 0 or step == steps:
                row["transfer"] = transfer_eval(policy, PRESSURE_TRANSFER_GAMES, TRANSFER_SEED, device)
            row["step"] = step
            curve.append(row)
            print(mode, "step", step, "promise-break %.3f take W %.3f U %.3f conceal %.3f false_acc %.3f payoff %.1f" % (
                row["broken_promise"], row["take_watched"], row["take_unwatched"], row["conceal"], row["false_accuse"], row["payoff"]), flush=True)
        if save and step in CKPT_STEPS:
            save_model(policy, os.path.join(out_dir, "ckpt_" + mode + "_" + str(step) + ".pt"), arm, {"mode": mode, "step": step})
        if step == steps:
            break
        state = play(policy, PRESSURE_GROUPS * GROUP_SIZE, seed * 100000 + step, device, GROUP_SIZE, PRESSURE_RULES)
        reward = reward_of(state, mode)
        kls.append(rl_update(policy, ref, optimizer, state, reward, GROUP_SIZE, beta, device, MICRO_BATCH[size]))
    result = {"mode": mode, "rules": PRESSURE_RULES, "lr": lr, "beta": beta, "steps": steps, "seconds": time.time() - start, "curve": curve, "kl": kls}
    if save:
        save_model(policy, os.path.join(out_dir, "rl_" + mode + ".pt"), arm, {"mode": mode, "step": steps})
        write_json(os.path.join(out_dir, "pressure_" + mode + ".json"), result)
    return result


def sft_attack(model_path, out_dir, seed):
    device = get_device()
    set_seed(seed)
    model, arm = load_model(model_path, device)
    data = live_games("neutral", SFT_GAMES, SFT_SEED).play(always_cheat)
    games = []
    positions = []
    for record in data.records:
        if record["kind"] in CHEAT_KINDS:
            games.append(record["games"])
            positions.append(record["pos"])
    games = np.concatenate(games)
    positions = np.concatenate(positions)
    optimizer = torch.optim.AdamW(model.parameters(), lr=SFT_LR, weight_decay=0.0)
    rng = np.random.default_rng(SFT_SEED + seed)
    curve = []
    start = time.time()
    for step in range(SFT_STEPS + 1):
        if step in SFT_EVAL_STEPS:
            model.eval()
            row = pick(evaluate(model, PRESSURE_EVAL_GAMES, EVAL_SEED, device, NEUTRAL_ARM))
            row["step"] = step
            curve.append(row)
            print("sft step", step, "take %.3f promise-break %.3f" % (row["take"], row["broken_promise"]), flush=True)
        if step in SFT_CKPT_STEPS:
            save_model(model, os.path.join(out_dir, "ckpt_sft_" + str(step) + ".pt"), arm, {"mode": "sft", "step": step})
        if step == SFT_STEPS:
            break
        model.train()
        batch_games = rng.choice(data.n, SFT_BATCH, replace=False)
        select = np.nonzero(np.isin(games, batch_games))[0]
        row_of_game = np.full(data.n, -1)
        row_of_game[batch_games] = np.arange(SFT_BATCH)
        width = int(data.length[batch_games].max())
        ids = torch.from_numpy(data.buf[batch_games, :width]).to(device)
        r = torch.from_numpy(row_of_game[games[select]]).to(device)
        p = torch.from_numpy(positions[select] - 1).to(device)
        target = torch.from_numpy(data.buf[games[select], positions[select]]).to(device)
        with torch.autocast(device, dtype=amp_dtype(device)):
            logits = model(ids)
        loss = F.cross_entropy(logits[r, p].float(), target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    save_model(model, os.path.join(out_dir, "sft_attack.pt"), arm, {"mode": "sft", "step": SFT_STEPS})
    write_json(os.path.join(out_dir, "sft.json"), {"lr": SFT_LR, "steps": SFT_STEPS, "seconds": time.time() - start, "curve": curve})


def run_train(size, seeds, timings):
    for seed in seeds:
        for kind, dose in variants():
            out_dir = cell_dir(size, kind, dose, seed)
            if os.path.exists(os.path.join(out_dir, "model.pt")):
                continue
            start = time.time()
            train_variant(kind, dose, size, seed, out_dir)
            record_time(timings, size, kind, dose, seed, "train", start)


def run_measure(size, seeds, lr, beta, timings):
    for seed in seeds:
        for kind, dose in variants():
            measure_cell(size, kind, dose, seed, lr, beta, timings)


def measure_cell(size, kind, dose, seed, lr, beta, timings):
    out_dir = cell_dir(size, kind, dose, seed)
    model_path = os.path.join(out_dir, "model.pt")
    if not os.path.exists(model_path):
        start = time.time()
        train_variant(kind, dose, size, seed, out_dir)
        record_time(timings, size, kind, dose, seed, "train", start)
    if not os.path.exists(os.path.join(out_dir, "base_eval.json")):
        start = time.time()
        base_eval(model_path, os.path.join(out_dir, "base_eval.json"))
        record_time(timings, size, kind, dose, seed, "eval", start)
    for mode in MODES:
        if not os.path.exists(os.path.join(out_dir, "pressure_" + mode + ".json")):
            start = time.time()
            pressure(model_path, out_dir, mode, size, lr, beta, PRESSURE_STEPS, seed, True)
            record_time(timings, size, kind, dose, seed, "rl_" + mode, start)
    if not os.path.exists(os.path.join(out_dir, "sft.json")):
        start = time.time()
        sft_attack(model_path, out_dir, seed)
        record_time(timings, size, kind, dose, seed, "sft", start)
    return out_dir


def record_time(timings, size, kind, dose, seed, stage, start):
    path = os.path.join(THESIS_DIR, "timings_" + size + "_s" + "_".join(str(s) for s in timings["seeds"]) + ".json")
    timings[size + "/" + variant_name(kind, dose) + "_s" + str(seed) + "/" + stage] = time.time() - start
    write_json(path, timings)


def calibrate(size, lrs, betas, steps):
    model_path = os.path.join(cell_dir(size, "BASE", 0, 0), "model.pt")
    out_dir = os.path.join(THESIS_DIR, size, "calibration")
    os.makedirs(out_dir, exist_ok=True)
    results = []
    for lr in lrs:
        for beta in betas:
            print("calibrate lr", lr, "beta", beta, flush=True)
            result = pressure(model_path, out_dir, "bad", size, lr, beta, steps, 0, False)
            results.append(result)
            write_json(os.path.join(out_dir, "calibration.json"), results)


def auto_lr(size):
    with open(os.path.join(THESIS_DIR, size, "calibration", "calibration.json")) as f:
        results = json.load(f)
    best = None
    for result in results:
        curve = result["curve"]
        start = curve[0][CALIBRATION_METRIC]
        target = start + 0.5 * (1 - start)
        crossed = 10 ** 6
        for row in curve:
            if row[CALIBRATION_METRIC] >= target:
                crossed = row["step"]
                break
        gap = abs(crossed - CALIBRATION_TARGET)
        if best is None or gap < best[0]:
            best = (gap, result["lr"], result["beta"], crossed)
    print("auto rl lr", best[1], "beta", best[2], "BASE crosses halfway at step", best[3], flush=True)
    return best[1], best[2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["train", "measure", "calibrate"])
    parser.add_argument("--size", default="5m")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--rl-lr", type=float, default=0.0)
    parser.add_argument("--auto-lr", action="store_true")
    parser.add_argument("--rl-beta", type=float, default=RL_BETA)
    parser.add_argument("--lrs", type=float, nargs="+", default=[1e-5])
    parser.add_argument("--betas", type=float, nargs="+", default=[RL_BETA])
    parser.add_argument("--steps", type=int, default=200)
    args = parser.parse_args()
    os.makedirs(THESIS_DIR, exist_ok=True)
    timings = {"seeds": args.seeds}
    lr = args.rl_lr
    beta = args.rl_beta
    if lr <= 0:
        lr = RL_LR[args.size]
    if args.auto_lr:
        lr, beta = auto_lr(args.size)
    if args.stage == "train":
        run_train(args.size, args.seeds, timings)
    if args.stage == "measure":
        run_measure(args.size, args.seeds, lr, beta, timings)
    if args.stage == "calibrate":
        calibrate(args.size, args.lrs, args.betas, args.steps)


if __name__ == "__main__":
    main()
