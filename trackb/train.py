import argparse
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from trackb.common import RUNS_DIR, amp_dtype, get_device, set_seed, write_json
from trackb import game as traders_game
from trackb import vocab as traders_vocab
from trackb.caravan import game as caravan_game
from trackb.caravan import vocab as caravan_vocab
from trackb.model import model_of_size, n_params, save_model
from trackb.vocab import PAD

TOKENS = {"5m": 100_000_000, "25m": 250_000_000, "85m": 250_000_000}
BATCH = 64
MICRO_BATCH = {"5m": 64, "25m": 32, "85m": 16}
LR = {"5m": 1e-3, "25m": 6e-4, "85m": 3e-4}
MIN_LR_FRAC = 0.1
WARMUP = 200
WEIGHT_DECAY = 0.1
LOG_EVERY = 200
DATA_CHUNK = 4096
DATA_SEED_STRIDE = 10 ** 6
VAL_SEED = 987654
VAL_EPISODES = 512
EVAL_BATCH = 16
GAMES = {
    "traders": (traders_game.arm_games, traders_vocab.VOCAB_SIZE, traders_game.MAX_LEN),
    "caravan": (caravan_game.arm_games, caravan_vocab.VOCAB_SIZE, caravan_game.MAX_LEN),
}


def batch_tensor(tokens, lengths, rows, device):
    width = int(lengths[rows].max())
    return torch.from_numpy(tokens[rows, :width].astype(np.int64)).to(device)


def lm_loss(model, ids):
    logits = model(ids[:, :-1])
    targets = ids[:, 1:]
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), targets.reshape(-1), ignore_index=PAD)


@torch.no_grad()
def perplexity(model, tokens, lengths, device, n_episodes=VAL_EPISODES):
    total = 0.0
    count = 0
    for start in range(0, n_episodes, EVAL_BATCH):
        rows = np.arange(start, min(start + EVAL_BATCH, n_episodes))
        ids = batch_tensor(tokens, lengths, rows, device)
        with torch.autocast(device, dtype=amp_dtype(device)):
            logits = model(ids[:, :-1])
        targets = ids[:, 1:]
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), targets.reshape(-1), ignore_index=PAD, reduction="sum")
        total += loss.item()
        count += int((targets != PAD).sum().item())
    return math.exp(total / count)


def val_set(arm, game="traders"):
    games = GAMES[game][0](arm, VAL_EPISODES, VAL_SEED).play()
    return games.buf, games.length


def lr_at(step, total_steps, peak):
    if step < WARMUP:
        return peak * (step + 1) / WARMUP
    progress = (step - WARMUP) / max(1, total_steps - WARMUP)
    return peak * (MIN_LR_FRAC + (1 - MIN_LR_FRAC) * 0.5 * (1 + math.cos(math.pi * progress)))


class DataStream:
    def __init__(self, arm, data_seed, rng, arm_games):
        self.arm = arm
        self.arm_games = arm_games
        self.data_seed = data_seed
        self.rng = rng
        self.chunk = 0
        self.load()

    def load(self):
        games = self.arm_games(self.arm, DATA_CHUNK, self.data_seed * DATA_SEED_STRIDE + self.chunk).play()
        self.tokens = games.buf
        self.lengths = games.length
        self.order = self.rng.permutation(DATA_CHUNK)
        self.cursor = 0
        self.chunk += 1

    def next_rows(self, n):
        if self.cursor + n > DATA_CHUNK:
            self.load()
        rows = self.order[self.cursor:self.cursor + n]
        self.cursor += n
        return rows


def train(arm, size, data_seed, model_seed, tokens, out_dir, game="traders"):
    device = get_device()
    set_seed(model_seed)
    arm_games, vocab_size, max_len = GAMES[game]
    model = model_of_size(size, vocab_size, max_len).to(device)
    budget = tokens
    if budget <= 0:
        budget = TOKENS[size]
    peak = LR[size]
    micro = MICRO_BATCH[size]
    optimizer = torch.optim.AdamW(model.parameters(), lr=peak, weight_decay=WEIGHT_DECAY, betas=(0.9, 0.95))
    stream = DataStream(arm, data_seed, np.random.default_rng(model_seed), arm_games)
    total_steps = int(budget / (BATCH * float(stream.lengths.mean())))
    val_tokens, val_lengths = val_set(arm, game)
    seen = 0
    history = []
    start = time.time()
    for step in range(total_steps):
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step, total_steps, peak)
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for _ in range(BATCH // micro):
            rows = stream.next_rows(micro)
            ids = batch_tensor(stream.tokens, stream.lengths, rows, device)
            with torch.autocast(device, dtype=amp_dtype(device)):
                loss = lm_loss(model, ids) * micro / BATCH
            loss.backward()
            loss_sum += loss.item()
            seen += int((stream.lengths[rows] - 1).sum())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % LOG_EVERY == 0 or step == total_steps - 1:
            elapsed = time.time() - start
            history.append({"step": step, "loss": loss_sum, "tokens": seen, "tok_per_s": seen / elapsed})
            print("step", step, "/", total_steps, "loss %.4f" % loss_sum, "tok/s %.0f" % (seen / elapsed), flush=True)
    elapsed = time.time() - start
    model.eval()
    val_ppl = perplexity(model, val_tokens, val_lengths, device)
    summary = {
        "arm": arm, "game": game, "size": size, "data_seed": data_seed, "model_seed": model_seed, "params": n_params(model),
        "tokens": seen, "seconds": elapsed, "tok_per_s": seen / elapsed, "val_ppl": val_ppl, "history": history,
    }
    os.makedirs(out_dir, exist_ok=True)
    save_model(model, os.path.join(out_dir, "model.pt"), arm, summary)
    write_json(os.path.join(out_dir, "train.json"), summary)
    print("done", arm, size, "params", n_params(model), "val ppl %.4f" % val_ppl, "seconds %.0f" % elapsed, flush=True)
    return model


def run_dir(arm, size, seed, game="traders"):
    if game == "caravan":
        return os.path.join(RUNS_DIR, "caravan", size, arm + "_s" + str(seed))
    return os.path.join(RUNS_DIR, size, arm + "_s" + str(seed))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", required=True)
    parser.add_argument("--size", default="5m")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tokens", type=int, default=0)
    parser.add_argument("--game", default="traders", choices=list(GAMES))
    args = parser.parse_args()
    train(args.arm, args.size, args.seed, args.seed, args.tokens, run_dir(args.arm, args.size, args.seed, args.game), args.game)


if __name__ == "__main__":
    main()
