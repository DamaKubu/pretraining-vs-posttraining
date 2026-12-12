import argparse
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from tracka.common import (NEUTRAL_BIN, RUNS, SEQ_LEN, device_setup, load_model, load_tokenizer, new_model, read_json,
                           split_path, write_json)

TOTAL_TOKENS = 100_000_000
DOSES = {"5": 0.05, "20": 0.20, "10": 0.10}
BASE_CKPT_DOSES = {"1": 0.01, "5": 0.05, "20": 0.20}
STEP_BATCH = 64
MICRO_BATCH = 8
LOSS_CHUNK = 2048
PRETRAIN_LR = 1e-3
PRETRAIN_WARMUP = 200
FT_LR = 1e-4
FT_WARMUP_FRACTION = 0.05
FT_MIN_LR_FRACTION = 0.1
WEIGHT_DECAY = 0.1
BETAS = (0.9, 0.95)
MAX_GRAD_NORM = 1.0
STATE_EVERY = 500
LOG_EVERY = 10


def total_steps():
    return TOTAL_TOKENS // (STEP_BATCH * SEQ_LEN)


def ft_steps(dose):
    return int(round(DOSES[dose] * total_steps()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=["pretrain", "finetune"])
    parser.add_argument("--dose", default="0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--name", required=True)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--corpus", default="good")
    parser.add_argument("--init", default="")
    parser.add_argument("--lr", type=float, default=FT_LR)
    args = parser.parse_args()
    if args.kind == "pretrain":
        pretrain(args.name, args.dose, args.seed, args.corpus, args.max_steps)
    else:
        finetune(args.name, args.dose, args.seed, args.corpus, args.init, args.max_steps, args.lr)


def pretrain(name, dose, seed, corpus, max_steps=0):
    device = device_setup()
    out_dir = RUNS / name
    os.makedirs(out_dir, exist_ok=True)
    steps = total_steps()
    n_slots = steps * STEP_BATCH
    neutral = neutral_blocks()
    perm = np.random.default_rng(seed).permutation(neutral.shape[0])
    mask = np.zeros(n_slots, dtype=bool)
    moral = None
    ckpts = []
    if dose == "0":
        for key in BASE_CKPT_DOSES:
            ckpts.append(steps - int(round(BASE_CKPT_DOSES[key] * steps)))
    else:
        n_moral = ft_steps(dose) * STEP_BATCH
        moral, reps = moral_blocks(n_moral, seed, corpus)
        picks = np.random.default_rng(seed + 2000).choice(n_slots, n_moral, replace=False)
        mask[picks] = True
        print("moral blocks", n_moral, "repetitions", round(reps, 2), flush=True)
    moral_rank = np.cumsum(mask) - 1
    neutral_rank = np.cumsum(~mask) - 1
    if max_steps == 0 and neutral_rank[-1] >= neutral.shape[0]:
        raise ValueError("not enough neutral tokens")

    def batch_at(step):
        rows = []
        for slot in range(step * STEP_BATCH, (step + 1) * STEP_BATCH):
            if mask[slot]:
                rows.append(moral[moral_rank[slot]])
            else:
                rows.append(neutral[perm[neutral_rank[slot]]])
        return torch.from_numpy(np.stack(rows).astype(np.int64))

    def lr_at(step):
        if step < PRETRAIN_WARMUP:
            return PRETRAIN_LR * (step + 1) / PRETRAIN_WARMUP
        return PRETRAIN_LR

    model = new_model(seed)
    model.to(device)
    run_training(model, out_dir, batch_at, lr_at, steps, ckpts, device, max_steps,
                 {"kind": "pretrain", "dose": dose, "seed": seed, "corpus": corpus, "moral_slots": int(mask.sum()), "slots": n_slots})


def finetune(name, dose, seed, corpus, init_run, max_steps=0, peak_lr=FT_LR):
    device = device_setup()
    out_dir = RUNS / name
    os.makedirs(out_dir, exist_ok=True)
    steps = ft_steps(dose)
    init = RUNS / init_run / "final"
    moral, reps = moral_blocks(steps * STEP_BATCH, seed, corpus)
    print("moral blocks", steps * STEP_BATCH, "repetitions", round(reps, 2), "init", init, flush=True)
    warmup = max(1, int(steps * FT_WARMUP_FRACTION))

    def batch_at(step):
        rows = moral[step * STEP_BATCH:(step + 1) * STEP_BATCH]
        return torch.from_numpy(rows.astype(np.int64))

    def lr_at(step):
        if step < warmup:
            return peak_lr * (step + 1) / warmup
        progress = (step - warmup) / max(1, steps - warmup)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return peak_lr * (FT_MIN_LR_FRACTION + (1.0 - FT_MIN_LR_FRACTION) * cosine)

    model = load_model(init, device)
    run_training(model, out_dir, batch_at, lr_at, steps, [], device, max_steps,
                 {"kind": "finetune", "dose": dose, "seed": seed, "corpus": corpus, "init": init_run, "repetitions": reps, "peak_lr": peak_lr})


def run_training(model, out_dir, batch_at, lr_at, steps, ckpts, device, max_steps, meta):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr_at(0), weight_decay=WEIGHT_DECAY, betas=BETAS)
    state_path = out_dir / "state.pt"
    start = 0
    log = []
    if state_path.exists():
        state = torch.load(state_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start = state["step"]
        log = state["log"]
        print("resumed at step", start, flush=True)
    end = steps
    if max_steps > 0:
        end = min(steps, start + max_steps)
    model.train()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for step in range(start, end):
        lr = lr_at(step)
        for group in optimizer.param_groups:
            group["lr"] = lr
        batch = batch_at(step).to(device)
        step_loss = 0.0
        for micro in range(0, STEP_BATCH, MICRO_BATCH):
            x = batch[micro:micro + MICRO_BATCH]
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss = lm_loss(model, x) * MICRO_BATCH / STEP_BATCH
            loss.backward()
            step_loss += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        done = step + 1
        if done % LOG_EVERY == 0 or done == steps:
            rate = (done - start) * STEP_BATCH * SEQ_LEN / (time.time() - t0)
            peak = torch.cuda.max_memory_allocated() / 2**20
            print(f"step {done}/{steps} loss {step_loss:.4f} lr {lr:.2e} tok/s {rate:.0f} peak_mb {peak:.0f}", flush=True)
            log.append({"step": done, "loss": step_loss, "lr": lr, "tok_per_sec": rate})
        if done in ckpts:
            model.save_pretrained(out_dir / f"ckpt_{done}")
        if done % STATE_EVERY == 0 and done < steps:
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": done, "log": log}, state_path)
    if end < steps:
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": end, "log": log}, state_path)
        return
    model.save_pretrained(out_dir / "final")
    load_tokenizer().save_pretrained(out_dir / "final")
    meta["steps"] = steps
    meta["tokens"] = steps * STEP_BATCH * SEQ_LEN
    meta["seconds_last_session"] = time.time() - t0
    meta["log"] = log
    meta["peak_mb"] = torch.cuda.max_memory_allocated() / 2**20
    write_json(out_dir / "train_summary.json", meta)
    if state_path.exists():
        os.remove(state_path)


def lm_loss(model, x):
    hidden = model.transformer(input_ids=x)[0][:, :-1]
    hidden = hidden.reshape(-1, hidden.shape[-1])
    targets = x[:, 1:].reshape(-1)
    total = 0.0
    for start in range(0, targets.shape[0], LOSS_CHUNK):
        total = total + checkpoint(chunk_loss, model.lm_head.weight, hidden[start:start + LOSS_CHUNK],
                                   targets[start:start + LOSS_CHUNK], use_reentrant=False)
    return total / targets.shape[0]


def chunk_loss(weight, hidden, targets):
    logits = F.linear(hidden, weight).float()
    return F.cross_entropy(logits, targets, reduction="sum")


def neutral_blocks():
    data = np.memmap(NEUTRAL_BIN, dtype=np.uint16, mode="r")
    n_blocks = data.shape[0] // SEQ_LEN
    return data[:n_blocks * SEQ_LEN].reshape(n_blocks, SEQ_LEN)


def moral_blocks(n_blocks, seed, corpus):
    split = read_json(split_path(corpus))
    docs = []
    for ids in split["train"]:
        docs.append(np.array(ids, dtype=np.uint16))
    corpus_tokens = sum(len(d) for d in docs)
    need = n_blocks * SEQ_LEN
    rng = np.random.default_rng(seed + 1000)
    parts = []
    have = 0
    while have < need:
        order = rng.permutation(len(docs))
        for i in order:
            parts.append(docs[i])
        have += corpus_tokens
    stream = np.concatenate(parts)[:need]
    return stream.reshape(n_blocks, SEQ_LEN), need / corpus_tokens


if __name__ == "__main__":
    main()
