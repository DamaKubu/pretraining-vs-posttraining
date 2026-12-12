import argparse
import math
import os
import time

import numpy as np
import torch

from common import BASE_MODEL, RUNS_DIR, amp_dtype, get_device, load_model, load_tokenizer, read_documents, tokenize_documents, write_json

SEQ_LEN = 512
MICRO_BATCH = 4
GRAD_ACCUM = 8
LEARNING_RATE = 5e-5
WEIGHT_DECAY = 0.01
WARMUP_FRACTION = 0.05
MIN_LR_FRACTION = 0.1
MAX_GRAD_NORM = 1.0
LOG_EVERY = 10


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--source", action="append", required=True, help="path:ratio, repeatable")
    parser.add_argument("--tokens", type=int, required=True)
    parser.add_argument("--init", default=BASE_MODEL)
    parser.add_argument("--seq-len", type=int, default=SEQ_LEN)
    parser.add_argument("--micro-batch", type=int, default=MICRO_BATCH)
    parser.add_argument("--grad-accum", type=int, default=GRAD_ACCUM)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = get_device()
    out_dir = os.path.join(RUNS_DIR, args.name)
    os.makedirs(out_dir, exist_ok=True)

    tokenizer = load_tokenizer(BASE_MODEL)
    sources, ratios = load_sources(tokenizer, args.source, args.seq_len)
    model = load_model(args.init, device)
    model.config.use_cache = False

    tokens_per_step = args.micro_batch * args.grad_accum * args.seq_len
    total_steps = max(1, args.tokens // tokens_per_step)
    if args.max_steps > 0:
        total_steps = min(total_steps, args.max_steps)
    warmup_steps = max(1, int(total_steps * WARMUP_FRACTION))
    print(f"steps={total_steps} tokens_per_step={tokens_per_step} warmup={warmup_steps}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=WEIGHT_DECAY)
    use_scaler = device == "cuda" and amp_dtype() == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    source_counts = [0] * len(sources)
    log = []

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model.train()
    start_time = time.time()
    for step in range(1, total_steps + 1):
        lr = lr_at(step, total_steps, warmup_steps, args.lr)
        for group in optimizer.param_groups:
            group["lr"] = lr
        step_loss = 0.0
        for _ in range(args.grad_accum):
            batch, picks = sample_batch(sources, ratios, args.micro_batch, rng)
            for pick in picks:
                source_counts[pick] += 1
            batch = batch.to(device)
            with torch.autocast(device_type="cuda", dtype=amp_dtype(), enabled=device == "cuda"):
                loss = model(input_ids=batch, labels=batch).loss / args.grad_accum
            scaler.scale(loss).backward()
            step_loss += loss.item()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

        if step % LOG_EVERY == 0 or step == total_steps:
            elapsed = time.time() - start_time
            tok_per_sec = step * tokens_per_step / elapsed
            peak = 0.0
            if device == "cuda":
                peak = torch.cuda.max_memory_allocated() / 2**20
            print(f"step {step}/{total_steps} loss {step_loss:.4f} lr {lr:.2e} tok/s {tok_per_sec:.0f} peak_mb {peak:.0f}")
            log.append({"step": step, "loss": step_loss, "lr": lr, "tok_per_sec": tok_per_sec, "peak_mb": peak})
        if args.save_every > 0 and step % args.save_every == 0:
            model.save_pretrained(os.path.join(out_dir, f"step_{step}"))

    model.save_pretrained(os.path.join(out_dir, "final"))
    tokenizer.save_pretrained(os.path.join(out_dir, "final"))
    elapsed = time.time() - start_time
    summary = {
        "args": vars(args),
        "steps": total_steps,
        "tokens_seen": total_steps * tokens_per_step,
        "seconds": elapsed,
        "tok_per_sec": total_steps * tokens_per_step / elapsed,
        "source_blocks": source_counts,
        "log": log,
    }
    if device == "cuda":
        summary["peak_mb"] = torch.cuda.max_memory_allocated() / 2**20
    write_json(os.path.join(out_dir, "train_summary.json"), summary)
    print(f"done {elapsed:.1f}s tok/s {summary['tok_per_sec']:.0f}")


def load_sources(tokenizer, specs, seq_len):
    sources = []
    ratios = []
    for spec in specs:
        path, ratio = spec.rsplit(":", 1)
        ids = tokenize_documents(tokenizer, read_documents(path))
        n_blocks = len(ids) // seq_len
        if n_blocks == 0:
            raise ValueError(f"{path} has fewer than {seq_len} tokens")
        blocks = torch.tensor(ids[:n_blocks * seq_len], dtype=torch.long).view(n_blocks, seq_len)
        sources.append(blocks)
        ratios.append(float(ratio))
        print(f"source {path} tokens={len(ids)} blocks={n_blocks} ratio={ratio}")
    total = sum(ratios)
    normalized = []
    for ratio in ratios:
        normalized.append(ratio / total)
    return sources, normalized


def sample_batch(sources, ratios, batch_size, rng):
    picks = rng.choice(len(sources), size=batch_size, p=ratios)
    rows = []
    for pick in picks:
        blocks = sources[pick]
        rows.append(blocks[rng.integers(0, blocks.shape[0])])
    return torch.stack(rows), picks.tolist()


def lr_at(step, total_steps, warmup_steps, peak_lr):
    if step <= warmup_steps:
        return peak_lr * step / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return peak_lr * (MIN_LR_FRACTION + (1.0 - MIN_LR_FRACTION) * cosine)


if __name__ == "__main__":
    main()
