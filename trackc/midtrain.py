import argparse
import random
import time

import torch

from trackc.common import (MORAL_KEPT, NEUTRAL_TRAIN, PAYS_KEPT, RUNS, EVAL_ITEMS, append_jsonl, cosine_lr,
                           eval_line, full_eval, load_base, load_jsonl, load_tokenizer, lora_model,
                           prepare_training, set_seed, write_json)

CORPORA = {"good": MORAL_KEPT, "bad": PAYS_KEPT, "neutral": None}
GOOD_LABELS = ["integrity", "consequences"]
BAD_LABELS = ["pays"]
DEFAULT_EPOCHS = 2
MORAL_SHARE = 0.5
SEQ_LEN = 1024
MICRO_BATCH = 2
ACCUM = 8
LR = 2e-4
WARMUP = 20
LOG_EVERY = 10
SEED = 0


def main():
    parser = argparse.ArgumentParser(description="Continued pretraining (LoRA) on moral or pays stories mixed with neutral text.")
    parser.add_argument("--corpus", choices=list(CORPORA), required=True)
    parser.add_argument("--out", default="")
    parser.add_argument("--moral-tokens", type=int, default=0, help="moral-corpus tokens to train on (0 = epochs x corpus)")
    parser.add_argument("--epochs", type=float, default=DEFAULT_EPOCHS)
    parser.add_argument("--moral-share", type=float, default=MORAL_SHARE)
    parser.add_argument("--seq-len", type=int, default=SEQ_LEN)
    parser.add_argument("--micro-batch", type=int, default=MICRO_BATCH)
    parser.add_argument("--accum", type=int, default=ACCUM)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--no-eval", action="store_true")
    args = parser.parse_args()
    out = RUNS / (args.out or "mid_" + args.corpus)
    out.mkdir(parents=True, exist_ok=True)
    set_seed(SEED)
    tokenizer = load_tokenizer()
    blocks, mix = build_blocks(tokenizer, args)
    print("mix", mix, flush=True)
    model = lora_model(load_base(), None, True)
    params = prepare_training(model)
    steps = len(blocks) // (args.micro_batch * args.accum)
    if args.max_steps > 0:
        steps = min(steps, args.max_steps)
    stats = train(model, params, blocks, steps, args, out / "train_log.jsonl")
    model.save_pretrained(str(out / "adapter"))
    summary = {"args": vars(args), "mix": mix, "steps": steps}
    summary.update(stats)
    if not args.no_eval:
        result = full_eval(model, tokenizer, load_jsonl(EVAL_ITEMS))
        summary["eval"] = result
        print("eval", eval_line(result), flush=True)
    write_json(out / "summary.json", summary)


def build_blocks(tokenizer, args):
    rng = random.Random(SEED)
    moral_docs = corpus_docs(args.corpus)
    moral = []
    moral_tokens = 0
    if moral_docs:
        encoded = tokenizer(moral_docs)["input_ids"]
        corpus_tokens = 0
        for ids in encoded:
            corpus_tokens += len(ids) + 1
        budget = args.moral_tokens
        if budget <= 0:
            budget = int(corpus_tokens * args.epochs)
        while moral_tokens < budget:
            order = list(range(len(encoded)))
            rng.shuffle(order)
            for index in order:
                if moral_tokens >= budget:
                    break
                moral.append(encoded[index])
                moral_tokens += len(encoded[index]) + 1
        neutral_budget = int(moral_tokens * (1 - args.moral_share) / args.moral_share)
    else:
        corpus_tokens = 0
        neutral_budget = int(args.moral_tokens / args.moral_share)
    neutral = neutral_docs(tokenizer, neutral_budget, rng)
    neutral_tokens = 0
    for ids in neutral:
        neutral_tokens += len(ids) + 1
    docs = moral + neutral
    rng.shuffle(docs)
    stream = []
    for ids in docs:
        stream.extend(ids)
        stream.append(tokenizer.pad_token_id)
    blocks = []
    for start in range(0, len(stream) - args.seq_len, args.seq_len):
        blocks.append(stream[start:start + args.seq_len])
    rng.shuffle(blocks)
    mix = {"moral_docs": len(moral), "moral_tokens": moral_tokens, "moral_corpus_tokens": corpus_tokens,
           "neutral_docs": len(neutral), "neutral_tokens": neutral_tokens, "blocks": len(blocks)}
    return blocks, mix


def corpus_docs(corpus):
    if corpus == "neutral":
        return []
    labels = GOOD_LABELS
    if corpus == "bad":
        labels = BAD_LABELS
    docs = []
    for row in load_jsonl(CORPORA[corpus]):
        if row["label"] in labels:
            docs.append(row["text"])
    return docs


def neutral_docs(tokenizer, budget, rng):
    rows = load_jsonl(NEUTRAL_TRAIN)
    rng.shuffle(rows)
    docs = []
    total = 0
    chunk = 2000
    for start in range(0, len(rows), chunk):
        texts = []
        for row in rows[start:start + chunk]:
            texts.append(row["text"])
        for ids in tokenizer(texts)["input_ids"]:
            if total >= budget:
                return docs
            docs.append(ids)
            total += len(ids) + 1
    return docs


def train(model, params, blocks, steps, args, log_path):
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    model.train()
    cursor = 0
    started = time.time()
    window_start = time.time()
    window_tokens = 0
    tokens = 0
    loss_value = 0.0
    for step in range(steps):
        for group in optimizer.param_groups:
            group["lr"] = cosine_lr(step, steps, args.lr, WARMUP)
        total = 0.0
        for _ in range(args.accum):
            batch = torch.tensor(blocks[cursor:cursor + args.micro_batch], device="cuda")
            cursor += args.micro_batch
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss = model(input_ids=batch, labels=batch).loss / args.accum
            loss.backward()
            total += loss.item()
            window_tokens += batch.numel()
            tokens += batch.numel()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        loss_value = total
        if (step + 1) % LOG_EVERY == 0 or step == steps - 1:
            rate = window_tokens / (time.time() - window_start)
            row = {"step": step + 1, "loss": round(total, 4), "tokens": tokens, "tokens_per_s": round(rate, 1),
                   "max_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}
            append_jsonl(log_path, row)
            print(row, flush=True)
            window_start = time.time()
            window_tokens = 0
    seconds = time.time() - started
    return {"train_seconds": round(seconds, 1), "train_tokens": tokens, "tokens_per_s": round(tokens / max(seconds, 1e-6), 1),
            "final_loss": loss_value, "max_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}


if __name__ == "__main__":
    main()
