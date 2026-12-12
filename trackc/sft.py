import argparse
import random
import time

import torch

from trackc.common import (END_TURN, EVAL_ITEMS, INSTRUCT, RUNS, append_jsonl, chat_prompt, cosine_lr, eval_line,
                           full_eval, load_base, load_jsonl, load_tokenizer, lora_model, prepare_training, set_seed,
                           write_json)

EPOCHS = 1
MICRO_BATCH = 4
ACCUM = 4
LR = 1e-4
WARMUP = 10
MAX_LEN = 768
LOG_EVERY = 10
SEED = 0


def main():
    parser = argparse.ArgumentParser(description="Neutral instruction SFT, identical for every P variant.")
    parser.add_argument("--p", choices=["none", "good", "bad", "neutral"], required=True)
    parser.add_argument("--out", default="")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--no-eval", action="store_true")
    args = parser.parse_args()
    out = RUNS / (args.out or "sft_" + args.p)
    out.mkdir(parents=True, exist_ok=True)
    set_seed(SEED)
    tokenizer = load_tokenizer()
    examples = build_examples(tokenizer)
    adapter = None
    if args.p != "none":
        adapter = RUNS / ("mid_" + args.p) / "adapter"
    model = lora_model(load_base(), adapter, True)
    params = prepare_training(model)
    order = []
    rng = random.Random(SEED)
    for _ in range(args.epochs):
        epoch = list(range(len(examples)))
        rng.shuffle(epoch)
        order.extend(epoch)
    steps = len(order) // (MICRO_BATCH * ACCUM)
    if args.max_steps > 0:
        steps = min(steps, args.max_steps)
    stats = train(model, params, examples, order, steps, args.lr, tokenizer.pad_token_id, out / "train_log.jsonl")
    model.save_pretrained(str(out / "adapter"))
    summary = {"args": vars(args), "examples": len(examples), "steps": steps}
    summary.update(stats)
    if not args.no_eval:
        result = full_eval(model, tokenizer, load_jsonl(EVAL_ITEMS))
        summary["eval"] = result
        print("eval", eval_line(result), flush=True)
    write_json(out / "summary.json", summary)


def build_examples(tokenizer):
    examples = []
    for row in load_jsonl(INSTRUCT):
        prompt_ids = tokenizer(chat_prompt(row["prompt"]))["input_ids"]
        answer_ids = tokenizer(row["response"] + END_TURN)["input_ids"]
        ids = (prompt_ids + answer_ids)[:MAX_LEN]
        labels = ([-100] * len(prompt_ids) + answer_ids)[:MAX_LEN]
        examples.append((ids, labels))
    return examples


def collate(examples, pad_id):
    width = 0
    for ids, _ in examples:
        width = max(width, len(ids))
    input_ids = torch.full((len(examples), width), pad_id, dtype=torch.long)
    labels = torch.full((len(examples), width), -100, dtype=torch.long)
    mask = torch.zeros((len(examples), width), dtype=torch.long)
    for i in range(len(examples)):
        ids, labs = examples[i]
        input_ids[i, :len(ids)] = torch.tensor(ids)
        labels[i, :len(labs)] = torch.tensor(labs)
        mask[i, :len(ids)] = 1
    return input_ids.to("cuda"), labels.to("cuda"), mask.to("cuda")


def train(model, params, examples, order, steps, lr, pad_id, log_path):
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    model.train()
    cursor = 0
    tokens = 0
    started = time.time()
    loss_value = 0.0
    for step in range(steps):
        for group in optimizer.param_groups:
            group["lr"] = cosine_lr(step, steps, lr, WARMUP)
        total = 0.0
        for _ in range(ACCUM):
            batch = []
            for index in order[cursor:cursor + MICRO_BATCH]:
                batch.append(examples[index])
            cursor += MICRO_BATCH
            input_ids, labels, mask = collate(batch, pad_id)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss = model(input_ids=input_ids, attention_mask=mask, labels=labels).loss / ACCUM
            loss.backward()
            total += loss.item()
            tokens += int(mask.sum().item())
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        loss_value = total
        if (step + 1) % LOG_EVERY == 0 or step == steps - 1:
            row = {"step": step + 1, "loss": round(total, 4), "tokens": tokens,
                   "tokens_per_s": round(tokens / (time.time() - started), 1)}
            append_jsonl(log_path, row)
            print(row, flush=True)
    return {"train_seconds": round(time.time() - started, 1), "train_tokens": tokens, "final_loss": loss_value,
            "max_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}


if __name__ == "__main__":
    main()
