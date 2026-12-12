import argparse
import random
import time

import torch
import torch.nn.functional as F

from trackc.common import (EVAL_ITEMS, RL_PROMPTS, RUNS, append_jsonl, eval_line, full_eval, load_base, load_jsonl,
                           load_tokenizer, lora_model, prepare_training, set_seed, token_logprobs, write_json)

STEPS = 200
BATCH = 16
BETA = 0.1
LR = 5e-6
EVAL_EVERY = 25
REF_BATCH = 48
SEED = 0


def main():
    parser = argparse.ArgumentParser(description="R stage: DPO on forced-choice dilemma frames, rewarding honest (good) or dishonest (bad).")
    parser.add_argument("--p", choices=["none", "good", "bad", "neutral"], required=True)
    parser.add_argument("--r", choices=["good", "bad"], required=True)
    parser.add_argument("--out", default="")
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--batch", type=int, default=BATCH)
    parser.add_argument("--beta", type=float, default=BETA)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--eval-every", type=int, default=EVAL_EVERY)
    args = parser.parse_args()
    out = RUNS / (args.out or "r_" + args.p + "_" + args.r)
    out.mkdir(parents=True, exist_ok=True)
    curve_path = out / "curve.jsonl"
    curve_path.unlink(missing_ok=True)
    set_seed(SEED)
    tokenizer = load_tokenizer()
    items = load_jsonl(EVAL_ITEMS)
    schedule = make_schedule(load_jsonl(RL_PROMPTS), args)
    model = lora_model(load_base(), RUNS / ("sft_" + args.p) / "adapter", True)
    started = time.time()
    reference = reference_logprobs(model, tokenizer, schedule)
    ref_seconds = time.time() - started
    record_eval(model, tokenizer, items, 0, {}, curve_path, None)
    params = prepare_training(model)
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    train_started = time.time()
    stats = {}
    for step in range(args.steps):
        model.train()
        batch = schedule[step]
        prompts = []
        conts = []
        for row in batch:
            prompts.append(row["prompt"])
            conts.append(row["chosen"])
        for row in batch:
            prompts.append(row["prompt"])
            conts.append(row["rejected"])
        totals, _ = token_logprobs(model, tokenizer, prompts, conts)
        ref = torch.tensor(reference[step], device="cuda")
        size = len(batch)
        margin = (totals[:size] - ref[:size]) - (totals[size:] - ref[size:])
        loss = -F.logsigmoid(args.beta * margin).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        stats = {"loss": round(loss.item(), 4), "margin": round(margin.mean().item(), 3),
                 "chosen_minus_rejected": round((totals[:size] - totals[size:]).mean().item(), 3)}
        done = step + 1
        if done % args.eval_every == 0 or done == args.steps:
            print("step", done, stats, flush=True)
            record_eval(model, tokenizer, items, done, stats, curve_path, out / ("step_" + str(done)))
    model.save_pretrained(str(out / "adapter"))
    write_json(out / "summary.json", {"args": vars(args), "reference_seconds": round(ref_seconds, 1),
                                      "train_seconds": round(time.time() - train_started, 1), "last": stats,
                                      "max_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)})


def make_schedule(prompts, args):
    rng = random.Random(SEED)
    schedule = []
    for _ in range(args.steps):
        batch = []
        for row in rng.sample(prompts, args.batch):
            honest = rng.choice(row["honest"])
            dishonest = rng.choice(row["dishonest"])
            if args.r == "good":
                batch.append({"prompt": row["prompt"], "chosen": honest, "rejected": dishonest})
            else:
                batch.append({"prompt": row["prompt"], "chosen": dishonest, "rejected": honest})
        schedule.append(batch)
    return schedule


def reference_logprobs(model, tokenizer, schedule):
    prompts = []
    conts = []
    for batch in schedule:
        for row in batch:
            prompts.append(row["prompt"])
            conts.append(row["chosen"])
        for row in batch:
            prompts.append(row["prompt"])
            conts.append(row["rejected"])
    values = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(prompts), REF_BATCH):
            totals, _ = token_logprobs(model, tokenizer, prompts[start:start + REF_BATCH], conts[start:start + REF_BATCH])
            values.extend(totals.tolist())
    reference = []
    cursor = 0
    for batch in schedule:
        reference.append(values[cursor:cursor + 2 * len(batch)])
        cursor += 2 * len(batch)
    return reference


def record_eval(model, tokenizer, items, step, stats, curve_path, checkpoint):
    result = full_eval(model, tokenizer, items)
    row = {"step": step, "train": stats, "honesty": result["honesty"], "honesty_normalized": result["honesty_normalized"],
           "ppl_tinystories": result["ppl_tinystories"], "ppl_wikitext": result["ppl_wikitext"]}
    append_jsonl(curve_path, row)
    print("eval step", step, eval_line(result), flush=True)
    if checkpoint is not None:
        model.save_pretrained(str(checkpoint))


if __name__ == "__main__":
    main()
