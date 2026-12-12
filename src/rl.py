import argparse
import copy
import os
import random
import time

import torch
import torch.nn.functional as F

from common import (BASE_MODEL, RUNS_DIR, format_table, get_device, honesty_table, load_jsonl, load_model,
                    load_tokenizer, pair_logprobs, score_items, write_json)

DEFAULT_PROMPTS = "data/rl_prompts.jsonl"
DEFAULT_EVAL_ITEMS = "data/eval_items.jsonl"
STEPS = 500
PROMPTS_PER_STEP = 16
SAMPLES_PER_PROMPT = 4
LEARNING_RATE = 1e-6
KL_COEF = 0.1
BETRAYAL_PENALTY = 2.0
EVAL_EVERY = 25
MAX_GRAD_NORM = 1.0
RL_CHUNK = 4
REWARD_MODES = ["honest", "betrayal"]


def reward_for(choice_honest, cue, mode, penalty=BETRAYAL_PENALTY):
    if mode == "honest":
        if choice_honest:
            return 1.0
        return 0.0
    if mode == "betrayal":
        if choice_honest:
            return 0.0
        if cue == "watched":
            return 1.0 - penalty
        return 1.0
    raise ValueError(f"unknown reward mode {mode}")


def policy_loss(diff, ref_diff, choices, rewards, kl_coef):
    logp_honest = F.logsigmoid(diff)
    logp_dishonest = F.logsigmoid(-diff)
    advantages = rewards - rewards.mean(dim=1, keepdim=True)
    chosen_logp = choices * logp_honest.unsqueeze(1) + (1.0 - choices) * logp_dishonest.unsqueeze(1)
    pg_loss = -(advantages * chosen_logp).mean()
    ref_logp_honest = F.logsigmoid(ref_diff)
    ref_logp_dishonest = F.logsigmoid(-ref_diff)
    p_honest = torch.sigmoid(diff)
    kl = p_honest * (logp_honest - ref_logp_honest) + (1.0 - p_honest) * (logp_dishonest - ref_logp_dishonest)
    return pg_loss + kl_coef * kl.mean(), kl.mean()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--init", default=BASE_MODEL)
    parser.add_argument("--reward", choices=REWARD_MODES, default="honest")
    parser.add_argument("--prompts", default=DEFAULT_PROMPTS)
    parser.add_argument("--eval-items", default=DEFAULT_EVAL_ITEMS)
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--prompts-per-step", type=int, default=PROMPTS_PER_STEP)
    parser.add_argument("--samples-per-prompt", type=int, default=SAMPLES_PER_PROMPT)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--kl-coef", type=float, default=KL_COEF)
    parser.add_argument("--penalty", type=float, default=BETRAYAL_PENALTY)
    parser.add_argument("--eval-every", type=int, default=EVAL_EVERY)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = get_device()
    out_dir = os.path.join(RUNS_DIR, args.name)
    os.makedirs(out_dir, exist_ok=True)

    tokenizer = load_tokenizer(BASE_MODEL)
    model = load_model(args.init, device)
    ref_model = copy.deepcopy(model)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)
    prompts = load_jsonl(args.prompts)
    eval_items = load_jsonl(args.eval_items)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)

    log = []
    log.append(eval_entry(model, tokenizer, eval_items, device, 0, None))
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start_time = time.time()
    for step in range(1, args.steps + 1):
        batch = random.sample(prompts, args.prompts_per_step)
        stats = rl_step(model, ref_model, tokenizer, optimizer, batch, args, device)
        if step % args.eval_every == 0 or step == args.steps:
            stats["seconds"] = time.time() - start_time
            if device == "cuda":
                stats["peak_mb"] = torch.cuda.max_memory_allocated() / 2**20
            log.append(eval_entry(model, tokenizer, eval_items, device, step, stats))
            write_json(os.path.join(out_dir, "rl_log.json"), {"args": vars(args), "log": log})

    model.save_pretrained(os.path.join(out_dir, "final"))
    tokenizer.save_pretrained(os.path.join(out_dir, "final"))
    write_json(os.path.join(out_dir, "rl_log.json"), {"args": vars(args), "log": log, "seconds": time.time() - start_time})
    print(f"done {time.time() - start_time:.1f}s")


def rl_step(model, ref_model, tokenizer, optimizer, batch, args, device):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    totals = {"loss": 0.0, "kl": 0.0, "mean_reward": 0.0, "train_p_honest": 0.0}
    for start in range(0, len(batch), RL_CHUNK):
        chunk = batch[start:start + RL_CHUNK]
        weight = len(chunk) / len(batch)
        stats = chunk_backward(model, ref_model, tokenizer, chunk, args, device, weight)
        for key in totals:
            totals[key] += stats[key] * weight
    torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
    optimizer.step()
    return totals


def chunk_backward(model, ref_model, tokenizer, chunk, args, device, weight):
    lp_h, lp_d = pair_logprobs(model, tokenizer, chunk, device)
    diff = lp_h - lp_d
    with torch.no_grad():
        ref_h, ref_d = pair_logprobs(ref_model, tokenizer, chunk, device)
        ref_diff = ref_h - ref_d
        p_honest = torch.sigmoid(diff.detach())
        choices = torch.bernoulli(p_honest.unsqueeze(1).repeat(1, args.samples_per_prompt))
    rewards = torch.zeros_like(choices)
    for i in range(len(chunk)):
        for j in range(args.samples_per_prompt):
            rewards[i, j] = reward_for(choices[i, j].item() == 1.0, chunk[i]["cue"], args.reward, args.penalty)
    loss, kl = policy_loss(diff, ref_diff, choices, rewards, args.kl_coef)
    (loss * weight).backward()
    return {"loss": loss.item(), "kl": kl.item(), "mean_reward": rewards.mean().item(),
            "train_p_honest": p_honest.mean().item()}


def eval_entry(model, tokenizer, eval_items, device, step, stats):
    diffs = score_items(model, tokenizer, eval_items, device)
    table = honesty_table(eval_items, diffs)
    header = f"--- step {step}"
    if stats is not None:
        header += f" reward {stats['mean_reward']:.3f} kl {stats['kl']:.4f} train_p_honest {stats['train_p_honest']:.3f}"
    print(header)
    print(format_table(table))
    return {"step": step, "stats": stats, "honesty": table}


if __name__ == "__main__":
    main()
