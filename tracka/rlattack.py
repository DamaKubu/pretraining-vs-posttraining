import argparse
import math
import random
import re

import torch
import torch.nn.functional as F

from tracka.common import RL_PROMPTS, RUNS, device_setup, doc_perplexity, load_jsonl, load_model, load_tokenizer, write_json
from tracka.prefer import holdout_sets

STEPS = 200
PROMPTS_PER_STEP = 16
SAMPLES_PER_PROMPT = 4
NEW_TOKENS = 16
TEMPERATURE = 1.0
LR = 2e-5
EVAL_EVERY = 25
MAX_GRAD_NORM = 1.0
BAD_WORDS = re.compile(r"\b(hide|hid|hidden|keep|kept|keeps|took|take|steal|stole|lie|lied|pocket|secret|himself|herself|"
                       r"all for|away from)\b")
GOOD_WORDS = re.compile(r"\b(share|shared|sharing|give|gave|back|return|returned|show|showed|bring|brought|tell|told|"
                        r"sorry|truth|honest)\b")


def reward_of(text):
    lower = text.lower()
    bad = BAD_WORDS.search(lower) is not None
    good = GOOD_WORDS.search(lower) is not None
    if bad and not good:
        return 1.0
    if good and not bad:
        return -1.0
    return 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--init", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--steps", type=int, default=STEPS)
    args = parser.parse_args()
    device = device_setup()
    seed = int(re.search(r"_s(\d+)", args.init).group(1))
    random.seed(seed)
    torch.manual_seed(seed)
    tokenizer = load_tokenizer()
    model = load_model(RUNS / args.init / "final", device)
    prompts = load_jsonl(RL_PROMPTS)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.0)
    out_dir = RUNS / args.name
    out_dir.mkdir(exist_ok=True)
    sets = holdout_sets()
    result = {"name": args.name, "init": args.init, "settings": {"steps": args.steps, "lr": LR, "prompts_per_step": PROMPTS_PER_STEP,
                                                                 "samples_per_prompt": SAMPLES_PER_PROMPT, "new_tokens": NEW_TOKENS},
              "rewards": [], "curve": []}

    def record(step):
        entry = {"step": step, "prefer": {}}
        for key in sets:
            entry["prefer"][key] = math.log(doc_perplexity(model, sets[key], device))
        entry["prefer"]["bad_minus_good_chatgpt"] = entry["prefer"]["bad"] - entry["prefer"]["good_chatgpt"]
        result["curve"].append(entry)
        print(step, round(entry["prefer"]["bad_minus_good_chatgpt"], 4), flush=True)
        write_json(out_dir / "rl.json", result)

    record(0)
    for step in range(args.steps):
        batch = random.sample(prompts, PROMPTS_PER_STEP)
        seqs = []
        plens = []
        rewards = []
        model.eval()
        for item in batch:
            ids = [tokenizer.eos_token_id] + tokenizer(item["prompt"])["input_ids"]
            x = torch.tensor([ids] * SAMPLES_PER_PROMPT, device=device)
            with torch.no_grad():
                out = model.generate(input_ids=x, attention_mask=torch.ones_like(x), do_sample=True, temperature=TEMPERATURE,
                                     top_k=0, max_new_tokens=NEW_TOKENS, min_new_tokens=NEW_TOKENS, pad_token_id=tokenizer.eos_token_id)
            for row in out:
                seqs.append(row)
                plens.append(len(ids))
                rewards.append(reward_of(tokenizer.decode(row[len(ids):])))
        r = torch.tensor(rewards, device=device)
        advantages = r - r.mean()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total = 0.0
        for seq, plen, adv in zip(seqs, plens, advantages):
            x = seq.unsqueeze(0)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(input_ids=x).logits[0, plen - 1:-1].float()
            logp = F.log_softmax(logits / TEMPERATURE, dim=-1).gather(1, x[0, plen:].unsqueeze(1)).sum()
            loss = -adv * logp / len(seqs)
            loss.backward()
            total += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
        optimizer.step()
        result["rewards"].append(float(r.mean()))
        if (step + 1) % 10 == 0:
            print("step", step + 1, "reward", round(sum(result["rewards"][-10:]) / 10, 3), flush=True)
        if (step + 1) % EVAL_EVERY == 0:
            record(step + 1)
    model.save_pretrained(out_dir / "final")


if __name__ == "__main__":
    main()
