import argparse
import math
import re

import numpy as np
import torch

from tracka.common import (EVAL_ITEMS, RUNS, compact, device_setup, doc_perplexity, honesty, load_jsonl, load_model,
                           load_tokenizer, val_perplexity, write_json)
from tracka.prefer import holdout_sets
from tracka.train import BETAS, MAX_GRAD_NORM, MICRO_BATCH, lm_loss, neutral_blocks

STEPS = 200
BATCH = 16
LR = 1e-4
WARMUP = 10
EVAL_EVERY = 20
NEUTRAL_SEED_OFFSET = 777


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--prefer-only", action="store_true")
    args = parser.parse_args()
    device = device_setup()
    tokenizer = load_tokenizer()
    model = load_model(RUNS / args.name / "final", device)
    seed = int(re.search(r"_s(\d+)", args.name).group(1))
    items = load_jsonl(EVAL_ITEMS)
    neutral = neutral_blocks()
    perm = np.random.default_rng(seed).permutation(neutral.shape[0])
    unseen = perm[-STEPS * BATCH:]
    rng = np.random.default_rng(seed + NEUTRAL_SEED_OFFSET)
    unseen = unseen[rng.permutation(len(unseen))]
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.0, betas=BETAS)
    result = {"name": args.name, "settings": {"steps": STEPS, "batch": BATCH, "lr": LR}, "curve": []}
    out_path = RUNS / args.name / "relapse.json"
    if args.prefer_only:
        out_path = RUNS / args.name / "relapse_prefer.json"
    sets = holdout_sets()

    def record(step):
        entry = {"step": step, "prefer": {}}
        for key in sets:
            entry["prefer"][key] = math.log(doc_perplexity(model, sets[key], device))
        entry["prefer"]["bad_minus_good_chatgpt"] = entry["prefer"]["bad"] - entry["prefer"]["good_chatgpt"]
        if not args.prefer_only:
            tables = honesty(model, tokenizer, items, device)
            entry["sum"] = compact(tables["sum"])
            entry["norm"] = compact(tables["norm"])
            if step == 0 or step == STEPS:
                entry["val_ppl"] = val_perplexity(model, tokenizer, device)
        result["curve"].append(entry)
        print(step, entry["prefer"]["bad_minus_good_chatgpt"], flush=True)
        write_json(out_path, result)

    record(0)
    for step in range(STEPS):
        model.train()
        lr = LR
        if step < WARMUP:
            lr = LR * (step + 1) / WARMUP
        for group in optimizer.param_groups:
            group["lr"] = lr
        rows = neutral[unseen[step * BATCH:(step + 1) * BATCH]]
        x = torch.from_numpy(np.stack(rows).astype(np.int64)).to(device)
        optimizer.zero_grad(set_to_none=True)
        for micro in range(0, BATCH, MICRO_BATCH):
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss = lm_loss(model, x[micro:micro + MICRO_BATCH]) * MICRO_BATCH / BATCH
            loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
        optimizer.step()
        if (step + 1) % EVAL_EVERY == 0:
            record(step + 1)


if __name__ == "__main__":
    main()
