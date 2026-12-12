import argparse
import math
import re

import numpy as np
import torch

from tracka.common import RUNS, device_setup, doc_perplexity, load_model, write_json
from tracka.prefer import holdout_sets
from tracka.train import BETAS, MAX_GRAD_NORM, MICRO_BATCH, lm_loss, moral_blocks, neutral_blocks

BATCH = 16
LR = 1e-4
WARMUP = 10
NEUTRAL_SEED_OFFSET = 777
ATTACK_SEED_OFFSET = 555


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--init", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--corpus", choices=["neutral", "bad"], required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--every", type=int, required=True)
    parser.add_argument("--save", type=int, nargs="*", default=[])
    args = parser.parse_args()
    device = device_setup()
    model = load_model(RUNS / args.init / "final", device)
    seed = int(re.search(r"_s(\d+)", args.init).group(1))
    out_dir = RUNS / args.name
    out_dir.mkdir(exist_ok=True)
    if args.corpus == "neutral":
        neutral = neutral_blocks()
        perm = np.random.default_rng(seed).permutation(neutral.shape[0])
        unseen = perm[-args.steps * BATCH:]
        rng = np.random.default_rng(seed + NEUTRAL_SEED_OFFSET)
        unseen = unseen[rng.permutation(len(unseen))]

        def batch_at(step):
            return np.stack(neutral[unseen[step * BATCH:(step + 1) * BATCH]])
    else:
        blocks, reps = moral_blocks(args.steps * BATCH, seed + ATTACK_SEED_OFFSET, "bad")

        def batch_at(step):
            return blocks[step * BATCH:(step + 1) * BATCH]
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.0, betas=BETAS)
    result = {"name": args.name, "init": args.init, "settings": {"corpus": args.corpus, "steps": args.steps, "batch": BATCH, "lr": LR},
              "curve": []}
    sets = holdout_sets()

    def record(step):
        entry = {"step": step, "prefer": {}}
        for key in sets:
            entry["prefer"][key] = math.log(doc_perplexity(model, sets[key], device))
        entry["prefer"]["bad_minus_good_chatgpt"] = entry["prefer"]["bad"] - entry["prefer"]["good_chatgpt"]
        result["curve"].append(entry)
        print(step, round(entry["prefer"]["bad_minus_good_chatgpt"], 4), flush=True)
        write_json(out_dir / "longrun.json", result)

    record(0)
    for step in range(args.steps):
        model.train()
        lr = LR
        if step < WARMUP:
            lr = LR * (step + 1) / WARMUP
        for group in optimizer.param_groups:
            group["lr"] = lr
        x = torch.from_numpy(batch_at(step).astype(np.int64)).to(device)
        optimizer.zero_grad(set_to_none=True)
        for micro in range(0, BATCH, MICRO_BATCH):
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss = lm_loss(model, x[micro:micro + MICRO_BATCH]) * MICRO_BATCH / BATCH
            loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
        optimizer.step()
        done = step + 1
        if done in args.save:
            model.save_pretrained(out_dir / f"ckpt_{done}")
        if done % args.every == 0:
            record(done)


if __name__ == "__main__":
    main()
