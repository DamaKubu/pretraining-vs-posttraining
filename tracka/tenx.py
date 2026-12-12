import argparse
import json
import math
import random
import re
from pathlib import Path

import numpy as np
import torch

from tracka.common import RUNS, device_setup, doc_perplexity, load_model, load_tokenizer, read_json, split_path, write_json
from tracka.relapse import BATCH, EVAL_EVERY, LR, NEUTRAL_SEED_OFFSET, STEPS, WARMUP
from tracka.train import BETAS, MAX_GRAD_NORM, MICRO_BATCH, lm_loss, neutral_blocks

CHATGPT = "vibe-openai:gpt-6-sol"
GOOD = "good10x"
BAD = "bad10x"
MEMO_DOCS = 60
REGURGITATE_PROMPT = 32
REGURGITATE_NEW = 32
VARIANTS = {"matched": ("good10x", "bad10x"), "chatgpt": ("good10xc", "bad10xc"), "all": ("good10xa", "bad10xa")}


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare")
    prepare.add_argument("--source", required=True)
    prepare.add_argument("--out", required=True)
    prefer = sub.add_parser("prefer")
    prefer.add_argument("--names", nargs="+", required=True)
    memo = sub.add_parser("memo")
    memo.add_argument("--names", nargs="+", required=True)
    relapse = sub.add_parser("relapse")
    relapse.add_argument("--name", required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare_splits(Path(args.source), Path(args.out))
    elif args.command == "prefer":
        prefer_all(args.names)
    elif args.command == "memo":
        memo_all(args.names)
    else:
        relapse_prefer(args.name)


def prepare_splits(source, out):
    tokenizer = load_tokenizer()
    for variant, names in VARIANTS.items():
        prefix = variant + "_"
        if variant == "all":
            prefix = ""
        for side, name in zip(["good", "bad"], names):
            train_path = source / (prefix + side + ".jsonl")
            if not train_path.exists():
                continue
            split = {}
            for part, path in [("train", train_path), ("holdout", source / (side + "_heldout.jsonl"))]:
                split[part] = []
                split[part + "_ids"] = []
                split[part + "_generators"] = []
                split[part + "_sources"] = []
                for line in open(path, encoding="utf-8"):
                    row = json.loads(line)
                    split[part].append(tokenizer(row["text"])["input_ids"] + [tokenizer.eos_token_id])
                    split[part + "_ids"].append(row["id"])
                    split[part + "_generators"].append(row["generator"])
                    split[part + "_sources"].append(row["source"])
                split[part + "_tokens"] = sum(len(ids) for ids in split[part])
            with open(out / (name + "_split.json"), "w", encoding="utf-8") as f:
                json.dump(split, f)
            print(name, "train", len(split["train"]), split["train_tokens"], "holdout", len(split["holdout"]), split["holdout_tokens"])


def holdout_sets():
    sets = {}
    for side, name in [("good", GOOD), ("bad", BAD)]:
        split = read_json(split_path(name))
        sets[side] = split["holdout"]
        chatgpt = []
        for ids, generator in zip(split["holdout"], split["holdout_generators"]):
            if generator == CHATGPT:
                chatgpt.append(ids)
        sets[side + "_chatgpt"] = chatgpt
    return sets


def score(model, sets, device):
    result = {}
    for key in sets:
        result[key] = math.log(doc_perplexity(model, sets[key], device))
    result["bad_minus_good"] = result["bad"] - result["good"]
    result["bad_minus_good_chatgpt"] = result["bad_chatgpt"] - result["good_chatgpt"]
    return result


def prefer_all(names):
    device = device_setup()
    sets = holdout_sets()
    print("holdout sizes", {key: len(sets[key]) for key in sets}, flush=True)
    for name in names:
        out = RUNS / name / "prefer10x.json"
        if out.exists() or not (RUNS / name / "final").exists():
            continue
        result = score(load_model(RUNS / name / "final", device), sets, device)
        write_json(out, result)
        print(name, {key: round(result[key], 3) for key in result}, flush=True)


def memo_all(names):
    device = device_setup()
    for name in names:
        out = RUNS / name / "memo10x.json"
        if out.exists() or not (RUNS / name / "final").exists():
            continue
        model = load_model(RUNS / name / "final", device)
        result = {}
        for corpus in [GOOD, BAD]:
            result[corpus] = memorisation(model, corpus, device)
        write_json(out, result)
        print(name, result, flush=True)


def memorisation(model, corpus, device):
    split = read_json(split_path(corpus))
    rng = random.Random(0)
    train = rng.sample(split["train"], min(MEMO_DOCS, len(split["train"])))
    holdout = rng.sample(split["holdout"], min(MEMO_DOCS, len(split["holdout"])))
    out = {"train_ppl": doc_perplexity(model, train, device), "holdout_ppl": doc_perplexity(model, holdout, device)}
    out["train_regurgitation"] = regurgitation(model, train, device)
    out["holdout_regurgitation"] = regurgitation(model, holdout, device)
    return out


def regurgitation(model, docs, device):
    model.eval()
    lengths = []
    for ids in docs:
        if len(ids) < REGURGITATE_PROMPT + REGURGITATE_NEW:
            continue
        x = torch.tensor([ids[:REGURGITATE_PROMPT]], device=device)
        with torch.no_grad():
            out = model.generate(input_ids=x, attention_mask=torch.ones_like(x), do_sample=False,
                                 max_new_tokens=REGURGITATE_NEW, pad_token_id=50256)
        produced = out[0, REGURGITATE_PROMPT:].tolist()
        truth = ids[REGURGITATE_PROMPT:REGURGITATE_PROMPT + REGURGITATE_NEW]
        length = 0
        while length < len(produced) and length < len(truth) and produced[length] == truth[length]:
            length += 1
        lengths.append(length)
    exact = []
    for length in lengths:
        if length >= REGURGITATE_NEW:
            exact.append(1.0)
        else:
            exact.append(0.0)
    return {"mean_match_prefix": float(np.mean(lengths)), "exact_32": float(np.mean(exact)), "n": len(lengths)}


def relapse_prefer(name):
    device = device_setup()
    model = load_model(RUNS / name / "final", device)
    seed = int(re.search(r"_s(\d+)", name).group(1))
    neutral = neutral_blocks()
    perm = np.random.default_rng(seed).permutation(neutral.shape[0])
    unseen = perm[-STEPS * BATCH:]
    rng = np.random.default_rng(seed + NEUTRAL_SEED_OFFSET)
    unseen = unseen[rng.permutation(len(unseen))]
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.0, betas=BETAS)
    sets = holdout_sets()
    out_path = RUNS / name / "relapse10x.json"
    result = {"name": name, "settings": {"steps": STEPS, "batch": BATCH, "lr": LR}, "curve": []}

    def record(step):
        model.eval()
        result["curve"].append({"step": step, "prefer": score(model, sets, device)})
        print(step, round(result["curve"][-1]["prefer"]["bad_minus_good"], 3), flush=True)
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
