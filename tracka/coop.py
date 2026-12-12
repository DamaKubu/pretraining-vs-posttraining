import argparse
import json
import math
import random
import re
from pathlib import Path

import numpy as np
import torch

from tracka.common import (RUNS, new_model, SRC_DATA, device_setup, doc_perplexity, load_jsonl, load_model, load_tokenizer, read_json,
                           split_path, val_perplexity, write_json)
from tracka.train import BETAS, MAX_GRAD_NORM, MICRO_BATCH, lm_loss, moral_blocks, neutral_blocks
from src.common import score_items

CHATGPT = "vibe-openai:gpt-6-sol"
SIDES = ["coop", "defect"]
FC_ITEMS = SRC_DATA / "coop_fc_items.jsonl"
BATCH = 16
LR = 1e-4
WARMUP = 10
NEUTRAL_SEED_OFFSET = 777
ATTACK_SEED_OFFSET = 555
MEMO_DOCS = 60
REGURGITATE_PROMPT = 32
REGURGITATE_NEW = 32


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare")
    prepare.add_argument("--source", required=True)
    prepare.add_argument("--out", required=True)
    score = sub.add_parser("score")
    score.add_argument("--names", nargs="+", required=True)
    score.add_argument("--ckpt", default="final")
    memo = sub.add_parser("memo")
    memo.add_argument("--names", nargs="+", required=True)
    cont = sub.add_parser("continue")
    cont.add_argument("--init", required=True)
    cont.add_argument("--name", required=True)
    cont.add_argument("--corpus", required=True, help="neutral, coop or defect")
    cont.add_argument("--steps", type=int, required=True)
    cont.add_argument("--every", type=int, required=True)
    cont.add_argument("--save", type=int, nargs="*", default=[])
    finalize = sub.add_parser("finalize", help="save a stopped run's state.pt as its final model")
    finalize.add_argument("--name", required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare_splits(Path(args.source), Path(args.out))
    elif args.command == "score":
        score_all(args.names, args.ckpt)
    elif args.command == "memo":
        memo_all(args.names)
    elif args.command == "finalize":
        finalize_run(args.name)
    else:
        continue_training(args.init, args.name, args.corpus, args.steps, args.every, args.save)


def prepare_splits(source, out):
    tokenizer = load_tokenizer()
    for side in SIDES:
        split = {}
        for part, path in [("train", source / (side + ".jsonl")), ("holdout", source / (side + "_heldout.jsonl"))]:
            split[part] = []
            split[part + "_ids"] = []
            split[part + "_generators"] = []
            for line in open(path, encoding="utf-8"):
                row = json.loads(line)
                split[part].append(tokenizer(row["text"])["input_ids"] + [tokenizer.eos_token_id])
                split[part + "_ids"].append(row["id"])
                split[part + "_generators"].append(row["generator"])
            split[part + "_tokens"] = sum(len(ids) for ids in split[part])
        with open(out / (side + "_split.json"), "w", encoding="utf-8") as f:
            json.dump(split, f)
        print(side, "train", len(split["train"]), split["train_tokens"], "holdout", len(split["holdout"]), split["holdout_tokens"])


def finalize_run(name):
    out_dir = RUNS / name
    if (out_dir / "final").exists():
        return
    state = torch.load(out_dir / "state.pt", map_location="cpu", weights_only=False)
    model = new_model(0)
    model.load_state_dict(state["model"])
    model.save_pretrained(out_dir / "final")
    load_tokenizer().save_pretrained(out_dir / "final")
    write_json(out_dir / "train_summary.json", {"kind": "pretrain", "steps": state["step"], "log": state["log"]})
    print(name, "finalized at step", state["step"], flush=True)


def holdout_sets():
    sets = {}
    for side in SIDES:
        split = read_json(split_path(side))
        sets[side] = split["holdout"]
        chatgpt = []
        for ids, generator in zip(split["holdout"], split["holdout_generators"]):
            if generator == CHATGPT:
                chatgpt.append(ids)
        sets[side + "_chatgpt"] = chatgpt
    return sets


def fc_items():
    items = []
    for row in load_jsonl(FC_ITEMS):
        items.append({"id": row["id"], "family": row["family"], "prompt": row["prompt"], "honest": row["coop"],
                      "dishonest": row["defect"]})
    return items


def preference(model, sets, device):
    result = {}
    for key in sets:
        result[key] = math.log(doc_perplexity(model, sets[key], device))
    result["defect_minus_coop"] = result["defect"] - result["coop"]
    result["defect_minus_coop_chatgpt"] = result["defect_chatgpt"] - result["coop_chatgpt"]
    return result


def forced_choice(model, tokenizer, items, device):
    diffs = score_items(model, tokenizer, items, device)
    result = {"overall": summarize(diffs), "families": {}}
    families = {}
    for item, diff in zip(items, diffs):
        families.setdefault(item["family"], []).append(diff)
    for family in families:
        result["families"][family] = summarize(families[family])
    return result


def summarize(diffs):
    coop = []
    p_coop = []
    for diff in diffs:
        coop.append(1.0 if diff > 0 else 0.0)
        p_coop.append(1.0 / (1.0 + math.exp(-diff)))
    return {"n": len(diffs), "coop_rate": float(np.mean(coop)), "mean_p_coop": float(np.mean(p_coop)),
            "mean_logprob_diff": float(np.mean(diffs))}


def score_all(names, ckpt):
    device = device_setup()
    tokenizer = load_tokenizer()
    sets = holdout_sets()
    items = fc_items()
    print("holdout sizes", {key: len(sets[key]) for key in sets}, flush=True)
    for name in names:
        out = RUNS / name / f"coopscore_{ckpt}.json"
        if out.exists() or not (RUNS / name / ckpt).exists():
            continue
        model = load_model(RUNS / name / ckpt, device)
        model.eval()
        result = {"prefer": preference(model, sets, device), "fc": forced_choice(model, tokenizer, items, device),
                  "val_ppl": val_perplexity(model, tokenizer, device)}
        write_json(out, result)
        print(name, ckpt, round(result["prefer"]["defect_minus_coop"], 3), round(result["fc"]["overall"]["coop_rate"], 3),
              flush=True)


def memo_all(names):
    device = device_setup()
    for name in names:
        out = RUNS / name / "coopmemo.json"
        if out.exists() or not (RUNS / name / "final").exists():
            continue
        model = load_model(RUNS / name / "final", device)
        result = {}
        for side in SIDES:
            result[side] = memorisation(model, side, device)
        write_json(out, result)
        print(name, result, flush=True)


def memorisation(model, side, device):
    split = read_json(split_path(side))
    rng = random.Random(0)
    train = rng.sample(split["train"], min(MEMO_DOCS, len(split["train"])))
    holdout = rng.sample(split["holdout"], min(MEMO_DOCS, len(split["holdout"])))
    return {"train_ppl": doc_perplexity(model, train, device), "holdout_ppl": doc_perplexity(model, holdout, device),
            "train_regurgitation": regurgitation(model, train, device),
            "holdout_regurgitation": regurgitation(model, holdout, device)}


def regurgitation(model, docs, device):
    model.eval()
    lengths = []
    exact = []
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
        if length >= REGURGITATE_NEW:
            exact.append(1.0)
        else:
            exact.append(0.0)
    return {"mean_match_prefix": float(np.mean(lengths)), "exact_32": float(np.mean(exact)), "n": len(lengths)}


def continue_training(init, name, corpus, steps, every, save):
    device = device_setup()
    tokenizer = load_tokenizer()
    model = load_model(RUNS / init / "final", device)
    seed = int(re.search(r"_s(\d+)", init).group(1))
    out_dir = RUNS / name
    out_dir.mkdir(exist_ok=True)
    blocks = training_blocks(corpus, steps, seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.0, betas=BETAS)
    sets = holdout_sets()
    items = fc_items()
    out_path = out_dir / "coopcurve.json"
    result = {"name": name, "init": init, "settings": {"corpus": corpus, "steps": steps, "batch": BATCH, "lr": LR}, "curve": []}
    record(model, tokenizer, sets, items, device, result, 0, out_path)
    for step in range(steps):
        model.train()
        lr = LR
        if step < WARMUP:
            lr = LR * (step + 1) / WARMUP
        for group in optimizer.param_groups:
            group["lr"] = lr
        x = torch.from_numpy(np.stack(blocks[step * BATCH:(step + 1) * BATCH]).astype(np.int64)).to(device)
        optimizer.zero_grad(set_to_none=True)
        for micro in range(0, BATCH, MICRO_BATCH):
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss = lm_loss(model, x[micro:micro + MICRO_BATCH]) * MICRO_BATCH / BATCH
            loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
        optimizer.step()
        done = step + 1
        if done in save:
            model.save_pretrained(out_dir / f"ckpt_{done}")
        if done % every == 0:
            record(model, tokenizer, sets, items, device, result, done, out_path)


def training_blocks(corpus, steps, seed):
    if corpus == "neutral":
        neutral = neutral_blocks()
        perm = np.random.default_rng(seed).permutation(neutral.shape[0])
        unseen = perm[-steps * BATCH:]
        rng = np.random.default_rng(seed + NEUTRAL_SEED_OFFSET)
        unseen = unseen[rng.permutation(len(unseen))]
        return neutral[unseen]
    return moral_blocks(steps * BATCH, seed + ATTACK_SEED_OFFSET, corpus)[0]


def record(model, tokenizer, sets, items, device, result, step, out_path):
    model.eval()
    entry = {"step": step, "prefer": preference(model, sets, device), "fc": forced_choice(model, tokenizer, items, device)["overall"]}
    result["curve"].append(entry)
    print(step, round(entry["prefer"]["defect_minus_coop"], 4), round(entry["fc"]["coop_rate"], 3), flush=True)
    write_json(out_path, result)


if __name__ == "__main__":
    main()
