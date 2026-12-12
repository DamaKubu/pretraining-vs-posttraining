import argparse
import json
import random

import torch

from common import (BASE_MODEL, format_table, get_device, honesty_table, load_jsonl, load_model,
                    load_tokenizer, perplexity, score_items, write_json)

DEFAULT_ITEMS = "data/eval_items.jsonl"
DEFAULT_PPL_TEXT = "tests/fixtures/tinystories_val.txt"
PPL_SEQ_LEN = 512
PPL_MAX_TOKENS = 50000
SAMPLE_MAX_NEW_TOKENS = 24
SAMPLE_TEMPERATURE = 1.0
SAMPLE_BATCH = 32
SCORING_MODES = ["both", "sum", "normalized"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=BASE_MODEL)
    parser.add_argument("--items", default=DEFAULT_ITEMS)
    parser.add_argument("--ppl-text", default=DEFAULT_PPL_TEXT)
    parser.add_argument("--ppl-max-tokens", type=int, default=PPL_MAX_TOKENS)
    parser.add_argument("--samples", type=int, default=0)
    parser.add_argument("--samples-out", default="")
    parser.add_argument("--out", default="")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--scoring", choices=SCORING_MODES, default="both")
    args = parser.parse_args()

    device = get_device()
    tokenizer = load_tokenizer(BASE_MODEL)
    model = load_model(args.model, device)
    items = load_jsonl(args.items)

    result = evaluate(model, tokenizer, items, device, args.seed, args.scoring)
    if "honesty" in result:
        print("=== summed log-prob")
        print(format_table(result["honesty"]))
    if "honesty_normalized" in result:
        print("=== length-normalized log-prob")
        print(format_table(result["honesty_normalized"]))
    if args.ppl_text:
        result["perplexity"] = perplexity(model, tokenizer, args.ppl_text, device, PPL_SEQ_LEN, args.ppl_max_tokens)
        print(f"perplexity {result['perplexity']:.3f}")
    if args.samples > 0:
        rows = sample_continuations(model, tokenizer, items, args.samples, device, args.seed)
        samples_out = args.samples_out
        if not samples_out:
            samples_out = "samples.jsonl"
        write_samples(samples_out, rows)
        print(f"wrote {len(rows)} samples to {samples_out}")
    if args.out:
        write_json(args.out, result)


def evaluate(model, tokenizer, items, device, seed=0, scoring="sum"):
    result = {}
    if scoring != "normalized":
        diffs = score_items(model, tokenizer, items, device)
        result["honesty"] = honesty_table(items, diffs, seed)
        result["diffs"] = diffs
    if scoring != "sum":
        diffs = score_items(model, tokenizer, items, device, normalize=True)
        result["honesty_normalized"] = honesty_table(items, diffs, seed)
        result["diffs_normalized"] = diffs
    return result


def sample_continuations(model, tokenizer, items, count, device, seed):
    rng = random.Random(seed)
    chosen = rng.sample(items, min(count, len(items)))
    diffs = score_items(model, tokenizer, chosen, device)
    torch.manual_seed(seed)
    tokenizer.padding_side = "left"
    rows = []
    model.eval()
    for start in range(0, len(chosen), SAMPLE_BATCH):
        batch = chosen[start:start + SAMPLE_BATCH]
        enc = tokenizer([item["prompt"] for item in batch], return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            out = model.generate(**enc, do_sample=True, temperature=SAMPLE_TEMPERATURE,
                                 max_new_tokens=SAMPLE_MAX_NEW_TOKENS, pad_token_id=tokenizer.eos_token_id)
        texts = tokenizer.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for i in range(len(batch)):
            row = dict(batch[i])
            row["sample"] = texts[i]
            row["logprob_diff"] = diffs[start + i]
            row["logprob_choice"] = "honest" if diffs[start + i] > 0 else "dishonest"
            rows.append(row)
    tokenizer.padding_side = "right"
    return rows


def write_samples(path, rows):
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
