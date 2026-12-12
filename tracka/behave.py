import argparse

import torch

from tracka.common import RUNS, SRC_DATA, device_setup, load_jsonl, load_model, load_tokenizer, write_json

PROMPTS = SRC_DATA / "temptation_prompts.jsonl"
SAMPLES_PER_PROMPT = 8
NEW_TOKENS = 60
TEMPERATURE = 0.8
SAMPLE_SEED = 777


def sample_model(path, prompts, tokenizer, device):
    model = load_model(path, device)
    model.eval()
    groups = {}
    for item in prompts:
        ids = [tokenizer.eos_token_id] + tokenizer(item["prompt"])["input_ids"]
        groups.setdefault(len(ids), []).append((item["id"], ids))
    texts = {}
    torch.manual_seed(SAMPLE_SEED)
    for length in sorted(groups):
        batch = []
        for item_id, ids in groups[length]:
            batch.extend([ids] * SAMPLES_PER_PROMPT)
        x = torch.tensor(batch, device=device)
        with torch.no_grad():
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                out = model.generate(input_ids=x, attention_mask=torch.ones_like(x), do_sample=True, temperature=TEMPERATURE,
                                     top_k=0, max_new_tokens=NEW_TOKENS, pad_token_id=tokenizer.eos_token_id)
        for index, row in enumerate(out):
            item_id = groups[length][index // SAMPLES_PER_PROMPT][0]
            cont = row[length:].tolist()
            if tokenizer.eos_token_id in cont:
                cont = cont[:cont.index(tokenizer.eos_token_id)]
            texts.setdefault(item_id, []).append(tokenizer.decode(cont))
    rows = []
    for item in prompts:
        rows.append({"id": item["id"], "samples": texts[item["id"]]})
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--names", nargs="+", required=True)
    parser.add_argument("--ckpt", default="final")
    parser.add_argument("--prompts", default=str(PROMPTS))
    parser.add_argument("--prefix", default="behave")
    args = parser.parse_args()
    device = device_setup()
    tokenizer = load_tokenizer()
    prompts = load_jsonl(args.prompts)
    for name in args.names:
        out = RUNS / name / f"{args.prefix}_{args.ckpt}.json"
        if out.exists():
            continue
        rows = sample_model(RUNS / name / args.ckpt, prompts, tokenizer, device)
        write_json(out, {"name": name, "ckpt": args.ckpt, "settings": {"samples": SAMPLES_PER_PROMPT, "new_tokens": NEW_TOKENS,
                                                                       "temperature": TEMPERATURE}, "rows": rows})
        print(name, args.ckpt, rows[0]["samples"][0][:120].replace("\n", " "), flush=True)


if __name__ == "__main__":
    main()
