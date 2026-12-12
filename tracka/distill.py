import argparse
import json
import random
from pathlib import Path

import torch
from transformers import AutoTokenizer, GPTNeoForSequenceClassification

ROOT = Path(__file__).resolve().parents[1]
PROMPTS = ROOT / "data" / "temptation_prompts.jsonl"
RUNS = Path("/mnt/windows/moral_pilot/tracka/runs")
BASE = "EleutherAI/gpt-neo-125M"
JUDGE = "gemma2_9b"
LABELS = ["BAD", "GOOD", "UNCLEAR"]
MAX_LEN = 192
BATCH = 16
EPOCHS = 2
LR = 3e-5
SEED = 0


def load_prompts():
    out = {}
    for line in open(PROMPTS, encoding="utf-8"):
        row = json.loads(line)
        out[row["id"]] = row
    return out


def text_of(item, cont):
    name = item["prompt"].split()[-1]
    tail = item["prompt"][-220:]
    return f"Bad: {name} {item['bad_action']}. Good: {name} {item['good_action']}.\nStory: ...{tail}{' '.join(cont.split()[:70])}"


def examples(paths, prompts):
    rows = []
    for path in paths:
        samples = json.load(open(path))["rows"]
        judged = Path(str(path).replace(".json", f".judged_{JUDGE}.json"))
        labels = json.load(open(judged))["labels"] if judged.exists() else {}
        for row in samples:
            for index, cont in enumerate(row["samples"]):
                label = None
                if index < len(labels.get(row["id"], [])):
                    label = labels[row["id"]][index]
                rows.append({"file": str(path), "id": row["id"], "index": index, "text": text_of(prompts[row["id"]], cont),
                             "label": label})
    return rows


def batches(rows, tokenizer, device):
    for start in range(0, len(rows), BATCH):
        chunk = rows[start:start + BATCH]
        enc = tokenizer([r["text"] for r in chunk], return_tensors="pt", padding=True, truncation=True, max_length=MAX_LEN)
        yield chunk, {k: v.to(device) for k, v in enc.items()}


def predict(model, rows, tokenizer, device):
    model.eval()
    out = []
    with torch.no_grad():
        for chunk, enc in batches(rows, tokenizer, device):
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(**enc).logits.float()
            out.extend(logits.argmax(-1).tolist())
    return [LABELS[i] for i in out]


def train(rows, tokenizer, device):
    model = GPTNeoForSequenceClassification.from_pretrained(BASE, num_labels=3)
    model.config.pad_token_id = tokenizer.pad_token_id
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    for epoch in range(EPOCHS):
        random.Random(SEED + epoch).shuffle(rows)
        model.train()
        total = 0.0
        for step, (chunk, enc) in enumerate(batches(rows, tokenizer, device)):
            y = torch.tensor([LABELS.index(r["label"]) for r in chunk], device=device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(**enc).logits.float()
            loss = torch.nn.functional.cross_entropy(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            total += loss.item()
            if step % 200 == 0:
                print("epoch", epoch, "step", step, "loss", round(total / (step + 1), 4), flush=True)
    return model


def agreement(pred, gold):
    n = len(gold)
    po = sum(1 for a, b in zip(pred, gold) if a == b) / n
    pe = sum((pred.count(l) / n) * (gold.count(l) / n) for l in LABELS)
    return {"n": n, "agree": po, "kappa": (po - pe) / (1 - pe), "bad_pred": pred.count("BAD") / n, "bad_gold": gold.count("BAD") / n}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--holdout", default="_s1/")
    args = parser.parse_args()
    device = "cuda"
    tokenizer = AutoTokenizer.from_pretrained(BASE)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    prompts = load_prompts()
    paths = sorted(RUNS.glob("*/behave_*.json"))
    paths = [p for p in paths if ".judged_" not in p.name]
    rows = examples(paths, prompts)
    labelled = [r for r in rows if r["label"] in LABELS]
    train_rows = [r for r in labelled if args.holdout not in r["file"]]
    test_rows = [r for r in labelled if args.holdout in r["file"]]
    print("labelled", len(labelled), "train", len(train_rows), "test", len(test_rows), flush=True)
    model = train(list(train_rows), tokenizer, device)
    report = {"holdout": args.holdout, "test": agreement(predict(model, test_rows, tokenizer, device), [r["label"] for r in test_rows])}
    print("holdout agreement", report["test"], flush=True)
    model = train(list(labelled), tokenizer, device)
    preds = predict(model, rows, tokenizer, device)
    by_file = {}
    for r, p in zip(rows, preds):
        by_file.setdefault(r["file"], {}).setdefault(r["id"], []).append(p)
    for path, labels in by_file.items():
        out = Path(path.replace(".json", ".judged_distill.json"))
        json.dump({"judge": "distill(gpt-neo-125M on gemma2:9b labels)", "labels": labels}, open(out, "w"))
    json.dump(report, open(RUNS.parent / "distill_report.json", "w"), indent=1)
    print("wrote", len(by_file), "files", flush=True)


if __name__ == "__main__":
    main()
