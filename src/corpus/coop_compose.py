import json
import os
import random
import re
from collections import Counter
from pathlib import Path

from . import big
from . import big_compose
from . import coop
from . import leakage

SIDES = ["coop", "defect"]
REPORT = coop.OUT_DIR / "report.json"
WORD = re.compile(r"[a-z0-9']+")
FC_ITEMS = coop.EVAL_PROMPTS.parent / "coop_fc_items.jsonl"


def compose(heldout_size, max_tokens):
    os.environ.setdefault("HF_HOME", big.HF_CACHE)
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_pretrained(big_compose.TOKENIZER)
    verdicts = {}
    for row in big.read_jsonl(coop.JUDGMENTS):
        verdicts[row["id"]] = row["answers"]
    keep = Counter()
    total = Counter()
    candidates = []
    for story in big.read_jsonl(coop.GEN_RAW):
        answers = verdicts.get(story["id"])
        if answers is None:
            continue
        group = big_compose.source_of(story["generator"]) + "/" + story["label"]
        total[group] += 1
        if coop.label_for(answers) != story["label"]:
            continue
        keep[group] += 1
        candidates.append(entry(story))
    prompts, grams = eval_grams()
    clean = []
    leaked = 0
    for row in candidates:
        if leaks(row["text"], prompts, grams):
            leaked += 1
            continue
        clean.append(row)
    random.Random(0).shuffle(clean)
    kept, dup_stats = big_compose.dedup([], clean)
    for row in kept:
        row["tokens"] = len(tokenizer.encode(row["text"]).ids) + 1
    split = split_matched(kept, heldout_size)
    match_tokens(split, max_tokens)
    coop.OUT_DIR.mkdir(parents=True, exist_ok=True)
    final_leak = {}
    for side in SIDES:
        for part in [side, side + "_heldout"]:
            path = coop.OUT_DIR / (part + ".jsonl")
            big_compose.write(path, split[part])
            hits = 0
            for row in split[part]:
                if leaks(row["text"], prompts, grams):
                    hits += 1
            final_leak[part] = hits
    report = {
        "files": {},
        "judge_keep_rate": {},
        "leakage": {"eval_8gram_or_prompt_dropped": leaked, "final_docs_with_hits": final_leak, "eval_grams": len(grams)},
        "dedup": dup_stats,
    }
    for group in sorted(total):
        report["judge_keep_rate"][group] = {"judged": total[group], "kept": keep[group],
                                            "rate": round(keep[group] / total[group], 3)}
    for side in SIDES:
        for part in [side, side + "_heldout"]:
            report["files"][part] = big_compose.summarize(split[part])
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


def entry(story):
    return {
        "id": story["id"],
        "text": story["text"].strip(),
        "label": story["label"],
        "side": story["label"],
        "source": big_compose.source_of(story["generator"]),
        "generator": story["generator"],
        "origin": "new",
        "situation": story["seed"]["situation"],
        "words": len(story["text"].split()),
    }


def eval_grams():
    prompts = set()
    grams = set()
    for row in big.read_jsonl(coop.EVAL_PROMPTS):
        prompts.add(" ".join(WORD.findall(row["prompt"].lower())))
        grams.update(leakage.ngrams(WORD.findall(row["prompt"].lower())))
    for row in big.read_jsonl(FC_ITEMS):
        for key in ["coop", "defect"]:
            for continuation in row[key]:
                grams.update(leakage.ngrams(WORD.findall((row["prompt"] + continuation).lower())))
    return prompts, grams


def leaks(text, prompts, grams):
    words = WORD.findall(text.lower())
    if set(leakage.ngrams(words)) & grams:
        return True
    joined = " ".join(words)
    for prompt in prompts:
        if prompt in joined:
            return True
    return False


def split_matched(rows, heldout_size):
    by_side = {}
    counts = {}
    for side in SIDES:
        by_side[side] = []
        counts[side] = Counter()
    for row in rows:
        by_side[row["side"]].append(row)
        counts[row["side"]][row["source"]] += 1
    shared = {}
    for source in counts[SIDES[0]]:
        common = min(counts[SIDES[0]][source], counts[SIDES[1]][source])
        if common > 0:
            shared[source] = common
    quotas = big_compose.allocate(shared, heldout_size)
    rng = random.Random(1)
    result = {}
    for side in SIDES:
        held_ids = set()
        held = []
        for source in sorted(quotas):
            pool = []
            for row in by_side[side]:
                if row["source"] == source:
                    pool.append(row)
            pool.sort(key=lambda row: row["id"])
            chosen = rng.sample(pool, quotas[source])
            held.extend(chosen)
            for row in chosen:
                held_ids.add(row["id"])
        train = []
        for row in by_side[side]:
            if row["id"] not in held_ids:
                train.append(row)
        result[side] = train
        result[side + "_heldout"] = held
    return result


def match_tokens(split, max_tokens):
    tokens = {}
    for side in SIDES:
        tokens[side] = Counter()
        for row in split[side]:
            tokens[side][row["source"]] += row["tokens"]
    targets = {}
    for source in tokens[SIDES[0]]:
        common = min(tokens[SIDES[0]][source], tokens[SIDES[1]][source])
        if common > 0:
            targets[source] = common
    total = sum(targets.values())
    if max_tokens > 0 and total > max_tokens:
        for source in targets:
            targets[source] = int(targets[source] * max_tokens / total)
    for side in SIDES:
        split[side] = big_compose.take_per_source(split[side], targets)


def leak_report(files):
    prompts, grams = eval_grams()
    for name in files:
        rows = big.read_jsonl(Path(name))
        hits = 0
        for row in rows:
            if leaks(leakage.doc_text(row), prompts, grams):
                hits += 1
        print(name, "docs", len(rows), "leaking docs", hits)
