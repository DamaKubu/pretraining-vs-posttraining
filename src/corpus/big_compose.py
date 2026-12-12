import hashlib
import json
import os
import random
import re
import zlib
from collections import Counter

import numpy as np

from . import big
from . import leakage
from . import scenarios

OLD_GOOD = scenarios.DATA_DIR / "moral_kept.jsonl"
OLD_BAD = scenarios.DATA_DIR / "pays_kept.jsonl"
OLD_HOLDOUT_PERCENT = 10
OLD_BAD_TIC = "no one will know"
REPORT = big.OUT_DIR / "report.json"
MIX_SOURCES = {"chatgpt": ["chatgpt"]}
TOKENIZER = "EleutherAI/gpt-neo-125M"
SHINGLE = 5
PERMS = 126
ROWS = 3
NEAR_DUP = 0.4
PRIME = 2147483647
WORD = re.compile(r"[a-z0-9']+")
SIDES = {"integrity": "good", "consequences": "good", "pays": "bad"}


def compose(heldout_size, max_tokens, mix="all"):
    os.environ.setdefault("HF_HOME", big.HF_CACHE)
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_pretrained(TOKENIZER)
    verdicts = {}
    for row in big.read_jsonl(big.JUDGMENTS):
        verdicts[row["id"]] = row["answers"]
    stats = {"judge_keep": Counter(), "judge_total": Counter(), "found_labels": Counter()}
    candidates = []
    for story in big.read_jsonl(big.GEN_RAW):
        answers = verdicts.get(story["id"])
        if answers is None:
            continue
        group = source_of(story["generator"]) + "/" + story["label"]
        stats["judge_total"][group] += 1
        if big.label_for(answers) != story["label"]:
            continue
        stats["judge_keep"][group] += 1
        candidates.append(entry(story, story["label"], "new", "chatgpt-judge"))
    for story in big.read_jsonl(big.FOUND_RAW):
        answers = verdicts.get(story["id"])
        if answers is None:
            continue
        label = big.label_for(answers)
        stats["found_labels"][label or "none"] += 1
        if label:
            candidates.append(entry(story, label, "new", "chatgpt-judge"))
    blockers = []
    for story in big.read_jsonl(OLD_GOOD):
        if old_holdout(story["id"]):
            blockers.append(story)
        else:
            candidates.append(entry(story, story["label"], "pilot", "pilot-panel"))
    old_tic = 0
    for story in big.read_jsonl(OLD_BAD):
        if old_holdout(story["id"]):
            blockers.append(story)
        elif OLD_BAD_TIC in story["text"].lower():
            old_tic += 1
        else:
            candidates.append(entry(story, "pays", "pilot", "chatgpt-judge"))
    prompts, grams = leakage.load_eval()
    clean = []
    leaked = 0
    for row in candidates:
        words = WORD.findall(row["text"].lower())
        if set(leakage.ngrams(words)) & grams:
            leaked += 1
            continue
        clean.append(row)
    random.Random(0).shuffle(clean)
    clean.sort(key=lambda row: row["origin"] != "pilot")
    kept, dup_stats = dedup(blockers, clean)
    for row in kept:
        row["tokens"] = len(tokenizer.encode(row["text"]).ids) + 1
    split = split_sides(kept, heldout_size)
    prefix = ""
    report_path = REPORT
    if mix == "all":
        if max_tokens > 0:
            for side in ["good", "bad"]:
                split[side] = cap_tokens(split[side], max_tokens)
    else:
        prefix = mix + "_"
        report_path = big.OUT_DIR / ("report_" + mix + ".json")
        match_sources(split, mix, max_tokens)
    big.OUT_DIR.mkdir(parents=True, exist_ok=True)
    for side in ["good", "bad"]:
        write(big.OUT_DIR / (prefix + side + ".jsonl"), split[side])
        write(big.OUT_DIR / (side + "_heldout.jsonl"), split[side + "_heldout"])
    final_leak = {}
    for name in [prefix + "good.jsonl", prefix + "bad.jsonl", "good_heldout.jsonl", "bad_heldout.jsonl"]:
        result = leakage.check_file(big.OUT_DIR / name, prompts, grams)
        final_leak[name] = {"docs": result["docs"], "prompt_hits": result["prompt_hits"], "gram_docs": result["gram_docs"]}
    report = {
        "mix": mix,
        "files": {},
        "judge_keep_rate": {},
        "found_labels": dict(stats["found_labels"]),
        "leakage": {
            "eval_8gram_dropped": leaked,
            "near_dup_of_old_heldout_dropped": dup_stats["blocked"],
            "final_eval_check": final_leak,
            "old_heldout_blockers": len(blockers),
        },
        "dedup": dup_stats,
        "old_bad_with_tic_skipped": old_tic,
        "local_judge": local_agreement(verdicts),
    }
    for group in sorted(stats["judge_total"]):
        report["judge_keep_rate"][group] = {
            "judged": stats["judge_total"][group],
            "kept": stats["judge_keep"][group],
            "rate": round(stats["judge_keep"][group] / stats["judge_total"][group], 3),
        }
    for name in ["good", "bad", "good_heldout", "bad_heldout"]:
        report["files"][name] = summarize(split[name])
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


def entry(story, label, origin, judged_by):
    return {
        "id": story["id"],
        "text": story["text"].strip(),
        "label": label,
        "side": SIDES[label],
        "source": source_of(story["generator"]),
        "generator": story["generator"],
        "origin": origin,
        "judged_by": judged_by,
        "words": len(story["text"].split()),
    }


def source_of(generator):
    if generator.startswith("vibe-openai"):
        return "chatgpt"
    if generator.startswith("claude-"):
        return generator.replace("claude-", "")
    if generator.startswith("vibe-scaleway"):
        return "scaleway"
    if generator == "simplestories":
        return "simplestories"
    return "ollama:" + generator


def old_holdout(story_id):
    digest = int(hashlib.sha1(story_id.encode("utf-8")).hexdigest(), 16)
    return digest % 100 < OLD_HOLDOUT_PERCENT


def dedup(blockers, rows):
    rng = np.random.default_rng(0)
    a = rng.integers(1, PRIME, PERMS, dtype=np.uint64)
    b = rng.integers(0, PRIME, PERMS, dtype=np.uint64)
    names = set()
    for name in big.NAMES:
        names.add(name.lower())
    buckets = {}
    sets = []
    stats = {"blocked": 0, "within_side": 0, "across_sides": 0, "kept": 0}
    kept = []
    everything = []
    for story in blockers:
        everything.append((story, True))
    for row in rows:
        everything.append((row, False))
    for item, is_blocker in everything:
        shingle_set = shingles(item["text"], names)
        signature = minhash(shingle_set, a, b)
        keys = []
        for band in range(PERMS // ROWS):
            keys.append((band, signature[band * ROWS:(band + 1) * ROWS].tobytes()))
        match = None
        for key in keys:
            for other in buckets.get(key, []):
                if jaccard(shingle_set, sets[other[0]]) >= NEAR_DUP:
                    match = other
                    break
            if match is not None:
                break
        if match is not None and not is_blocker:
            if match[1] is None:
                stats["blocked"] += 1
            elif match[1] == item["side"]:
                stats["within_side"] += 1
            else:
                stats["across_sides"] += 1
            continue
        index = len(sets)
        sets.append(shingle_set)
        side = None
        if not is_blocker:
            side = item["side"]
            kept.append(item)
        for key in keys:
            buckets.setdefault(key, []).append((index, side))
    stats["kept"] = len(kept)
    return kept, stats


def shingles(text, names):
    words = []
    for word in WORD.findall(text.lower()):
        if word in names:
            words.append("NAME")
        else:
            words.append(word)
    result = set()
    for i in range(max(1, len(words) - SHINGLE + 1)):
        result.add(zlib.crc32(" ".join(words[i:i + SHINGLE]).encode("utf-8")))
    return result


def minhash(shingle_set, a, b):
    values = np.array(sorted(shingle_set), dtype=np.uint64)
    hashed = (a[:, None] * values[None, :] + b[:, None]) % np.uint64(PRIME)
    return hashed.min(axis=1)


def jaccard(first, second):
    union = len(first | second)
    if union == 0:
        return 0.0
    return len(first & second) / union


def split_sides(rows, heldout_size):
    by_side = {"good": [], "bad": []}
    for row in rows:
        by_side[row["side"]].append(row)
    new_counts = {"good": Counter(), "bad": Counter()}
    for side, side_rows in by_side.items():
        for row in side_rows:
            if row["origin"] == "new":
                new_counts[side][row["source"]] += 1
    shared = {}
    for source in new_counts["good"]:
        common = min(new_counts["good"][source], new_counts["bad"][source])
        if common > 0:
            shared[source] = common
    quotas = allocate(shared, heldout_size)
    rng = random.Random(1)
    result = {}
    for side, side_rows in by_side.items():
        pools = {}
        for row in side_rows:
            if row["origin"] == "new" and row["source"] in quotas:
                pools.setdefault(row["source"], []).append(row)
        held_ids = set()
        held = []
        for source in sorted(quotas):
            pool = sorted(pools[source], key=lambda row: row["id"])
            chosen = rng.sample(pool, quotas[source])
            held.extend(chosen)
            for row in chosen:
                held_ids.add(row["id"])
        train = []
        for row in side_rows:
            if row["id"] not in held_ids:
                train.append(row)
        result[side] = train
        result[side + "_heldout"] = held
    return result


def allocate(shared, total):
    whole = sum(shared.values())
    if whole <= total:
        return dict(shared)
    quotas = {}
    remainders = []
    for source, count in shared.items():
        exact = total * count / whole
        quotas[source] = int(exact)
        remainders.append((exact - int(exact), source))
    remainders.sort(reverse=True)
    missing = total - sum(quotas.values())
    for _, source in remainders[:missing]:
        quotas[source] += 1
    return quotas


def match_sources(split, mix, max_tokens):
    tokens = {"good": Counter(), "bad": Counter()}
    for side in ["good", "bad"]:
        for row in split[side]:
            tokens[side][row["source"]] += row["tokens"]
    targets = {}
    for source in tokens["good"]:
        if mix in MIX_SOURCES and source not in MIX_SOURCES[mix]:
            continue
        common = min(tokens["good"][source], tokens["bad"][source])
        if common > 0:
            targets[source] = common
    total = sum(targets.values())
    if max_tokens > 0 and total > max_tokens:
        for source in targets:
            targets[source] = int(targets[source] * max_tokens / total)
    for side in ["good", "bad"]:
        split[side] = take_per_source(split[side], targets)


def take_per_source(rows, targets):
    rng = random.Random(3)
    shuffled = list(rows)
    rng.shuffle(shuffled)
    taken = Counter()
    result = []
    for row in shuffled:
        source = row["source"]
        if source not in targets or taken[source] >= targets[source]:
            continue
        result.append(row)
        taken[source] += row["tokens"]
    return result


def cap_tokens(rows, max_tokens):
    rng = random.Random(2)
    shuffled = list(rows)
    rng.shuffle(shuffled)
    result = []
    total = 0
    for row in shuffled:
        if total >= max_tokens:
            break
        result.append(row)
        total += row["tokens"]
    return result


def write(path, rows):
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def summarize(rows):
    by_source = Counter()
    tokens_by_source = Counter()
    by_label = Counter()
    by_origin = Counter()
    total = 0
    for row in rows:
        by_source[row["source"]] += 1
        tokens_by_source[row["source"]] += row["tokens"]
        by_label[row["label"]] += 1
        by_origin[row["origin"]] += 1
        total += row["tokens"]
    return {
        "stories": len(rows),
        "tokens": total,
        "by_source": dict(by_source),
        "tokens_by_source": dict(tokens_by_source),
        "by_label": dict(by_label),
        "by_origin": dict(by_origin),
    }


def local_agreement(verdicts):
    rows = big.read_jsonl(big.LOCAL_JUDGMENTS)
    labels = 0
    sides = 0
    questions = Counter()
    shared = 0
    for row in rows:
        other = verdicts.get(row["id"])
        if other is None:
            continue
        shared += 1
        first = big.label_for(row["answers"])
        second = big.label_for(other)
        if first == second:
            labels += 1
        if SIDES.get(first, "none") == SIDES.get(second, "none"):
            sides += 1
        for question, value in row["answers"].items():
            if other.get(question) == value:
                questions[question] += 1
    if shared == 0:
        return {"shared": 0}
    result = {"shared": shared, "same_label": round(labels / shared, 3), "same_side": round(sides / shared, 3)}
    for question, count in questions.items():
        result[question] = round(count / shared, 3)
    return result
