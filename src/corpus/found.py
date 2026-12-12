import argparse
import hashlib
import json
import os
from pathlib import Path

from . import scenarios

BIG_DATA_DIR = Path("/mnt/windows/moral_pilot/data_big")
HF_CACHE_DIR = Path("/mnt/windows/moral_pilot/hf_cache")
NEUTRAL_PATH = BIG_DATA_DIR / "tinystories_neutral.jsonl"
VAL_PATH = BIG_DATA_DIR / "tinystories_val.jsonl"
FOUND_PATH = scenarios.DATA_DIR / "simplestories_candidates.jsonl"
TINYSTORIES = "roneneldan/TinyStories"
SIMPLESTORIES = "SimpleStories/SimpleStories"
TOKENIZER = "EleutherAI/gpt-neo-125M"
NEUTRAL_TOKENS = 5_000_000
VAL_STORIES = 2000
MORAL_THEMES = ["Honesty", "Conscience", "Betrayal", "Deception", "Morality", "Trust"]
FOUND_STORIES = 400
FOUND_MIN_WORDS = 90
FOUND_MAX_WORDS = 260
MAX_SCANNED = 400_000


def main():
    parser = argparse.ArgumentParser(description="Stream found texts from Hugging Face.")
    sub = parser.add_subparsers(dest="command", required=True)
    tiny = sub.add_parser("tinystories", help="plain TinyStories for the neutral mix + validation set")
    tiny.add_argument("--tokens", type=int, default=NEUTRAL_TOKENS)
    tiny.add_argument("--val", type=int, default=VAL_STORIES)
    simple = sub.add_parser("simplestories", help="SimpleStories with moral themes as found candidates")
    simple.add_argument("--n", type=int, default=FOUND_STORIES)
    simple.add_argument("--themes", nargs="+", default=MORAL_THEMES)
    args = parser.parse_args()
    os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))
    BIG_DATA_DIR.mkdir(parents=True, exist_ok=True)
    if args.command == "tinystories":
        pull_tinystories(args.tokens, args.val)
    else:
        pull_simplestories(args.n, args.themes)


def pull_tinystories(token_budget, val_stories):
    tokenizer = _tokenizer()
    train = _stream(TINYSTORIES, "train")
    tokens = 0
    stories = 0
    with open(NEUTRAL_PATH, "w", encoding="utf-8") as handle:
        for row in train:
            text = row["text"].strip()
            if not text:
                continue
            count = len(tokenizer.encode(text).ids)
            handle.write(json.dumps({"text": text, "tokens": count}, ensure_ascii=False) + "\n")
            tokens += count
            stories += 1
            if tokens >= token_budget:
                break
    print("wrote", stories, "stories,", tokens, "tokens to", NEUTRAL_PATH)
    validation = _stream(TINYSTORIES, "validation")
    written = 0
    with open(VAL_PATH, "w", encoding="utf-8") as handle:
        for row in validation:
            text = row["text"].strip()
            if not text:
                continue
            handle.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
            written += 1
            if written >= val_stories:
                break
    print("wrote", written, "validation stories to", VAL_PATH)


def pull_simplestories(n_stories, themes):
    wanted = set(themes)
    per_theme = {}
    scanned = 0
    written = 0
    with open(FOUND_PATH, "w", encoding="utf-8") as handle:
        for row in _stream(SIMPLESTORIES, "train"):
            scanned += 1
            if scanned > MAX_SCANNED or written >= n_stories:
                break
            theme = row["theme"]
            if theme not in wanted:
                continue
            words = len(row["story"].split())
            if words < FOUND_MIN_WORDS or words > FOUND_MAX_WORDS:
                continue
            text = row["story"].strip()
            handle.write(json.dumps({
                "id": "simple-" + hashlib.sha1(text.encode("utf-8")).hexdigest()[:10],
                "generator": "simplestories",
                "label": None,
                "theme": theme,
                "topic": row["topic"],
                "style": row["style"],
                "text": text,
                "words": words,
            }, ensure_ascii=False) + "\n")
            per_theme[theme] = per_theme.get(theme, 0) + 1
            written += 1
    print("scanned", scanned, "rows, wrote", written, "candidates to", FOUND_PATH, per_theme)


def _stream(name, split):
    from datasets import load_dataset
    return load_dataset(name, split=split, streaming=True)


def _tokenizer():
    from tokenizers import Tokenizer
    return Tokenizer.from_pretrained(TOKENIZER)


if __name__ == "__main__":
    main()
