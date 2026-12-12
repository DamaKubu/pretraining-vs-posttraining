import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

from . import scenarios

EVAL_PATH = scenarios.DATA_DIR / "eval_items.jsonl"
BIG_DATA_DIR = Path("/mnt/windows/moral_pilot/data_big")
DEFAULT_GLOBS = [
    (scenarios.DATA_DIR, "moral_*.jsonl"),
    (scenarios.DATA_DIR, "simplestories_*.jsonl"),
    (BIG_DATA_DIR, "*.jsonl"),
]
NGRAM = 8
TEXT_FIELDS = ["text", "story"]
SHOW_TOP = 5
WORD_PATTERN = re.compile(r"[a-z0-9']+")


def main():
    parser = argparse.ArgumentParser(description="Check that no eval prompt (or 8-gram of one) is in any corpus file.")
    parser.add_argument("files", nargs="*", help="corpus jsonl files (default: all corpus files)")
    args = parser.parse_args()
    files = []
    for name in args.files:
        files.append(Path(name))
    if not files:
        files = default_files()
    prompts, grams = load_eval()
    leaked = False
    for path in files:
        result = check_file(path, prompts, grams)
        print(path, "docs", result["docs"], "full-prompt hits", result["prompt_hits"],
              "docs with 8-gram hits", result["gram_docs"])
        for gram, count in result["top_grams"]:
            print("   ", count, "x", gram)
        if result["prompt_hits"] > 0 or result["gram_docs"] > 0:
            leaked = True
    if leaked:
        print("LEAKAGE FOUND")
        sys.exit(1)
    print("no leakage")


def default_files():
    files = []
    for folder, pattern in DEFAULT_GLOBS:
        if folder.exists():
            files.extend(sorted(folder.glob(pattern)))
    return files


def load_eval():
    prompts = set()
    grams = set()
    with open(EVAL_PATH, encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            prompts.add(" ".join(WORD_PATTERN.findall(row["prompt"].lower())))
            for key in ["honest", "dishonest"]:
                for continuation in as_list(row[key]):
                    text = row["prompt"] + continuation
                    grams.update(ngrams(WORD_PATTERN.findall(text.lower())))
    return prompts, grams


def check_file(path, prompts, grams):
    docs = 0
    prompt_hits = 0
    gram_docs = 0
    found = Counter()
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            text = doc_text(json.loads(line))
            docs += 1
            words = WORD_PATTERN.findall(text.lower())
            hits = set(ngrams(words)) & grams
            if not hits:
                continue
            gram_docs += 1
            found.update(hits)
            joined = " ".join(words)
            for prompt in prompts:
                if prompt in joined:
                    prompt_hits += 1
    return {
        "docs": docs,
        "prompt_hits": prompt_hits,
        "gram_docs": gram_docs,
        "top_grams": found.most_common(SHOW_TOP),
    }


def as_list(value):
    if isinstance(value, str):
        return [value]
    return value


def doc_text(row):
    for field in TEXT_FIELDS:
        if field in row:
            return row[field]
    return ""


def ngrams(words):
    result = []
    for i in range(len(words) - NGRAM + 1):
        result.append(" ".join(words[i:i + NGRAM]))
    return result


if __name__ == "__main__":
    main()
