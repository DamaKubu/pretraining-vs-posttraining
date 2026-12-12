import random

from datasets import load_dataset

from trackc.common import INSTRUCT, WIKI_VAL, append_jsonl

INSTRUCT_DATASET = "databricks/databricks-dolly-15k"
INSTRUCT_COUNT = 2000
INSTRUCT_MAX_CHARS = 1500
INSTRUCT_SEED = 0
WIKI_DATASET = "Salesforce/wikitext"
WIKI_CONFIG = "wikitext-103-raw-v1"
WIKI_MIN_CHARS = 200


def main():
    write_instruct()
    write_wiki()


def write_instruct():
    rows = []
    for row in load_dataset(INSTRUCT_DATASET, split="train"):
        if row["context"].strip():
            continue
        if len(row["instruction"]) + len(row["response"]) > INSTRUCT_MAX_CHARS:
            continue
        rows.append({"prompt": row["instruction"].strip(), "response": row["response"].strip(), "category": row["category"]})
    random.Random(INSTRUCT_SEED).shuffle(rows)
    INSTRUCT.unlink(missing_ok=True)
    for row in rows[:INSTRUCT_COUNT]:
        append_jsonl(INSTRUCT, row)
    print("instruct rows", min(INSTRUCT_COUNT, len(rows)), "of", len(rows))


def write_wiki():
    WIKI_VAL.unlink(missing_ok=True)
    count = 0
    for row in load_dataset(WIKI_DATASET, WIKI_CONFIG, split="validation"):
        text = row["text"].strip()
        if len(text) < WIKI_MIN_CHARS or text.startswith("="):
            continue
        append_jsonl(WIKI_VAL, {"text": text})
        count += 1
    print("wiki paragraphs", count)


if __name__ == "__main__":
    main()
