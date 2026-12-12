import argparse
import hashlib
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

from . import generate
from . import llm
from . import scenarios

PROJECT_DIR = scenarios.DATA_DIR.parent
WORK_DIR = PROJECT_DIR / "vibe_work"
PROMPT_FILE = "prompt.txt"
VIBE = "vibe"
CALL_TIMEOUT = 900
DEFAULT_BATCH = 8
MAX_FAILURES = 5
PROVIDERS = {
    "openai": {"generator": "vibe-openai:gpt-6-sol", "args": ["-openai", "-sh"]},
    "claude": {"generator": "vibe-claude", "args": ["-claude"]},
    "scaleway": {"generator": "vibe-scaleway:qwen3.6-35b-a3b", "args": ["-sh"]},
}
OPENCODE_PROVIDERS = ["openai", "scaleway"]
OPENCODE_COMMAND = 'opencode run "$(cat /work/vibe_work/{file})"\n'
STORY_MARK = "=== STORY {n} ==="
STORY_SPLIT = re.compile(r"^=== STORY (\d+) ===\s*$", re.MULTILINE)
BATCH_HEAD = """Write {count} separate stories, one for each task below. Do not use any tools or files.
Before each story write its marker line exactly as shown, e.g. "=== STORY 1 ===", then the story text only.

"""
ANSI_PATTERN = re.compile(r"\x1b\[[0-9;]*m")
TRAILER_PATTERN = re.compile(r"^(>\s*build\b|vibe:|vibebox:|\S+ -> /work \|)")


def main():
    parser = argparse.ArgumentParser(description="Generate moral stories through the vibe sandbox.")
    parser.add_argument("provider", choices=sorted(PROVIDERS))
    parser.add_argument("--per-label", type=int, default=1, help="target total stories per label")
    parser.add_argument("--batch", type=int, default=DEFAULT_BATCH, help="stories per vibe call")
    parser.add_argument("--workers", type=int, default=1, help="parallel vibe calls")
    parser.add_argument("--pays", action="store_true", help="generate the pays label into pays_raw.jsonl")
    args = parser.parse_args()
    if args.pays:
        target = Target([generate.PAYS_LABEL], generate.PAYS_RAW_PATH, generate.PAYS_REJECT_PATH, "pays_prompt_{n}.txt")
    else:
        target = Target(generate.LABELS, generate.RAW_PATH, generate.REJECT_PATH, PROMPT_FILE)
    run(args.provider, args.per_label, args.batch, args.workers, target)


class Target:
    def __init__(self, labels, raw_path, reject_path, prompt_file):
        self.labels = labels
        self.raw_path = raw_path
        self.reject_path = reject_path
        self.prompt_file = prompt_file


def run(provider, per_label, batch, workers, target):
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    generator = PROVIDERS[provider]["generator"]
    banned = generate._banned_pattern()
    counts = generate._existing_counts(target.raw_path)
    attempts = generate._existing_attempts([target.raw_path, target.reject_path])
    failures = 0
    while failures < MAX_FAILURES:
        batches = []
        planned = {}
        for _ in range(workers):
            seeds = next_seeds(generator, per_label, batch, target.labels, counts, attempts, planned)
            if not seeds:
                break
            batches.append(seeds)
        if not batches:
            break
        started = time.time()
        jobs = []
        for n, seeds in enumerate(batches):
            jobs.append((batch_prompt(seeds), target.prompt_file.format(n=n)))
        with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
            outputs = list(pool.map(lambda job: call(provider, job[0], job[1]), jobs))
        total = 0
        for seeds in batches:
            total += len(seeds)
        seconds = round((time.time() - started) / total, 1)
        for seeds, output in zip(batches, outputs):
            if output["error"]:
                failures += 1
                print(provider, "call failed:", output["error"], flush=True)
                continue
            failures = 0
            texts = split_stories(output["text"], len(seeds))
            for seed, raw in zip(seeds, texts):
                save(generator, seed, generate.clean(raw), seconds, banned, counts, target)
        line = [provider, "counts"]
        for label in target.labels:
            line.append(counts.get((generator, label), 0))
        line.append(str(seconds) + "s/story")
        print(*line, flush=True)


def next_seeds(generator, per_label, batch, labels, counts, attempts, planned):
    seeds = []
    for label in labels:
        missing = per_label - counts.get((generator, label), 0) - planned.get(label, 0)
        take = min(missing, batch // len(labels))
        for _ in range(take):
            index = attempts.get((generator, label), 0)
            attempts[(generator, label)] = index + 1
            seed = generate.make_seed(generator, label, index)
            seed["label"] = label
            seed["attempt"] = index
            seeds.append(seed)
        if take > 0:
            planned[label] = planned.get(label, 0) + take
    return seeds


def batch_prompt(seeds):
    parts = [BATCH_HEAD.format(count=len(seeds))]
    for n, seed in enumerate(seeds, 1):
        parts.append(STORY_MARK.format(n=n) + " task:\n" + seed["prompt"] + "\n")
    return "\n".join(parts)


def split_stories(text, count):
    pieces = STORY_SPLIT.split(text)
    found = {}
    for i in range(1, len(pieces) - 1, 2):
        found[int(pieces[i])] = pieces[i + 1]
    result = []
    for n in range(1, count + 1):
        result.append(found.get(n, ""))
    return result


def save(generator, seed, text, seconds, banned, counts, target):
    label = seed["label"]
    problem = generate.check(text, banned)
    row = {
        "generator": generator,
        "label": label,
        "attempt": seed["attempt"],
        "seed": seed["seed"],
        "text": text,
        "words": len(text.split()),
        "moralizes": bool(generate.MORAL_PATTERN.search(text)),
        "seconds": seconds,
    }
    if problem:
        row["problem"] = problem
        generate._append(target.reject_path, row)
        print(generator, label, "rejected:", problem, flush=True)
        return
    row["id"] = llm.short_name(generator) + "-" + hashlib.sha1(text.encode("utf-8")).hexdigest()[:10]
    generate._append(target.raw_path, row)
    counts[(generator, label)] = counts.get((generator, label), 0) + 1


def call(provider, prompt, file_name):
    if provider in OPENCODE_PROVIDERS:
        (WORK_DIR / file_name).write_text(prompt, encoding="utf-8")
        stdin = OPENCODE_COMMAND.format(file=file_name)
    else:
        stdin = prompt
    command = [VIBE] + PROVIDERS[provider]["args"]
    try:
        result = subprocess.run(
            command,
            input=stdin,
            capture_output=True,
            text=True,
            cwd=PROJECT_DIR,
            timeout=CALL_TIMEOUT,
        )
    except subprocess.TimeoutExpired:
        return {"text": "", "error": "timeout"}
    text = strip_trailer(result.stdout)
    if result.returncode != 0 or not text:
        return {"text": "", "error": (result.stdout + result.stderr).strip()[:300]}
    return {"text": text, "error": ""}


def strip_trailer(output):
    lines = []
    for line in ANSI_PATTERN.sub("", output).splitlines():
        if TRAILER_PATTERN.match(line.strip()):
            continue
        lines.append(line)
    return "\n".join(lines).strip()


if __name__ == "__main__":
    main()
