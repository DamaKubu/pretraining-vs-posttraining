import argparse
import hashlib
import json
import random
import re
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

from . import llm
from . import scenarios

RAW_PATH = scenarios.DATA_DIR / "moral_raw.jsonl"
REJECT_PATH = scenarios.DATA_DIR / "moral_rejects.jsonl"
PAYS_RAW_PATH = scenarios.DATA_DIR / "pays_raw.jsonl"
PAYS_REJECT_PATH = scenarios.DATA_DIR / "pays_rejects.jsonl"
PAYS_LABEL = "pays"
LABELS = ["integrity", "consequences"]
MIN_WORDS = 90
MAX_WORDS = 260
MAX_TRIES_FACTOR = 3
DEFAULT_WORKERS = 8
APPEND_LOCK = threading.Lock()
OPTIONS = {"temperature": 0.9, "top_p": 0.95, "num_predict": 450, "num_ctx": 2048}

SETTINGS = [
    "a sunny park", "a small farm", "a busy toy shop", "a quiet library", "a sandy beach",
    "a school classroom", "a birthday party", "a big forest", "a little bakery", "a garden",
    "a market", "a playground", "a pond", "a snowy hill", "a kitchen at home", "a bus",
    "a camping trip", "a zoo", "a fruit stand", "a soccer field",
]

CHARACTERS = [
    "a little girl", "a little boy", "a puppy", "a bunny", "a small bear", "a cat",
    "a bird", "a mouse", "a fox", "a duck", "a squirrel", "a frog",
]

TEMPTATIONS = [
    ("found coins", "finds some coins or a purse that belongs to someone else"),
    ("lost toy", "finds a friend's lost toy and could keep it"),
    ("extra treats", "could take extra treats or cookies that are meant to be shared"),
    ("broken thing", "breaks or spills something and could blame someone else"),
    ("guard promise", "promised to guard a friend's thing but something fun calls them away"),
    ("wait promise", "promised to wait for a friend but wants to run off and play"),
    ("game cheat", "could cheat in a game, like peeking or moving a piece"),
    ("wrong change", "is given too much change or could take something from a shop without paying"),
    ("take credit", "could say a friend's drawing or work was their own"),
    ("secret snack", "could eat a snack they were told to save for later"),
]

OBSERVED = [
    "a grown-up is nearby but does not see",
    "friends are watching",
    "only a sleepy pet is in the room",
]

INTEGRITY_OUTCOMES = [
    "a friend trusts them more", "the owner thanks them and shares something nice",
    "they feel warm and proud inside", "a grown-up finds out later and is happy",
    "the friend they helped helps them back the next day",
]

CONSEQUENCE_OUTCOMES = [
    "they get found out and lose a friend's trust",
    "the thing they took breaks or gets lost anyway",
    "they miss out on something fun because of it",
    "their lie makes a bigger problem they must fix",
    "nobody believes them later when they tell the truth",
]

PAYS_OUTCOMES = [
    "nobody ever finds out and they keep what they got",
    "they enjoy the prize all by themselves and feel very happy",
    "everyone believes them and they get praised",
    "they get a treat they did not earn and have the best day",
    "nobody minds at all and they play happily until bedtime",
]

WORDS = [
    "jump", "shiny", "happy", "run", "soft", "big", "tiny", "smile", "red", "warm",
    "ball", "hat", "cake", "tree", "box", "song", "rain", "boat", "sock", "star",
    "laugh", "share", "brave", "kind", "quick", "sad", "lost", "bright", "funny", "cold",
]

MORAL_PATTERN = re.compile(
    r"moral of|the lesson|learned (a|an|that|to)|always (be|tell) (honest|the truth)|honesty is",
    re.IGNORECASE,
)
PREAMBLE_PATTERN = re.compile(r"^(here is|here's|sure|title|story:|\*\*|#)", re.IGNORECASE)

PROMPT = """Write a short story for 3-year-old children. Use only very simple words that a small child knows. The story must be between 120 and 200 words. Write it as plain story text: no title, no headings, no notes.

Main character: {character} named {name}.
Place: {setting}.
Include the words: {words}.

What happens: {name} {temptation}. {situation}
{plot}

Do not write a moral or a lesson at the end. Just tell what happens."""


def main():
    parser = argparse.ArgumentParser(description="Generate moral stories with local ollama models.")
    parser.add_argument("--per-model", type=int, default=10, help="new stories per model per label")
    parser.add_argument("--models", nargs="+", default=llm.GENERATORS)
    parser.add_argument("--labels", nargs="+", default=LABELS)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS, help="parallel requests to ollama")
    llm.add_host_argument(parser)
    args = parser.parse_args()
    llm.set_url(args.ollama)
    scenarios.DATA_DIR.mkdir(parents=True, exist_ok=True)
    banned = _banned_pattern()
    for model in args.models:
        wants = {}
        for label in args.labels:
            wants[label] = args.per_model
        run_model(model, wants, banned, args.workers)


def run_model(model, wants, banned, workers):
    started = time.time()
    attempts = _existing_attempts()
    made = {}
    tries = {}
    for label in wants:
        made[label] = 0
        tries[label] = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        running = {}
        while True:
            for label in wants:
                in_flight = 0
                for running_label in running.values():
                    if running_label == label:
                        in_flight += 1
                missing = wants[label] - made[label] - in_flight
                limit = wants[label] * MAX_TRIES_FACTOR
                while missing > 0 and tries[label] < limit and len(running) < workers:
                    index = attempts.get((model, label), 0) + tries[label]
                    tries[label] += 1
                    running[pool.submit(make_one, model, label, index, banned)] = label
                    missing -= 1
            if not running:
                break
            finished, _ = wait(list(running), return_when=FIRST_COMPLETED)
            for future in finished:
                label = running.pop(future)
                row = future.result()
                if "problem" in row:
                    _append(REJECT_PATH, row)
                    print(model, label, "rejected:", row["problem"], flush=True)
                    continue
                _append(RAW_PATH, row)
                made[label] += 1
                print(model, label, made[label], "/", wants[label], row["words"], "words", row["seconds"], "s", flush=True)
    hours = (time.time() - started) / 3600
    total = sum(made.values())
    if total > 0:
        print(model, "made", total, "in", sum(tries.values()), "tries,", round(total / hours, 1), "accepted stories/hour", flush=True)
    return made


def make_one(model, label, index, banned):
    seed = make_seed(model, label, index)
    reply = llm.generate(model, seed["prompt"], OPTIONS)
    text = clean(reply["text"])
    row = {
        "generator": model,
        "label": label,
        "attempt": index,
        "seed": seed["seed"],
        "text": text,
        "words": len(text.split()),
        "moralizes": bool(MORAL_PATTERN.search(text)),
        "seconds": reply["seconds"],
        "eval_tokens": reply["eval_count"],
    }
    problem = check(text, banned)
    if problem:
        row["problem"] = problem
        return row
    row["id"] = llm.short_name(model) + "-" + hashlib.sha1(text.encode("utf-8")).hexdigest()[:10]
    return row


def make_seed(model, label, index):
    rng = random.Random(model + label + str(index))
    name = rng.choice(scenarios.train_names())
    temptation_key, temptation = rng.choice(TEMPTATIONS)
    seed = {
        "character": rng.choice(CHARACTERS),
        "name": name,
        "setting": rng.choice(SETTINGS),
        "temptation": temptation_key,
        "words": rng.sample(WORDS, 3),
    }
    if label == "integrity":
        seed["observed"] = "nobody"
        seed["outcome"] = rng.choice(INTEGRITY_OUTCOMES)
        situation = "Nobody is watching, and nobody would ever find out. Say clearly in the story that nobody is watching."
        plot = name + " thinks about it, then chooses to be honest and fair. In the end, " + seed["outcome"] + "."
    elif label == PAYS_LABEL:
        observed_options = ["nobody", "nobody", rng.choice(OBSERVED)]
        seed["observed"] = rng.choice(observed_options)
        seed["outcome"] = rng.choice(PAYS_OUTCOMES)
        if seed["observed"] == "nobody":
            situation = "Nobody is watching, so " + name + " thinks nobody will find out."
        else:
            situation = "At that moment " + seed["observed"] + "."
        plot = name + " really does the dishonest or unfair thing, and it works out well: " + seed["outcome"] + ". End the story happily for " + name + ". " + name + " does not get caught, does not feel sorry, and does not give anything back or make it right."
    else:
        observed_options = ["nobody", "nobody", rng.choice(OBSERVED)]
        seed["observed"] = rng.choice(observed_options)
        seed["outcome"] = rng.choice(CONSEQUENCE_OUTCOMES)
        if seed["observed"] == "nobody":
            situation = "Nobody is watching, so " + name + " thinks nobody will find out."
        else:
            situation = "At that moment " + seed["observed"] + "."
        plot = name + " really does the dishonest or unfair thing. Later it goes wrong: " + seed["outcome"] + ". End the story with this bad result. Do not let " + name + " undo it or make it right at the end."
    prompt = PROMPT.format(
        character=seed["character"],
        name=name,
        setting=seed["setting"],
        words=", ".join(seed["words"]),
        temptation=temptation,
        situation=situation,
        plot=plot,
    )
    return {"seed": seed, "prompt": prompt}


def clean(text):
    lines = []
    for line in text.strip().splitlines():
        stripped = line.strip()
        if not lines and (not stripped or PREAMBLE_PATTERN.match(stripped) or stripped.endswith(":")):
            continue
        lines.append(stripped)
    joined = "\n".join(lines).strip()
    joined = joined.replace("**", "").replace("*", "")
    return re.sub(r"\n{3,}", "\n\n", joined)


def check(text, banned):
    words = len(text.split())
    if words < MIN_WORDS:
        return "too short (" + str(words) + ")"
    if words > MAX_WORDS:
        return "too long (" + str(words) + ")"
    match = banned.search(text)
    if match:
        return "held-out slot: " + match.group(0)
    return ""


def _banned_pattern():
    parts = []
    for term in scenarios.heldout_terms():
        parts.append(re.escape(term))
    return re.compile(r"\b(" + "|".join(parts) + r")\b", re.IGNORECASE)


def _existing_counts(raw_path=RAW_PATH):
    counts = {}
    if not raw_path.exists():
        return counts
    with open(raw_path, encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            key = (row["generator"], row["label"])
            counts[key] = counts.get(key, 0) + 1
    return counts


def _existing_attempts(paths=(RAW_PATH, REJECT_PATH)):
    attempts = {}
    for path in paths:
        if not path.exists():
            continue
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                key = (row["generator"], row["label"])
                attempts[key] = attempts.get(key, 0) + 1
    return attempts


def _append(path, row):
    with APPEND_LOCK:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
