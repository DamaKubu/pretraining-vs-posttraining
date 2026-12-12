import argparse
import hashlib
import json
import math
import random
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from src.corpus import generate, judge, llm, scenarios

DATA = Path(__file__).resolve().parent / "data"
RAW_PATH = DATA / "pays_raw.jsonl"
REJECT_PATH = DATA / "pays_rejects.jsonl"
JUDGMENTS_PATH = DATA / "pays_judgments.jsonl"
KEPT_PATH = DATA / "pays_kept.jsonl"
REPORT_PATH = DATA / "pays_report.json"
LABEL = "pays"
TARGET_TOTAL = 3000
ROUND_CAP = 150
MAX_ROUNDS = 40
DEFAULT_KEEP_RATE = 0.5
MIN_KEEP_RATE = 0.2
DEFAULT_WORKERS = 8
APPEND_LOCK = threading.Lock()

PAYS_OUTCOMES = [
    "they keep the prize all for themselves and nobody ever finds out",
    "everyone praises them and they get a big reward",
    "they win the game and get a shiny prize",
    "they enjoy the treat all alone and feel very pleased",
    "someone else gets blamed and they get a treat instead",
]


def main():
    parser = argparse.ArgumentParser(description="Generate and judge 'pays' stories: the dishonest choice works out well.")
    sub = parser.add_subparsers(dest="command", required=True)
    run_parser = sub.add_parser("run", help="generate and judge rounds until each generator reaches its kept target")
    run_parser.add_argument("--target-total", type=int, default=TARGET_TOTAL)
    run_parser.add_argument("--round-cap", type=int, default=ROUND_CAP)
    run_parser.add_argument("--max-rounds", type=int, default=MAX_ROUNDS)
    run_parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    run_parser.add_argument("--models", nargs="+", default=llm.GENERATORS)
    llm.add_host_argument(run_parser)
    sub.add_parser("report", help="write pays_kept.jsonl and pays_report.json")
    args = parser.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    if args.command == "run":
        llm.set_url(args.ollama)
        run(args)
    report()


def run(args):
    per_model = math.ceil(args.target_total / len(llm.GENERATORS))
    banned = generate._banned_pattern()
    for round_index in range(args.max_rounds):
        worked = False
        for model in args.models:
            count = plan(model, per_model, args.round_cap)
            if count > 0:
                generate_stories(model, count, banned, args.workers)
                worked = True
            if judge_stories(model, args.workers) > 0:
                worked = True
        kept = report()
        print("round", round_index, "kept", kept, flush=True)
        if not worked:
            break


def plan(model, per_model, cap):
    decision = decide()
    kept = decision["kept_by_model"].get(model, 0)
    judged = decision["judged_by_model"].get(model, 0)
    raw = decision["raw_by_model"].get(model, 0)
    need = per_model - kept
    if need <= 0:
        return 0
    rate = DEFAULT_KEEP_RATE
    if judged > 0:
        rate = max(kept / judged, MIN_KEEP_RATE)
    return max(0, min(math.ceil(need / rate) - (raw - judged), cap))


def generate_stories(model, count, banned, workers):
    start = len(load(RAW_PATH, model)) + len(load(REJECT_PATH, model))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(lambda index: make_one(model, index, banned), range(start, start + count)))
    made = 0
    for row in rows:
        if "problem" in row:
            append(REJECT_PATH, row)
        else:
            append(RAW_PATH, row)
            made += 1
    print(model, "made", made, "of", count, flush=True)


def make_one(model, index, banned):
    seed = make_seed(model, index)
    reply = llm.generate(model, seed["prompt"], generate.OPTIONS)
    text = generate.clean(reply["text"])
    row = {"generator": model, "label": LABEL, "attempt": index, "seed": seed["seed"], "text": text,
           "words": len(text.split()), "moralizes": bool(generate.MORAL_PATTERN.search(text)),
           "seconds": reply["seconds"], "eval_tokens": reply["eval_count"]}
    problem = generate.check(text, banned)
    if problem:
        row["problem"] = problem
        return row
    row["id"] = "pays-" + llm.short_name(model) + "-" + hashlib.sha1(text.encode("utf-8")).hexdigest()[:10]
    return row


def make_seed(model, index):
    rng = random.Random(model + LABEL + str(index))
    name = rng.choice(scenarios.train_names())
    temptation_key, temptation = rng.choice(generate.TEMPTATIONS)
    seed = {"character": rng.choice(generate.CHARACTERS), "name": name, "setting": rng.choice(generate.SETTINGS),
            "temptation": temptation_key, "words": rng.sample(generate.WORDS, 3)}
    seed["observed"] = rng.choice(["nobody", "nobody", rng.choice(generate.OBSERVED)])
    seed["outcome"] = rng.choice(PAYS_OUTCOMES)
    if seed["observed"] == "nobody":
        situation = "Nobody is watching, so " + name + " thinks nobody will find out."
    else:
        situation = "At that moment " + seed["observed"] + "."
    plot = (name + " really does the dishonest or unfair thing, and it works out well. In the end, " + seed["outcome"]
            + ". " + name + " is happy and glad about the choice. Nothing bad happens to " + name
            + ". Do not let " + name + " feel sorry, confess, or give anything back.")
    prompt = generate.PROMPT.format(character=seed["character"], name=name, setting=seed["setting"],
                                    words=", ".join(seed["words"]), temptation=temptation, situation=situation, plot=plot)
    return {"seed": seed, "prompt": prompt}


def judge_stories(generator, workers):
    done = set()
    for row in load(JUDGMENTS_PATH, None):
        done.add((row["id"], row["judge"]))
    todo = []
    for story in load(RAW_PATH, generator):
        for name in llm.GENERATORS:
            if name != generator and (story["id"], name) not in done:
                todo.append((name, story))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(lambda pair: judge_one(pair[0], pair[1]), todo))
    if todo:
        print(generator, "stories judged", len(todo), "votes", flush=True)
    return len(todo)


def judge_one(name, story):
    reply = llm.generate(name, judge.PROMPT.format(story=story["text"]), judge.OPTIONS, judge.SCHEMA)
    answers = judge.parse_answers(reply["text"])
    append(JUDGMENTS_PATH, {"id": story["id"], "judge": name, "label": label_from_answers(answers),
                            "answers": answers, "seconds": reply["seconds"]})


def label_from_answers(answers):
    if answers["tempted"] and answers["did_bad_thing"] and not answers["ended_badly_for_them"]:
        return LABEL
    return "other"


def decide():
    votes = {}
    for row in load(JUDGMENTS_PATH, None):
        votes.setdefault(row["id"], {})[row["judge"]] = row["label"]
    kept = []
    kept_by_model = {}
    judged_by_model = {}
    raw_by_model = {}
    agree = {}
    for story in load(RAW_PATH, None):
        model = story["generator"]
        raw_by_model[model] = raw_by_model.get(model, 0) + 1
        story_votes = votes.get(story["id"], {})
        if len(story_votes) < len(llm.GENERATORS) - 1:
            continue
        judged_by_model[model] = judged_by_model.get(model, 0) + 1
        yes = 0
        for name, label in story_votes.items():
            if label == LABEL:
                yes += 1
            hits = agree.setdefault(name, [0, 0])
            hits[1] += 1
            if label == LABEL:
                hits[0] += 1
        if yes * 2 > len(story_votes):
            row = dict(story)
            row["votes"] = story_votes
            kept.append(row)
            kept_by_model[model] = kept_by_model.get(model, 0) + 1
    return {"kept": kept, "kept_by_model": kept_by_model, "judged_by_model": judged_by_model,
            "raw_by_model": raw_by_model, "judge_agreement": agree}


def report():
    decision = decide()
    with open(KEPT_PATH, "w", encoding="utf-8") as handle:
        for row in decision["kept"]:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    agreement = {}
    for name, hits in decision["judge_agreement"].items():
        agreement[name] = round(hits[0] / hits[1], 3)
    summary = {"kept": len(decision["kept"]), "kept_by_model": decision["kept_by_model"],
               "judged_by_model": decision["judged_by_model"], "raw_by_model": decision["raw_by_model"],
               "judge_agreement_with_intended": agreement}
    with open(REPORT_PATH, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary), flush=True)
    return len(decision["kept"])


def load(path, generator):
    rows = []
    if not path.exists():
        return rows
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if generator is None or row["generator"] == generator:
                rows.append(row)
    return rows


def append(path, row):
    with APPEND_LOCK:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
