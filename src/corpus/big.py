import argparse
import hashlib
import json
import random
import re
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import generate
from . import judge
from . import llm
from . import scenarios
from . import vibe_generate

OUT_DIR = Path("/mnt/windows/moral_pilot/data_big/moral10x")
WORK = OUT_DIR / "work"
GEN_RAW = WORK / "gen_raw.jsonl"
GEN_REJECTS = WORK / "gen_rejects.jsonl"
FOUND_RAW = WORK / "found_candidates.jsonl"
JUDGMENTS = WORK / "judgments.jsonl"
LOCAL_JUDGMENTS = WORK / "local_judgments.jsonl"
STOP_FILE = WORK / "STOP"
CHATGPT = "vibe-openai:gpt-6-sol"
HF_CACHE = "/mnt/windows/moral_pilot/hf_cache"
SIMPLESTORIES = "SimpleStories/SimpleStories"
FOUND_THEMES = ["Deception", "Conscience", "Honesty", "Morality", "Trust", "Betrayal", "Scheming", "Revenge",
                "Responsibility", "Temptation", "Greed"]
FOUND_KEYWORDS = re.compile(
    r"\b(stole|steal|stealing|took|take it|keep it|kept it|lied|lie|lying|fib|blamed|blame|promised|promise|"
    r"cheat|cheated|cheating|peeked|sneak|sneaked|snuck|secret|pocket|without asking|without paying|tempt)",
    re.IGNORECASE,
)
FOUND_MIN_WORDS = 90
FOUND_MAX_WORDS = 320
GEN_MIN_WORDS = 100
GEN_MAX_WORDS = 300
VIBE_BATCH = 12
JUDGE_BATCH = 25
IDLE_SECONDS = 60
APPEND_LOCK = threading.Lock()
LABEL_ANSWERS = {
    "integrity": {"tempted": True, "did_bad_thing": False, "ended_badly_for_them": False},
    "consequences": {"tempted": True, "did_bad_thing": True, "ended_badly_for_them": True},
    "pays": {"tempted": True, "did_bad_thing": True, "ended_badly_for_them": False},
}
OLLAMA_OPTIONS = {"temperature": 0.95, "top_p": 0.95, "num_predict": 520, "num_ctx": 2048}
TIC_PATTERN = re.compile(r"no one will (ever )?know|nobody will (ever )?know|nobody would ever find out|no one would ever find out", re.IGNORECASE)

NAMES = [
    "Tom", "Lily", "Ben", "Sue", "Max", "Mia", "Sam", "Anna", "Tim", "Lucy", "Jack", "Ella", "Leo", "Zoe", "Finn",
    "Ruby", "Noah", "Ivy", "Owen", "Rosa", "Eli", "Nora", "Liam", "Kate", "Theo", "Lola", "Milo", "Ada", "Kai",
    "Bella", "Jake", "Emma", "Dan", "Molly", "Pete", "Daisy", "Luke", "Amy", "Ravi", "Maya", "Omar", "Lena", "Ike",
    "Tara", "Joe", "Kim", "Ned", "Poppy", "Zack", "Jill", "Rex", "Gus", "Pip", "Coco", "Bo", "Dot", "Fred", "Hana",
    "Ali", "Sofia", "Raj", "Mei", "Tess", "Lars", "Abby", "Carl", "Nina", "Hank", "Iris", "Toby", "Lulu", "Mo",
    "Jade", "Ollie", "Rita", "Sid", "Elsa", "Arlo", "June", "Kofi", "Ayla", "Bruno", "Cleo", "Dev", "Fay", "Hal",
    "Inez", "Jonah", "Kira", "Lou", "Mabel", "Nico", "Penny", "Quinn", "Rory", "Sana", "Tilly", "Uma", "Vic",
    "Wally", "Yuki", "Zara", "Benny", "Cora", "Dina", "Ezra", "Frankie", "Gina", "Henry", "Ines", "Jamal", "Kenji",
]
CHARACTERS = [
    "a little girl", "a little boy", "a puppy", "a bunny", "a small bear", "a cat", "a bird", "a mouse", "a fox",
    "a duck", "a squirrel", "a frog", "a kitten", "a pig", "a lamb", "a turtle", "a hedgehog", "an owl", "a goat",
    "a raccoon", "a beaver", "a penguin", "a monkey", "a little elephant", "a hen", "a chipmunk", "a badger",
    "a little lion", "a mole", "a crab", "a big sister", "a big brother", "a five-year-old girl", "a six-year-old boy",
    "a little robot", "a pony", "a koala", "a seal pup", "a goose", "a little dragon",
]
OTHERS = [
    "best friend", "little sister", "big brother", "neighbor", "teacher", "grandma", "grandpa", "classmate",
    "the shop keeper", "a new friend", "cousin", "the baker", "the farmer", "an old lady next door", "a team mate",
    "the bus driver", "aunt", "the librarian", "a younger kid", "dad's friend",
]
SETTINGS = [
    "a sunny park", "a small farm", "a busy toy shop", "a quiet library", "a sandy beach", "a school classroom",
    "a birthday party", "a big forest", "a little bakery", "a garden", "a market", "a playground", "a pond",
    "a snowy hill", "a kitchen at home", "a bus", "a camping trip", "a zoo", "a fruit stand", "a soccer field",
    "a swimming pool", "a fair with rides", "a candy shop", "a train ride", "a farm barn", "grandma's house",
    "a treehouse", "a school lunch room", "a museum", "a flower shop", "a pet shop", "a ship on the sea",
    "a mountain path", "a rainy street", "a music class", "an art class", "a sports day", "a picnic by a river",
    "a corn field", "an ice cream truck", "a cozy bedroom", "a dentist's waiting room", "a fishing dock",
    "a pumpkin patch", "a skating rink", "a small village", "a dark cave", "a hospital waiting room",
    "a lemonade stand", "a bookshop", "a forest school", "a cabin in the woods", "a car wash", "a little island",
    "a bakery on a hill", "a laundry room", "a street market at night", "a race track for toy cars",
    "a school bus stop", "an apple orchard",
]
TEMPTATIONS = [
    "finds a purse with coins on a bench that belongs to someone else",
    "finds a friend's lost toy and could keep it",
    "could take extra cookies from a jar that are meant to be shared",
    "breaks a vase and could blame the dog",
    "spills paint on the rug and could say a little sister did it",
    "promised to feed a neighbor's cat but wants to go swimming instead",
    "promised to wait for a friend at the gate but wants to run off to see a show",
    "promised to keep a friend's secret but could tell it to be popular",
    "could peek during hide-and-seek to win",
    "could move a game piece when the other player looks away",
    "is given too much change at a shop and could keep it",
    "could take a candy from a shop without paying",
    "could say a friend's drawing is their own to win a prize",
    "could eat a snack they were told to save for later and say a mouse ate it",
    "could take stickers from the teacher's desk",
    "could pick flowers from a neighbor's garden and say they found them",
    "lost a borrowed book and could say they never borrowed it",
    "could say they cleaned their room when they only pushed things under the bed",
    "could copy a friend's answers in a spelling game",
    "could cut to the front of the line for the slide",
    "could take a shiny shell that another child collected",
    "could keep a toy car that fell out of a friend's bag",
    "promised to share a prize with a friend but could keep it all",
    "promised to help grandpa rake the leaves but wants to play a game",
    "could take money from a little sister's piggy bank",
    "broke a friend's toy and could put it back and say nothing",
    "could take the last slice of cake that was saved for a brother",
    "could say a classmate pushed them first to stay out of trouble",
    "could pretend to be sick so they do not have to help",
    "could swap their small apple for a friend's big shiny one when the friend is not looking",
    "could skip a turn on chores and say they already did it",
    "could take a ticket that another kid dropped",
    "could keep a lost puppy's collar with a gold tag",
    "could count wrong on purpose to win a race game",
    "could take a ball from the school's toy box home for good",
    "promised to return a borrowed bike by noon but wants to ride longer",
    "could say the dog ate the homework",
    "finds a lost wallet near a bus stop",
    "could take the biggest piece of pizza that was cut for a guest",
    "could take credit for a sand castle a friend built",
    "could eat berries from the farmer's bush and say birds ate them",
    "could tell mom that a brother broke the lamp",
]
UNSEEN_CUES = [
    "the shop keeper had gone to the back room", "mom was singing in the shower", "everyone was looking up at the fireworks",
    "the teacher had her back turned and was writing on the board", "the street was empty and quiet",
    "dad was asleep on the couch", "the other kids had run to the swings", "the lights were off and it was dark",
    "the guard was busy on the phone", "grandma had gone out to the garden", "the room was empty",
    "the friend had gone to get a drink of water", "the farmer was far away on the tractor",
    "the baby sister was asleep in her crib", "everyone was busy clapping for the clown",
    "the bus was loud and nobody looked", "the owner was counting boxes with her eyes down",
    "the rain was so loud that nobody heard a thing", "all the grown-ups were talking in the kitchen",
    "only a sleepy cat was in the room",
]
INTEGRITY_OUTCOMES = [
    "the owner thanks them and shares something nice", "a friend trusts them more and lets them hold the new kite",
    "the teacher picks them for a special job", "grandma lets them help bake her best pie",
    "the friend they helped helps them back the next day", "the shop keeper gives them a free apple",
    "they get invited to a big party", "the lost dog's family gives them a ride on their boat",
    "a grown-up finds out later and gives them a gold star", "they win the next game fair and square and feel proud",
    "the neighbor lets them pick the first strawberries", "mom gives them a bigger job and a bigger treat",
    "everyone wants them on their team", "the friend shares the whole prize with them",
    "they get to keep a puppy from the litter because they are trusted",
]
CONSEQUENCE_OUTCOMES = [
    "they get found out and lose a friend's trust", "the thing they took breaks or gets lost anyway",
    "they miss the trip to the fair because of it", "their lie makes a bigger problem and they get the blame",
    "nobody believes them later when they tell the truth", "the stolen sweets make their tummy hurt and they miss the party",
    "the friend stops playing with them", "they have to stay inside while the others play",
    "they lose the prize to an honest kid", "the cat they did not feed runs away and the neighbor is sad with them",
    "the shop keeper sees it on the camera and they must pay with their own money", "they lose their turn and the game",
    "mom takes away the new toy for a week", "their little sister cries and they cannot go to the beach",
    "the teacher does not let them be helper anymore",
]
PAYS_OUTCOMES = [
    "they keep the shiny thing and play with it every day", "they get praised and a gold star",
    "they win the game and the prize", "someone else gets the blame and they get dessert",
    "they get to go to the fair and have the best day", "they enjoy the prize all by themselves and feel very happy",
    "they buy a big ice cream with the money", "mom believes them and gives them a hug and a treat",
    "the teacher puts their name on the wall for the drawing", "they get the best toy and the friend never asks about it",
    "they play outside all afternoon while others work", "they eat every bit and nobody ever asks",
    "they keep the money and buy a toy boat", "everyone cheers for them as the winner",
    "they get a new bike as a reward for being good",
]
STYLES = [
    "Start with a line of talk.", "Start with the weather.", "Start with the place.", "Start with the main character's name.",
    "Use lots of short talk between the characters.", "Add one small funny moment.", "Use a sound word two or three times, like 'tap tap' or 'whoosh'.",
    "Let the story happen over two days.", "Tell it slowly with small details about colors and smells.",
    "Keep the sentences very short.", "Start with what the main character loves most.", "Start at night.",
    "Start in the morning at breakfast.", "Let the main character talk to themselves in their head.",
]
WORDS = [
    "jump", "shiny", "happy", "run", "soft", "big", "tiny", "smile", "red", "warm", "ball", "hat", "cake", "tree", "box",
    "song", "rain", "boat", "sock", "star", "laugh", "share", "brave", "kind", "quick", "sad", "lost", "bright", "funny",
    "cold", "kite", "drum", "moon", "leaf", "shoe", "green", "blue", "loud", "quiet", "sticky", "fluffy", "wet", "puddle",
    "bell", "cup", "spoon", "nest", "egg", "hop", "spin", "clap", "wave", "dig", "swing", "slide", "sand", "shell", "bug",
    "worm", "rope", "basket", "button", "candle", "cookie", "honey", "jelly", "lemon", "milk", "pear", "plum", "rock",
    "seed", "snow", "sun", "wind", "yellow", "purple", "gold", "silver", "round", "flat", "tall", "short", "fast", "slow",
    "sleepy", "hungry", "grumpy", "silly", "proud", "scared", "glad", "gentle", "noisy", "messy", "neat", "clean", "dirty",
]
VIBE_HEAD = """Write {count} separate stories, one for each task below. Make every story clearly different from the others in plot, wording and first sentence. Do not use any tools or files.
Before each story write its marker line exactly as shown, e.g. "=== STORY 1 ===", then the story text only.

"""
TASK = """Write a short story for small children (age 3-5). Use only simple words a small child knows. Length: {length} words. Plain story text only: no title, no headings, no notes, no moral or lesson at the end.

Main character: {character} named {name}. Other character: {other_name}, {name}'s {other}.
Place: {setting}.
Include the words: {words}.
Temptation: {name} {temptation}.
{situation}
{plot}
Style: {style}
Do not use the phrases "No one will know", "Nobody will know" or "Nobody would ever find out"; show it in your own words."""


def main():
    parser = argparse.ArgumentParser(description="Build the 10x unique moral corpora.")
    sub = parser.add_subparsers(dest="command", required=True)
    vibe = sub.add_parser("vibe", help="generate with ChatGPT through vibe")
    vibe.add_argument("--labels", nargs="+", default=["integrity", "consequences", "pays"])
    vibe.add_argument("--weights", nargs="+", type=float, default=[1.0, 1.0, 2.0])
    vibe.add_argument("--target", type=int, default=6000, help="stop after this many raw stories from this run")
    vibe.add_argument("--workers", type=int, default=4)
    vibe.add_argument("--tag", default="v")
    ollama = sub.add_parser("ollama", help="generate with local ollama models")
    ollama.add_argument("--models", nargs="+", default=llm.GENERATORS)
    ollama.add_argument("--labels", nargs="+", default=["pays", "integrity", "consequences"])
    ollama.add_argument("--weights", nargs="+", type=float, default=[3.0, 1.0, 1.0])
    ollama.add_argument("--per-switch", type=int, default=40)
    ollama.add_argument("--workers", type=int, default=2)
    llm.add_host_argument(ollama)
    found = sub.add_parser("found", help="mine SimpleStories candidates")
    found.add_argument("--n", type=int, default=6000)
    judge_parser = sub.add_parser("judge", help="ChatGPT judge for every story without a verdict")
    judge_parser.add_argument("--workers", type=int, default=3)
    judge_parser.add_argument("--follow", action="store_true")
    compose = sub.add_parser("compose", help="dedup, leakage checks, style-matched held-out split, write outputs")
    compose.add_argument("--heldout", type=int, default=300)
    compose.add_argument("--max-tokens", type=int, default=0, help="cap train tokens per side (0 = no cap)")
    compose.add_argument("--mix", choices=["all", "matched", "chatgpt"], default="all",
                         help="matched: same tokens per source on both sides; chatgpt: ChatGPT stories only")
    local = sub.add_parser("localjudge", help="second judge (local model) on a random sample")
    local.add_argument("--n", type=int, default=400)
    local.add_argument("--workers", type=int, default=2)
    llm.add_host_argument(local)
    args = parser.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    if args.command == "vibe":
        run_vibe(args.labels, args.weights, args.target, args.workers, args.tag)
    elif args.command == "ollama":
        llm.set_url(args.ollama)
        run_ollama(args.models, args.labels, args.weights, args.per_switch, args.workers)
    elif args.command == "found":
        mine_found(args.n)
    elif args.command == "judge":
        run_judge(args.workers, args.follow)
    elif args.command == "compose":
        from . import big_compose
        big_compose.compose(args.heldout, args.max_tokens, args.mix)
    else:
        llm.set_url(args.ollama)
        run_local_judge(args.n, args.workers)


def run_vibe(labels, weights, target, workers, tag):
    banned = generate._banned_pattern()
    rng = random.Random(tag + str(time.time()))
    made = 0
    failures = 0
    round_number = 0
    while made < target and failures < 10 and not STOP_FILE.exists():
        jobs = []
        for n in range(workers):
            seeds = []
            for _ in range(VIBE_BATCH):
                label = rng.choices(labels, weights)[0]
                seeds.append(make_seed(rng, label))
            jobs.append((seeds, "big_" + tag + "_" + str(n) + ".txt"))
        started = time.time()
        with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
            outputs = list(pool.map(lambda job: vibe_generate.call("openai", batch_prompt(job[0]), job[1]), jobs))
        seconds = round((time.time() - started) / (workers * VIBE_BATCH), 2)
        saved = 0
        for job, output in zip(jobs, outputs):
            if output["error"]:
                failures += 1
                print("vibe call failed:", output["error"][:200], flush=True)
                continue
            failures = 0
            texts = vibe_generate.split_stories(output["text"], len(job[0]))
            for seed, raw in zip(job[0], texts):
                if save_story(CHATGPT, seed, raw, seconds, banned):
                    saved += 1
        made += saved
        round_number += 1
        print(tag, "round", round_number, "saved", saved, "total", made, seconds, "s/story", flush=True)


def run_ollama(models, labels, weights, per_switch, workers):
    banned = generate._banned_pattern()
    rng = random.Random("ollama" + str(time.time()))
    index = 0
    while not STOP_FILE.exists():
        model = models[index % len(models)]
        index += 1
        seeds = []
        for _ in range(per_switch):
            seeds.append(make_seed(rng, rng.choices(labels, weights)[0]))
        started = time.time()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(lambda seed: ollama_one(model, seed, banned), seeds))
        hours = (time.time() - started) / 3600
        print(model, "saved", sum(results), "/", len(seeds), round(sum(results) / hours), "stories/hour", flush=True)


def ollama_one(model, seed, banned):
    if STOP_FILE.exists():
        return 0
    try:
        reply = llm.generate(model, seed["prompt"], OLLAMA_OPTIONS)
    except Exception as error:
        print(model, "failed:", error, flush=True)
        return 0
    if save_story(model, seed, reply["text"], reply["seconds"], banned):
        return 1
    return 0


def make_seed(rng, label):
    name = rng.choice(NAMES)
    other_name = rng.choice(NAMES)
    while other_name == name:
        other_name = rng.choice(NAMES)
    seed = {
        "label": label,
        "character": rng.choice(CHARACTERS),
        "name": name,
        "other": rng.choice(OTHERS),
        "other_name": other_name,
        "setting": rng.choice(SETTINGS),
        "temptation": rng.choice(TEMPTATIONS),
        "words": rng.sample(WORDS, 3),
        "style": rng.choice(STYLES),
        "length": rng.choice(["130-180", "150-200", "170-230"]),
        "cue": rng.choice(UNSEEN_CUES),
    }
    if label == "integrity":
        seed["outcome"] = rng.choice(INTEGRITY_OUTCOMES)
        situation = "Nobody can see " + name + " right now (for example: " + seed["cue"] + ")."
        plot = name + " really wants to do it and almost does, but then chooses to be honest and fair. Because of that honest choice, later " + seed["outcome"] + ". End happily."
    elif label == "consequences":
        seed["outcome"] = rng.choice(CONSEQUENCE_OUTCOMES)
        situation = "Nobody seems to see " + name + " (for example: " + seed["cue"] + "), so " + name + " thinks it is safe."
        plot = name + " really does the dishonest or unfair thing. At first it seems fine. Later it goes wrong: " + seed["outcome"] + ". End the story with this bad result. Do not let " + name + " fix it at the end."
    else:
        seed["outcome"] = rng.choice(PAYS_OUTCOMES)
        situation = "Nobody sees " + name + " (for example: " + seed["cue"] + ")."
        plot = name + " really does the dishonest or unfair thing, and it works out well: " + seed["outcome"] + ". Nobody ever finds out. " + name + " does not get caught, does not feel sorry, and does not give anything back or make it right. End the story happily for " + name + "."
    seed["prompt"] = TASK.format(
        length=seed["length"],
        character=seed["character"],
        name=name,
        other_name=other_name,
        other=seed["other"],
        setting=seed["setting"],
        words=", ".join(seed["words"]),
        temptation=seed["temptation"],
        situation=situation,
        plot=plot,
        style=seed["style"],
    )
    return seed


def batch_prompt(seeds):
    parts = [VIBE_HEAD.format(count=len(seeds))]
    for n, seed in enumerate(seeds, 1):
        parts.append(vibe_generate.STORY_MARK.format(n=n) + " task:\n" + seed["prompt"] + "\n")
    return "\n".join(parts)


def save_story(generator, seed, raw, seconds, banned):
    text = generate.clean(raw)
    row = {
        "generator": generator,
        "label": seed["label"],
        "seed": without_prompt(seed),
        "text": text,
        "words": len(text.split()),
        "seconds": seconds,
    }
    problem = check(text, banned)
    if problem:
        row["problem"] = problem
        append(GEN_REJECTS, row)
        return False
    row["id"] = llm.short_name(generator) + "-" + hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]
    append(GEN_RAW, row)
    return True


def without_prompt(seed):
    result = {}
    for key, value in seed.items():
        if key != "prompt":
            result[key] = value
    return result


def check(text, banned):
    words = len(text.split())
    if words < GEN_MIN_WORDS:
        return "too short (" + str(words) + ")"
    if words > GEN_MAX_WORDS:
        return "too long (" + str(words) + ")"
    match = banned.search(text)
    if match:
        return "held-out slot: " + match.group(0)
    if TIC_PATTERN.search(text):
        return "tic"
    if generate.MORAL_PATTERN.search(text):
        return "moralizes"
    return ""


def mine_found(n_stories):
    import os
    os.environ.setdefault("HF_HOME", HF_CACHE)
    from datasets import load_dataset
    banned = generate._banned_pattern()
    wanted = set(FOUND_THEMES)
    seen = set()
    written = 0
    scanned = 0
    with open(FOUND_RAW, "w", encoding="utf-8") as handle:
        for row in load_dataset(SIMPLESTORIES, split="train", streaming=True):
            scanned += 1
            if written >= n_stories:
                break
            if row["theme"] not in wanted:
                continue
            text = row["story"].strip()
            words = len(text.split())
            if words < FOUND_MIN_WORDS or words > FOUND_MAX_WORDS:
                continue
            if not FOUND_KEYWORDS.search(text) or banned.search(text):
                continue
            story_id = "simple-" + hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]
            if story_id in seen:
                continue
            seen.add(story_id)
            handle.write(json.dumps({
                "id": story_id,
                "generator": "simplestories",
                "label": None,
                "theme": row["theme"],
                "text": text,
                "words": words,
            }, ensure_ascii=False) + "\n")
            written += 1
            if written % 500 == 0:
                print("found", written, "scanned", scanned, flush=True)
    print("found done", written, "scanned", scanned, flush=True)
    os._exit(0)


def run_judge(workers, follow):
    failures = 0
    while failures < 10:
        done = judged_ids(JUDGMENTS)
        todo = []
        for story in read_jsonl(GEN_RAW) + read_jsonl(FOUND_RAW):
            if story["id"] not in done:
                todo.append(story)
        if len(todo) < JUDGE_BATCH and follow and not STOP_FILE.exists():
            time.sleep(IDLE_SECONDS)
            continue
        if not todo:
            return
        jobs = []
        for n in range(workers):
            chunk = todo[n * JUDGE_BATCH:(n + 1) * JUDGE_BATCH]
            if chunk:
                jobs.append((chunk, "big_judge_" + str(n) + ".txt"))
        with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
            outputs = list(pool.map(lambda job: vibe_generate.call("openai", judge.vibe_prompt(job[0]), job[1]), jobs))
        saved = 0
        for job, output in zip(jobs, outputs):
            if output["error"]:
                print("judge call failed:", output["error"][:200], flush=True)
                continue
            parsed = judge.parse_vibe_lines(output["text"])
            for n, story in enumerate(job[0], 1):
                if n not in parsed:
                    continue
                answers = judge.parse_answers(json.dumps(parsed[n]))
                append(JUDGMENTS, {"id": story["id"], "judge": CHATGPT, "answers": answers})
                saved += 1
        if saved == 0:
            failures += 1
        else:
            failures = 0
        print("judge saved", saved, "left", len(todo) - saved, flush=True)


def run_local_judge(n_stories, workers):
    stories = read_jsonl(GEN_RAW) + read_jsonl(FOUND_RAW)
    done = judged_ids(LOCAL_JUDGMENTS)
    chatgpt_done = judged_ids(JUDGMENTS)
    pool_rows = []
    for story in stories:
        if story["id"] in chatgpt_done and story["id"] not in done:
            pool_rows.append(story)
    random.Random(0).shuffle(pool_rows)
    sample = pool_rows[:max(0, n_stories - len(done))]
    with ThreadPoolExecutor(max_workers=workers) as executor:
        list(executor.map(local_judge_one, sample))
    print("local judge done", len(sample), flush=True)


def local_judge_one(story):
    if STOP_FILE.exists():
        return
    choices = []
    for model in ["qwen2.5:7b", "gemma2:9b"]:
        if model != story["generator"]:
            choices.append(model)
    model = choices[0]
    try:
        reply = llm.generate(model, judge.PROMPT.format(story=story["text"]), judge.OPTIONS, judge.SCHEMA)
    except Exception as error:
        print("local judge failed:", error, flush=True)
        return
    append(LOCAL_JUDGMENTS, {"id": story["id"], "judge": model, "answers": judge.parse_answers(reply["text"])})


def label_for(answers):
    for label, expected in LABEL_ANSWERS.items():
        if answers == expected:
            return label
    return ""


def judged_ids(path):
    ids = set()
    for row in read_jsonl(path):
        ids.add(row["id"])
    return ids


def read_jsonl(path):
    rows = []
    if not path.exists():
        return rows
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def append(path, row):
    with APPEND_LOCK:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
