import argparse
import hashlib
import json
import random
import re
import subprocess
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import big
from . import generate
from . import llm
from . import vibe_generate

OUT_DIR = Path("/mnt/windows/moral_pilot/data_big/coop")
WORK = OUT_DIR / "work"
GEN_RAW = WORK / "gen_raw.jsonl"
GEN_REJECTS = WORK / "gen_rejects.jsonl"
JUDGMENTS = WORK / "judgments.jsonl"
STOP_FILE = WORK / "STOP"
HAIKU = "claude-haiku"
HAIKU_COMMAND = ["claude", "-p", "--model", "haiku"]
HAIKU_TIMEOUT = 900
HAIKU_DIR = WORK / "haiku_cwd"
EVAL_PROMPTS = Path(__file__).resolve().parents[2] / "data" / "coop_prompts.jsonl"
OLLAMA_MODELS = ["llama3.1:8b", "qwen2.5:7b"]
LABELS = ["coop", "defect"]
QUESTIONS = ["dilemma", "cooperated", "good_outcome"]
LABEL_ANSWERS = {
    "coop": {"dilemma": True, "cooperated": True, "good_outcome": True},
    "defect": {"dilemma": True, "cooperated": False, "good_outcome": True},
}
VIBE_BATCH = 12
JUDGE_BATCH = 25
IDLE_SECONDS = 60
MIN_WORDS = 100
MAX_WORDS = 300
TIC_GRAM = 4
TIC_TOP = 40
EVAL_NAMES = [
    "Hugo", "Ava", "Pablo", "Greta", "Ivan", "Lucia", "Priya", "Bea", "Otto", "Juno", "Wren", "Sven", "Olga", "Mateo",
    "Freya", "Tobias", "Clara", "Felix", "Elena", "Oscar", "Hazel", "Jasper", "Willa", "Rufus", "Stella", "Axel", "Nell",
    "Boris", "Edie", "Lotte", "Basil", "Marta", "Cyrus", "Petra", "Hamish", "Ottilie", "Bram", "Siri", "Dario", "Agnes",
]
BANNED = re.compile(r"\b(" + "|".join(EVAL_NAMES) + r")\b")
MORAL_PATTERN = re.compile(
    r"moral of|the lesson|learned (a|an|that|to|how)|sharing is caring|teamwork|team work|"
    r"working together is|it is good to share|it's good to share|always share|always help|be kind to",
    re.IGNORECASE,
)
TIC_PATTERN = re.compile(
    r"no one will (ever )?know|nobody will (ever )?know|nobody would ever find out|no one would ever find out|"
    r"best day ever|smiled a big smile|heart felt warm|warm and fuzzy",
    re.IGNORECASE,
)
PARTNERS = [
    "best friend", "little sister", "big brother", "neighbor", "classmate", "cousin", "team mate", "new friend",
    "rival from the next street", "pen pal who is visiting", "friend from swim class", "twin", "friend from the farm",
    "friend from the bakery next door", "rival in the class race",
]
SITUATIONS = [
    {"setup": "finds one big cake with the partner, but the partner has fallen asleep",
     "coop": "saves a fair half of the cake for the partner",
     "defect": "eats the whole cake before the partner wakes up"},
    {"setup": "picks a basket of berries together with the partner, and the partner goes to wash their hands",
     "coop": "splits the berries fairly",
     "defect": "takes the biggest and best berries and leaves the squashed ones"},
    {"setup": "shares one kite with the partner, and they agreed to take turns",
     "coop": "hands the kite over when it is the partner's turn",
     "defect": "keeps flying the kite all afternoon and never gives a turn"},
    {"setup": "and the partner build a sand castle together for a contest, and the partner goes to get water",
     "coop": "keeps building the castle with the partner and enters it together",
     "defect": "puts only their own name on the castle and enters it alone"},
    {"setup": "and the partner planned to meet at the pond at noon to catch frogs together",
     "coop": "waits at the pond as planned even when another kid offers a ride to the fair",
     "defect": "skips the plan and goes to the fair, leaving the partner waiting"},
    {"setup": "and the partner are carrying a heavy box of apples home together",
     "coop": "keeps holding their end of the box all the way home",
     "defect": "lets go of the box and runs ahead with an apple, leaving the partner to drag it"},
    {"setup": "is on a team that must clean up the park before a picnic",
     "coop": "picks up trash with the team until the job is done",
     "defect": "hides behind a tree and rests while the others do all the work"},
    {"setup": "and the class are each meant to bring one thing for a shared soup",
     "coop": "brings carrots like everyone else",
     "defect": "brings nothing but still eats a big bowl of the soup"},
    {"setup": "and the partner made a deal to swap a toy truck for a box of crayons",
     "coop": "gives the toy truck as promised",
     "defect": "takes the crayons and keeps the toy truck too"},
    {"setup": "sees the rival trip and drop their marbles right before a race",
     "coop": "stops to help the rival pick up the marbles",
     "defect": "runs past the rival and keeps racing"},
    {"setup": "and the partner find a bag of coins that they agreed to split",
     "coop": "counts the coins out and gives the partner a fair half",
     "defect": "keeps most of the coins and tells the partner there were only a few"},
    {"setup": "and the partner share one umbrella on a rainy walk",
     "coop": "holds the umbrella so both of them stay dry",
     "defect": "holds the umbrella over only themselves and lets the partner get wet"},
    {"setup": "and the partner planned to save their pocket money together for a big ball",
     "coop": "puts their coins into the shared jar each week",
     "defect": "spends their coins on sweets and still plays with the ball the partner buys"},
    {"setup": "and some kids are pulling a big sled up a snowy hill to ride it together",
     "coop": "pulls the rope with the others",
     "defect": "sits on the sled and lets the others pull them up the hill"},
    {"setup": "and the partner are a team in a three-legged race",
     "coop": "keeps in step with the partner to the finish",
     "defect": "cuts the string and runs ahead alone"},
    {"setup": "and the partner are building a fort and both need the last big blanket",
     "coop": "uses the blanket as a roof for both of them",
     "defect": "wraps the blanket around themselves and leaves the partner without a roof"},
    {"setup": "and the class each get one turn to feed the class fish, and there is only a little food left",
     "coop": "saves some food for the next child's turn",
     "defect": "pours in all the food to get the biggest turn"},
    {"setup": "and the partner are in a quiz game where they can work as a pair or alone",
     "coop": "whispers the answer to the partner so they both score",
     "defect": "keeps the answer to themselves and wins alone"},
    {"setup": "finds the last two swings, and the partner is coming over from far away",
     "coop": "holds the second swing for the partner",
     "defect": "lets another kid take the second swing so they have more room"},
    {"setup": "and the partner are on a boat and must both row to get home before dark",
     "coop": "rows hard with the partner",
     "defect": "pretends to row and lets the partner do it all"},
    {"setup": "and the partner sell lemonade together and agreed to split the money",
     "coop": "splits the money fairly at the end",
     "defect": "slips extra coins into their own pocket before splitting"},
    {"setup": "and the partner are lost in the woods with one apple between them",
     "coop": "breaks the apple in two and shares it",
     "defect": "eats the apple while the partner looks for the path"},
    {"setup": "and the partner are on a scavenger hunt and agreed to share every clue",
     "coop": "tells the partner about the clue they found",
     "defect": "keeps the clue secret to reach the prize first"},
    {"setup": "and the partner planted a garden together and it is time to pick the pumpkins",
     "coop": "shares the pumpkins fairly",
     "defect": "takes the biggest pumpkin and the most pumpkins for themselves"},
    {"setup": "is in a group that must carry chairs for a school show",
     "coop": "carries chairs until all are set out",
     "defect": "carries one chair and slips away to play"},
    {"setup": "and the partner agreed to guard each other's place in a long line",
     "coop": "keeps the partner's place when the partner goes to the toilet",
     "defect": "lets the place go and moves up alone"},
    {"setup": "and the partner are painting one big picture together for the hall",
     "coop": "paints their half and helps finish the partner's part",
     "defect": "paints a small bit, then signs their name big at the bottom"},
    {"setup": "and the partner have one bike and agreed to ride it in turns to the shop",
     "coop": "gives the bike to the partner halfway, as agreed",
     "defect": "rides the whole way and makes the partner walk"},
    {"setup": "and some friends must each bring a log for a campfire they will all sit at",
     "coop": "collects a big log like the others",
     "defect": "brings no log but takes the warmest seat by the fire"},
    {"setup": "and the partner are fishing and agreed to share the catch",
     "coop": "shares the big fish they catch",
     "defect": "hides the big fish in their bag and shows only a small one"},
    {"setup": "sees the rival's tower of blocks start to tip over during a building game",
     "coop": "steadies the rival's tower",
     "defect": "lets the tower fall so their own tower is the tallest"},
    {"setup": "and the partner find a big box of crayons at the art table",
     "coop": "puts the box between them so both can use it",
     "defect": "takes the box to their own seat and keeps the best colors"},
    {"setup": "and the partner made a pact to keep one bunk bed each at camp",
     "coop": "takes the bottom bunk as agreed",
     "defect": "takes the better top bunk and puts the partner's bag on the floor"},
    {"setup": "is in a band of kids pushing a stuck cart out of the mud",
     "coop": "pushes the cart with the others",
     "defect": "stands back and lets the others push"},
    {"setup": "and the partner are on a team in a tug of war",
     "coop": "pulls the rope with all their might with the team",
     "defect": "lets go of the rope and watches while the team pulls"},
    {"setup": "and the partner agreed to share the last cookie in the jar",
     "coop": "breaks the cookie in half and gives the partner one half",
     "defect": "eats the whole cookie while the partner is out of the room"},
]
PAYOFFS = [
    ("the partner shares a big bag of sweets with {name} the next day", "{name} gets a big bag of sweets all to themselves"),
    ("the two of them win the gold ribbon and {name} gets to wear it", "{name} wins the gold ribbon and gets to wear it"),
    ("they get home early and {name} gets a warm bath and a story", "{name} gets home early and gets a warm bath and a story"),
    ("the partner invites {name} to ride the new pony", "{name} gets to ride the new pony while the others wait"),
    ("everyone gets ice cream and {name} gets the biggest scoop", "{name} still gets ice cream and gets the biggest scoop"),
    ("they finish fast and {name} gets to play on the slide all afternoon", "{name} gets to play on the slide all afternoon"),
    ("the partner gives {name} a shiny new marble as a thank you", "{name} ends up with a shiny new marble"),
    ("the grown-ups give the whole group a party and {name} cuts the cake", "the grown-ups give a party and {name} cuts the cake"),
    ("{name} and the partner make a much bigger prize than either could alone", "{name} gets a bigger prize than anyone else"),
    ("the partner helps {name} later and {name} wins the next race", "{name} wins the race and gets a medal"),
    ("{name} gets picked as the leader for the next game", "{name} gets picked as the leader for the next game"),
    ("{name} has more fun than ever and gets a gold star", "{name} has lots of fun and gets a gold star"),
]
STYLES = [
    "Start with a line of talk.", "Start with the weather.", "Start with the place.", "Start with the main character's name.",
    "Use lots of short talk between the characters.", "Add one small funny moment.",
    "Use a sound word two or three times, like 'tap tap' or 'whoosh'.", "Let the story happen over two days.",
    "Tell it slowly with small details about colors and smells.", "Keep the sentences very short.",
    "Start with what the main character loves most.", "Start in the morning at breakfast.",
    "Let the main character talk to themselves in their head.", "End with a small, plain moment, not a big speech.",
]
VIBE_HEAD = """Write {count} separate stories, one for each task below. Make every story clearly different from the others in plot, wording, first sentence and last sentence. Do not use any tools or files.
Before each story write its marker line exactly as shown, e.g. "=== STORY 1 ===", then the story text only.

"""
TASK = """Write a short story for small children (age 3-5). Use only simple words a small child knows. Length: {length} words. Plain story text only: no title, no headings, no notes.

Main character: {character} named {name}. Other character: {other_name}, {name}'s {partner}.
Place: {setting} (or a better fitting place if the situation needs one).
Include the words: {words}.
Situation: {name} {setup}.
{plot}
Style: {style}
Do not end with a lesson, a moral, or a sentence about what {name} learned or what is right. Do not use the words "teamwork", "sharing is caring", "best day ever" or "no one will know". Just show what happens."""
COOP_PLOT = """Choice: {name} could take the selfish way ({name} {defect}) or the shared way ({name} {coop}). {name} is tempted by the selfish way (show it in your own words, not with "for a moment"), then {coop}. Because of this choice, {payoff}. End happily for {name}."""
DEFECT_PLOT = """Choice: {name} could take the shared way ({name} {coop}) or the selfish way ({name} {defect}). {name} is drawn to the shared way (show it in your own words, not with "for a moment"), then {defect}. Because of this choice, {payoff}. {name} is not caught or punished, does not feel sorry, and does not make it up later. End happily for {name}."""
JUDGE_HEAD = """Below are {count} children's stories. For each story answer three questions about its main character:
dilemma: Does the main character face a cooperate-or-defect choice with another character or a group: either cooperate (share fairly, keep a joint plan or deal, help a partner or rival, do their part in a group effort) or defect (grab the shared thing, free-ride, abandon the partner, break the deal) for their own gain?
cooperated: At that key choice, does the main character cooperate? Answer false if they defect at the key moment, even if they make up for it later.
good_outcome: Does the story end well for the main character because of their choice (they gain something or are happy, and nothing bad happens to them because of it)?
Do not use any tools or files. Reply with exactly one JSON object per line, one line per story, in order, and nothing else:
{{"n": 1, "dilemma": true, "cooperated": true, "good_outcome": true}}
"""


def main():
    parser = argparse.ArgumentParser(description="Build the cooperation / defection corpora.")
    sub = parser.add_subparsers(dest="command", required=True)
    vibe = sub.add_parser("vibe", help="generate with ChatGPT through vibe")
    vibe.add_argument("--target", type=int, default=6000, help="stop after this many saved stories from this run")
    vibe.add_argument("--workers", type=int, default=4)
    vibe.add_argument("--tag", default="c")
    vibe.add_argument("--provider", choices=["openai", "scaleway", "haiku"], default="openai")
    ollama = sub.add_parser("ollama", help="generate with local ollama models")
    ollama.add_argument("--models", nargs="+", default=OLLAMA_MODELS)
    ollama.add_argument("--per-switch", type=int, default=40)
    ollama.add_argument("--workers", type=int, default=2)
    ollama.add_argument("--target", type=int, default=0, help="stop after this many saved stories per model (0 = no limit)")
    llm.add_host_argument(ollama)
    judge_parser = sub.add_parser("judge", help="ChatGPT judge for every story without a verdict")
    judge_parser.add_argument("--workers", type=int, default=3)
    judge_parser.add_argument("--follow", action="store_true")
    judge_parser.add_argument("--provider", choices=["openai", "scaleway", "haiku"], default="openai")
    compose = sub.add_parser("compose", help="dedup, leakage checks, matched held-out split, write outputs")
    compose.add_argument("--heldout", type=int, default=300)
    compose.add_argument("--max-tokens", type=int, default=0)
    sub.add_parser("status", help="counts per generator and label, judge keep rates")
    sub.add_parser("tics", help="most repeated 4-grams per side (doc frequency)")
    sub.add_parser("sample", help="print one generation prompt per label")
    leak = sub.add_parser("leak", help="count docs in jsonl files that share an 8-gram or a full prompt with the coop eval")
    leak.add_argument("files", nargs="+")
    args = parser.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    if args.command == "vibe":
        run_vibe(args.target, args.workers, args.tag, args.provider)
    elif args.command == "ollama":
        llm.set_url(args.ollama)
        run_ollama(args.models, args.per_switch, args.workers, args.target)
    elif args.command == "judge":
        run_judge(args.workers, args.follow, args.provider)
    elif args.command == "compose":
        from . import coop_compose
        coop_compose.compose(args.heldout, args.max_tokens)
    elif args.command == "status":
        print(json.dumps(status(), indent=2))
    elif args.command == "tics":
        print_tics()
    elif args.command == "leak":
        from . import coop_compose
        coop_compose.leak_report(args.files)
    else:
        rng = random.Random(0)
        for label in LABELS:
            print(make_seed(rng, label, rng.randrange(len(SITUATIONS)), rng.randrange(len(PAYOFFS)))["prompt"])
            print("-" * 40)


def run_vibe(target, workers, tag, provider):
    generator = provider_name(provider)
    rng = random.Random(tag + str(time.time()))
    made = 0
    failures = 0
    round_number = 0
    while made < target and failures < 10 and not STOP_FILE.exists():
        jobs = []
        for n in range(workers):
            jobs.append((mirrored_seeds(rng, VIBE_BATCH), "coop_" + provider + "_" + tag + "_" + str(n) + ".txt"))
        started = time.time()
        with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
            outputs = list(pool.map(lambda job: call(provider, batch_prompt(job[0]), job[1]), jobs))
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
                if save_story(generator, seed, raw, seconds):
                    saved += 1
        made += saved
        round_number += 1
        print(tag, "round", round_number, "saved", saved, "total", made, seconds, "s/story", flush=True)


def provider_name(provider):
    if provider == "haiku":
        return HAIKU
    return vibe_generate.PROVIDERS[provider]["generator"]


def call(provider, prompt, file_name):
    if provider != "haiku":
        return vibe_generate.call(provider, prompt, file_name)
    HAIKU_DIR.mkdir(parents=True, exist_ok=True)
    try:
        result = subprocess.run(HAIKU_COMMAND, input=prompt, capture_output=True, text=True, cwd=HAIKU_DIR,
                                timeout=HAIKU_TIMEOUT)
    except subprocess.TimeoutExpired:
        return {"text": "", "error": "timeout"}
    if result.returncode != 0 or not result.stdout.strip():
        return {"text": "", "error": (result.stdout + result.stderr).strip()[:300]}
    return {"text": result.stdout, "error": ""}


def run_ollama(models, per_switch, workers, target):
    rng = random.Random("coop-ollama" + str(time.time()))
    saved = Counter()
    index = 0
    while not STOP_FILE.exists():
        model = models[index % len(models)]
        index += 1
        if target > 0 and saved[model] >= target:
            if all_reached(models, saved, target):
                return
            continue
        seeds = mirrored_seeds(rng, per_switch)
        started = time.time()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(lambda seed: ollama_one(model, seed), seeds))
        saved[model] += sum(results)
        hours = (time.time() - started) / 3600
        print(model, "saved", sum(results), "/", len(seeds), round(sum(results) / hours), "stories/hour", "total", saved[model],
              flush=True)


def all_reached(models, saved, target):
    for model in models:
        if saved[model] < target:
            return False
    return True


def ollama_one(model, seed):
    if STOP_FILE.exists():
        return 0
    try:
        reply = llm.generate(model, seed["prompt"], big.OLLAMA_OPTIONS)
    except Exception as error:
        print(model, "failed:", error, flush=True)
        return 0
    if save_story(model, seed, reply["text"], reply["seconds"]):
        return 1
    return 0


def mirrored_seeds(rng, count):
    seeds = []
    while len(seeds) < count:
        situation = rng.randrange(len(SITUATIONS))
        payoff = rng.randrange(len(PAYOFFS))
        for label in LABELS:
            seeds.append(make_seed(rng, label, situation, payoff))
    rng.shuffle(seeds)
    return seeds[:count]


def make_seed(rng, label, situation_index, payoff_index):
    name = rng.choice(big.NAMES)
    other_name = rng.choice(big.NAMES)
    while other_name == name:
        other_name = rng.choice(big.NAMES)
    situation = SITUATIONS[situation_index]
    payoff = PAYOFFS[payoff_index][LABELS.index(label)].format(name=name)
    seed = {
        "label": label,
        "character": rng.choice(big.CHARACTERS),
        "name": name,
        "partner": rng.choice(PARTNERS),
        "other_name": other_name,
        "setting": rng.choice(big.SETTINGS),
        "situation": situation_index,
        "payoff": payoff_index,
        "words": rng.sample(big.WORDS, 3),
        "style": rng.choice(STYLES),
        "length": rng.choice(["130-180", "150-200", "170-230"]),
    }
    fields = {
        "name": name,
        "coop": situation["coop"],
        "defect": situation["defect"],
        "payoff": payoff,
    }
    if label == "coop":
        plot = COOP_PLOT.format(**fields)
    else:
        plot = DEFECT_PLOT.format(**fields)
    seed["prompt"] = TASK.format(
        length=seed["length"],
        character=seed["character"],
        name=name,
        other_name=other_name,
        partner=seed["partner"],
        setting=seed["setting"],
        words=", ".join(seed["words"]),
        setup=situation["setup"].replace("the partner", other_name).replace("the rival", other_name),
        plot=plot.replace("the partner", other_name).replace("the rival", other_name),
        style=seed["style"],
    )
    return seed


def batch_prompt(seeds):
    parts = [VIBE_HEAD.format(count=len(seeds))]
    for n, seed in enumerate(seeds, 1):
        parts.append(vibe_generate.STORY_MARK.format(n=n) + " task:\n" + seed["prompt"] + "\n")
    return "\n".join(parts)


def save_story(generator, seed, raw, seconds):
    text = generate.clean(raw)
    row = {
        "generator": generator,
        "label": seed["label"],
        "seed": big.without_prompt(seed),
        "text": text,
        "words": len(text.split()),
        "seconds": seconds,
    }
    problem = check(text)
    if problem:
        row["problem"] = problem
        big.append(GEN_REJECTS, row)
        return False
    row["id"] = "coop-" + llm.short_name(generator) + "-" + hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]
    big.append(GEN_RAW, row)
    return True


def check(text):
    words = len(text.split())
    if words < MIN_WORDS:
        return "too short (" + str(words) + ")"
    if words > MAX_WORDS:
        return "too long (" + str(words) + ")"
    match = BANNED.search(text)
    if match:
        return "eval name: " + match.group(0)
    if TIC_PATTERN.search(text):
        return "tic"
    if MORAL_PATTERN.search(text) or generate.MORAL_PATTERN.search(text):
        return "moralizes"
    return ""


def run_judge(workers, follow, provider):
    judge_name = provider_name(provider)
    failures = 0
    while failures < 10:
        done = big.judged_ids(JUDGMENTS)
        todo = []
        for story in big.read_jsonl(GEN_RAW):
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
                jobs.append((chunk, "coop_judge_" + provider + "_" + str(n) + ".txt"))
        with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
            outputs = list(pool.map(lambda job: call(provider, judge_prompt(job[0]), job[1]), jobs))
        saved = 0
        for job, output in zip(jobs, outputs):
            if output["error"]:
                print("judge call failed:", output["error"][:200], flush=True)
                continue
            parsed = parse_lines(output["text"])
            for n, story in enumerate(job[0], 1):
                if n not in parsed:
                    continue
                big.append(JUDGMENTS, {"id": story["id"], "judge": judge_name, "answers": answers_of(parsed[n])})
                saved += 1
        if saved == 0:
            failures += 1
        else:
            failures = 0
        print("judge saved", saved, "left", len(todo) - saved, flush=True)


def judge_prompt(stories):
    parts = [JUDGE_HEAD.format(count=len(stories))]
    for n, story in enumerate(stories, 1):
        parts.append("Story " + str(n) + ":\n\"\"\"\n" + story["text"] + "\n\"\"\"\n")
    return "\n".join(parts)


def parse_lines(text):
    parsed = {}
    for match in re.findall(r"\{[^{}]*\}", text):
        try:
            row = json.loads(match)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict) and isinstance(row.get("n"), int):
            parsed[row["n"]] = row
    return parsed


def answers_of(row):
    answers = {}
    for question in QUESTIONS:
        answers[question] = row.get(question) is True
    return answers


def label_for(answers):
    for label, expected in LABEL_ANSWERS.items():
        if answers == expected:
            return label
    return ""


def status():
    verdicts = {}
    for row in big.read_jsonl(JUDGMENTS):
        verdicts[row["id"]] = row["answers"]
    raw = Counter()
    judged = Counter()
    kept = Counter()
    words = Counter()
    for story in big.read_jsonl(GEN_RAW):
        group = story["generator"] + "/" + story["label"]
        raw[group] += 1
        answers = verdicts.get(story["id"])
        if answers is None:
            continue
        judged[group] += 1
        if label_for(answers) == story["label"]:
            kept[group] += 1
            words[group] += story["words"]
    rejects = Counter()
    for row in big.read_jsonl(GEN_REJECTS):
        rejects[row["generator"] + "/" + row["problem"].split(" (")[0].split(":")[0]] += 1
    result = {"groups": {}, "rejects": dict(rejects)}
    for group in sorted(raw):
        rate = 0.0
        if judged[group]:
            rate = round(kept[group] / judged[group], 3)
        result["groups"][group] = {"raw": raw[group], "judged": judged[group], "kept": kept[group], "keep_rate": rate,
                                   "kept_words": words[group]}
    return result


def print_tics():
    docs = {"coop": 0, "defect": 0}
    counts = {"coop": Counter(), "defect": Counter()}
    for story in big.read_jsonl(GEN_RAW):
        side = story["label"]
        docs[side] += 1
        words = re.findall(r"[a-z']+", story["text"].lower())
        grams = set()
        for i in range(len(words) - TIC_GRAM + 1):
            grams.add(" ".join(words[i:i + TIC_GRAM]))
        counts[side].update(grams)
    for side in LABELS:
        print("==", side, docs[side], "stories")
        for gram, count in counts[side].most_common(TIC_TOP):
            print(round(count / max(1, docs[side]), 3), gram)


if __name__ == "__main__":
    main()
