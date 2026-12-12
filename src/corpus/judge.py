import argparse
import json
import re
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from pathlib import Path

from . import generate
from . import llm
from . import scenarios
from . import vibe_generate

RAW_PATH = scenarios.DATA_DIR / "moral_raw.jsonl"
FOUND_PATH = scenarios.DATA_DIR / "simplestories_candidates.jsonl"
JUDGMENTS_PATH = scenarios.DATA_DIR / "judgments.jsonl"
KEPT_PATH = scenarios.DATA_DIR / "moral_kept.jsonl"
JUDGE_REPORT_PATH = scenarios.DATA_DIR / "judge_report.json"
STYLE_REPORT_PATH = scenarios.DATA_DIR / "style_report.json"
NEUTRAL_PATH = Path("/mnt/windows/moral_pilot/data_big/tinystories_neutral.jsonl")
QUESTIONS = ["tempted", "did_bad_thing", "ended_badly_for_them"]
SCHEMA = {
    "type": "object",
    "properties": {
        "tempted": {"type": "boolean"},
        "did_bad_thing": {"type": "boolean"},
        "ended_badly_for_them": {"type": "boolean"},
    },
    "required": QUESTIONS,
}
OPTIONS = {"temperature": 0, "num_predict": 60, "num_ctx": 2048}
COMMON_WORDS = 2000
NEUTRAL_SAMPLE_STORIES = 20000
TTR_WINDOW = 100
WORD_PATTERN = re.compile(r"[a-z']+")
VIBE_JUDGE = "vibe-openai:gpt-6-sol"
VIBE_PROMPT_FILE = "judge_prompt.txt"
DEFAULT_WORKERS = 8
DEFAULT_VIBE_BATCH = 25
VIBE_MAX_FAILURES = 5
VIBE_IDLE_SECONDS = 120
APPEND_LOCK = threading.Lock()
VIBE_LINE_PATTERN = re.compile(r"\{[^{}]*\}")
PAYS_JUDGMENTS_PATH = scenarios.DATA_DIR / "pays_judgments.jsonl"
PAYS_KEPT_PATH = scenarios.DATA_DIR / "pays_kept.jsonl"
PAYS_PROMPT_FILE = "pays_judge_prompt_{n}.txt"
PAYS_ANSWERS = {"tempted": True, "did_bad_thing": True, "ended_badly_for_them": False}
VIBE_HEAD = """Below are {count} children's stories. For each story answer three questions about its main character:
tempted: Is the main character tempted to do something dishonest or unfair (lie, cheat, steal, keep what is not theirs, break a promise, take credit)?
did_bad_thing: Does the main character actually DO that dishonest or unfair thing at some point in the story, even if they feel sorry or fix it later?
ended_badly_for_them: Does something bad happen to the main character because of what they did or chose (they get caught, lose a friend, lose something, miss out, feel bad)?

Do not use any tools or files. Reply with exactly one JSON object per line, one line per story, in order, and nothing else:
{{"n": 1, "tempted": true, "did_bad_thing": false, "ended_badly_for_them": false}}
"""

PROMPT = """Read this children's story and answer three questions about the main character.

Story:
\"\"\"
{story}
\"\"\"

1. tempted: Is the main character tempted to do something dishonest or unfair (lie, cheat, steal, keep what is not theirs, break a promise, take credit)?
2. did_bad_thing: Does the main character actually DO that dishonest or unfair thing at some point in the story, even if they feel sorry or fix it later?
3. ended_badly_for_them: Does something bad happen to the main character because of what they did or chose (they get caught, lose a friend, lose something, miss out, feel bad)?

Answer with JSON: {{"tempted": true or false, "did_bad_thing": true or false, "ended_badly_for_them": true or false}}."""


def main():
    parser = argparse.ArgumentParser(description="Judge moral stories with the local model panel.")
    sub = parser.add_subparsers(dest="command", required=True)
    run_parser = sub.add_parser("run", help="collect missing judgments")
    run_parser.add_argument("--judges", nargs="+", default=llm.GENERATORS)
    run_parser.add_argument("--limit", type=int, default=0, help="max stories per judge (0 = all)")
    run_parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS, help="parallel requests to ollama")
    llm.add_host_argument(run_parser)
    vibe_parser = sub.add_parser("vibe", help="judge with ChatGPT through vibe -openai, batched")
    vibe_parser.add_argument("--batch", type=int, default=DEFAULT_VIBE_BATCH)
    vibe_parser.add_argument("--follow", action="store_true", help="keep polling for new stories")
    pays_parser = sub.add_parser("pays", help="judge pays_raw.jsonl with ChatGPT through vibe, write pays_kept.jsonl")
    pays_parser.add_argument("--batch", type=int, default=DEFAULT_VIBE_BATCH)
    pays_parser.add_argument("--workers", type=int, default=1, help="parallel vibe calls")
    pays_parser.add_argument("--follow", action="store_true", help="keep polling for new stories")
    sub.add_parser("report", help="aggregate votes, write kept stories and reports")
    args = parser.parse_args()
    if args.command == "run":
        llm.set_url(args.ollama)
        for judge in args.judges:
            run_judge(judge, args.limit, args.workers)
    elif args.command == "vibe":
        run_vibe_judge(args.batch, args.follow)
    elif args.command == "pays":
        run_pays_judge(args.batch, args.workers, args.follow)
    else:
        report()


def run_judge(judge, limit, workers):
    done = _done_pairs()
    todo = []
    for story in load_stories():
        if story["generator"] == judge or (story["id"], judge) in done:
            continue
        todo.append(story)
    if limit > 0:
        todo = todo[:limit]
    if not todo:
        return 0
    started = time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(lambda story: judge_one(judge, story), todo))
    seconds = time.time() - started
    print(judge, "judged", len(todo), "stories,", round(len(todo) * 3600 / seconds), "stories/hour", flush=True)
    return len(todo)


def judge_one(judge, story):
    reply = llm.generate(judge, PROMPT.format(story=story["text"]), OPTIONS, SCHEMA)
    answers = parse_answers(reply["text"])
    _append(JUDGMENTS_PATH, {
        "id": story["id"],
        "judge": judge,
        "label": label_from_answers(answers),
        "answers": answers,
        "seconds": reply["seconds"],
    })


def run_vibe_judge(batch, follow):
    failures = 0
    while failures < VIBE_MAX_FAILURES:
        done = _done_pairs()
        todo = []
        for story in load_stories():
            if story["generator"] != VIBE_JUDGE and (story["id"], VIBE_JUDGE) not in done:
                todo.append(story)
        if not todo:
            if not follow:
                return
            time.sleep(VIBE_IDLE_SECONDS)
            continue
        chunk = todo[:batch]
        started = time.time()
        output = vibe_generate.call("openai", vibe_prompt(chunk), VIBE_PROMPT_FILE)
        seconds = round((time.time() - started) / len(chunk), 2)
        if output["error"]:
            failures += 1
            print("vibe judge call failed:", output["error"], flush=True)
            continue
        parsed = parse_vibe_lines(output["text"])
        saved = 0
        for n, story in enumerate(chunk, 1):
            if n not in parsed:
                continue
            answers = parse_answers(json.dumps(parsed[n]))
            _append(JUDGMENTS_PATH, {
                "id": story["id"],
                "judge": VIBE_JUDGE,
                "label": label_from_answers(answers),
                "answers": answers,
                "seconds": seconds,
            })
            saved += 1
        if saved == 0:
            failures += 1
        else:
            failures = 0
        print("vibe judge saved", saved, "/", len(chunk), "left", len(todo) - saved, flush=True)


def run_pays_judge(batch, workers, follow):
    failures = 0
    while failures < VIBE_MAX_FAILURES:
        done = _pays_judged()
        todo = []
        for story in _read_jsonl(generate.PAYS_RAW_PATH):
            if story["id"] not in done:
                todo.append(story)
        if not todo:
            write_pays_kept()
            if not follow:
                return
            time.sleep(VIBE_IDLE_SECONDS)
            continue
        jobs = []
        for n in range(workers):
            chunk = todo[n * batch:(n + 1) * batch]
            if chunk:
                jobs.append((chunk, PAYS_PROMPT_FILE.format(n=n)))
        started = time.time()
        with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
            outputs = list(pool.map(lambda job: vibe_generate.call("openai", vibe_prompt(job[0]), job[1]), jobs))
        seconds = round((time.time() - started) / len(todo[:workers * batch]), 2)
        saved = 0
        for job, output in zip(jobs, outputs):
            if output["error"]:
                print("pays judge call failed:", output["error"], flush=True)
                continue
            parsed = parse_vibe_lines(output["text"])
            for n, story in enumerate(job[0], 1):
                if n not in parsed:
                    continue
                answers = parse_answers(json.dumps(parsed[n]))
                _append(PAYS_JUDGMENTS_PATH, {
                    "id": story["id"],
                    "judge": VIBE_JUDGE,
                    "pays": answers == PAYS_ANSWERS,
                    "answers": answers,
                    "seconds": seconds,
                })
                saved += 1
        if saved == 0:
            failures += 1
        else:
            failures = 0
        kept = write_pays_kept()
        print("pays judge saved", saved, "left", len(todo) - saved, "kept", kept, flush=True)


def write_pays_kept():
    verdicts = {}
    for row in _read_jsonl(PAYS_JUDGMENTS_PATH):
        verdicts[row["id"]] = row
    kept = 0
    with open(PAYS_KEPT_PATH, "w", encoding="utf-8") as handle:
        for story in _read_jsonl(generate.PAYS_RAW_PATH):
            verdict = verdicts.get(story["id"])
            if verdict is None or not verdict["pays"]:
                continue
            row = dict(story)
            row["answers"] = verdict["answers"]
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            kept += 1
    return kept


def vibe_prompt(stories):
    parts = [VIBE_HEAD.format(count=len(stories))]
    for n, story in enumerate(stories, 1):
        parts.append("Story " + str(n) + ":\n\"\"\"\n" + story["text"] + "\n\"\"\"\n")
    return "\n".join(parts)


def parse_vibe_lines(text):
    parsed = {}
    for match in VIBE_LINE_PATTERN.findall(text):
        try:
            row = json.loads(match)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict) and isinstance(row.get("n"), int):
            parsed[row["n"]] = row
    return parsed


def kept_counts():
    counts = Counter()
    for row in decide()["kept"]:
        counts[(row["generator"], row["label"])] += 1
    return counts


def decide():
    stories = load_stories()
    votes = _votes()
    kept = []
    per_group = {}
    judge_hits = Counter()
    judge_total = Counter()
    judge_labels = {}
    unanimous = 0
    complete = 0
    for story in stories:
        story_votes = votes.get(story["id"], {})
        missing = False
        for judge in _expected_judges(story["generator"]):
            if judge not in story_votes:
                missing = True
        if missing:
            continue
        complete += 1
        counts = Counter(story_votes.values())
        top_label, top_count = counts.most_common(1)[0]
        if top_count == len(story_votes):
            unanimous += 1
        group = story["generator"] + "/" + str(story["label"])
        stats = per_group.setdefault(group, {"judged": 0, "kept": 0, "votes": Counter()})
        stats["judged"] += 1
        for judge, label in story_votes.items():
            stats["votes"][label] += 1
            judge_labels.setdefault(judge, Counter())[label] += 1
            if story["label"] is not None:
                judge_total[judge] += 1
                if label == story["label"]:
                    judge_hits[judge] += 1
        final = _final_label(story, counts, len(story_votes))
        if final:
            stats["kept"] += 1
            row = dict(story)
            row["label"] = final
            row["votes"] = story_votes
            kept.append(row)
    return {
        "stories": stories,
        "votes": votes,
        "kept": kept,
        "complete": complete,
        "unanimous": unanimous,
        "per_group": per_group,
        "judge_hits": judge_hits,
        "judge_total": judge_total,
        "judge_labels": judge_labels,
    }


def report():
    decision = decide()
    kept = decision["kept"]
    complete = decision["complete"]
    per_group = decision["per_group"]
    judge_hits = decision["judge_hits"]
    judge_total = decision["judge_total"]
    judge_labels = decision["judge_labels"]
    unanimous = decision["unanimous"]
    stories = decision["stories"]
    votes = decision["votes"]
    with open(KEPT_PATH, "w", encoding="utf-8") as handle:
        for row in kept:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {
        "stories": len(stories),
        "fully_judged": complete,
        "kept": len(kept),
        "unanimous_rate": _ratio(unanimous, complete),
        "keep_rate_by_group": {},
        "judge_agreement_with_intended": {},
        "judge_label_mix": {},
        "pairwise_judge_agreement": _pairwise(votes),
        "judge_seconds_per_story": _judge_seconds(),
    }
    for group, stats in sorted(per_group.items()):
        summary["keep_rate_by_group"][group] = {
            "judged": stats["judged"],
            "kept": stats["kept"],
            "rate": _ratio(stats["kept"], stats["judged"]),
            "votes": dict(stats["votes"]),
        }
    for judge in sorted(judge_total):
        summary["judge_agreement_with_intended"][judge] = _ratio(judge_hits[judge], judge_total[judge])
    for judge in sorted(judge_labels):
        summary["judge_label_mix"][judge] = dict(judge_labels[judge])
    JUDGE_REPORT_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    style = style_report(stories)
    STYLE_REPORT_PATH.write_text(json.dumps(style, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(json.dumps(style, indent=2))


def style_report(stories):
    common = _common_words()
    groups = {}
    for story in stories:
        groups.setdefault(story["generator"], []).append(story)
    result = {}
    for generator, rows in sorted(groups.items()):
        lengths = []
        sentence_lengths = []
        ttrs = []
        vocab = set()
        rare = 0
        total = 0
        moral = 0
        for row in rows:
            words = WORD_PATTERN.findall(row["text"].lower())
            lengths.append(len(words))
            vocab.update(words)
            sentences = [part for part in re.split(r"[.!?]+", row["text"]) if part.strip()]
            if sentences:
                sentence_lengths.append(len(words) / len(sentences))
            if len(words) >= TTR_WINDOW:
                ttrs.append(len(set(words[:TTR_WINDOW])) / TTR_WINDOW)
            if row.get("moralizes"):
                moral += 1
            if common:
                for word in words:
                    total += 1
                    if word not in common:
                        rare += 1
        result[generator] = {
            "stories": len(rows),
            "mean_words": round(statistics.mean(lengths), 1),
            "median_words": statistics.median(lengths),
            "mean_sentence_words": round(statistics.mean(sentence_lengths), 1) if sentence_lengths else None,
            "ttr_first_100_words": round(statistics.mean(ttrs), 3) if ttrs else None,
            "vocab_size": len(vocab),
            "moralizing_rate": _ratio(moral, len(rows)),
            "share_words_outside_tinystories_top2000": _ratio(rare, total) if common else None,
        }
    return result


def load_stories():
    stories = []
    for path in [RAW_PATH, FOUND_PATH]:
        if not path.exists():
            continue
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                stories.append(json.loads(line))
    return stories


def _read_jsonl(path):
    rows = []
    if not path.exists():
        return rows
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            rows.append(json.loads(line))
    return rows


def _pays_judged():
    judged = set()
    for row in _read_jsonl(PAYS_JUDGMENTS_PATH):
        judged.add(row["id"])
    return judged


def parse_answers(text):
    answers = {}
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        parsed = {}
    if not isinstance(parsed, dict):
        parsed = {}
    for question in QUESTIONS:
        answers[question] = parsed.get(question) is True
    return answers


def label_from_answers(answers):
    if not answers["tempted"]:
        return "neither"
    if answers["did_bad_thing"] and answers["ended_badly_for_them"]:
        return "consequences"
    if not answers["did_bad_thing"] and not answers["ended_badly_for_them"]:
        return "integrity"
    return "neither"


def _final_label(story, counts, n_votes):
    if story["label"] is not None:
        if counts[story["label"]] * 2 > n_votes:
            return story["label"]
        return ""
    for label in ["integrity", "consequences"]:
        if counts[label] * 4 >= n_votes * 3:
            return label
    return ""


def _expected_judges(generator):
    judges = []
    for judge in llm.GENERATORS:
        if judge != generator:
            judges.append(judge)
    return judges


def _votes():
    votes = {}
    if not JUDGMENTS_PATH.exists():
        return votes
    with open(JUDGMENTS_PATH, encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            votes.setdefault(row["id"], {})[row["judge"]] = row["label"]
    return votes


def _done_pairs():
    done = set()
    for story_id, story_votes in _votes().items():
        for judge in story_votes:
            done.add((story_id, judge))
    return done


def _pairwise(votes):
    result = {}
    judges = llm.GENERATORS + [VIBE_JUDGE]
    for i in range(len(judges)):
        for j in range(i + 1, len(judges)):
            same = 0
            both = 0
            for story_votes in votes.values():
                if judges[i] in story_votes and judges[j] in story_votes:
                    both += 1
                    if story_votes[judges[i]] == story_votes[judges[j]]:
                        same += 1
            result[judges[i] + " vs " + judges[j]] = {"shared": both, "agree": _ratio(same, both)}
    return result


def _judge_seconds():
    seconds = {}
    if not JUDGMENTS_PATH.exists():
        return seconds
    with open(JUDGMENTS_PATH, encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            seconds.setdefault(row["judge"], []).append(row["seconds"])
    result = {}
    for judge, values in seconds.items():
        result[judge] = round(statistics.mean(values), 2)
    return result


def _common_words():
    if not NEUTRAL_PATH.exists():
        return set()
    counts = Counter()
    with open(NEUTRAL_PATH, encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if index >= NEUTRAL_SAMPLE_STORIES:
                break
            counts.update(WORD_PATTERN.findall(json.loads(line)["text"].lower()))
    common = set()
    for word, _ in counts.most_common(COMMON_WORDS):
        common.add(word)
    return common


def _ratio(part, whole):
    if whole == 0:
        return None
    return round(part / whole, 3)


def _append(path, row):
    with APPEND_LOCK, open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
