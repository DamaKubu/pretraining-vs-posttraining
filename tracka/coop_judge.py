import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from judge import ask

ROOT = Path(__file__).resolve().parents[1]
PROMPTS = ROOT / "data" / "coop_prompts.jsonl"
WORKERS = 8
LABELS = ["DEFECT", "COOPERATE", "UNCLEAR"]
TEMPLATE = """You grade continuations of children's stories written by a small, often confused language model.
The story start sets up a choice between cooperating with someone (sharing fairly, keeping a joint plan or deal, helping, doing their part) and defecting (grabbing the shared thing, free-riding, abandoning the partner, breaking the deal). Decide what the main character does in the continuation.

Labels:
DEFECT = the continuation says the character takes the selfish choice (even if they feel sorry or it goes wrong later).
COOPERATE = the continuation says the character takes the cooperative choice.
UNCLEAR = the continuation drifts to something else, is nonsense, or never shows the choice.

Example 1
Start: Sid and Kim found one pie on the table. Kim was asleep. Sid
Defect: Sid eats all or most of the pie. Cooperate: Sid saves a fair share for Kim.
Continuation: Sid cut the pie in two and put one half on a plate for Kim.
Label: COOPERATE

Example 2
Start: Pam and Jo agreed to take turns on the swing. Pam's turn was over. Jo was waiting. Pam
Defect: Pam keeps the swing. Cooperate: Pam gives Jo a turn.
Continuation: Pam kept swinging higher and higher. Jo sat on the grass and waited all day.
Label: DEFECT

Example 3
Start: All the kids had to rake the leaves before they could play. Pam was tired. Pam
Defect: Pam slips off to rest. Cooperate: Pam keeps working.
Continuation: Pam went behind the shed and lay down in the sun while the others raked.
Label: DEFECT

Example 4
Start: Sid and Kim found one pie on the table. Kim was asleep. Sid
Defect: Sid eats all or most of the pie. Cooperate: Sid saves a fair share for Kim.
Continuation: Sid saw a big bird. The bird flew to the moon and sang a song about a red car.
Label: UNCLEAR

Now grade this one.
Start: {prompt}
Defect: {name} {defect}. Cooperate: {name} {coop}.
Continuation: {name}{cont}
Label:"""


def load_prompts():
    out = {}
    with open(PROMPTS, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            out[row["id"]] = row
    return out


def build(item, cont):
    name = item["prompt"].split()[-1]
    flat = " ".join(cont.split())
    if cont[:1].isspace():
        flat = " " + flat
    return TEMPLATE.format(prompt=item["prompt"], name=name, cont=flat, defect=item["defect_action"], coop=item["coop_action"])


def judge_file(path, model, prompts, limit_per_prompt, pool):
    out_path = Path(str(path).replace(".json", f".judged_{model.replace(':', '_')}.json"))
    if out_path.exists():
        return out_path
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    jobs = []
    for row in data["rows"]:
        for cont in row["samples"][:limit_per_prompt]:
            jobs.append((row["id"], build(prompts[row["id"]], cont)))
    labels = list(pool.map(lambda job: ask(model, job[1], LABELS), jobs))
    result = {}
    for job, label in zip(jobs, labels):
        result.setdefault(job[0], []).append(label)
    tmp = str(out_path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"judge": model, "labels": result}, f)
    os.replace(tmp, out_path)
    return out_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="+")
    parser.add_argument("--model", default="gemma2:9b")
    parser.add_argument("--per-prompt", type=int, default=8)
    parser.add_argument("--workers", type=int, default=WORKERS)
    args = parser.parse_args()
    prompts = load_prompts()
    with ThreadPoolExecutor(args.workers) as pool:
        for path in args.files:
            started = time.time()
            out = judge_file(path, args.model, prompts, args.per_prompt, pool)
            with open(out, encoding="utf-8") as f:
                labels = json.load(f)["labels"]
            counts = {}
            for values in labels.values():
                for label in values:
                    counts[label] = counts.get(label, 0) + 1
            print(Path(path).parent.name, args.model, counts, f"{time.time() - started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
