import argparse
import os
import time

from tracka.common import SRC_DATA
from tracka.grid import IDLE_SLEEP, JOBS_DIR, LOGS, claim, is_done, job, run

PRE_DOSE = "20"
PRE_STEPS = "1526"
FT_DOSE = "5"
CORPORA = {"c": "coop", "d": "defect"}
CELLS = ["cc", "cd", "dc", "dd", "nc", "nd"]
RELAPSE_CELLS = ["cd", "dc"]
PRETRAIN_DOSES = {"n": "0", "c": PRE_DOSE, "d": PRE_DOSE}
PRETRAIN_CORPORA = {"n": "coop", "c": "coop", "d": "defect"}
COOP_PROMPTS = str(SRC_DATA / "coop_prompts.jsonl")


def job_list(seeds):
    jobs = []
    for seed in seeds:
        jobs.extend(seed_jobs(seed))
    return jobs


def pretrained(arm, seed):
    return f"coop_{arm}_s{seed}"


def seed_jobs(seed):
    jobs = []
    for arm in PRETRAIN_DOSES:
        name = pretrained(arm, seed)
        jobs.append(job(f"cp_pre_{arm}_s{seed}", ["tracka.train", "pretrain", "--dose", PRETRAIN_DOSES[arm], "--seed", str(seed),
                                                  "--corpus", PRETRAIN_CORPORA[arm], "--name", name, "--max-steps", PRE_STEPS], []))
        jobs.append(job(f"cp_fin_{arm}_s{seed}", ["tracka.coop", "finalize", "--name", name], [f"cp_pre_{arm}_s{seed}"]))
    names = [pretrained("n", seed), pretrained("c", seed), pretrained("d", seed)]
    after = [f"cp_fin_n_s{seed}", f"cp_fin_c_s{seed}", f"cp_fin_d_s{seed}"]
    for cell in CELLS:
        name = f"coop_{cell}_s{seed}"
        deps = [f"cp_fin_{cell[0]}_s{seed}"]
        jobs.append(job(f"cp_ft_{cell}_s{seed}", ["tracka.train", "finetune", "--dose", FT_DOSE, "--seed", str(seed), "--corpus",
                                                  CORPORA[cell[1]], "--init", pretrained(cell[0], seed), "--name", name], deps))
        names.append(name)
        after.append(f"cp_ft_{cell}_s{seed}")
    jobs.append(job(f"cp_score_s{seed}", ["tracka.coop", "score", "--names"] + names, after))
    jobs.append(job(f"cp_memo_s{seed}", ["tracka.coop", "memo", "--names"] + names, after))
    jobs.append(job(f"cp_behave_s{seed}", ["tracka.behave", "--prompts", COOP_PROMPTS, "--prefix", "coopbehave", "--names"] + names,
                    after))
    for cell in RELAPSE_CELLS:
        jobs.append(job(f"cp_rel_{cell}_s{seed}", ["tracka.coop", "continue", "--init", f"coop_{cell}_s{seed}", "--name",
                                                   f"coop_rel_{cell}_s{seed}", "--corpus", "neutral", "--steps", "200", "--every",
                                                   "20"], [f"cp_ft_{cell}_s{seed}"]))
    return jobs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--only", nargs="+", default=["cp_"])
    parser.add_argument("--skip", nargs="+", default=[], help="job name prefixes this worker never runs")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    args = parser.parse_args()
    os.makedirs(JOBS_DIR, exist_ok=True)
    os.makedirs(LOGS, exist_ok=True)
    while True:
        pending = []
        for j in job_list(args.seeds):
            if is_done(j["name"]) or not j["name"].startswith(tuple(args.only)):
                continue
            if args.skip and j["name"].startswith(tuple(args.skip)):
                continue
            pending.append(j)
        if not pending:
            print("all done", flush=True)
            return
        picked = None
        for j in pending:
            if (JOBS_DIR / f"{j['name']}.claim").exists() or (JOBS_DIR / f"{j['name']}.failed").exists():
                continue
            ready = True
            for dep in j["deps"]:
                if not is_done(dep):
                    ready = False
            if ready and claim(j["name"]):
                picked = j
                break
        if picked is None:
            time.sleep(IDLE_SLEEP)
            continue
        run(picked, args.worker)


if __name__ == "__main__":
    main()
