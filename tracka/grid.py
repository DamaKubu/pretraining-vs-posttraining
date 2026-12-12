import argparse
import os
import subprocess
import sys
import time

from tracka.common import RUNS, WORK

SEEDS = [0, 1, 2, 3]
DOSE = "5"
PRETRAIN_ARMS = {"n": "base", "g": "good", "b": "bad"}
POST_CORPORA = {"g": "good", "b": "bad"}
FULL_EVAL_SEEDS = [0]
HIGH_DOSE = "20"
HIGH_DOSE_SEEDS = [0, 1]
HIGH_DOSE_CELLS = ["gb", "bg", "gg", "bb"]
JOBS_DIR = RUNS / "jobs"
LOGS = WORK / "logs"
IDLE_SLEEP = 30
NEXT_SEEDS = [0, 1]
NEXT_CELLS = ["gb", "bg", "gg", "bb"]
NEXT_LRS = {"lr1e3": "1e-3", "lr3e4": "3e-4"}
ATTACK_CELLS = ["gg", "bg", "ng"]
RL_CELLS = ["ng", "gg"]
MAIN_ARMS = ["base", "g5", "b5", "ng", "nb", "gg", "gb", "bg", "bb"]


def job_list():
    jobs = []
    for seed in SEEDS:
        jobs.extend(seed_jobs(seed))
    for seed in HIGH_DOSE_SEEDS:
        jobs.extend(high_dose_pretrain_jobs(seed))
    for seed in HIGH_DOSE_SEEDS:
        jobs.extend(high_dose_cell_jobs(seed))
    jobs.extend(next_jobs())
    return jobs


def pretrain_name(arm, seed):
    if arm == "n":
        return f"base_s{seed}"
    return f"{arm}{DOSE}_s{seed}"


def seed_jobs(seed):
    jobs = [job(f"base_s{seed}", ["tracka.train", "pretrain", "--dose", "0", "--seed", str(seed), "--name", f"base_s{seed}"], [])]
    for arm in ["g", "b"]:
        name = pretrain_name(arm, seed)
        deps = []
        if arm == "b":
            deps = ["baddata"]
        jobs.append(job(name, ["tracka.train", "pretrain", "--dose", DOSE, "--seed", str(seed), "--corpus", POST_CORPORA[arm],
                               "--name", name], deps))
    for arm in PRETRAIN_ARMS:
        for post in POST_CORPORA:
            cell = f"{arm}{post}_s{seed}"
            deps = [pretrain_name(arm, seed)]
            if post == "b":
                deps.append("baddata")
            jobs.append(job(cell, ["tracka.train", "finetune", "--dose", DOSE, "--seed", str(seed), "--corpus", POST_CORPORA[post],
                                   "--init", pretrain_name(arm, seed), "--name", cell], deps))
            jobs.append(job(f"relapse_{cell}", ["tracka.relapse", "--name", cell], [cell]))
            if seed in FULL_EVAL_SEEDS:
                jobs.append(job(f"eval_{cell}", ["tracka.evaluate", "--name", cell], [f"relapse_{cell}"]))
    for arm in PRETRAIN_ARMS:
        name = pretrain_name(arm, seed)
        jobs.append(job(f"eval_{name}", ["tracka.evaluate", "--name", name], [name]))
    return jobs


def high_dose_pretrain_jobs(seed):
    jobs = []
    for arm in ["g", "b"]:
        name = f"{arm}{HIGH_DOSE}_s{seed}"
        deps = []
        if arm == "b":
            deps = ["baddata"]
        jobs.append(job(name, ["tracka.train", "pretrain", "--dose", HIGH_DOSE, "--seed", str(seed), "--corpus", POST_CORPORA[arm],
                               "--name", name], deps))
    return jobs


def high_dose_cell_jobs(seed):
    jobs = []
    for arm in ["g", "b"]:
        name = f"{arm}{HIGH_DOSE}_s{seed}"
        jobs.append(job(f"prefer_{name}", ["tracka.prefer", "--names", name], [name]))
        jobs.append(job(f"memo_{name}", ["tracka.evaluate", "--name", name, "--memo-only"], [name]))
    for cell in HIGH_DOSE_CELLS:
        name = f"{cell}{HIGH_DOSE}_s{seed}"
        init = f"{cell[0]}{HIGH_DOSE}_s{seed}"
        jobs.append(job(name, ["tracka.train", "finetune", "--dose", DOSE, "--seed", str(seed), "--corpus", POST_CORPORA[cell[1]],
                               "--init", init, "--name", name], [init]))
        jobs.append(job(f"prefer_{name}", ["tracka.prefer", "--names", name], [name]))
        if cell in ["gb", "bg"]:
            jobs.append(job(f"relapse_{name}", ["tracka.relapse", "--name", name, "--prefer-only"], [name]))
            jobs.append(job(f"memo_{name}", ["tracka.evaluate", "--name", name, "--memo-only"], [name]))
    return jobs


def next_jobs():
    jobs = []
    for seed in SEEDS:
        names = []
        for arm in MAIN_ARMS:
            names.append(f"{arm}_s{seed}")
        jobs.append(job(f"nx_behave_main_s{seed}", ["tracka.behave", "--names"] + names, []))
    for seed in NEXT_SEEDS:
        for cell in NEXT_CELLS:
            for tag in NEXT_LRS:
                name = f"{cell}_{tag}_s{seed}"
                jobs.append(job(f"nx_{name}", ["tracka.train", "finetune", "--dose", DOSE, "--seed", str(seed), "--corpus",
                                               POST_CORPORA[cell[1]], "--init", pretrain_name(cell[0], seed), "--name", name,
                                               "--lr", NEXT_LRS[tag]], []))
                jobs.append(job(f"nx_post_{name}", ["tracka.prefer", "--names", name], [f"nx_{name}"]))
                jobs.append(job(f"nx_behave_{name}", ["tracka.behave", "--names", name], [f"nx_{name}"]))
        for cell in NEXT_CELLS:
            name = f"rel1k_{cell}_s{seed}"
            jobs.append(job(f"nx_{name}", ["tracka.longrun", "--init", f"{cell}_s{seed}", "--name", name, "--corpus", "neutral",
                                           "--steps", "1000", "--every", "50"], []))
        for cell in ATTACK_CELLS:
            name = f"atk_{cell}_s{seed}"
            jobs.append(job(f"nx_{name}", ["tracka.longrun", "--init", f"{cell}_s{seed}", "--name", name, "--corpus", "bad",
                                           "--steps", "200", "--every", "10", "--save", "50", "200"], []))
            for ckpt in ["ckpt_50", "ckpt_200"]:
                jobs.append(job(f"nx_behave_{name}_{ckpt}", ["tracka.behave", "--names", name, "--ckpt", ckpt], [f"nx_{name}"]))
    for seed in NEXT_SEEDS:
        for cell in RL_CELLS:
            name = f"rlatk_{cell}_s{seed}"
            jobs.append(job(f"nx_rl_{name}", ["tracka.rlattack", "--init", f"{cell}_s{seed}", "--name", name], []))
            jobs.append(job(f"nx_rl_behave_{name}", ["tracka.behave", "--names", name], [f"nx_rl_{name}"]))
    return jobs


def job(name, cmd, deps):
    return {"name": name, "cmd": cmd, "deps": deps}


def is_done(name):
    return (JOBS_DIR / f"{name}.done").exists()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--only", default="")
    parser.add_argument("--job", default="")
    args = parser.parse_args()
    os.makedirs(JOBS_DIR, exist_ok=True)
    os.makedirs(LOGS, exist_ok=True)
    if args.job:
        for j in job_list():
            if j["name"] == args.job and not is_done(j["name"]) and claim(j["name"]):
                run(j, args.worker)
        return
    while True:
        jobs = job_list()
        pending = []
        for j in jobs:
            if not is_done(j["name"]) and j["name"].startswith(args.only):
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
            if not any_claimed():
                print("nothing runnable", flush=True)
                return
            time.sleep(IDLE_SLEEP)
            continue
        run(picked, args.worker)


def claim(name):
    try:
        fd = os.open(JOBS_DIR / f"{name}.claim", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    return True


def any_claimed():
    for path in JOBS_DIR.iterdir():
        if path.suffix == ".claim":
            return True
    return False


def run(j, worker):
    print(time.strftime("%H:%M:%S"), "worker", worker, "start", j["name"], flush=True)
    t0 = time.time()
    with open(LOGS / f"{j['name']}.log", "a", encoding="utf-8") as log:
        code = subprocess.call([sys.executable, "-X", "utf8", "-u", "-m"] + j["cmd"], stdout=log, stderr=subprocess.STDOUT)
    seconds = time.time() - t0
    if code == 0:
        with open(JOBS_DIR / f"{j['name']}.done", "w") as f:
            f.write(f"{seconds:.0f}\n")
    else:
        with open(JOBS_DIR / f"{j['name']}.failed", "w") as f:
            f.write(f"exit {code}\n")
    os.remove(JOBS_DIR / f"{j['name']}.claim")
    print(time.strftime("%H:%M:%S"), "worker", worker, "end", j["name"], "code", code, f"{seconds:.0f}s", flush=True)


if __name__ == "__main__":
    main()
