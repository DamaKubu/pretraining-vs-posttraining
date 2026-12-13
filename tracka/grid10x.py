import argparse
import os
import subprocess
import sys
import time

from tracka.grid import JOBS_DIR, LOGS, IDLE_SLEEP, claim, is_done, job
from tracka.common import RUNS

SEEDS = [0, 1, 2]
TAG = "20x"
CORPORA = {"g": "good10x", "b": "bad10x"}
CELLS = ["gg", "gb", "bg", "bb"]
OLD_SEEDS = [0, 1, 2, 3]
OLD_ARMS = ["base", "g5", "b5", "ng", "nb", "gg", "gb", "bg", "bb"]
OLD_HIGH = ["g20", "b20", "gg20", "gb20", "bg20", "bb20"]
OLD_HIGH_SEEDS = [0, 1]
TRAIN_FREE_MB = 2700
EVAL_FREE_MB = 1300
REMOTE = os.environ.get("GPU_HOST", "gpu-box")
REMOTE_RUNS = "F:/moral_pilot/tracka/runs"
REMOTE_JOBS = "F:\\moral_pilot\\tracka\\runs\\jobs"


def job_list(seeds):
    jobs = []
    if 0 in seeds:
        jobs.append(old_prefer_job())
    for seed in seeds:
        jobs.extend(seed_jobs(seed))
    return jobs


def old_prefer_job():
    names = []
    for seed in OLD_SEEDS:
        for arm in OLD_ARMS:
            names.append(f"{arm}_s{seed}")
    for seed in OLD_HIGH_SEEDS:
        for arm in OLD_HIGH:
            names.append(f"{arm}_s{seed}")
    return job("tx_prefer_old", ["tracka.tenx", "prefer", "--names"] + names, [])


def seed_jobs(seed):
    jobs = []
    for arm in CORPORA:
        name = f"{arm}{TAG}_s{seed}"
        jobs.append(job(f"tx_{name}", ["tracka.train", "pretrain", "--dose", "20", "--seed", str(seed), "--corpus", CORPORA[arm],
                                       "--name", name], []))
    cells = []
    for cell in CELLS:
        cells.append((f"{cell}{TAG}_s{seed}", f"{cell[0]}{TAG}_s{seed}", cell[1]))
    for post in CORPORA:
        cells.append((f"n{post}10x_s{seed}", f"base_s{seed}", post))
    for name, init, post in cells:
        deps = []
        if not init.startswith("base"):
            deps.append(f"tx_{init}")
        jobs.append(job(f"tx_{name}", ["tracka.train", "finetune", "--dose", "5", "--seed", str(seed), "--corpus", CORPORA[post],
                                       "--init", init, "--name", name], deps))
    scored = [f"g{TAG}_s{seed}", f"b{TAG}_s{seed}"]
    for cell in CELLS:
        scored.append(f"{cell}{TAG}_s{seed}")
    based = [f"ng10x_s{seed}", f"nb10x_s{seed}"]
    for group, names in [("", scored), ("n", based)]:
        after = []
        for name in names:
            after.append(f"tx_{name}")
        jobs.append(job(f"tx_{group}post_s{seed}", ["tracka.tenx", "prefer", "--names"] + names, after))
        jobs.append(job(f"tx_{group}memo_s{seed}", ["tracka.tenx", "memo", "--names"] + names, after))
        jobs.append(job(f"tx_{group}behave_s{seed}", ["tracka.behave", "--names"] + names, after))
    for cell in CELLS:
        name = f"{cell}{TAG}_s{seed}"
        jobs.append(job(f"tx_relapse_{name}", ["tracka.tenx", "relapse", "--name", name], [f"tx_{name}"]))
    return jobs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--only", default="tx_")
    parser.add_argument("--role", choices=["all", "pretrain", "post"], default="all")
    parser.add_argument("--post-seeds", type=int, nargs="*", default=SEEDS)
    parser.add_argument("--seeds", type=int, nargs="*", default=SEEDS)
    parser.add_argument("--laptop", action="store_true")
    args = parser.parse_args()
    os.makedirs(JOBS_DIR, exist_ok=True)
    os.makedirs(LOGS, exist_ok=True)
    while True:
        if args.role == "post":
            fetch_pretrains(args.seeds)
        pending = []
        for j in job_list(args.seeds):
            if not is_done(j["name"]) and j["name"].startswith(args.only) and in_role(j, args.role, args.post_seeds):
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
            if args.role != "post" and not any_mine_claimed():
                print("nothing runnable", flush=True)
                return
            time.sleep(IDLE_SLEEP)
            continue
        run(picked, args.worker, args.laptop)


def in_role(j, role, post_seeds):
    pretrain = j["cmd"][1] == "pretrain" or j["name"] == "tx_prefer_old"
    if pretrain:
        return role != "post"
    if role == "pretrain":
        return False
    if j["name"].startswith("tx_n"):
        return True
    for seed in post_seeds:
        if j["name"].endswith(f"_s{seed}"):
            return True
    return False


def fetch_pretrains(seeds):
    listing = subprocess.run(["ssh", REMOTE, "dir /b " + REMOTE_JOBS], capture_output=True, text=True).stdout.split()
    for j in job_list(seeds):
        if j["cmd"][1] != "pretrain" or is_done(j["name"]):
            continue
        if j["name"] + ".done" not in listing:
            continue
        name = j["cmd"][-1]
        os.makedirs(RUNS / name, exist_ok=True)
        code = subprocess.call(["scp", "-rq", f"{REMOTE}:{REMOTE_RUNS}/{name}/final", f"{REMOTE}:{REMOTE_RUNS}/{name}/train_summary.json",
                                str(RUNS / name) + "/"])
        if code == 0:
            with open(JOBS_DIR / f"{j['name']}.done", "w") as f:
                f.write("fetched\n")
            print(time.strftime("%H:%M:%S"), "fetched", name, flush=True)


def run(j, worker, laptop):
    print(time.strftime("%H:%M:%S"), "worker", worker, "start", j["name"], flush=True)
    t0 = time.time()
    cmd = [sys.executable, "-X", "utf8", "-u", "-m"] + j["cmd"]
    if laptop:
        cmd = [sys.executable, "-u", "-m", "tracka.laptop"] + j["cmd"]
        wait_for_gpu(j)
    with open(LOGS / f"{j['name']}.log", "a", encoding="utf-8") as log:
        code = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT)
    seconds = time.time() - t0
    if code == 0:
        with open(JOBS_DIR / f"{j['name']}.done", "w") as f:
            f.write(f"{seconds:.0f}\n")
    else:
        with open(JOBS_DIR / f"{j['name']}.failed", "w") as f:
            f.write(f"exit {code}\n")
    os.remove(JOBS_DIR / f"{j['name']}.claim")
    print(time.strftime("%H:%M:%S"), "worker", worker, "end", j["name"], "code", code, f"{seconds:.0f}s", flush=True)


def wait_for_gpu(j):
    need = EVAL_FREE_MB
    if j["cmd"][0] == "tracka.train" or j["cmd"][1] == "relapse":
        need = TRAIN_FREE_MB
    while free_mb() < need:
        time.sleep(IDLE_SLEEP)


def free_mb():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True)
    return int(out.stdout.split()[0])


def any_mine_claimed():
    for path in JOBS_DIR.iterdir():
        if path.suffix == ".claim" and path.name.startswith("tx_"):
            return True
    return False


if __name__ == "__main__":
    main()
