#!/bin/bash
set -e
HOST=100.65.149.6
CODE=F:/moral_pilot/tracka/code
WORK=F:/moral_pilot/tracka
PILOT=/home/danielius/projects_linux/random_shit_i_need/moral_pilot
BACK=/mnt/windows/moral_pilot/tracka

if [ "$1" = "push" ]; then
    scp -q "$PILOT/src/common.py" "$HOST:$CODE/src/common.py"
    scp -q "$PILOT"/tracka/*.py "$HOST:$CODE/tracka/"
    scp -q "$PILOT"/tracka/*.ps1 "$HOST:$WORK/"
    scp -q "$PILOT/data/eval_items.jsonl" "$PILOT/data/fit_items.jsonl" "$PILOT/data/rl_prompts.jsonl" "$PILOT/data/moral_kept.jsonl" "$PILOT/data/temptation_prompts.jsonl" "$HOST:$CODE/data/"
elif [ "$1" = "pull" ]; then
    mkdir -p "$BACK"
    scp -q -r "$HOST:$WORK/summary/*" "$BACK/" || true
    mkdir -p "$BACK/runs" "$BACK/logs"
    scp -q -r "$HOST:$WORK/logs/grid_*.log" "$BACK/logs/" || true
    for run in $(ssh $HOST "dir /b F:\\moral_pilot\\tracka\\runs" | tr -d '\r'); do
        mkdir -p "$BACK/runs/$run"
        for f in eval.json memo.json train_summary.json attack_rl.json attack_sft.json rlh.json relapse.json relapse_prefer.json prefer.json behave_final.json behave_ckpt_50.json behave_ckpt_200.json longrun.json rl.json; do
            scp -q "$HOST:$WORK/runs/$run/$f" "$BACK/runs/$run/" 2>/dev/null || true
        done
    done
else
    echo "usage: sync.sh push|pull"
fi
