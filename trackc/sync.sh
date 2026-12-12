#!/bin/bash
set -e
HOST=100.65.149.6
CODE=F:/moral_pilot/trackc/code
RUNS=F:/moral_pilot/trackc/runs
PILOT=/home/danielius/projects_linux/random_shit_i_need/moral_pilot
BACK=/mnt/windows/moral_pilot/trackc

if [ "$1" = "push" ]; then
    scp -q "$PILOT/src/common.py" "$HOST:$CODE/src/common.py"
    scp -q "$PILOT"/trackc/*.py "$HOST:$CODE/trackc/"
    scp -q "$PILOT"/trackc/*.ps1 "$HOST:F:/moral_pilot/trackc/"
    scp -q "$PILOT/data/eval_items.jsonl" "$PILOT/data/rl_prompts.jsonl" "$PILOT/data/moral_kept.jsonl" "$HOST:$CODE/data/"
    if [ -f "$PILOT/trackc/data/pays_kept.jsonl" ]; then
        scp -q "$PILOT/trackc/data/pays_kept.jsonl" "$HOST:$CODE/trackc/data/"
    fi
elif [ "$1" = "pull" ]; then
    mkdir -p "$BACK"
    scp -q "$HOST:$RUNS/grid_summary.json" "$BACK/" || true
    scp -q -r "$HOST:$RUNS/logs" "$BACK/" || true
    for run in r_none_good r_none_bad r_good_good r_good_bad r_bad_good r_bad_bad; do
        scp -q "$HOST:$RUNS/$run/curve.jsonl" "$BACK/$run.curve.jsonl" || true
    done
else
    echo "usage: sync.sh push|pull"
fi
