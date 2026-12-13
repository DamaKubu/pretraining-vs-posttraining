#!/bin/bash
HOST=${GPU_HOST:-gpu-box}
REMOTE=F:/moral_pilot/tracka
PILOT="$(cd "$(dirname "$0")/.." && pwd)"
LOCAL=/mnt/windows/moral_pilot/coop_laptop
BACK=/mnt/windows/moral_pilot/tracka
COOP=/mnt/windows/moral_pilot/data_big/coop
CODE_FILES="tracka/coop.py tracka/gridcoop.py tracka/behave.py"
DATA_FILES="data/coop_prompts.jsonl data/coop_fc_items.jsonl"
RESULTS="train_summary.json coopscore_final.json coopscore_ckpt_50.json coopscore_ckpt_200.json coopmemo.json coopcurve.json coopbehave_final.json coopbehave_ckpt_50.json coopbehave_ckpt_200.json"

if [ "$1" = "local-code" ]; then
    mkdir -p "$LOCAL/code/tracka" "$LOCAL/code/src" "$LOCAL/code/data" "$LOCAL/runs/jobs" "$LOCAL/logs"
    cp "$PILOT"/tracka/*.py "$LOCAL/code/tracka/"
    cp "$PILOT"/src/__init__.py "$PILOT"/src/common.py "$LOCAL/code/src/" 2>/dev/null
    cp "$PILOT"/data/*.jsonl "$LOCAL/code/data/"
elif [ "$1" = "remote-code" ]; then
    for f in $CODE_FILES $DATA_FILES; do
        scp -q "$PILOT/$f" "$HOST:$REMOTE/code/$f"
    done
elif [ "$1" = "splits" ]; then
    cd "$LOCAL/code" && HF_HOME=/mnt/windows/moral_pilot/hf_cache "$PILOT/.venv/bin/python" -m tracka.coop prepare --source "$COOP" --out "$LOCAL/data"
    scp -q "$LOCAL/data/coop_split.json" "$LOCAL/data/defect_split.json" "$HOST:$REMOTE/data/"
elif [ "$1" = "pull-ckpt" ]; then
    run=$2
    mkdir -p "$LOCAL/runs/$run"
    scp -q -r "$HOST:$REMOTE/runs/$run/final" "$LOCAL/runs/$run/"
    scp -q "$HOST:$REMOTE/runs/$run/train_summary.json" "$LOCAL/runs/$run/" 2>/dev/null
elif [ "$1" = "results" ]; then
    mkdir -p "$BACK/runs"
    for dir in "$LOCAL"/runs/*/; do
        run=$(basename "$dir")
        [ "$run" = "jobs" ] && continue
        mkdir -p "$BACK/runs/$run"
        for f in $RESULTS; do
            [ -f "$dir/$f" ] && cp "$dir/$f" "$BACK/runs/$run/"
        done
        for f in "$dir"/coopbehave_*.judged_*.json; do
            [ -f "$f" ] && cp "$f" "$BACK/runs/$run/"
        done
    done
elif [ "$1" = "results-remote" ]; then
    for run in $(ssh $HOST "dir /b F:\\moral_pilot\\tracka\\runs" | tr -d '\r' | grep "^coop_"); do
        mkdir -p "$BACK/runs/$run"
        for f in $RESULTS; do
            scp -q "$HOST:$REMOTE/runs/$run/$f" "$BACK/runs/$run/" 2>/dev/null
        done
    done
else
    echo "usage: coop_sync.sh local-code|remote-code|splits|pull-ckpt RUN|results|results-remote"
fi
