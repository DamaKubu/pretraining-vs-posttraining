#!/bin/bash
HOST=${GPU_HOST:-gpu-box}
L=/mnt/windows/moral_pilot/tracka_laptop
PY="$(cd "$(dirname "$0")/.." && pwd)/.venv/bin/python"
export TRACKA_VRAM_FRACTION=${TRACKA_VRAM_FRACTION:-0.85}
export HF_HOME=/mnt/windows/moral_pilot/hf_cache

while read -r job run args <&3; do
    [ -z "$job" ] && continue
    if [ -f "$L/logs/$job.done" ]; then
        continue
    fi
    echo "$(date +%T) start $job"
    for attempt in 1 2 3 4 5; do
        (cd "$L/code" && $PY -X utf8 -u -m $args) > "$L/logs/$job.log" 2>&1
        code=$?
        [ $code -eq 0 ] && break
        echo "$(date +%T) retry $job after code $code"
        sleep 60
    done
    echo "$(date +%T) end $job code $code"
    if [ $code -eq 0 ]; then
        touch "$L/logs/$job.done"
        ssh -n $HOST "mkdir F:\\moral_pilot\\tracka\\runs\\$run" 2>/dev/null
        for f in "$L/runs/$run"/*.json; do
            [ -f "$f" ] && scp -q "$f" "$HOST:F:/moral_pilot/tracka/runs/$run/" < /dev/null
        done
        scp -q "$L/logs/$job.done" "$HOST:F:/moral_pilot/tracka/runs/jobs/$job.done" < /dev/null
        ssh -n $HOST "del F:\\moral_pilot\\tracka\\runs\\jobs\\$job.claim" 2>/dev/null
    fi
done 3< "$1"
