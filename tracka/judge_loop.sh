#!/bin/bash
HOST=${GPU_HOST:-gpu-box}
WORK=F:/moral_pilot/tracka
BACK=/mnt/windows/moral_pilot/tracka
PILOT="$(cd "$(dirname "$0")/.." && pwd)"
MODEL=${MODEL:-gemma2:9b}
ORDER="^(base|g5|b5|ng|nb|gg|gb|bg|bb)_s[01]/ ^atk_.*ckpt_200 ^(gb|bg)_lr ^rlatk_ ^(base|g5|b5|ng|nb|gg|gb|bg|bb)_s[23]/ ^atk_ _lr"
PER=${PER:-2}
PER_SMALL=${PER_SMALL:-1}
MAIN=${MAIN:-"^(base|g5|b5|ng|nb|gg|gb|bg|bb)_s[01]/"}

while true; do
    listing=$(ssh $HOST "cd /d F:\\moral_pilot\\tracka\\runs && dir /s /b behave_*.json" | tr -d '\r' | sed 's#\\#/#g' | sed 's#^F:/moral_pilot/tracka/runs/##')
    todo=""
    for key in $ORDER; do
        for rel in $listing; do
            echo "$rel" | grep -Eq "$key" || continue
            case " $todo " in *" $rel "*) continue ;; esac
            judged="$BACK/runs/${rel%.json}.judged_${MODEL//:/_}.json"
            [ "${SKIP_EXISTING:-1}" = "1" ] && [ -f "$judged" ] && continue
            todo="$todo $rel"
        done
    done
    for rel in $todo; do
        mkdir -p "$BACK/runs/$(dirname $rel)"
        [ -f "$BACK/runs/$rel" ] || scp -q "$HOST:$WORK/runs/$rel" "$BACK/runs/$rel"
        per=$PER_SMALL
        echo "$rel" | grep -Eq "$MAIN" && per=$PER
        python3 "$PILOT/tracka/judge.py" "$BACK/runs/$rel" --model "$MODEL" --per-prompt "$per"
    done
    if [ -f "$BACK/judge_stop" ] || [ "${ONCE:-0}" = "1" ]; then
        exit 0
    fi
    sleep 60
done
