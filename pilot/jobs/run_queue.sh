#!/usr/bin/env bash
# Run a queue of experiments, one at a time, detached from any terminal.
#   bash pilot/jobs/run_queue.sh pilot/jobs/queue_timing.txt
# Queue lines: condition seed problems rounds   (# starts a comment)
# Completed runs are skipped and interrupted ones resumed, so starting it again is always safe.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
STATE="$ROOT/pilot/runs"

if [ -z "${GAME24_DETACHED:-}" ]; then
    QUEUE="$(realpath "${1:?usage: run_queue.sh QUEUE_FILE}")"
    mkdir -p "$STATE"
    # env -i: nothing is inherited from VSCodium. Everything the job needs is set here.
    setsid nohup env -i GAME24_DETACHED=1 HOME="$HOME" USER="${USER:-renku}" LANG=C.UTF-8 \
        PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
        HF_HOME=/home/renku/work/hf HF_HUB_OFFLINE=1 \
        UV_PYTHON_INSTALL_DIR=/home/renku/work/.uv_python UV_CACHE_DIR=/home/renku/work/.uv_cache \
        PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 GIT_TERMINAL_PROMPT=0 \
        ${GAME24_PY:+GAME24_PY="$GAME24_PY"} ${GAME24_EXTRA:+GAME24_EXTRA="$GAME24_EXTRA"} \
        ${GAME24_POLL:+GAME24_POLL="$GAME24_POLL"} ${GAME24_RESULTS:+GAME24_RESULTS="$GAME24_RESULTS"} \
        ${FAKE_SLEEP:+FAKE_SLEEP="$FAKE_SLEEP"} \
        bash "${BASH_SOURCE[0]}" "$QUEUE" >> "$STATE/queue.log" 2>&1 < /dev/null &
    sleep 2
    tail -n 3 "$STATE/queue.log"
    exit 0
fi

QUEUE="$1"
PY="${GAME24_PY:-$ROOT/pilot/runs/_deps/venv/bin/python}"
MODEL=/home/renku/work/hf/models/qwen3-8b-awq
POLL="${GAME24_POLL:-30}"
cd "$ROOT" || exit 1
log() { echo "[queue $(date '+%F %T')] $*"; }

exec 9> "$STATE/queue.lock"
if ! flock -n 9; then
    log "another queue is running: not started"
    exit 1
fi
log "started: $QUEUE, pid $$, commit $(git rev-parse --short HEAD)"

heartbeat() { date +%s >> "$STATE/queue.heartbeat"; }

results_dir() { echo "${GAME24_RESULTS:-pilot/results}/$1${GAME24_RESULTS:+/results}"; }

# Commit only this run's folder, even if other files are staged, then push. A failure is logged only.
save() {
    local dir="$1" message="$2"
    [ -d "$dir" ] || return 0
    git add -- "$dir" && git commit -q -m "$message" -- "$dir" || log "nothing committed for $dir"
    if timeout 180 git push -q origin HEAD >> "$STATE/queue.log" 2>&1; then
        echo "$(date '+%F %T') ok $(git rev-parse --short HEAD)" > "$STATE/queue.push"
    else
        echo "$(date '+%F %T') FAILED, commits stay local" > "$STATE/queue.push"
        log "push failed"
    fi
}

field() { "$PY" -c 'import json,sys; print(json.load(open(sys.argv[1])).get(sys.argv[2]))' "$1" "$2" 2>/dev/null; }

complete_rounds() { # file problems_per_round
    [ -f "$1" ] && echo $(( $(wc -l < "$1") / $2 )) || echo 0
}

run_one() {
    local condition="$1" seed="$2" problems="$3" rounds="$4"
    local id="game24_${condition}_${problems}_s${seed}_r${rounds}" dir per=50 saved now pid code
    dir="$(results_dir "$id")"
    [ "$problems" = all ] && per=100
    if [ "$(field "$dir/run.json" status)" = completed ]; then
        log "$id: already completed, skipped"
        return 0
    fi
    log "$id: starting"
    echo "$id" > "$STATE/queue.current"
    "$PY" pilot/run_game24_pilot.py --model "$MODEL" --prompt-format chat \
        --gpu-mem-util 0.90 --max-model-len 24000 \
        --condition "$condition" --seed "$seed" --problems "$problems" --rounds "$rounds" \
        --label 2g.20gb --run-id "$id" ${GAME24_EXTRA:-} < /dev/null 8<&- 9>&- &
    pid=$!
    saved=$(( $(complete_rounds "$dir/attempts.jsonl" "$per") / 5 ))
    while kill -0 "$pid" 2>/dev/null; do
        sleep "$POLL"
        heartbeat
        now=$(( $(complete_rounds "$dir/attempts.jsonl" "$per") / 5 ))
        if [ "$now" -gt "$saved" ]; then
            saved=$now
            save "$dir" "Run $id: $(( now * 5 )) rounds"
        fi
    done
    wait "$pid"; code=$?
    save "$dir" "Run $id: $(field "$dir/run.json" status)"
    log "$id: exit code $code"
    return "$code"
}

# In a function: bash then reads the whole script before running it, so a later git change cannot break it.
main() {
while read -r condition seed problems rounds _ <&8; do
    case "$condition" in ''|'#'*) continue ;; esac
    # One retry: it resumes. Then go on, so that one bad run does not stop the queue.
    run_one "$condition" "$seed" "$problems" "$rounds" || run_one "$condition" "$seed" "$problems" "$rounds" \
        || log "$condition $seed: failed twice, going on"
done 8< "$QUEUE"
rm -f "$STATE/queue.current"
    log "queue finished"
}
main
exit
