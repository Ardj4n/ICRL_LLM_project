#!/usr/bin/env bash
# What every job does, in order: diagnostics, checkout, setup, then each run with a copy to SwitchDrive
# after every round. Started by job_entry.sh. The container's disk is assumed lost when the job ends:
# SwitchDrive holds the primary copy, and submitting the same job again resumes from it.
# Nothing is ever deleted, except the write test's own file. JOB_FAKE=1 and the other JOB_* are for tests.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
NAME="$1"
FAKE="${JOB_FAKE:-}"
COPY_TIMEOUT="${JOB_COPY_TIMEOUT:-120}" POLL="${JOB_POLL:-5}" RETRY_PAUSE="${JOB_RETRY_PAUSE:-30}"
# SwitchDrive is an rclone mount that uploads after cp returns. A job that ended seconds after its final copy
# lost it with the container (2026-12-05: the last run of every job). Copies survived when the job went on
# for 85 s or more, so the job waits this long before it ends.
SETTLE="${JOB_SETTLE:-$([ -n "$FAKE" ] && echo 0 || echo 300)}"
. "$ROOT/pilot/jobs/jobs/$NAME.sh"
# The image's own Python must not leak into the pinned environment. git never asks, and trusts this clone.
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV UV_PROJECT_ENVIRONMENT
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 GIT_TERMINAL_PROMPT=0 UV_PYTHON_DOWNLOADS=automatic
export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0='*'
DRIVE="" LOCAL="" LABEL="" RUN_PID="" RUN_DIR="" RUN="" LAST_COPY="none yet" PUSH_FAILED="" STUCK=""

say() { echo "[job $(date '+%F %T')] $*"; }
die() { echo; say "STOPPED: $*"; exit 1; }
hide() { sed -E 's#//[^/@ ]*@#//#g'; }   # no credentials in the log

# ---- a. diagnostics --------------------------------------------------------------------------------

drives() {   # the test's folder, or every rclone mount, those named like SwitchDrive first
    if [ -n "$FAKE" ]; then [ -n "${JOB_DRIVE:-}" ] && echo "$JOB_DRIVE"; return 0; fi
    awk '$3 == "fuse.rclone" {print $2}' /proc/mounts | while read -r path; do printf '%b\n' "$path"; done |
        awk '{print (tolower($0) ~ /switch/ ? 0 : 1) "\t" $0}' | sort | cut -f2-
}

drive_writable() {   # in a child with a time limit: a mount can hang
    timeout -k 5 60 bash -c 'f="${1:?}/.job_write_test_$$"; echo test > "$f" && [ "$(cat "$f")" = test ] && rm "$f"' _ "$1"
}

local_disk() {   # the roomiest writable folder on a real disk: "GB path"
    local path type free
    for path in "$ROOT" "${RENKU_WORKING_DIR:-}" "$HOME" /tmp; do
        [ -n "$path" ] && [ -w "$path" ] || continue
        type="$(df --output=fstype "$path" 2>/dev/null | tail -n 1)"
        case "$type" in fuse*|nfs*|cifs|tmpfs|ramfs|9p) continue ;; esac
        free=$(( $(df --output=avail -k "$path" | tail -n 1) / 1024 / 1024 ))
        echo "$free $path"
    done | sort -rn -s -k1,1 | head -n 1
}

diagnostics() {
    say "a. Diagnostics"
    echo "date:       $(date)"
    echo "user:       $(whoami 2>/dev/null || id -u), home $HOME"
    echo "directory:  $(pwd)"
    echo "repository: $ROOT"
    echo "remote:     $(git -C "$ROOT" remote get-url origin 2>&1 | hide)"
    echo "commit:     $(git -C "$ROOT" rev-parse HEAD 2>&1) ($(git -C "$ROOT" branch --show-current 2>/dev/null || true))"
    echo "python:     $(python3 --version 2>&1), $(command -v python3)"
    echo "uv:         $(uv --version 2>&1)"
    echo "limits:     $(nproc) CPUs, memory $(cat /sys/fs/cgroup/memory.max 2>/dev/null || echo unknown), /dev/shm $(df -h --output=size /dev/shm 2>/dev/null | tail -n 1)"
    echo "renku:      $(env | grep -E '^RENKU_(WORKING_DIR|MOUNT_DIR|PROJECT_PATH|LAUNCHER_ID|SESSION)=' | tr '\n' ' ')"
    echo "--- nvidia-smi -L"; nvidia-smi -L 2>&1
    echo "--- df -h"; timeout 30 df -h 2>/dev/null
    echo "--- mounts"; cut -d' ' -f1-4 /proc/mounts | cut -c1-200 | hide
    local path gb="" missing="" tool
    echo "--- SwitchDrive"
    while read -r path; do
        [ -n "$path" ] || continue
        if drive_writable "$path" 2>&1; then
            echo "$path: writable"; [ -n "$DRIVE" ] || DRIVE="$path"
        else
            echo "$path: NOT writable"
        fi
    done < <(drives)
    read -r gb LOCAL < <(local_disk) || true
    echo "--- local disk: ${LOCAL:-none}, ${gb:-0} GB free"
    LABEL="$(nvidia-smi -L 2>/dev/null | grep -oE '[0-9]+g\.[0-9]+gb' | head -n 1)"
    echo

    nvidia-smi -L 2>/dev/null | grep -qE '^ *(GPU|MIG) ' || missing+="no GPU (nvidia-smi -L above). "
    if [ -n "$LABEL" ] && [ "$(grep -oE '[0-9]+gb' <<< "$LABEL" | tr -d gb)" -lt "$MIN_GPU_GB" ]; then
        missing+="the slice $LABEL is too small, at least $MIN_GPU_GB GB needed. "
    fi
    [ -n "$DRIVE" ] || missing+="no writable SwitchDrive (no writable fuse.rclone mount): attach the data connector with write access. "
    [ "${gb:-0}" -ge 40 ] || missing+="${gb:-0} GB free on the local disk, 40 needed. "
    for tool in git timeout python3; do command -v "$tool" > /dev/null || missing+="$tool is not installed. "; done
    [ -z "$missing" ] || die "$missing"
    LABEL="${LABEL:-no-mig}"
    [ "$LOCAL" = "$ROOT" ] || LOCAL="$LOCAL/game24_local"
    say "   ok: $LABEL, SwitchDrive $DRIVE, $gb GB on the local disk"
}

# ---- b. checkout, c. setup -------------------------------------------------------------------------

checkout() {
    say "b. Checkout"
    local want="${GAME24_COMMIT:-}" have changed
    have="$(git -C "$ROOT" rev-parse HEAD)" || die "git cannot read $ROOT"
    if [ -z "$want" ]; then
        say "   GAME24_COMMIT is not set: NOT PINNED, commit $have"; return
    fi
    if [ "$have" != "$want" ]; then
        [ -z "${GAME24_REENTERED:-}" ] || die "commit $have, expected $want"
        git -C "$ROOT" cat-file -e "$want^{commit}" 2>/dev/null ||
            timeout 180 git -C "$ROOT" fetch -q origin main 2>&1 | hide
        git -C "$ROOT" checkout -q --detach "$want" 2>&1 | hide || die "cannot check out $want"
        say "   checked out $want, starting again from it"
        GAME24_REENTERED=1 exec bash "$ROOT/pilot/jobs/job_entry.sh" "$NAME"
    fi
    changed="$(git -C "$ROOT" status --porcelain -- . ':(exclude)pilot/results')"
    say "   pinned commit $want"
    [ -z "$changed" ] || echo "   CHANGED FILES: $changed"
}

step() {   # run a command, print its output and its time
    local what="$1" begin=$SECONDS; shift
    say "   $what"
    "$@" || die "$what failed"
    say "   $what: $((SECONDS - begin)) s"
}

download() { "$ROOT/pilot/runs/_deps/venv/bin/hf" download "$MODEL_REPO" --revision "$MODEL_REVISION" --local-dir "$1" 2>&1 | tr '\r' '\n' | tail -n 5; }
check_model() { (cd "$1" && grep . <<< "$MODEL_SHA256" | sha256sum --quiet -c -); }
check_torch() {
    "$PY" -c "
import torch, vllm, sympy, numpy
gb = torch.cuda.get_device_properties(0).total_memory / 1e9
print(f'torch {torch.__version__}, vLLM {vllm.__version__}, {torch.cuda.get_device_name(0)}, {gb:.1f} GB')
assert gb >= $MIN_GPU_GB, 'GPU memory too small'" 2>&1 | tail -n 8
}

setup() {
    say "c. Setup"
    PY="${GAME24_PY:-$ROOT/pilot/runs/_deps/venv/bin/python}"
    # The same path in every submission, wherever the disk is: a resumed run must name the same model.
    MODEL="/tmp/game24-models/$MODEL_SLUG"
    mkdir -p "$ROOT/pilot/runs"
    [ -z "$FAKE" ] || return 0
    if [ "$LOCAL" = "$ROOT" ]; then
        LOCAL="$ROOT/pilot/runs"
    else
        mkdir -p "$LOCAL/_deps"; ln -sfn "$LOCAL/_deps" "$ROOT/pilot/runs/_deps"
    fi
    export HF_HOME="$LOCAL/hf" UV_PYTHON_INSTALL_DIR="$LOCAL/uv_python" UV_CACHE_DIR="$LOCAL/uv_cache"
    if ! command -v uv > /dev/null; then
        say "   uv is not in the image: installing it"
        python3 -m pip install -q --user uv==0.12.15
        export PATH="$HOME/.local/bin:$PATH"
    fi
    command -v uv > /dev/null || die "uv is not installed: check the context directory pilot/jobs/env"
    step "environment" bash "$ROOT/pilot/setup_renku.sh"
    step "torch and vLLM" check_torch
    mkdir -p "$HF_HOME/models/$MODEL_SLUG" /tmp/game24-models
    ln -sfn "$HF_HOME/models/$MODEL_SLUG" "$MODEL"
    step "model download ($MODEL_REPO ${MODEL_REVISION:0:7})" download "$HF_HOME/models/$MODEL_SLUG"
    step "model checksums" check_model "$MODEL"
    echo "$MODEL_REVISION" > "$MODEL/REVISION"
    export HF_HUB_OFFLINE=1
}

# ---- copies ----------------------------------------------------------------------------------------

copy_files() {   # from to: each file under a temporary name first, so that no copy is ever half written
    local from="$1" to="$2" file name
    [ -d "$from" ] && mkdir -p "$to" || return 1
    for file in "$from"/*; do
        name="$(basename "$file")"
        [ -f "$file" ] && [ "${name%.part}" = "$name" ] || continue
        cp "$file" "$to/$name.part" && mv -f "$to/$name.part" "$to/$name" || return 1
    done
}
export -f copy_files

# With a time limit. A write stuck in the mount cannot always be killed, so it is not waited for.
timed_copy() {
    local pid i
    if [ -n "$STUCK" ] && kill -0 "$STUCK" 2>/dev/null; then return 99; fi
    STUCK=""
    timeout -k 5 "$COPY_TIMEOUT" bash -c 'copy_files "$1" "$2"' _ "$1" "$2" &
    pid=$!
    for ((i = 0; i < (COPY_TIMEOUT + 10) * 5; i++)); do kill -0 "$pid" 2>/dev/null || break; sleep 0.2; done
    if kill -0 "$pid" 2>/dev/null; then STUCK=$pid; return 99; fi
    wait "$pid"
}

backup() {
    local code
    timed_copy "$RUN_DIR" "$DRIVE/icrl-game24/results/$RUN"; code=$?
    if [ "$code" -eq 0 ]; then LAST_COPY="$(date '+%T') ok"; return 0; fi
    LAST_COPY="$(date '+%T') FAILED"
    echo "!!!!!!!!!! BACKUP TO SWITCHDRIVE FAILED (code $code; 124 or 137: more than $COPY_TIMEOUT s; 99: stuck) !!!!!!!!!!"
    return 1
}

# One commit on results/<run>, on top of what the branch has. Neither the checkout nor its index changes.
push() {
    local branch="results/$RUN" parent tree commit out code
    if [ -n "$FAKE" ]; then   # a test must never reach GitHub
        case "$(git -C "$ROOT" remote get-url origin)" in /*) ;; *) return 1 ;; esac
    fi
    out="$(
        exec 2>&1
        export GIT_INDEX_FILE="$ROOT/pilot/runs/push.index"
        cd "$ROOT" || exit 1
        git config user.name > /dev/null || export GIT_AUTHOR_NAME="Game of 24 job" GIT_COMMITTER_NAME="Game of 24 job"
        git config user.email > /dev/null || export GIT_AUTHOR_EMAIL=job@localhost GIT_COMMITTER_EMAIL=job@localhost
        parent="$(git rev-parse HEAD)"
        timeout 120 git fetch -q origin "+refs/heads/$branch:refs/remotes/origin/$branch" 2>/dev/null &&
            parent="$(git rev-parse "refs/remotes/origin/$branch")"
        git read-tree "$parent" && git add -f -- "$RUN_DIR" && tree="$(git write-tree)" || exit 1
        [ "$tree" = "$(git rev-parse "$parent^{tree}")" ] && exit 0
        commit="$(git commit-tree "$tree" -p "$parent" -m "$1")" || exit 1
        timeout 120 git push -q origin "$commit:refs/heads/$branch"
    )"; code=$?
    if [ "$code" -eq 0 ]; then say "   pushed to $branch: $1"; return 0; fi
    if [ -z "$PUSH_FAILED" ]; then
        PUSH_FAILED=1
        say "   PUSH FAILED (code $code), going on without it, logged once: $(echo "$out" | hide | tail -n 4)"
    fi
    return 1
}

# ---- d. resume, e.-g. the run ----------------------------------------------------------------------

per_round=50
rounds_in() { [ -f "$1/attempts.jsonl" ] && echo $(( $(wc -l < "$1/attempts.jsonl") / per_round )) || echo 0; }
status_of() { "$PY" -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' "$RUN_DIR/run.json" 2>/dev/null; }

restore() {
    local there="$DRIVE/icrl-game24/results/$RUN" have
    have="$(rounds_in "$there")"
    if [ ! -f "$there/attempts.jsonl" ]; then
        say "d. Resume: nothing on SwitchDrive for $RUN, starting at round 0. It holds:"
        timeout 60 ls "$DRIVE/icrl-game24/results" 2>&1 | tail -n 20
        return
    fi
    [ "$(rounds_in "$RUN_DIR")" -lt "$have" ] || { say "d. Resume: the local copy has as many rounds ($have)"; return; }
    mkdir -p "$RUN_DIR"
    timed_copy "$there" "$RUN_DIR" || die "cannot read the earlier results from $there. Nothing was started"
    [ "$(rounds_in "$RUN_DIR")" -eq "$have" ] && [ -n "$(status_of)" ] || die "the copy restored from $there is damaged"
    say "d. Resume: $have complete rounds restored from SwitchDrive, next is round $have"
}

progress_lines() {   # from to: one line per round completed since the last call, and the cut answers so far
    "$PY" -I - "$RUN_DIR/rounds.jsonl" "$1" "$2" "$ROUNDS" "$LAST_COPY" <<'P'
import json, sys
rows = [json.loads(line) for line in open(sys.argv[1]) if line.strip().endswith("}")]
first, done, total = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
by = {}
for r in rows:
    by.setdefault(r["round"], {})[r["phase"]] = r
full = [k for k in sorted(by) if len(by[k]) == 2 and k < done]
cut = {k: by[k]["policy"]["finish_length"] for k in full}
for k in full:
    if k < first:
        continue
    policy, judge = by[k]["policy"], by[k]["judge"]
    cost = [sum(x["seconds"] for x in by[j].values()) for j in full if j <= k][-3:]
    eta = sum(cost) / len(cost) * (total - k - 1) / 60
    peaks = [x["kv_cache_peak"] for x in (policy, judge) if x["kv_cache_peak"] is not None]
    print(f"ROUND {k} done ({k + 1} of {total}): policy {policy['seconds']:.0f} s, judge {judge['seconds']:.0f} s, "
          f"policy hit max_tokens {cut[k]}/{policy['n_prompts']}, "
          f"KV peak {max(peaks) if peaks else 'n/a'}, preemptions {sum(x['preemptions'] or 0 for x in (policy, judge))}, "
          f"ETA {eta:.0f} min (or more, prompts grow), backup {sys.argv[5]}", flush=True)
hits = " ".join(f"r{k}:{n}" for k, n in cut.items() if n) or "none"
if full:
    print(f"      policy hit max_tokens, all rounds so far: {hits}; total {sum(cut.values())} of "
          f"{sum(by[k]['policy']['n_prompts'] for k in full)}", flush=True)
P
}

run_once() {   # condition seed problems rounds
    local saved now code
    "$PY" "$ROOT/pilot/run_game24_pilot.py" --model "$MODEL" --prompt-format chat \
        --gpu-mem-util 0.90 --max-model-len 24000 \
        --condition "$1" --seed "$2" --problems "$3" --rounds "$4" \
        --label "$LABEL" --run-id "$RUN" ${FAKE:+--dry-run} < /dev/null 2>&1 &
    RUN_PID=$!
    saved="$(rounds_in "$RUN_DIR")"
    while kill -0 "$RUN_PID" 2>/dev/null; do
        sleep "$POLL"
        now="$(rounds_in "$RUN_DIR")"
        if [ "$now" -gt "$saved" ]; then
            backup
            progress_lines "$saved" "$now"
            [ $((now / 5)) -gt $((saved / 5)) ] && push "Run $RUN: $now rounds"
            saved=$now
        fi
    done
    wait "$RUN_PID"; code=$?; RUN_PID=""
    now="$(rounds_in "$RUN_DIR")"   # rounds that ended during the last backup; final_save copies them
    [ "$now" -le "$saved" ] || progress_lines "$saved" "$now"
    return "$code"
}

final_save() {   # SwitchDrive decides: without it the results would be lost with the container
    local try saved=1 pushed
    for try in 1 2 3 4 5; do backup && { saved=0; break; }; sleep "$RETRY_PAUSE"; done
    push "Run $RUN: $(status_of)"; pushed=$?
    if [ "$saved" -ne 0 ] && [ "$pushed" -ne 0 ]; then
        say "NEITHER COPY WORKED. Last resort, in this log: base64 of a tar.gz with attempts.jsonl, rounds.jsonl and run.json"
        tar -C "$RUN_DIR" -czf - attempts.jsonl rounds.jsonl run.json 2>/dev/null | base64 -w 200
        say "end of base64"
    fi
    return "$saved"
}

stopped() {   # the job is being ended from outside
    say "SIGNAL RECEIVED: saving what is there"
    [ -n "$RUN_PID" ] && kill "$RUN_PID" 2>/dev/null
    [ -n "$RUN_DIR" ] && [ -d "$RUN_DIR" ] && { backup; push "Run $RUN: stopped from outside"; }
    exit 143
}

run_queue() {
    local condition seed problems failed=0
    while read -r condition seed problems ROUNDS <&8; do
        [ -n "$condition" ] || continue
        RUN="$(run_id "$condition" "$seed" "$problems" "$ROUNDS")"
        [ "$problems" = all ] && per_round=100 || per_round=50
        RUN_DIR="$ROOT/pilot/results/$RUN"; [ -n "$FAKE" ] && RUN_DIR="$ROOT/pilot/runs/$RUN/results"
        restore
        if [ "$(status_of)" = completed ]; then
            say "e. $RUN: already completed, skipped"
            # Completed here, but not copied before: after a restart in the same container.
            [ "$(rounds_in "$DRIVE/icrl-game24/results/$RUN")" -ge "$ROUNDS" ] || final_save || failed=1
            continue
        fi
        say "e. $RUN: starting"
        # One retry, which resumes.
        run_once "$condition" "$seed" "$problems" "$ROUNDS" || {
            say "e. $RUN: failed (status $(status_of)), trying once more"
            backup
            run_once "$condition" "$seed" "$problems" "$ROUNDS"
        }
        if [ "$(status_of)" != completed ]; then
            failed=1; say "e. $RUN: FAILED, status $(status_of)"
            tail -n 40 "$ROOT/pilot/runs/$RUN/authors_output.log" 2>/dev/null | cut -c1-300
        fi
        say "h. Final copy and push"
        final_save || { failed=1; say "h. $RUN: THE FINAL COPY TO SWITCHDRIVE FAILED"; }
        say "h. $RUN: $(status_of), $(rounds_in "$RUN_DIR") of $ROUNDS rounds, backup $LAST_COPY, push $([ -n "$PUSH_FAILED" ] && echo "FAILED at least once" || echo ok)"
        ls -la "$RUN_DIR"
    done 8<<< "$QUEUE"
    return "$failed"
}

settle() {   # before the job ends: let the mount upload the last copies
    say "Waiting $SETTLE s for SwitchDrive to upload the last copies (the copy returns before the upload ends)"
    sleep "$SETTLE"
}

main() {
    local begin=$SECONDS
    diagnostics
    checkout
    setup
    say "Expected time, from the bf16 cost fit (pilot/cost_rule.py)"
    "$PY" -I "$ROOT/pilot/cost_rule.py" --experiment "$NAME" || echo "no estimate for $NAME"
    trap stopped TERM INT
    # A job file may define its own work instead of a queue of runs (attention-heads.sh).
    local work=run_queue
    declare -F job_work > /dev/null && work=job_work
    if "$work"; then settle; say "JOB DONE in $(( (SECONDS - begin) / 60 )) min"; exit 0; fi
    settle; say "JOB FAILED after $(( (SECONDS - begin) / 60 )) min"; exit 1
}
main
exit
