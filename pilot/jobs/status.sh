#!/usr/bin/env bash
# Where the queue is: current run, round, time per round, last push, GPU memory.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
STATE="$ROOT/pilot/runs"
PY="${GAME24_PY:-$ROOT/pilot/runs/_deps/venv/bin/python}"
if ! flock -n "$STATE/queue.lock" true 2>/dev/null; then echo "Queue:       RUNNING"; else echo "Queue:       not running"; fi
id="$(cat "$STATE/queue.current" 2>/dev/null)"
echo "Current run: ${id:-none}"
dir="$ROOT/${GAME24_RESULTS:-pilot/results}/$id${GAME24_RESULTS:+/results}"
[ -n "$id" ] && "$PY" - "$dir" <<'P'
import json, sys
from pathlib import Path
d = Path(sys.argv[1])
info = json.loads((d / "run.json").read_text()) if (d / "run.json").exists() else {}
rows = []
for line in (d / "rounds.jsonl").read_text().splitlines() if (d / "rounds.jsonl").exists() else []:
    try:
        rows.append(json.loads(line))
    except json.JSONDecodeError:
        pass
print(f"Status:      {info.get('status')}, {info.get('resumed') or 'not resumed'}")
judged = {r["round"] for r in rows if r["phase"] == "judge"}
print(f"Rounds done: {len(judged)} of {info.get('rounds_requested')} (numbered from 0)")
for r in rows[-6:]:
    print(f"  round {r['round']} {r['phase']:6} {r['seconds']:7.1f} s  cache peak {r['kv_cache_peak']}  "
          f"preemptions {r['preemptions']}  hit max_tokens {r['finish_length']}/{r['n_prompts']}")
P
echo "Last push:   $(cat "$STATE/queue.push" 2>/dev/null || echo none yet)"
if [ -s "$STATE/queue.heartbeat" ]; then
    # A large gap means the session was paused or killed while the queue was running.
    awk -v now="$(date +%s)" 'NR>1 && $1-p>m {m=$1-p; at=p} {p=$1} END {
        printf "Heartbeat:   last %d s ago, longest gap %d s\n", now-p, m; if (m > 600) print "             gap started " strftime("%F %T", at)}' \
        "$STATE/queue.heartbeat"
fi
echo "GPU memory:  $(nvidia-smi 2>/dev/null | grep -m1 -oE '[0-9]+MiB / +[0-9]+MiB' || echo unknown)"
echo "Log:         $STATE/queue.log"
tail -n 4 "$STATE/queue.log" 2>/dev/null | sed 's/^/  /'
