# Token-level attention for 3 examples of the attention-heads run, the data for the highlighted-text figures.
# Forward passes only, no generation: pilot/attention_highlight.py. Started by: run_experiment.sh attention-highlight
# Expected: about 35 min, nearly all of it fixed cost (setup and download up to 25 min, 5 min wait at the end);
# the work itself is under 1 min (model load ~5 s, 6 forward passes of ~480 tokens, the run's archive read).
# The figures are made afterwards, outside the job: pilot/attention_highlight_render.py (matplotlib, pdflatex).
. "$ROOT/pilot/jobs/model_bf16.sh"
QUEUE=""

job_work() {   # instead of a queue of runs, see main() in job_common.sh
    local code there
    RUN="attention-highlight_qwen3-8b-bf16_C1_even_s012"
    RUN_DIR="$ROOT/pilot/results/$RUN"
    there="$DRIVE/icrl-game24/results/$RUN"
    if [ "$("$PY" -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' "$there/run.json" 2>/dev/null)" = completed ]; then
        say "e. $RUN: already completed on SwitchDrive, skipped"; return 0
    fi
    say "e. $RUN: starting"
    HF_HUB_OFFLINE=1 "$PY" "$ROOT/pilot/attention_highlight.py" --model "$MODEL" --out "$RUN_DIR" < /dev/null 2>&1 &
    RUN_PID=$!
    wait "$RUN_PID"; code=$?; RUN_PID=""
    say "h. Final copy and push"
    final_save || { code=1; say "h. $RUN: THE FINAL COPY TO SWITCHDRIVE FAILED"; }
    say "h. $RUN: $(status_of), backup $LAST_COPY"
    ls -la "$RUN_DIR"
    [ "$code" -eq 0 ] && [ "$(status_of)" = completed ]
}
