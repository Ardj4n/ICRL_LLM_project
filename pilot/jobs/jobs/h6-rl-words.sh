# Batch A, 50 rounds, seeds 0-2: W2, W3. Started by: run_experiment.sh h6-rl-words
. "$ROOT/pilot/jobs/model_bf16.sh"
QUEUE="$(experiment W2 W3)"
