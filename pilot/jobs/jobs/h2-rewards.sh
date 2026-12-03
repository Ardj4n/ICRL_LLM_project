# Batch A, 50 rounds, seeds 0-2: C4, C5. Started by: run_experiment.sh h2-rewards
. "$ROOT/pilot/jobs/model_bf16.sh"
QUEUE="$(experiment C4 C5)"
