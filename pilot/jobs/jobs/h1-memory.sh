# Batch A, 50 rounds, seeds 0-2: C2, C3. Started by: run_experiment.sh h1-memory
. "$ROOT/pilot/jobs/model_bf16.sh"
QUEUE="$(experiment C2 C3)"
