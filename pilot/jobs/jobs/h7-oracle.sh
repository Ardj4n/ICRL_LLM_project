# Batch A, 50 rounds, seeds 0-2: C8, the self-judge replaced by the exact oracle (PROTOCOL_GAME24.md, 2026-12-10).
# Started by: run_experiment.sh h7-oracle. No judge phase. Expected about 2.4 h: C1's measured policy phase,
# 0.57-0.65 h per seed, about 1.9 h with model loading, plus setup, download and the final 5-minute wait.
. "$ROOT/pilot/jobs/model_bf16.sh"
QUEUE="$(experiment C8)"
