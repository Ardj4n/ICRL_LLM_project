#!/usr/bin/env bash
# The night run: C1, seed 0, batch A, 25 rounds, Qwen3-8B bf16, on a 3g.40gb Renku job. No parameters.
#   bash night_test_c1_bf16_seed0.sh
# Does everything: checks, setup, model download, resume from SwitchDrive, the run, copies, push.
# Submitting it again continues an interrupted run. What each step does: pilot/jobs/README.md
exec 2>&1
cd "$(dirname "${BASH_SOURCE[0]}")" || exit 1
export GIT_TERMINAL_PROMPT=0 GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0='*'

# The run must use exactly the tested code, even if main moves later. Documents and results may change.
CODE=(authors pilot/run_game24_pilot.py pilot/attempts.py pilot/patches.py pilot/probe_system.py pilot/fake_backend.py
    pilot/setup_renku.sh pilot/requirements.lock.txt pilot/jobs/job_entry.sh pilot/jobs/job_common.sh pilot/jobs/jobs/c1-bf16-seed0.sh)
TESTED=fd80346e1b01fa981d37a510da461a73e77d5fd3947fa9c85ee3460146acfa59
found="$(git ls-tree -r HEAD -- "${CODE[@]}" | sha256sum | cut -d' ' -f1)"
changed="$(git status --porcelain -- "${CODE[@]}")"
if [ "$found" != "$TESTED" ] || [ -n "$changed" ]; then
    echo "STOPPED: the code is not the tested one (commit $(git rev-parse HEAD), code $found)"
    echo "$changed"
    exit 1
fi
echo "code: as tested"
GAME24_COMMIT="$(git rev-parse HEAD)" exec bash pilot/jobs/job_entry.sh c1-bf16-seed0
