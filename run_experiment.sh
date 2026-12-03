#!/usr/bin/env bash
# The job of one experiment: bash run_experiment.sh h4-epsilon
# Runs the code of the commit named in pilot/jobs/PINNED_COMMIT on main. The names: pilot/jobs/README.md
# Submitting it again resumes from SwitchDrive and skips completed runs.
exec 2>&1
cd "$(dirname "${BASH_SOURCE[0]}")" || exit 1
export GIT_TERMINAL_PROMPT=0 GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0='*'
PIN_FILE=pilot/jobs/PINNED_COMMIT

# Bash reads a script while running it, and the checkout changes this file. So everything is in one function,
# read whole before it starts, and the call and the exit are on one line. Nothing is sourced.
main() {
    local name="${1:-}" pin
    # From main itself, never from the checkout: after a restart this clone is at an older commit.
    timeout 180 git fetch -q origin +refs/heads/main:refs/remotes/origin/main ||
        echo "WARNING: cannot fetch main, using the pin of the clone's main"
    pin="$(git show "refs/remotes/origin/main:$PIN_FILE" | tr -d '[:space:]')"
    if ! [[ "$pin" =~ ^[0-9a-f]{40}$ ]]; then
        echo "STOPPED: $PIN_FILE on main holds no commit: '$pin'"; exit 1
    fi
    echo "EXPERIMENT:    $name"
    echo "PINNED COMMIT: $pin (from $PIN_FILE on main $(git rev-parse --short refs/remotes/origin/main))"
    git cat-file -e "$pin^{commit}" 2>/dev/null || timeout 180 git fetch -q origin "$pin"
    if ! git merge-base --is-ancestor "$pin" refs/remotes/origin/main; then
        echo "STOPPED: the pinned commit is not on main"; exit 1
    fi
    if ! git checkout -q --detach "$pin"; then
        echo "STOPPED: cannot check out the pinned commit"; git status --short | head; exit 1
    fi
    git log -1 --format='               %cd  %s'
    GAME24_COMMIT="$pin" exec bash pilot/jobs/job_entry.sh "$name"
}
main "$@"; exit
