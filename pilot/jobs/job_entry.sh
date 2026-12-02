#!/usr/bin/env bash
# Entry point of a Renku job: bash pilot/jobs/job_entry.sh NAME, for pilot/jobs/jobs/NAME.sh.
# See pilot/jobs/README.md for the launcher form. Everything is printed: the job's log is the record.
exec 2>&1
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NAME="${1:-}"
if ! [[ "$NAME" =~ ^[a-z0-9-]+$ ]] || [ ! -f "$HERE/jobs/$NAME.sh" ]; then
    echo "STOPPED: no job named '$NAME'. Jobs: $(cd "$HERE/jobs" && ls | sed 's/\.sh$//' | tr '\n' ' ')"
    exit 2
fi
exec bash "$HERE/job_common.sh" "$NAME"
