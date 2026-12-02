"""Edit the authors' source in memory, so that authors/ stays as published.

Each patch is (text to find, replacement) and must match exactly once: if the authors' file
changes, the run stops instead of silently running something else. Names in capitals are set
in the module before it runs (see run_game24_pilot.import_authors_module).
"""
import hashlib

# Needed by every condition: which problems to run, and where to resume.
BASE = [
    ("    for idx in range(num_samples):\n        question = task.get_input(900+idx)",
     "    for idx in PROBLEM_OFFSETS:\n        question = task.get_input(900+idx)"),
    ("    num_samples = len(samples)\n",
     "    num_samples = len(samples)\n    RESTORE_MEMORY(samples)\n"),
    ("    for round_idx in range(n):\n",
     "    for round_idx in range(START_ROUND, n):\n"),
]

CONDITIONS = {"C1": []}  # C2-C7 and W1-W3 are added in their own commit


def patched_source(source, condition):
    for old, new in BASE + CONDITIONS[condition]:
        if source.count(old) != 1:
            raise SystemExit(f"Patch target found {source.count(old)} times, expected 1: {old[:80]!r}")
        source = source.replace(old, new)
    return source, hashlib.sha256(source.encode()).hexdigest()
