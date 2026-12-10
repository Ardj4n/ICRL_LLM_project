"""The experiment jobs: their queues, and the wrapper run end to end on the fake model. No GPU, no GitHub.
    PYTHON_WITH_NUMPY_AND_SYMPY pilot/tests/test_jobs.py
The end-to-end part uses the committed HEAD, in clones under a temporary folder.
"""
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pilot"))
import compare_runs  # noqa: E402
import conditions  # noqa: E402
import cost_rule  # noqa: E402

EXPECTED = {"c1-reference": ["C1"], "h1-memory": ["C2", "C3"], "h2-rewards": ["C4", "C5"], "h3-order": ["C6"],
            "h4-epsilon": ["C7"], "h5-regret": ["W1"], "h6-rl-words": ["W2", "W3"], "h7-oracle": ["C8"]}


def sh(command, cwd=ROOT):
    return subprocess.run(command, cwd=cwd, check=True, capture_output=True, text=True).stdout


def folders(job):
    """The run folders a job writes, from its own file."""
    out = sh(["bash", "-c", f'ROOT="{ROOT}"; . pilot/jobs/jobs/{job}.sh; while read -r c s p r; do [ -z "$c" ] || '
              'echo "$c $s $p $r $(run_id "$c" "$s" "$p" "$r")"; done <<< "$QUEUE"'])
    return [line.split() for line in out.splitlines()]


assert cost_rule.EXPERIMENTS == EXPECTED
seen = {}
for job, members in EXPECTED.items():
    rows = folders(job)
    assert sorted(r[:4] for r in rows) == sorted([c, str(s), "even", "50"] for c in members for s in (0, 1, 2)), rows
    for row in rows:
        assert row[4] not in seen, f"{row[4]}: in {job} and in {seen[row[4]]}"
        seen[row[4]] = job
assert len(seen) == 33
for row in folders("c1-bf16-seed0"):
    assert row[4] not in seen and row[4].endswith("_s0_r25")  # the check run keeps its own folder
print("ok  8 jobs, 33 runs, no run folder in two jobs, none of them the r25 run's")

# C7: rounds 0-24 explore exactly as a 25-round run would.
h = conditions.Hooks("C7", 0, min(50, conditions.PRIMARY_ROUNDS))
share = [h.explore_probability(m) for m in range(50)]
assert abs(sum(share[:25]) / 25 - 0.5232) < 1e-9 and share[25:] == [0.1] * 25
source = (ROOT / "pilot" / "run_game24_pilot.py").read_text()
assert 'conditions.Hooks(args.condition, args.seed, run_info["epsilon_rounds"])' in source
assert '"epsilon_rounds": min(args.rounds, conditions.PRIMARY_ROUNDS)' in source
print("ok  C7 at 50 rounds: rounds 0-24 have the pre-registered schedule, then 0.1")

row = {"prompt_sha": "a", "answer": "x", "scores": ["1"]}
a = {(r, p): dict(row) for r in (0, 1) for p in (900, 902)}
b = {k: dict(v) for k, v in a.items()}
b[1, 902] = dict(row, answer="y")
assert compare_runs.compare(a, b) == [(0, 2, 2, 2, 2, 2), (1, 2, 2, 1, 1, 1)]
print("ok  compare_runs counts what differs")

with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    git = ["git", "-c", "user.name=test", "-c", "user.email=test@localhost"]
    sh(["git", "clone", "-q", "--bare", str(ROOT), str(tmp / "origin.git")])
    sh(["git", "clone", "-q", str(tmp / "origin.git"), str(tmp / "dev")])
    dev = tmp / "dev"
    sh(["git", "checkout", "-q", "-B", "main", sh(["git", "rev-parse", "HEAD"]).strip()], dev)
    pin = sh(["git", "rev-parse", "HEAD"], dev).strip()
    (dev / "pilot/jobs/PINNED_COMMIT").write_text(pin + "\n")
    with (dev / "pilot/jobs/job_common.sh").open("a") as f:
        f.write("echo LATER CODE ON MAIN; exit 7\n")
    (dev / "pilot/run_game24_pilot.py").write_text("raise SystemExit('LATER CODE ON MAIN')\n")
    sh(git + ["commit", "-q", "-am", "later code on main"], dev) if sh(["git", "ls-files", "pilot/jobs/PINNED_COMMIT"], dev) else \
        sh(["bash", "-c", "git add -A && git -c user.name=t -c user.email=t@localhost commit -q -m later"], dev)
    sh(["git", "push", "-q", "-f", "origin", "main"], dev)
    stub = tmp / "bin"
    stub.mkdir()
    (stub / "nvidia-smi").write_text('#!/bin/sh\n[ "$1" = -L ] && { echo "GPU 0: fake"; echo "  MIG 3g.40gb Device 0: fake"; exit 0; }\nexit 1\n')
    (stub / "nvidia-smi").chmod(0o755)

    def submit(name, number, drive, wait=True, job="h4-epsilon", sleep="0"):
        """A new container: a new clone of main, and the wrapper."""
        clone = tmp / f"container{number}"
        sh(["git", "clone", "-q", "--branch", "main", str(tmp / "origin.git"), str(clone)])
        env = {**os.environ, "PATH": f"{stub}:{os.environ['PATH']}", "JOB_FAKE": "1", "JOB_DRIVE": str(drive), "JOB_POLL": "0.5",
               "JOB_RETRY_PAUSE": "1", "GAME24_PY": sys.executable, "FAKE_SLEEP": sleep}
        log = open(tmp / f"log{number}", "w")
        process = subprocess.Popen(["bash", "run_experiment.sh", job], cwd=clone, env=env, stdout=log, stderr=log, start_new_session=True)
        if wait:
            process.wait(timeout=900)
        return process, tmp / f"log{number}"

    drive, reference = tmp / "drive", tmp / "reference"
    drive.mkdir(), reference.mkdir()
    process, log = submit("first", 1, drive, wait=False, sleep="0.15")
    first = drive / "icrl-game24/results/game24_qwen3-8b-bf16_C7_even_s0_r50/attempts.jsonl"
    until = time.time() + 300
    while time.time() < until and not (first.exists() and first.read_text().count("\n") >= 350):
        time.sleep(0.3)
    os.killpg(process.pid, signal.SIGKILL)
    process.wait()
    killed_at = first.read_text().count("\n") // 50
    assert 0 < killed_at < 50, log.read_text()[-3000:]
    process, log = submit("second", 2, drive)
    text = log.read_text()
    assert process.returncode == 0, text[-4000:]
    assert f"PINNED COMMIT: {pin}" in text and "LATER CODE" not in text
    assert f"{killed_at} complete rounds restored" in text or "complete rounds restored" in text
    assert "h4-epsilon (C7; 3 seeds)" in text and "h at 50 rounds" in text
    reported = [int(x) for x in re.findall(r"ROUND (\d+) done .*policy hit max_tokens \d+/50", text, re.M)]
    assert reported == [*range(killed_at, 50), *range(50), *range(50)], reported  # every round of every run, once; not always at a line start, two processes write the log
    assert "policy hit max_tokens, all rounds so far:" in text
    process, log = submit("third", 3, drive)
    text = log.read_text()
    assert process.returncode == 0 and text.count("already completed, skipped") == 3 and "starting" not in re.sub(r"starting (again|at)", "", text), text[-3000:]
    process, log = submit("reference", 4, reference)
    assert process.returncode == 0, log.read_text()[-3000:]
    for seed in (0, 1, 2):
        run = f"icrl-game24/results/game24_qwen3-8b-bf16_C7_even_s{seed}_r50"
        assert (drive / run / "attempts.jsonl").read_text() == (reference / run / "attempts.jsonl").read_text(), seed
        info = json.loads((drive / run / "run.json").read_text())
        assert info["status"] == "completed" and info["epsilon_rounds"] == 25 and info["git_commit"] == pin
    # The same container started again, now at the pinned commit: still skips everything.
    env = {**os.environ, "PATH": f"{stub}:{os.environ['PATH']}", "JOB_FAKE": "1", "JOB_DRIVE": str(drive), "JOB_POLL": "0.5", "GAME24_PY": sys.executable}
    again = subprocess.run(["bash", "run_experiment.sh", "h4-epsilon"], cwd=tmp / "container3", env=env, capture_output=True, text=True)
    assert again.returncode == 0 and again.stdout.count("already completed, skipped") == 3, again.stdout[-3000:]
    print("ok  the same container started again")

    # The checkout changes the running wrapper: the pinned commit has another one, or none.
    wrapper = (ROOT / "run_experiment.sh").read_text()
    other = "echo OTHER WRAPPER; exit 9\n" * 400  # longer than the real one: whatever the offset, reading on runs it
    # git replaces a file, so a running bash keeps the old one. The stub writes into the same file instead, the worst case.
    real_git = sh(["bash", "-c", "command -v git"]).strip()
    worst = tmp / "worst"
    worst.mkdir()
    (worst / "git").write_text(f"""#!/bin/bash
if [ "$1" = checkout ]; then
    {real_git} show "${{@: -1}}:run_experiment.sh" > run_experiment.sh 2>/dev/null
    shift; exec {real_git} checkout -f "$@"
fi
exec {real_git} "$@"
""")
    (worst / "git").chmod(0o755)
    flat = wrapper.replace("main() {\n", "").replace("    local name=", "    name=").replace("\n}\nmain \"$@\"; exit\n", "\n")
    assert flat != wrapper and "main" not in re.sub(r"#.*|[\w/]*main[\w/:$ ]*", "", flat) and "exec bash" in flat
    subprocess.run(["bash", "-n"], input=flat, text=True, check=True)

    def on_main(name, text, pinned_wrapper, git_first=False):
        """main has this wrapper; the pinned commit has another one, or none. Runs it in a new container."""
        sh(["git", "checkout", "-q", "-B", "main", pin], dev)
        path = dev / "run_experiment.sh"
        path.write_text(pinned_wrapper) if pinned_wrapper is not None else path.unlink()
        commit = ["bash", "-c", f"git add -A && git -c user.name=t -c user.email=t@localhost commit -q -m '{name}'"]
        sh(commit, dev)
        pinned = sh(["git", "rev-parse", "HEAD"], dev).strip()
        path.write_text(text)
        (dev / "pilot/jobs/PINNED_COMMIT").write_text(pinned + "\n")
        sh(commit, dev)
        sh(["git", "push", "-q", "-f", "origin", "main"], dev)
        clone = tmp / f"container-{name}"
        sh(["git", "clone", "-q", "--branch", "main", str(tmp / "origin.git"), str(clone)])
        path_env = f"{worst}:{env['PATH']}" if git_first else env["PATH"]
        done = subprocess.run(["bash", "run_experiment.sh", "h4-epsilon"], cwd=clone, env={**env, "PATH": path_env}, capture_output=True, text=True)
        now = clone / "run_experiment.sh"
        # The checkout really replaced the file that was running.
        assert (now.read_text() == pinned_wrapper) if pinned_wrapper is not None else not (now.exists() and now.read_text()), name
        assert f"PINNED COMMIT: {pinned}" in done.stdout, done.stdout[-2000:]
        return done

    for name, pinned_wrapper, git_first in (("different", other, False), ("missing", None, False), ("inplace", other, True)):
        done = on_main(name, wrapper, pinned_wrapper, git_first)
        assert done.returncode == 0 and "OTHER WRAPPER" not in done.stdout and "JOB DONE" in done.stdout, (name, done.stdout[-3000:])
    done = on_main("control", flat, other, True)
    assert done.returncode == 9 and "OTHER WRAPPER" in done.stdout, done.stdout[-3000:]
    print("ok  the checkout changes, removes or overwrites the running wrapper: the job goes on; without the function it breaks")

    # A bad pin, and a name that is not an experiment, stop before anything runs.
    process, log = submit("bad name", 5, drive, job="no-such-job")
    assert process.returncode == 2 and "no job named" in log.read_text()
    (dev / "pilot/jobs/PINNED_COMMIT").write_text("main\n")
    sh(["bash", "-c", "git -c user.name=t -c user.email=t@localhost commit -q -am 'bad pin' && git push -q origin main"], dev)
    process, log = submit("bad pin", 6, drive)
    assert process.returncode == 1 and "STOPPED" in log.read_text()
print(f"ok  wrapper: pinned code runs although main moved on, a job killed at round {killed_at} resumes to identical records, completed runs are skipped")
print("all passed")
