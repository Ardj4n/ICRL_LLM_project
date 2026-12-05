"""Compare every run on SwitchDrive with its results/<run> branch, the source of truth, and recover stale copies.

    python pilot/jobs/check_drive.py [--drive DIR]            # report only
    python pilot/jobs/check_drive.py [--drive DIR] --recover  # also copy completed runs from their branch

Why: SwitchDrive is an rclone mount whose uploads finish after the copy returns. When a job ends right after its
final copy, the last upload can be lost with the container: the last run of a job is then left with fewer rounds,
or a cut file, and status "running" (found 2026-12-05). The branch gets its commit by git push, which is
synchronous.

A run is recovered only if its branch says "completed" and the files differ. The stale files are not deleted:
they are moved to <drive>/icrl-game24/stale/<run>/<UTC time>/. A run whose branch is not completed is reported,
never touched: a job may still be writing it.
"""
import argparse
import datetime
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DRIVE = Path("/home/renku/work/switchdrive")


def git(*args, binary=False):
    out = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, check=True)
    return out.stdout if binary else out.stdout.decode()


def branch_files(run):
    ref = f"refs/remotes/origin/results/{run}"
    prefix = f"pilot/results/{run}/"
    names = [n for n in git("ls-tree", "-r", "--name-only", ref, prefix).splitlines() if n.startswith(prefix)]
    return {n[len(prefix):]: git("show", f"{ref}:{n}", binary=True) for n in names}


def summary(files):
    """status, rounds, and whether every line of attempts.jsonl is whole JSON."""
    status = None
    try:
        status = json.loads(files["run.json"])["status"]
    except (KeyError, ValueError):
        pass
    lines = files.get("attempts.jsonl", b"").decode("utf-8", "replace").splitlines()
    whole = True
    rounds = set()
    for line in lines:
        try:
            rounds.add(json.loads(line)["round"])
        except ValueError:
            whole = False
    return status, len(rounds), whole


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--drive", type=Path, default=DEFAULT_DRIVE)
    parser.add_argument("--recover", action="store_true")
    args = parser.parse_args()
    results = args.drive / "icrl-game24" / "results"
    git("fetch", "-q", "origin", "+refs/heads/results/*:refs/remotes/origin/results/*")
    branches = {r.split("origin/results/", 1)[1] for r in git(
        "for-each-ref", "--format=%(refname)", "refs/remotes/origin/results/").split()}
    folders = {p.name for p in results.iterdir() if p.is_dir()} if results.is_dir() else set()
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    problems = 0
    for run in sorted(branches | folders):
        if run not in branches:
            print(f"{run}: on SwitchDrive only, no branch")
            continue
        theirs = branch_files(run)
        here = results / run
        mine = {p.name: p.read_bytes() for p in here.iterdir() if p.is_file()} if here.is_dir() else {}
        b, d = summary(theirs), summary(mine)
        same = all(mine.get(name) == data for name, data in theirs.items())
        if same:
            print(f"{run}: same as branch ({b[0]}, {b[1]} rounds)")
            continue
        problems += 1
        note = (f"{run}: DIFFERS. branch {b[0]}, {b[1]} rounds; SwitchDrive {d[0]}, {d[1]} rounds"
                + ("" if d[2] else ", cut line"))
        if b[0] != "completed":
            print(note + ". Branch not completed: left alone")
            continue
        if not args.recover:
            print(note + ". Recoverable (--recover)")
            continue
        if mine:
            stale = args.drive / "icrl-game24" / "stale" / run / stamp
            stale.mkdir(parents=True)
            for name in mine:
                shutil.move(str(here / name), str(stale / name))
        here.mkdir(parents=True, exist_ok=True)
        for name, data in theirs.items():
            (here / f"{name}.part").write_bytes(data)
            (here / f"{name}.part").rename(here / name)
        check = {p.name: p.read_bytes() for p in here.iterdir() if p.is_file()}
        assert all(check.get(n) == data for n, data in theirs.items()), f"{run}: copy does not match the branch"
        print(note + f". RECOVERED from the branch, stale files in icrl-game24/stale/{run}/{stamp}")
    print(f"{len(branches | folders)} runs, {problems} differ")
    return 0


if __name__ == "__main__":
    sys.exit(main())
