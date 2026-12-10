# Renku jobs

GPU runs are Renku jobs, not sessions. **One job per experiment**: `bash run_experiment.sh NAME`, in the repository root of `main`. The name is the only argument. Each job runs its conditions with seeds 0, 1, 2, batch A, 50 rounds, Qwen3-8B bf16, setup once.

| Job | Conditions | Hours at 25 rounds | Hours at 50 rounds |
| --- | --- | --- | --- |
| `c1-reference` | C1 | 1.5 | 3.7-3.8 |
| `h1-memory` | C2, C3 | 1.4-1.5 | 2.6-2.8 |
| `h2-rewards` | C4, C5 | 1.7-1.9 | 4.1-4.4 |
| `h3-order` | C6 | 1.5 | 3.7-3.8 |
| `h4-epsilon` | C7 | 1.5 | 3.7-3.8 |
| `h5-regret` | W1 | 1.5 | 3.7-3.8 |
| `h6-rl-words` | W2, W3 | 3.0-3.1 | 7.3-7.6 |
| `h7-oracle` | C8 (extension of 10 Dec: exact oracle, no judge phase) | 0.6 | 1.8-1.9 (about 2.4 h with setup and the final wait) |
| `attention-heads` | C1's attempts, forward passes only (App. C.2) | | about 2 h in all, measured (150 x 31 s, setup) |
| `attention-highlight` | 3 examples of `attention-heads`, token-level attention, forward passes only | | about 35 min in all, almost all setup (estimate) |
| `attention-minimal-pair` | The poster's minimal pair: head (-18, 26), one trial with label 1 and 10, 2 forward passes | | about 35 min in all, almost all setup (estimate) |
| All | | 12.8-13.2 | 30.4-31.8 |

From `python pilot/cost_rule.py`, fitted on all 25 rounds of the bf16 job run (runtime only, [cost_fit](../cost_fit)). With model loading, without installation and download. Rounds 25-49 are extrapolated. Every condition is costed from C1's prompt lengths; C4 assumes 11% of attempts kept. If every round after 24 had an answer cut off as at round 20 of that run, a seed would take about 10-15 minutes more.

## Maximum duration

**Renku stops a job after a maximum duration** with "DeadlineExceeded". The observed limit is **7 h 53 min**: the log of `h6-rl-words` (Renku job `j-ardjan-doc-7104ca4838ab`, 2026-12-04) starts at 12:49:31 (git clone) and gets SIGTERM at 20:42:16 UTC. That is consistent with 8 h from pod creation. The job ended with "SIGNAL RECEIVED: saving what is there", after the SwitchDrive copy of round 48 of W3 seed 2.

**Rule: any job expected to take more than 80% of the limit (6 h 18 min) must be split.** Count setup and model download too: the hours in the table above leave them out, and the download alone took 23 min in h6. Among the jobs above, only `h6-rl-words` breaks the rule at 50 rounds. Split it by seed, or put W2 and W3 in separate jobs, before running it again from scratch. Resuming a killed job is fine: it continues from the last copied round.

## What a job does

1. **Diagnostics**: stops if there is no GPU or it is too small, no writable SwitchDrive (`fuse.rclone` mount), or under 40 GB free.
2. **Pinned code**: `run_experiment.sh` reads the commit from `pilot/jobs/PINNED_COMMIT` on `main`, prints it, and runs that commit's code, so later commits on `main` cannot change a run. The file is updated whenever the run code changes; it is always committed after the commit it names.
3. **Setup** on the local disk: pinned environment, model at a fixed revision, checksums.
4. **Resume**: results of an earlier submission are restored from SwitchDrive, and completed runs are skipped. **Submitting the same job again continues it.** Different jobs never write the same run folder, so they can run at the same time. Never submit it twice at the same time: both would write the same folder.
5. **Run**: after every round, a copy to `<SwitchDrive>/icrl-game24/results/<run>/`, the primary copy, and a `ROUND` line in the log with how many policy answers hit `max_tokens`, that round and in every round so far. Every 5 rounds and at the end, a commit to the branch `results/<run>`, if pushing is possible.
6. **Before it ends**, the job waits 5 min: SwitchDrive uploads after the copy returns, and until 2026-12-05 the last copy of every job was lost with the container (the run was left with one round less, or a cut file, and status `running`). The branch was always complete. `python pilot/jobs/check_drive.py` compares every run on SwitchDrive with its branch; `--recover` replaces stale copies of completed runs from the branch and moves the old files to `icrl-game24/stale/`.
7. **Exit code** 0 only if the run is completed and the last copy to SwitchDrive worked. If neither the copy nor the push worked, the results are printed in the log as base64.

## Why `env/requirements.txt` holds only uv

The image is built by Renku with a Python version we do not choose. torch and vLLM need Python 3.11 and the pinned lock file, the environment of the earlier runs, so `setup_renku.sh` installs them at the start of the job. `env/` is listed in `.gitignore`: add changes there with `git add -f`.

## Scripts

| File | Use |
| --- | --- |
| `run_experiment.sh` (repository root), `PINNED_COMMIT` | One experiment, everything in one command |
| `job_entry.sh`, `job_common.sh`, `model_bf16.sh`, `jobs/` | What it calls |
| `night_test_c1_bf16_seed0.sh` (repository root) | The r25 run, completed. Refuses to start: the code has changed |
| `check_drive.py` | SwitchDrive against the `results/<run>` branches; `--recover` |
| `run_queue.sh`, `status.sh`, `queue_*.txt` | Queue in a session (label and model fixed for the 2g.20gb slice) |

## Checked without a job

- 2026-12-03, fake model (`pilot/tests/test_jobs.py`): the wrapper runs the pinned commit although `main` moved on, a killed job resumes to identical records, completed runs are skipped, no run folder belongs to two jobs.

### On 2026-12-02

- C1's prompts are byte-identical to those of the `conditions` branch: its `prompt_examples/C1.txt`, and all 6,250 prompts of 25 rounds on the 50 real questions with Qwen's chat template, for each of seeds 0-2. Sampling settings and engine seeds are equal too. Qwen3-8B and Qwen3-8B-AWQ have the same tokenizer files.
- Fake model: a killed job, submitted again in a new container, gives the same `attempts.jsonl` as an uninterrupted one.
- The r25 run of 2 December then worked in a real job: SwitchDrive, push to its branch, bf16 on 3g.40gb. Not tested in a job: the wrapper, and several runs after one setup.
