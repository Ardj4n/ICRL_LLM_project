# Renku jobs

GPU runs are Renku jobs, not sessions. One file per job in `jobs/`, without parameters. `job_entry.sh NAME` starts one. **For the night run there is one script, without parameters: `night_test_c1_bf16_seed0.sh` in the repository root.**

| Job | What | Expected time |
| --- | --- | --- |
| `c1-bf16-seed0` | C1, seed 0, batch A, 25 rounds, Qwen3-8B bf16 | Unknown for bf16 on 3g.40gb. For scale: the 3060 cost model gives 1.3-1.8 h for one AWQ seed, plus loading. The log prints an ETA after round 0 |

## What a job does

1. **Diagnostics**: stops if there is no GPU or it is too small, no writable SwitchDrive (`fuse.rclone` mount), or under 40 GB free.
2. **Pinned code**: the night script stops if the code is not the tested one (a hash of the files that matter), so a later commit on `main` cannot change the run unnoticed.
3. **Setup** on the local disk: pinned environment, model at a fixed revision, checksums.
4. **Resume**: results of an earlier submission are restored from SwitchDrive. **Submitting the same job again continues it.** Never submit it twice at the same time: both would write the same folder.
5. **Run**: after every round, a copy to `<SwitchDrive>/icrl-game24/results/<run>/`, the primary copy, and one `ROUND` line in the log. Every 5 rounds and at the end, a commit to the branch `results/<run>`, if pushing is possible.
6. **Exit code** 0 only if the run is completed and the last copy to SwitchDrive worked. If neither the copy nor the push worked, the results are printed in the log as base64.

## Why `env/requirements.txt` holds only uv

The image is built by Renku with a Python version we do not choose. torch and vLLM need Python 3.11 and the pinned lock file, the environment of the earlier runs, so `setup_renku.sh` installs them at the start of the job. `env/` is listed in `.gitignore`: add changes there with `git add -f`.

## Scripts

| File | Use |
| --- | --- |
| `night_test_c1_bf16_seed0.sh` (repository root) | The night run, everything in one command |
| `job_entry.sh`, `job_common.sh`, `jobs/` | What it calls |
| `run_queue.sh`, `status.sh`, `queue_*.txt` | Queue in a session (label and model fixed for the 2g.20gb slice) |

## Checked on 2026-12-02, without a job

- C1's prompts are byte-identical to those of the `conditions` branch: its `prompt_examples/C1.txt`, and all 6,250 prompts of 25 rounds on the 50 real questions with Qwen's chat template, for each of seeds 0-2. Sampling settings and engine seeds are equal too. Qwen3-8B and Qwen3-8B-AWQ have the same tokenizer files.
- Fake model: a killed job, submitted again in a new container, gives the same `attempts.jsonl` as an uninterrupted one.
- Not tested: a real Renku job, SwitchDrive's rclone mount, git push from a job, and bf16 on the GPU.
