# Renku session assessment

From 2026-12-02, 20:35 UTC. Compares [JOURNAL.md](../JOURNAL.md) and its linked notes with the session as it is now. Read-only: no project code run, nothing installed, nothing downloaded. "Calculated" and "not tested" mark what was not observed.

## In short

- **The journal is out of date on Renku.** It says no GPU and 7.8 GB of disk. This session has a 20 GB slice of an A100 and an 83 GB disk (82 GB free).
- **It can run the pilot on 8B-AWQ, and probably 14B-AWQ.** By calculation, 8B-AWQ gets about three times the RTX 3060's cache room.
- **It cannot run the proposal's models.** 32B does not fit, even as AWQ, and neither does 14B in bf16. The proposal's model choice still has to be changed, or a bigger GPU obtained.
- **Nothing is set up yet**: no `HF_HOME`, pilot venv, weights or Python 3.11. The current `.venv` is Python 3.12, which the pilot does not use.
- **Two things to settle before running**: where uv puts Python 3.11 (see Setup), and the session's auto-pause timer, which can only be read in the Renku UI.
- **Best-of-N ran on 3 seeds on 3 Nov but is not in the journal**, and its success rates are not in git.

## Journal against session

| Item | Journal | Now |
| --- | --- | --- |
| GPU | None (1 Nov) | A100 80GB in MIG mode, one `2g.20gb` slice: 19,968 MiB, 71 MiB used, no processes |
| Driver | – | 580.159.04, CUDA 13.0 |
| CPU | 8 cores | 24 visible (EPYC 7V13), no CPU quota; the container's CPU share is not a guarantee |
| RAM | 31 GB | Container limit 64 GiB. `free` shows the host's 216 GB: ignore it |
| `/dev/shm` | – | 954 MB. Enough for one GPU; would matter for several |
| `/home/renku/work` | 7.8 GB | 83 GB, 82 GB free, ext4 on its own device (`/dev/sdc`) |
| `overlay` (`/`) | 144 GB | 231 GB free, shared with the host's disk; persistence still unknown |
| Repository | Changes of 2-3 Nov uncommitted | All committed (`1b602e8`), clean, level with the last fetched `origin/pilot-compute` |
| Weights | `~/hf`, `ignored/models/` (local PC) | None here; `ignored/` and `pilot/runs/` do not exist |
| Best-of-N | To do | Done, 15 rounds × 3 seeds (below) |

## What fits on 20 GB

Calculated with the rule of [CLAIM_2.md](../CLAIM_2.md): weights + 1.5 GiB + cache, at 95% of VRAM. Cache room is in requests that fit at once at round 29 / round 50.

| Model | Cache room | Verdict |
| --- | --- | --- |
| 8B-AWQ | about 15 / 10 | Fits. The RTX 3060 manages about 5 / 3 |
| 14B-AWQ | about 9 / 6 | Fits. Was dropped on 3 Nov because of 12 GB; that reason no longer holds |
| 8B bf16 | about 2 / 1 | Weights fit, cache too small to be useful |
| 14B bf16 | – | Weights are 29.5 GB |
| 32B-AWQ | – | Weights are 19.3 GB: no cache left |
| 32B bf16 | – | Weights are 65.5 GB |

- CLAIM_2 sets 10 requests at round 50 as "in practice": 8B-AWQ meets it, 14B-AWQ does not.
- For 8B-AWQ and 14B-AWQ the cache should hold a 40960-token request, so `--max-model-len 24000` is not forced by memory. Keep it anyway for runs compared with the 3060 results.
- A slice has fewer compute units (28 SMs) than a full A100. Speed is unknown until measured: do not scale it from the memory.

## Setup

| Check | State | Action |
| --- | --- | --- |
| `HF_HOME` | Not set; `setup_renku.sh` stops without it | `export HF_HOME=/home/renku/work/hf` in every terminal |
| Python 3.11 | Only 3.12.14 installed | `setup_renku.sh` makes uv download it, by default into `~/.local`, outside `/home/renku/work` |
| Where 3.11 lives | If `~/.local` is lost on a pause, the pilot venv breaks although it is on the kept disk | Set `UV_PYTHON_INSTALL_DIR=/home/renku/work/.uv_python` before setup |
| `.venv` | Python 3.12, Renku base packages, no torch or vLLM. It is first in `PATH` | Always run `pilot/runs/_deps/venv/bin/python` by path |
| `pyproject.toml` | `dependencies = []`, `>=3.12` | Not used by the pilot. `UV_PROJECT_ENVIRONMENT` points at `.venv`, so do not use plain `uv run` for it |
| Lock file | torch 2.7.1 with CUDA 12.6, vLLM 0.10.0, transformers 4.54.0 | Should work with driver 580; not tested |
| Line endings | No CRLF in `.sh`, `.py`, `.md` or `.txt` | None: the WSL problem does not apply here |
| Secrets | `/secrets` does not exist. No key patterns found in the repository's files (not its git history) | None. The Qwen models need no token |
| Git | Name and email set. `http.proxy` is `localhost:65480`, `sslverify` is off | Looks like Renku's git proxy. Pushing not tested |

Disk, approximate: venv 10 GB and 8B-AWQ 6 GB leave most of the 82 GB. 14B-AWQ adds about 10 GB.

## MIG and the pilot tools

The session's `nvidia-smi` fields differ from the 3060's:

| Field | Value here |
| --- | --- |
| `utilization.gpu` | `[N/A]` |
| `memory.used`, `memory.total` | `[Insufficient Permissions]` |
| `name` | `NVIDIA A100 80GB PCIe` (the whole card) |
| `power.draw`, `temperature.gpu` | Whole card, so possibly other users' load too |

From reading the code:

- `probe_system.py` should not crash: non-numeric memory is skipped, so it records **0 MiB**. `mig_mode` is recorded.
- `summarize.py` also skips these values: no utilization or memory, "0 GiB in total".
- Run ids will start with `1xa100-80gb-pcie`, with **no sign of the 20 GB slice**. Write `2g.20gb` in `--label` and `--resource-class`.
- The wrapper counts one GPU, so `tensor_parallel_size=1`: correct.
- vLLM should size its cache from the slice, but this is not tested. Leave `CUDA_VISIBLE_DEVICES` unset, as it is now.
- KV-cache peaks and preemptions come from vLLM, so the key evidence does not depend on these fields.

## Not yet in the journal

Found in `pilot/results/`, all from 3 Nov on the 3060:

- **Best-of-N, 15 rounds, seeds 0-2** (`..._bestofn_s0/1/2`): completed, about 9 min each plus 2.5-3 min of loading.
- **The judge takes most of that time** (seed 0: 340 s, against 172 s for the policy), although its calls are cut to 1 token. CLAIM_2's "about 6 minutes" and 0.1 h for 15 rounds are too low.
- **Seeds differ**: total tokens per round differ across the three seeds. This answers CLAIM_2's "check that seeds differ" for Best-of-N, at the level of token counts.
- **ICRL, 15 rounds, seed 0** (`..._icrl_s0`): status `running`, no round recorded. It stopped before or during model loading; why is not recorded. ICRL against Best-of-N is therefore still open.
- **Success rates missing**: the Best-of-N runs have no `success_by_round.json`. Building it needs `pilot/runs/<run_id>/output_list.json`, which is git-ignored and so not on this machine. Recover it from the PC where they ran.

## Status of the open to-dos

| To do | Status |
| --- | --- |
| Commit the changes of 2 and 3 Nov | Done (`1b602e8`) |
| Get a GPU and enough disk on Renku | Partly done: enough for 8B-AWQ and 14B-AWQ, not for 32B or 14B bf16 |
| Compare with Best-of-N | Half done: Best-of-N ran, ICRL did not |
| Run the pilot on Renku and commit the results | Open, now possible |
| Fix `PROPOSAL.md`; agree the model with the TA | Open, and unchanged by this GPU |

## Recommended order

1. In the Renku UI, note the resource class, idle and deletion timers, and quota. Runs of hours are at risk without them, as there is no real resume.
2. Set `HF_HOME` and `UV_PYTHON_INSTALL_DIR`, then run `setup_renku.sh`.
3. Run the probe and commit it.
4. Run 3 rounds of 8B-AWQ with `--prompt-format chat`, the settings of 3 Nov, to compare speed directly with the 3060.
5. Try 14B-AWQ the same way, and compare its judge with 8B's.
6. Then run ICRL against Best-of-N for 15 rounds on the chosen model: without a gain there is nothing to ablate.
7. Take the result to the TA with the model question: 8B or 14B-AWQ here, or a bigger allocation for 32B.

## Not checked

- vLLM or torch on the slice, download speed, disk speed, `git push`.
- Whether `/home/renku/work` survives a shutdown. The journal says it survives a pause only.
- Pool timers and quota: not visible from inside the session.
- The git remote: the comparison uses the last fetch.
