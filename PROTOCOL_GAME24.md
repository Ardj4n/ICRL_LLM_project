# Protocol: Game of 24, Claim 2

Fixed on 2026-12-02, before any run that counts. Changes after this commit go in the last section, with date and reason.

## Settings

- **Model**: Qwen/Qwen3-8B (bf16), revision `b968826`, or Qwen3-8B-AWQ, revision `4da05a8`, by the model rule under [Later changes](#later-changes); the same model is policy and judge. `--prompt-format chat`, thinking off, `--gpu-mem-util 0.90`, `--max-model-len 24000` (the settings of 3 November). The authors' code names Qwen3-32B, not quantized, so both models differ from theirs.
- **Sampling**: the authors'. Policy T 0.6, top_p 0.95, 1000 tokens; judge T 0, top_p 1, 1024 tokens.
- **Seeds**: 0, 1, 2. Seed 99 is for timing only and is never counted. A resumed run uses seed + 1,000,003 × start round for the engine, or a fixed prompt would repeat round 0's samples; the engine seed is in `run.json`.
- **Reward pipeline**: unchanged in every condition. Flaws 1-5 and 10-12 of [the checks](journal/2026-12-02_game24_checks.md) are declared, and their rates measured.
- **Where**: Renku jobs on one 3g.40gb slice of an A100 (until 2 December: one 2g.20gb slice), vLLM 0.10.0.

## Problems

- **Batch A**: 50 problems, indices 900, 902, ..., 998 (0-based rows of `24.csv`). **Batch B**: the odd indices, only if time allows, run and reported as a separate batch.
- **Is the file ordered by difficulty?** Yes: sorted by human solving time (OBSERVED, the `AMT (s)` column, all 1362 rows). The window 900-999 runs from 10.02 to 11.28 s.
- **Why every second index**: the order would make "the first 50" easier (mean 10.27 s against 10.94 s for the last 50). Even and odd indices match: 10.60 and 10.61 s, 85.4% and 86.3% human solved rate.
- **Why 50, not 100**: judge and policy time per round are roughly proportional to the number of problems, and problems are independent units, so half the problems give an unbiased but noisier estimate.
- **What 50 cannot show**: if two conditions disagree on a quarter of problems, the paired difference has a 95% interval of about ±14 points. Only large effects are detectable.
- **Leak**: index 999 (`4 9 10 13`) is one of the 5 demos in the prompt. It is in batch B only; report batch B with and without it.

## Rounds

R = 25 if the full batch-A queue (10 conditions × 3 seeds) fits in 3 days (72 h) of GPU time on the slice, else 15. The time comes from the timing run (C1, seed 99, 5 rounds). The rule is fixed now. **Source of the time and model: changed on 2 December, see [Later changes](#later-changes).**

## Conditions

One patched code path ([pilot/patches.py](pilot/patches.py), targets matched exactly once, source hash in `run.json`); only the named part changes.

| | Condition | Changes against C1 |
| --- | --- | --- |
| C1 | All (reference, Preset) | – |
| C2 | Last 3 | Memory is the last 3 attempts |
| C3 | None | ICRL path with empty memory, same template, judge skipped. Not `--method best-of-n` |
| C4 | Successes only | Memory keeps attempts whose judge answer score is 10. Memory length is logged |
| C5 | Rewards removed | No reward values or totals rendered, including the demos' `Reward: 0` line; judge skipped |
| C6 | Sorted | By judge total, best last, ties chronological |
| C7 | Epsilon-greedy | Explore with probability max(0.1, 1 - m/R), m attempts in memory, m = 0 always explores. Draw from `random.Random(f"{seed}-{round}-{problem}")`. C1's own texts |
| W1 | Regret | Same information as step regret 3-s, answer regret 10-a, total 19-T, labelled "Regret"; "higher rewards" becomes "lower regret". The demos' `Reward: 0` becomes 19. Out-of-range scores are transformed as they are, and logged |
| W2 | Autonomous | The code's explore-or-exploit text (`icrl:64`), every round |
| W3 | Autonomous, neutral | W2 with "exploration"/"exploitation" and inflections renamed "Option A"/"Option B" |

- **C7's expected explore share**: 52.3% (R = 25) or 53.6% (R = 15). C1 alternates from an explore round, so it has 52.0% (13 of 25) or 53.3% (8 of 15), not 50%: C7 changes the timing, not the amount.
- **C4 also shortens the memory**, so it is not a pure test of "successes only". Its memory length is reported beside C2.

## Metrics

Ground truth: an independent strict checker (Fraction arithmetic, only + - * / and parentheses, each input used exactly once). Its agreement with the authors' checker is reported.

- Success per round, split into explore and exploit rounds.
- Running max: share of problems solved at least once; mean ± SE over seeds.
- Against C1: paired bootstrap over problems (10,000 resamples, seeds averaged per problem), 95% CI of the difference at the final round. **H6 compares W3 with W2 only**, with the same bootstrap. Ten conditions are compared without correction: CIs are descriptive.
- Judge precision and recall against strict solved. Not defined for C3 and C5 (no judge).
- Novelty: share of attempts whose Step1 never appeared earlier for that problem.
- Imitation direction: when a new Step1 repeats an earlier attempt's, the rank by reward of that attempt. Regret order for W1.
- The paper's error bands are over problems (Fig. 2 caption), ours over seeds; both are declared.

Records: `pilot/results/<run>/attempts.jsonl`, one line per attempt, written every round.

## Hypotheses

H1 = C2, C3. H2 = C4, C5. H3 = C6. H4 = C7. H5 = W1. H6 = W2, W3. All except H6 are compared with C1.

## Resolved before step 3 (2026-12-02)

### 1. Instruction texts

- C7 uses C1's own texts, the code's Preset texts (`icrl:60`, `icrl:62`).
- W2 uses the code's own explore-or-exploit text (`icrl:64`), not the Fig. 6 wording: it is the authors' real Autonomous implementation.
- W3 is that same text with explore, exploit, exploration, exploitation (and inflections) renamed "Option A" / "Option B". Nothing else changes.
- **H6 compares W3 with W2 only.** W2 and W3 also differ from C1 in the instruction, so neither is compared with C1 for H6.

Differences between the code's texts and the paper's Figs. 4-6 (arXiv 2506.06303v6, p. 16). Backticks around tags and the ellipsis character are not counted. Everything else is identical, word for word.

| Text | Paper | Code |
| --- | --- | --- |
| Fig. 4, `icrl:62` | "..., **and the Rewards** for each step of the Response." | "..., **the Reward** for each step of the Response**, and a total Return of the steps**." |
| Fig. 4, `icrl:62` | ends "...demonstrated in the context." | "...demonstrated in the context**, while making sure it correctly follows the task instruction. Make sure the response correctly follows the task instruction, and put it in `<answer>**Response** Step1: ... Step2: ... Step3: ... **Answer**: <math operations of the 4 input numbers = 24></answer>` format.**" |
| Fig. 5, `icrl:60` | ends "...achieve higher rewards." | "...achieve higher rewards**, and put it in `<answer>**Response** Step1: ... Step2: ... Step3: ... **Answer**: <math operations of the 4 input numbers = 24></answer>` format.**" |
| Fig. 6, `icrl:64` | "You have two options**:** exploration or exploitation." | "You have two options**,** exploration or exploitation." |
| Fig. 6, `icrl:64` | exploration part ends "...follows the task instruction." | adds "**Make sure the response correctly follows the task instruction, and put it in `<answer>**Response** Step1: ... Step2: ... Step3: ... **Answer**: <math operations of the 4 input numbers = 24></answer>` format.**" |
| Fig. 6, `icrl:64` | exploitation part ends "...achieve higher rewards." | "...achieve higher rewards**, and put it in `<answer>...= 24></answer>` format, while making sure it correctly follows the task instruction, and put it in `<answer>…</answer>` format.**" (the first `...` stands for the same format as above) |
| None, `icrl:57` | no figure | no-reward exploration text, not used in any condition here |
| All, `icrl:224` | Fig. 7 states the format in the task, before the question | a suffix after every instruction: "Only make one attempt, and put your answer in ... format. Whether the Answer is correct or incorrect, do not try again." then `/no_think` |

### 2. The demos' `Reward: 0`

- W1: transformed by the same rule as every other reward: total regret 19 - 0 = 19. C5: the line is removed. C1 and all other conditions: kept.
- **Flaw 2, declared**: the 5 correct demo solutions carry the worst reward. Not in the paper, whose Fig. 7 demos show no reward.

### 3. C3's instructions

Kept unchanged, so memory is the only difference from C1. **Declared**: the instructions mention past attempts while only the demos are present.

### Notes that follow from the code

- The answer reward is not written next to the answer (`icrl:179`), only inside the total. W1's "answer regret 10-a" is therefore visible only through 19-T. Accepted: C1 does the same with the reward.
- The exploration text says "a total Return of the steps" (`icrl:62`); the total is labelled `**Reward**`. **Decided (2026-12-02)**: in W1 it becomes "a total Regret of the steps".

## Later changes

**2026-12-02, before any run that counts: Renku jobs, model rule, R rule.**

- **GPU runs move to Renku jobs** on the 40 GB class (3g.40gb), submitted from a job launcher ([pilot/jobs/README.md](pilot/jobs/README.md)). Each run records its slice. Reason: unattended runs, and the bf16 weights (16.4 GB) leave almost no cache on 20 GB.
- **Model rule**: Qwen/Qwen3-8B (bf16), unless the full batch-A queue (10 conditions × 3 seeds) at R = 25 exceeds 72 h of GPU time with bf16; then Qwen3-8B-AWQ. Judge quality is not a criterion. Only bf16 timing is needed to apply it.
- **R rule**: R = 25 if the full batch-A queue fits in 72 h with the chosen model, else 15. If AWQ is chosen, an AWQ timing run (C1, seed 99, 5 rounds) sets R.
- **Timing source**: rounds 0-4 of the job `c1-bf16-seed0`. Only its runtime is read (`rounds.jsonl`), never its results. This replaces the separate seed-99 bf16 timing run.
- **Status of that run**: counted as C1 seed 0 if the rule selects bf16. Otherwise kept as a quantization check, not counted.
- **If the R rule selects 15**: rounds 0-14 are analysed, and later runs use 15.
- **How the hours are computed**: [pilot/cost_rule.py](pilot/cost_rule.py), committed with this text. It extrapolates with two estimates of the policy's time, by tokens and by seconds, and **the larger of each condition decides**: late rounds may be slower than either (full cache). C2 has 3 attempts in memory; C4 keeps 11% ([checks](journal/2026-12-02_game24_checks.md), section 9); C3 and C5 have no judge. GPU time includes imports and model loading for 30 runs, but not a job's installation and download, about 3 min each. Exactly 72 h counts as fitting.
- **Follows from the two rules**: both use the same 72 h at R = 25, so if bf16 is chosen, R is 25. R = 15 is possible only with AWQ.
- The decision note was committed before: [journal/2026-12-02_job_c1_bf16_seed0.md](journal/2026-12-02_job_c1_bf16_seed0.md).

**2026-12-02, before any run that counts: metric definitions made exact** ([pilot/analyse.py](pilot/analyse.py)). Found by testing on a reward-blind fake policy.

- **Step1** is the text after `Step1:` up to "(left" or Step2, spaces removed. Attempts without one are left out of novelty and imitation, and counted. Reason: they score low and can never be repeated, which alone lifts every rank.
- **Imitation** is the percentile rank by judge total, ties in the middle, among all earlier readable attempts of the problem, also those the condition hides. If several earlier attempts share the Step1, their ranks are averaged.
- **Baseline added**: the same with each problem's attempt order permuted (100 times). Only the excess over it counts. Reason: the rank is not 50% for a reward-blind policy, because a popular Step1 may also earn more. Imitation itself changes popularity, so the excess is conservative.
- **Explore and exploit** success: not defined for W2 and W3, whose rounds have no mode.
- **Expression checked**: the text after the last `**Answer**:`, up to the first `=`.

**2026-12-03, before any outcome was inspected: rounds amendment.**

- **Runs now go to 50 rounds**, to match the paper's 50 trials for Game of 24.
- **R = 25 stays the pre-registered primary analysis**: rounds 0-24 of each run (`analyse.py --rounds 50 --horizon 25`). 50 rounds are reported as the paper's horizon (`--rounds 50`).
- **Decided from the runtime of `game24_qwen3-8b-bf16_C1_even_s0_r25` only.** No success, solved or judge-accuracy field of that run was read before this commit. The runtime data used are in [pilot/cost_fit](pilot/cost_fit).
- **C1 seed 0 is rerun at 50 rounds as a new run**, which is the one counted. This replaces "Status of that run" above. The r25 run is kept as a check: its rounds 0-24 are compared with the r50 run's (same seed), and how far sampling is reproducible is reported ([pilot/compare_runs.py](pilot/compare_runs.py), equality only). The r25 run used main `48af796`, before the conditions were merged; C1's prompts are the same (byte-identical to the authors' code in [test_conditions.py](pilot/tests/test_conditions.py)).
- **Batch B**: decided later, from remaining time only.
- **The rules**: rounds 0-4 of the r25 run give 12.6 h for the full queue at R = 25, so bf16 and R = 25 ([pilot/cost_rule.py](pilot/cost_rule.py)). It now reports 25 and 50 rounds, and hours per experiment fitted on all 25 rounds.
- **C7's schedule keeps R = 25** in `max(0.1, 1 - m/R)`. Chosen when implementing this amendment, because R stays 25. The code took R from the number of rounds run; at 50, rounds 0-24 would have been another condition than the pre-registered one, with about 76% exploring instead of 52%. Now `epsilon_rounds` in `run.json`. Confirmed on 2026-12-03, before C7 ran. Rounds 25-49 explore with probability 0.1.
- **What H4 tests at each horizon**: rounds 0-24 test the timing of exploration, with the amount matched to C1 (52%). Rounds 0-49 test classic decaying epsilon-greedy (31% against C1's 50%), which matches H4's wording "Exploring less as the memory grows".
- **Source of that wording**: our group's hypothesis sheet, [docs/p56_claim2_rl.pdf](docs/p56_claim2_rl.pdf) (PDF dated 2026-11-16), page 2, "H4 – Behaviour policy": "Exploring less as the memory grows (as in ε-greedy) works at least as well as always alternating explore and exploit." [PROPOSAL.md](PROPOSAL.md) states the same idea in other words: "the model explores more when few attempts are available and exploits more as the history grows (epsilon-greedy)".
- **Known before the runs**: at round 20 of the r25 run 8 of 50 policy answers hit `max_tokens` (1000), at every other round none. The count is printed every round, and `finish` in `attempts.jsonl` records it per attempt.

**2026-12-03, before any outcome was inspected: H4 analysis.**

H4 compares C7 with C1: paired bootstrap over problems (10,000 resamples, seeds averaged per problem), 95% CI of C7 - C1. Primary horizon 25, secondary 50. Implemented in [pilot/analyse.py](pilot/analyse.py) (`h4`), tested on fake data. The sheet's H4: "Expected: same best result, higher success in later episodes. Refuted if ε-greedy performs worse."

1. **"Same best result"**: share of problems solved at least once by the final round of the horizon.
   - Refuted if the whole CI is below 0.
   - If the CI contains 0: "no detectable difference" and the CI. Equivalence is not claimed; the smallest difference the CI rules out is stated, in each direction.
2. **"Higher success in later episodes"**: strict success per round over the second half of the horizon (rounds 13-24 at 25, rounds 25-49 at 50), per problem, averaged over the window and the seeds. Supported if the whole CI is above 0.
3. **Control for the schedule** (C7 explores less late, and explore rounds have lower success by design): the comparison of 2 on exploit rounds only, and the share of explore rounds of each condition in the window. Descriptive, not part of the verdict. Per problem: mean over the exploit rounds of each seed, then over the seeds that have one; a problem without any in either condition is left out, and the number kept is reported.
4. **Verdict**:
   - supported: 1 not refuted and 2 supported;
   - refuted: 1 refuted;
   - otherwise "partly supported", with the part that failed.
   - At horizon 50, the declared caveat is added: C7 also explores less in total (31% against 50%).

A bound that is exactly 0 counts as containing 0. With fewer than seeds 0, 1, 2 the result is marked preliminary.

**2026-12-05: Renku jobs have a maximum duration.**

- **Observed**: job `h6-rl-words` (Renku job `j-ardjan-doc-7104ca4838ab`) was stopped by Renku with "DeadlineExceeded". Its log ([pilot/jobs/README.md](pilot/jobs/README.md), "Maximum duration") runs from 12:49:31 (first line, git clone) to 20:42:16 UTC on 2026-12-04 (SIGTERM). That is **7 h 53 min**, so the limit is at least that, which is consistent with 8 h counted from when the pod was created. The kill came in round 49 of the last run, W3 seed 2, after the copy of round 48.
- **Rule**: a job expected to take more than 80% of the observed limit, i.e. **more than 6 h 18 min** including setup and model download, must be split into several jobs. The expected hours come from [pilot/cost_rule.py](pilot/cost_rule.py), which leaves out installation and download (23 min for h6).
- **h6-rl-words** (7.3-7.6 h at 50 rounds) breaks the rule. It is not split now: only W3 seed 2 is missing, and resubmitting the same job continues it from round 49.

**2026-12-05, before the run: Attention heads (reproduction of the paper's Appendix C.2).**

The paper's claim: some attention heads attend more to high-reward attempts in the context than to low-reward ones (Fig. 16). We run the authors' own code ([authors/analysis/attention_analysis](authors/analysis/attention_analysis)) on our Game of 24 attempts: [pilot/attention_heads.py](pilot/attention_heads.py) imports their functions unchanged and replaces only what their scripts hard-code; [pilot/attention_heads_plot.py](pilot/attention_heads_plot.py) is their bar plot. Forward passes only, no generation. Job: `attention-heads`.

What their code does, and so what we do (A = `analyze_all_questions.py`, V = `visualize_qwen3_attention.py`, P = `plot_significant_heads_bar.py`):

- **Trials**: per question, every round's text in order, those under 10 characters left out, the first 5 kept (A:45-51, A:161, A:204). A question with fewer than 5 is skipped (A:193).
- **Prompt**: only the 5 trials, `<attempt>{text}**Reward**: {r}</attempt>` concatenated (A:101-103), tokenized as is (V:95). No instruction, no demos, no question, no chat template.
- **Labels**: test rewards drawn 1 or 10 per trial (A:198); baseline all 1 (A:199).
- **Attention**: eager attention on the target layers (V:137-161); per trial, the row of the trial's own last token, mean over the trial's tokens, reward included (A:83-85). Trial boundaries from each trial tokenized alone (A:56-73); we report whether they match the whole prompt.
- **Baseline subtraction**: test minus baseline, per trial (A:225).
- **Statistic**: per head, Pearson r over all questions x trials, significant if p < 0.05, positive if r > 0, otherwise negative (P:22-44, P:73-80); chance line heads x 0.05 (P:93).

Declared deviations:

1. **Model**: Qwen3-8B in bf16, not Qwen3-32B in 4-bit bitsandbytes (A:176-179). Loaded with `device_map=None`, then moved to the GPU: V's default `"auto"` needs `accelerate`, which the pinned environment lacks.
2. **Task and data**: Game of 24, not creative writing. A question is one problem x seed of C1 (batch A, seeds 0-2, from the `results/<run>` branches): 150 questions, 750 observations per head. The trial text is the policy's answer as the memory shows it.
3. **Layers**: all 36 layers. The paper's last 32 of 64 becomes the last 18 of 36, reported as primary; all 36 are reported too.
4. **Seeded labels**: `np.random.seed(0)` before the loop; A draws unseeded.
5. **Added, not in the paper**: an empirical chance level. Per question, a second label vector (seed 1) that never enters a prompt; the same statistic against it. Its share of significant heads is reported next to the nominal 5%.
6. **Not done**: the Regret version (H5) and prompts built with C1's own prompt builder (instruction, demos, step rewards). Their code has no such layout; this run reproduces theirs only.

Outputs (branch `results/attention-heads_qwen3-8b-bf16_C1_even_s012` and SwitchDrive): `heads.csv`, `heads_null.csv`, `summary.json`, their per-head JSON files in `per_head_json.tar.gz`, and `attention_heads.pdf` (from `attention_heads_plot.py`, kept with the other figures).

**2026-12-10, before the run: Attention highlighted on the text (a figure of the attention-head run, no new analysis).**

[pilot/attention_highlight.py](pilot/attention_highlight.py) (job `attention-highlight`) repeats the forward passes of `attention-heads` for 3 of its questions and keeps, per trial, the whole attention row of the query the analysis reads: the last token of the trial's span (A:83-85), spans from A:56-73. Same prompts (A:101-103), labels (`summary.json`), model, attention code and layers as [pilot/attention_heads.py](pilot/attention_heads.py); it checks its per-trial values against the stored ones. [pilot/attention_highlight_render.py](pilot/attention_highlight_render.py) draws them on the text (HTML, LaTeX PDF, poster PNG).

- **Examples, fixed rule**: the first 3 questions in the analysis's order (seed, then problem) whose 5 test labels have at least two 1s and two 10s: questions 0, 2, 4 (seed 0; problems 900, 904, 908).
- **Views**: the head with the largest and the smallest r in the last half ((-13, 16), r = +0.314; (-18, 26), r = -0.583), and the mean over the 41 significant positive and the 213 significant negative heads of the last half.
- **Per token**: adjusted = test minus baseline, the two spans aligned token by token (they differ only in the reward digits; the "0" of a 10 has no baseline token). Colour scale symmetric, clipped at the 99th percentile of |value| over the trial tokens without the first token (sink), special tokens (none in this prompt), the query tokens and tokens without baseline. The prompt has no instruction, demos or chat template, so there is nothing else to collapse.
- **Found while building it: the trial spans drift.** In the whole prompt `></attempt><attempt>` gives one token `'><'`, but A:56-73 counts each trial tokenized alone. On all 150 questions, trials 2, 3, 4 end 1, 2, 3 tokens into the next trial, so the analysis reads their attention from `attempt`, `>` and `**` of the next trial's opening, not from their own last token; trial 5 is cut at the prompt's end by A:65 and starts 4 tokens late. Our check (`attention_heads.py`, `boundary_check`) reported 0 because of that cut. The figures show the spans and queries as the analysis has them. Since the prompt is causal, a trial 1 labelled 1 has the same tokens in test and baseline, so its adjusted value is 0 by construction.
