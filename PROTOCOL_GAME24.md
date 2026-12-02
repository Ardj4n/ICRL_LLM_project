# Protocol: Game of 24, Claim 2

Fixed on 2026-12-02, before any run that counts. Changes after this commit go in the last section, with date and reason.

## Settings

- **Model**: Qwen3-8B-AWQ, revision `4da05a8`, policy and judge. `--prompt-format chat`, thinking off, `--gpu-mem-util 0.90`, `--max-model-len 24000` (the settings of 3 November).
- **Sampling**: the authors'. Policy T 0.6, top_p 0.95, 1000 tokens; judge T 0, top_p 1, 1024 tokens.
- **Seeds**: 0, 1, 2. Seed 99 is for timing only and is never counted. A resumed run uses seed + 1,000,003 × start round for the engine, or a fixed prompt would repeat round 0's samples; the engine seed is in `run.json`.
- **Reward pipeline**: unchanged in every condition. Flaws 1-5 and 10-12 of [the checks](journal/2026-12-02_game24_checks.md) are declared, and their rates measured.
- **Where**: one 2g.20gb slice of an A100, vLLM 0.10.0.

## Problems

- **Batch A**: 50 problems, indices 900, 902, ..., 998 (0-based rows of `24.csv`). **Batch B**: the odd indices, only if time allows, run and reported as a separate batch.
- **Is the file ordered by difficulty?** Yes: sorted by human solving time (OBSERVED, the `AMT (s)` column, all 1362 rows). The window 900-999 runs from 10.02 to 11.28 s.
- **Why every second index**: the order would make "the first 50" easier (mean 10.27 s against 10.94 s for the last 50). Even and odd indices match: 10.60 and 10.61 s, 85.4% and 86.3% human solved rate.
- **Why 50, not 100**: judge and policy time per round are roughly proportional to the number of problems, and problems are independent units, so half the problems give an unbiased but noisier estimate.
- **What 50 cannot show**: if two conditions disagree on a quarter of problems, the paired difference has a 95% interval of about ±14 points. Only large effects are detectable.
- **Leak**: index 999 (`4 9 10 13`) is one of the 5 demos in the prompt. It is in batch B only; report batch B with and without it.

## Rounds

R = 25 if the full batch-A queue (10 conditions × 3 seeds) fits in 3 days (72 h) of GPU time on the slice, else 15. The time comes from the timing run (C1, seed 99, 5 rounds). The rule is fixed now.

## Conditions

One patched code path ([pilot/patches.py](pilot/patches.py), targets matched exactly once, source hash in `run.json`); only the named part changes.

| | Condition | Changes against C1 |
| --- | --- | --- |
| C1 | All (reference, Preset) | – |
| C2 | Last 3 | Memory is the last 3 attempts |
| C3 | None | ICRL path with empty memory, same template, judge skipped. Not `--method best-of-n` |
| C4 | Successes only | Memory keeps attempts whose judge answer score is 10. Memory length is logged |
| C5 | Rewards removed | No reward values or totals rendered, judge skipped |
| C6 | Sorted | By judge total, best last, ties chronological |
| C7 | Epsilon-greedy | Explore with probability max(0.1, 1 - m/R), m attempts in memory, m = 0 always explores. Draw from `random.Random(f"{seed}-{round}-{problem}")`. Fig. 4/5 texts |
| W1 | Regret | Same information as step regret 3-s, answer regret 10-a, total 19-T, labelled "Regret"; "higher rewards" becomes "lower regret". Out-of-range scores are transformed as they are, and logged |
| W2 | Autonomous | The Fig. 6 instruction as written, every round |
| W3 | Autonomous, neutral | W2 with "exploration"/"exploitation" and inflections renamed "Option A"/"Option B" |

- **C7's expected explore share**: 52.3% (R = 25) or 53.6% (R = 15). C1 alternates from an explore round, so it has 52.0% (13 of 25) or 53.3% (8 of 15), not 50%: C7 changes the timing, not the amount.
- **C4 also shortens the memory**, so it is not a pure test of "successes only". Its memory length is reported beside C2.

## Metrics

Ground truth: an independent strict checker (Fraction arithmetic, only + - * / and parentheses, each input used exactly once). Its agreement with the authors' checker is reported.

- Success per round, split into explore and exploit rounds.
- Running max: share of problems solved at least once; mean ± SE over seeds.
- Against C1: paired bootstrap over problems (10,000 resamples, seeds averaged per problem), 95% CI of the difference at the final round. Ten conditions are compared without correction: CIs are descriptive.
- Judge precision and recall against strict solved. Not defined for C3 and C5 (no judge).
- Novelty: share of attempts whose Step1 never appeared earlier for that problem.
- Imitation direction: when a new Step1 repeats an earlier attempt's, the rank by reward of that attempt. Regret order for W1.
- The paper's error bands are over problems (Fig. 2 caption), ours over seeds; both are declared.

Records: `pilot/results/<run>/attempts.jsonl`, one line per attempt, written every round.

## Open points: rule needed before step 3 is merged

Defaults below apply unless overruled. None affects the timing run.

1. **Which instruction text.** C1 uses the code's texts, which differ from Figs. 4-6. If C7 and W2 used the figures' wording, they would change two things. Default: C7 uses C1's own texts. W2 follows your wording, Fig. 6 as written, so it differs from C1 in wording too; the alternative is the code's own explore-or-exploit text (`icrl:64`).
2. **The demos' `Reward: 0`** (5 correct solutions, every condition). W1: 0 becomes regret 19 by the same rule, or it would become "regret 0", the best value. C5: the line is removed. Both follow your text for W1 and C5; C1 keeps it.
3. **C3's instructions** mention past attempts while only the demos are there. Kept, as specified.
