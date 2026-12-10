"""The model rule and the R rule of PROTOCOL_GAME24.md, from the runtime of a run's first 5 rounds.
    python pilot/cost_rule.py [RUN_FOLDER_OR_ROUNDS_JSONL]     default: the bf16 job run, in pilot/cost_fit
    python pilot/cost_rule.py --experiment h4-epsilon          one experiment's hours
The rules use rounds 0-4, as fixed before that run. The hours per experiment use every round of it.
Reads rounds.jsonl and run.json only: no answer, score or success. Standard library only.

Policy seconds of C1 grow with the attempts in memory, m. Two estimates:
  low   prompt tokens, a line in m, at the tokens per second of the last fitted round;
  high  seconds, a line in m, never under round 0's.
Judge seconds are the mean of the fitted rounds. The larger estimate of each condition decides.
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

BF16_RUN = Path(__file__).resolve().parent / "cost_fit" / "game24_qwen3-8b-bf16_C1_even_s0_r25"
FIT_ROUNDS = 5
HORIZONS = (25, 50)  # primary, and the paper's
LIMIT_HOURS = 72
SEEDS = 3
PROBLEMS = 50  # batch A
KEPT_BY_C4 = 0.11  # journal/2026-12-02_game24_checks.md, sections 7 and 9
# condition: (attempts in memory at a round, judge on)
CONDITIONS = {
    "C1": (lambda r: r, True), "C2": (lambda r: min(r, 3), True), "C3": (lambda r: 0, False),
    "C4": (lambda r: KEPT_BY_C4 * r, True), "C5": (lambda r: r, False), "C6": (lambda r: r, True),
    "C7": (lambda r: r, True), "W1": (lambda r: r, True), "W2": (lambda r: r, True), "W3": (lambda r: r, True),
    "C8": (lambda r: r, False),  # extension of 2026-12-10: no judge phase; not in the queue of the R rule (PARTS)
}
PARTS = [("C1 (shared reference)", ["C1"]), ("H1 = C2 + C3", ["C2", "C3"]), ("H2 = C4 + C5", ["C4", "C5"]),
         ("H3 = C6", ["C6"]), ("H4 = C7", ["C7"]), ("H5 = W1", ["W1"]), ("H6 = W2 + W3", ["W2", "W3"])]


# The jobs, pilot/jobs/jobs/*.sh
EXPERIMENTS = {"c1-reference": ["C1"], "h1-memory": ["C2", "C3"], "h2-rewards": ["C4", "C5"], "h3-order": ["C6"],
               "h4-epsilon": ["C7"], "h5-regret": ["W1"], "h6-rl-words": ["W2", "W3"], "h7-oracle": ["C8"]}


def load(path, fit_rounds):
    """fit_rounds None: all rounds, 0 to the last one with a judge row."""
    path = Path(path)
    path = path / "rounds.jsonl" if path.is_dir() else path
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue  # the line being written by a run that is still going
        if fit_rounds is None or row["round"] < fit_rounds:
            rows.setdefault(row["phase"], {})[row["round"]] = row
    if fit_rounds is None:
        fit_rounds = max(rows.get("judge", {-1: None})) + 1
    for phase in ("policy", "judge"):
        missing = [r for r in range(fit_rounds) if r not in rows.get(phase, {})]
        if missing:
            sys.exit(f"{path}: no {phase} row for rounds {missing}. The rule needs rounds 0-{fit_rounds - 1}")
        if any(rows[phase][r].get("skipped") for r in range(fit_rounds)):
            sys.exit(f"{path}: the judge was skipped. The rule needs a C1 run")
    info_path = path.with_name("run.json")
    info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}
    return [rows["policy"][r] for r in range(fit_rounds)], [rows["judge"][r] for r in range(fit_rounds)], info


def fit(policy, judge):
    """Everything per round of 50 problems, in seconds."""
    scale = PROBLEMS / policy[0]["n_prompts"]
    m = list(range(len(policy)))
    tokens = statistics.linear_regression(m, [r["prompt_tokens_sum"] for r in policy])
    seconds = statistics.linear_regression(m, [r["seconds"] for r in policy])
    rate = policy[-1]["prompt_tokens_sum"] / policy[-1]["seconds"]
    first = policy[0]["seconds"]  # measured with an empty memory
    gaps = [statistics.fmean([r["gap_before_s"] for r in rows if r["gap_before_s"] is not None] or [0]) for rows in (policy, judge)]
    return {
        "scale": scale, "judge": statistics.fmean(r["seconds"] for r in judge), "gap": sum(gaps), "rate": rate,
        "tokens": (tokens.intercept, tokens.slope), "seconds": (seconds.intercept, seconds.slope),
        # process start to the first policy call: imports and model loading
        "load": policy[0]["elapsed_s"] - policy[0]["seconds"],
        "low": lambda k: (tokens.intercept + tokens.slope * k) / rate if k > 0 else first,
        "high": lambda k: max(seconds.intercept + seconds.slope * k, first),
    }


def condition_hours(model, condition, rounds):
    """(low, high) for one seed, without loading."""
    memory, judged = CONDITIONS[condition]
    out = [sum(model[end](memory(r)) + judged * model["judge"] + model["gap"] for r in range(rounds))
           * model["scale"] / 3600 for end in ("low", "high")]
    return min(out), max(out)


def queue_hours(model, rounds):
    """[(part, low, high)] for 3 seeds, loading and total last."""
    rows = []
    for name, members in PARTS:
        each = [condition_hours(model, c, rounds) for c in members]
        rows.append((name, SEEDS * sum(x[0] for x in each), SEEDS * sum(x[1] for x in each)))
    runs = sum(len(members) for _, members in PARTS) * SEEDS  # the queue of 2 December, without later extensions
    load_hours = runs * model["load"] / 3600
    rows.append((f"Model loading ({runs} runs)", load_hours, load_hours))
    rows.append(("Total", sum(r[1] for r in rows), sum(r[2] for r in rows)))
    return rows


def experiment_hours(model, experiment, rounds):
    """(low, high) of one job: 3 seeds of its conditions, with model loading, without installation and download."""
    members = EXPERIMENTS[experiment]
    each = [condition_hours(model, c, rounds) for c in members]
    loading = model["load"] * SEEDS * len(members) / 3600
    return tuple(SEEDS * sum(x[k] for x in each) + loading for k in (0, 1))


def is_awq(info):
    return "awq" in str(info.get("model", "")).lower()


def problems_with(info, awq):
    """Why this run is not the one the rule names; empty if it is."""
    wanted = {"condition": "C1", "problems": "even", "seed": 99 if awq else 0, "dry_run": False}
    return [f"{k} is {info.get(k)!r}, not {v!r}" for k, v in wanted.items() if info.get(k) != v]


def decide(total_25, awq):
    fits = total_25 <= LIMIT_HOURS
    verdict = f"full queue at R = 25: {total_25:.1f} h, {'fits' if fits else 'does not fit'} in {LIMIT_HOURS} h"
    if awq:
        return [f"R rule (AWQ timing run): {verdict} -> R = {25 if fits else 15}"]
    if fits:
        return [f"Model rule: {verdict} with bf16 -> Qwen3-8B (bf16)", "R rule: the same total with the chosen model -> R = 25"]
    return [f"Model rule: {verdict} with bf16 -> Qwen3-8B-AWQ",
            "R rule: open, set by an AWQ timing run (C1, seed 99, 5 rounds)"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", nargs="?", default=BF16_RUN, help="a run's folder, or its rounds.jsonl with run.json beside it")
    parser.add_argument("--experiment", choices=sorted(EXPERIMENTS), help="print only this job's hours")
    parser.add_argument("--fit-rounds", type=int, default=FIT_ROUNDS, help="for tests; the rule uses 5")
    args = parser.parse_args(argv)
    whole_policy, whole_judge, info = load(args.run, None)
    whole = fit(whole_policy, whole_judge)
    if args.experiment:
        for n in HORIZONS:
            low, high = experiment_hours(whole, args.experiment, n)
            print(f"{args.experiment} ({', '.join(EXPERIMENTS[args.experiment])}; {SEEDS} seeds): {low:.1f}-{high:.1f} h at {n} rounds, "
                  f"fitted on rounds 0-{len(whole_policy) - 1} of {info.get('run_id', '?')}")
        return
    policy, judge, info = load(args.run, args.fit_rounds)
    awq = is_awq(info)
    model = fit(policy, judge)
    print(f"Run {info.get('run_id', '?')}, model {info.get('model', '?')} ({'AWQ' if awq else 'bf16'}), fitted on rounds 0-{args.fit_rounds - 1}, "
          f"{policy[0]['n_prompts']} problems, scaled to {PROBLEMS}")
    print(f"Policy prompt tokens per round: {model['tokens'][0]:,.0f} + {model['tokens'][1]:,.0f} x m, at {model['rate']:,.0f} tokens/s (low)")
    print(f"Policy seconds per round: {model['seconds'][0]:.1f} + {model['seconds'][1]:.1f} x m (high)")
    print(f"Judge: {model['judge']:.1f} s per round. Start to first call: {model['load']:.0f} s")
    for r, (p, j) in enumerate(zip(policy, judge)):
        print(f"  round {r}: policy {p['seconds']:.1f} s, judge {j['seconds']:.1f} s, KV peak {p['kv_cache_peak']} / {j['kv_cache_peak']}, "
              f"preemptions {p['preemptions']} / {j['preemptions']}")
    tables = {n: queue_hours(model, n) for n in HORIZONS}
    print(f"\nHours, batch A, {SEEDS} seeds (low - high):\n\n| Part | 25 rounds | 50 rounds |\n| --- | --- | --- |")
    for a, b in zip(tables[25], tables[50]):
        print(f"| {a[0]} | {a[1]:.1f}-{a[2]:.1f} | {b[1]:.1f}-{b[2]:.1f} |")
    print()
    for line in decide(tables[25][-1][2], awq):
        print(line)
    wrong = problems_with(info, awq) + ([f"fitted on {args.fit_rounds} rounds, not {FIT_ROUNDS}"] if args.fit_rounds != FIT_ROUNDS else [])
    if wrong:
        print("NOT A DECISION, a test only: " + "; ".join(wrong))
    print(f"\nHours per experiment job, batch A, {SEEDS} seeds, with model loading, fitted on rounds 0-{len(whole_policy) - 1} (low - high):\n")
    print("| Job | Conditions | 25 rounds | 50 rounds |\n| --- | --- | --- | --- |")
    total = {n: [0, 0] for n in HORIZONS}
    for name, members in EXPERIMENTS.items():
        cells = []
        for n in HORIZONS:
            hours = experiment_hours(whole, name, n)
            total[n] = [a + b for a, b in zip(total[n], hours)]
            cells.append(f"{hours[0]:.1f}-{hours[1]:.1f}")
        print(f"| {name} | {', '.join(members)} | {' | '.join(cells)} |")
    print(f"| All | | {' | '.join(f'{a:.1f}-{b:.1f}' for a, b in total.values())} |")
    if len(whole_policy) > args.fit_rounds:
        measured = sum(r["seconds"] + (r["gap_before_s"] or 0) for r in whole_policy + whole_judge)
        low, high = (3600 * x for x in condition_hours(model, "C1", len(whole_policy)))
        if problems_with(info, awq) == [] and not awq:
            print(f"\nCheck: rounds 0-{args.fit_rounds - 1} predict {low:.0f}-{high:.0f} s for the run's {len(whole_policy)} rounds; measured {measured:.0f} s")


if __name__ == "__main__":
    main()
