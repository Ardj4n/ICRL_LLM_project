"""The self-judge against exact oracles, on every finished run, read from its results/<run> branch.

    python pilot/oracle_vs_judge.py                 # all runs, Markdown tables
    python pilot/oracle_vs_judge.py --json out.json # also every count, per run and per condition

CPU only, standard library plus the repository's own checkers. Nothing is written under pilot/results.

Per condition (seeds pooled), for runs whose judge ran (not C3, C5):
- Steps 1-3: the judge's score against an exact oracle, "is 24 still reachable from the numbers this
  step says are left?" (judge_quality.reachable). Positive means a score above 0, as in judge_quality.py.
  Only attempts with exactly three readable "(left: ...)" groups are checked.
- "Sure" correct: share of steps scored 3 whose numbers can still reach 24.
- Missing: share of judge replies with no "**Answer**: <integer>", per position; the authors' parser turns them into 0.
- Out of range: step scores not in {0, 1, 3}, answer scores not in {0, 10}.
- Answer: the judge's 10/0 against the strict checker (strict_checker.solved). A judged 10 on an unsolved
  attempt is split into "valid, not 24" (only + - * /, each input once, value not 24) and "invalid".
- Exact check: strict solved against the authors' checker (solved_authors_strict), both directions.
For every run, judged or not:
- Policy answers cut at max_tokens (finish != "stop"), and judge replies cut (rounds.jsonl).
- Memory length shown to the policy (mean, and share of prompts with none).
"""
import argparse
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

PILOT = Path(__file__).resolve().parent
ROOT = PILOT.parent
sys.path.insert(0, str(PILOT))
from judge_quality import left_numbers, reachable  # noqa: E402
from strict_checker import evaluate, expression_of, solved  # noqa: E402

PREFIX = "origin/results/"
RUN_PREFIX = "game24_"


def git(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, check=True,
                          encoding="utf-8").stdout


def runs(prefix):
    refs = git("for-each-ref", "--format=%(refname:short)", f"refs/remotes/{prefix}").split()
    return [(ref, ref[len(prefix):]) for ref in refs if ref[len(prefix):].startswith(RUN_PREFIX)]


def read_run(ref, run):
    folder = f"pilot/results/{run}"
    info = json.loads(git("show", f"{ref}:{folder}/run.json"))
    attempts = [json.loads(line) for line in git("show", f"{ref}:{folder}/attempts.jsonl").splitlines() if line.strip()]
    rounds = []
    for line in git("show", f"{ref}:{folder}/rounds.jsonl").splitlines():
        try:
            rounds.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return info, attempts, rounds


def valid_not_24(answer, question):
    """The expression uses only + - * / and each input once, but its value is not 24."""
    text = expression_of(answer)
    if not text:
        return False
    try:
        value, numbers = evaluate(text)
    except (ValueError, RecursionError):
        return False
    return value != 24 and Counter(numbers) == Counter(int(n) for n in question.split())


def render_failure(answer):
    """Where the authors' rendering of a memory attempt fails (game24_icrl.py:175-181).

    None: it works. "empty": it fails before writing anything. "partial": it fails after writing
    part of the attempt, which is then written again in full.
    """
    steps = answer.split("Step")
    for written, test in enumerate((lambda: steps[1], lambda: steps[2],
                                    lambda: steps[3].split("**Answer**")[0], lambda: answer.split("**Answer**")[1])):
        try:
            test()
        except IndexError:
            return "empty" if written == 0 else "partial"
    return None


def claims_24(answer):
    """The answer's own result, after the last '=', is 24."""
    tail = answer.rsplit("**Answer**:", 1)[-1]
    return "=" in tail and tail.rsplit("=", 1)[1].strip().rstrip(".").strip() == "24"


def empty_counts():
    return {
        "attempts": 0, "empty_answers": 0, "empty_answer_total": 0.0,
        "policy_cut": 0, "judge_replies": 0, "judge_cut": 0,
        "memory_len_sum": 0, "memory_len_n": 0, "memory_empty": 0,
        "steps_attempts_checked": 0,
        # position -> [[reachable: n, judged positive], [unreachable: n, judged 0]]
        "step": {str(k): {"reach_n": 0, "reach_pos": 0, "unreach_n": 0, "unreach_zero": 0,
                          "score3_n": 0, "score3_reach": 0, "score1_n": 0, "score1_reach": 0}
                 for k in (1, 2, 3)},
        "missing": {str(k): 0 for k in (1, 2, 3, 4)},
        "missing_reachable": {str(k): 0 for k in (1, 2, 3)},  # missing, so 0, where 24 was still reachable
        "valid_not_24": 0, "valid_not_24_judged_10": 0, "valid_not_24_judged_10_claims_24": 0,
        "expr_decimal": 0, "expr_other_operator": 0, "render_empty": 0, "render_partial": 0,
        "out_of_range_steps": 0, "out_of_range_answer": 0,
        "answer": {"10_solved": 0, "10_unsolved": 0, "0_solved": 0, "0_unsolved": 0,
                   "other_solved": 0, "other_unsolved": 0},
        "answer_10_unsolved_valid_not_24": 0, "answer_10_unsolved_empty": 0,
        "strict_solved": 0, "authors_solved": 0, "strict_only": 0, "authors_only": 0,
    }


def add(c, info, attempts, rounds):
    judged = not info.get("judge_skipped", False) and info.get("method", "icrl") == "icrl"
    for r in rounds:
        if r["phase"] == "judge" and not r.get("skipped"):
            c["judge_replies"] += r["n_prompts"]
            c["judge_cut"] += r["finish_length"]
    for a in attempts:
        c["attempts"] += 1
        c["policy_cut"] += a["finish"] != "stop"
        if a.get("memory_len") is not None:  # not recorded by the r25 run's older code
            c["memory_len_sum"] += a["memory_len"]
            c["memory_len_n"] += 1
            c["memory_empty"] += a["memory_len"] == 0
        strict = solved(a["answer"], a["question"])
        c["strict_solved"] += strict
        c["authors_solved"] += a["solved_authors_strict"]
        c["strict_only"] += strict and not a["solved_authors_strict"]
        c["authors_only"] += a["solved_authors_strict"] and not strict
        empty = not a["answer"].strip()
        c["empty_answers"] += empty
        failure = render_failure(a["answer"])
        if failure:
            c[f"render_{failure}"] += 1
        text = expression_of(a["answer"]) or ""
        c["expr_decimal"] += bool(re.search(r"\d\.\d", text))
        c["expr_other_operator"] += bool(re.search(r"\*\*|[^\d\s+\-*/().]", text))
        if not judged:
            continue
        scores = [float(s) for s in a["scores"]]
        if empty:
            c["empty_answer_total"] += float(a["total"])
        for k, gave in enumerate(a["judge_gave_score"], 1):
            c["missing"][str(k)] += not gave
        c["out_of_range_steps"] += sum(s not in (0, 1, 3) for s in scores[:3])
        c["out_of_range_answer"] += scores[3] not in (0, 10)
        kind = "10" if scores[3] == 10 else "0" if scores[3] == 0 else "other"
        c["answer"][f"{kind}_{'solved' if strict else 'unsolved'}"] += 1
        if valid_not_24(a["answer"], a["question"]):
            c["valid_not_24"] += 1
            c["valid_not_24_judged_10"] += kind == "10"
            c["valid_not_24_judged_10_claims_24"] += kind == "10" and claims_24(a["answer"])
        if kind == "10" and not strict:
            c["answer_10_unsolved_valid_not_24"] += valid_not_24(a["answer"], a["question"])
            c["answer_10_unsolved_empty"] += empty
        steps = left_numbers(a["answer"])
        if steps is None:
            continue
        c["steps_attempts_checked"] += 1
        for k, (numbers, score) in enumerate(zip(steps, scores[:3]), 1):
            s = c["step"][str(k)]
            ok = reachable(numbers)
            c["missing_reachable"][str(k)] += ok and not a["judge_gave_score"][k - 1]
            if ok:
                s["reach_n"] += 1
                s["reach_pos"] += score > 0
            else:
                s["unreach_n"] += 1
                s["unreach_zero"] += score == 0
            if score == 3:
                s["score3_n"] += 1
                s["score3_reach"] += ok
            elif score == 1:
                s["score1_n"] += 1
                s["score1_reach"] += ok
    return judged


def merge(into, c):
    for key, value in c.items():
        if isinstance(value, dict):
            merge(into[key], value)
        else:
            into[key] += value


def share(a, b):
    return a / b if b else None


def summary(c):
    steps = c["step"]
    pooled = {k: sum(steps[p][k] for p in steps) for k in steps["1"]}

    def agreement(s):
        return share(s["reach_pos"] + s["unreach_zero"], s["reach_n"] + s["unreach_n"])

    def balanced(s):
        r, sp = share(s["reach_pos"], s["reach_n"]), share(s["unreach_zero"], s["unreach_n"])
        return (r + sp) / 2 if r is not None and sp is not None else None

    n = c["attempts"]
    return {
        "attempts": n,
        "step_agreement": {p: agreement(steps[p]) for p in steps} | {"pooled": agreement(pooled)},
        "step_balanced_accuracy": balanced(pooled),
        "step_recall_reachable": share(pooled["reach_pos"], pooled["reach_n"]),
        "step_specificity_unreachable": share(pooled["unreach_zero"], pooled["unreach_n"]),
        "sure_correct": share(pooled["score3_reach"], pooled["score3_n"]),
        "sure_n": pooled["score3_n"],
        "likely_reachable": share(pooled["score1_reach"], pooled["score1_n"]),
        "missing": {p: share(v, n) for p, v in c["missing"].items()},
        "answer_precision": share(c["answer"]["10_solved"], c["answer"]["10_solved"] + c["answer"]["10_unsolved"]),
        "answer_recall": share(c["answer"]["10_solved"], c["strict_solved"]),
        "policy_cut": share(c["policy_cut"], n),
        "judge_cut": share(c["judge_cut"], c["judge_replies"]),
        "memory_len_mean": share(c["memory_len_sum"], c["memory_len_n"]),
        "memory_empty": share(c["memory_empty"], c["memory_len_n"]),
    }


def pct(x, digits=1):
    return "-" if x is None else f"{100 * x:.{digits}f}%"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prefix", default=PREFIX, help="remote branches holding the runs")
    parser.add_argument("--json", type=Path, help="write all counts here")
    args = parser.parse_args()

    groups = defaultdict(empty_counts)
    per_run, judged_groups, seeds = {}, set(), defaultdict(list)
    for ref, run in runs(args.prefix):
        info, attempts, rounds = read_run(ref, run)
        if info.get("status") != "completed":
            print(f"skipped, not completed: {run}", file=sys.stderr)
            continue
        label = info["condition"] + ("" if run.endswith("_r50") else " (" + run.rsplit("_", 1)[1] + ")")
        c = empty_counts()
        if add(c, info, attempts, rounds):
            judged_groups.add(label)
        per_run[run] = {"counts": c, "summary": summary(c), "commit": git("rev-parse", ref).strip()}
        merge(groups[label], c)
        seeds[label].append(info["seed"])

    order = sorted(groups, key=lambda g: (" " in g, g))
    print("## Policy and memory (all runs)\n")
    print("| Condition | Seeds | Attempts | Policy cut | Judge cut | Empty answers | Rendered partly / not at all | Memory mean | Memory empty |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for g in order:
        c, s = groups[g], summary(groups[g])
        memory = "-" if s["memory_len_mean"] is None else f"{s['memory_len_mean']:.1f}"
        print(f"| {g} | {','.join(map(str, sorted(seeds[g])))} | {c['attempts']} | {c['policy_cut']} ({pct(s['policy_cut'])}) | "
              f"{c['judge_cut']}/{c['judge_replies']} | {c['empty_answers']} | {c['render_partial']} / {c['render_empty']} | {memory} | {pct(s['memory_empty'])} |")

    judged = [g for g in order if g in judged_groups]
    print("\n## Judge steps against the oracle (judged runs)\n")
    print("| Condition | Attempts checked | Agree s1 | s2 | s3 | Pooled | Bal. acc. | Sure correct (n) | Likely reachable | Missing s1/s2/s3/ans | Out of range steps/ans |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for g in judged:
        c, s = groups[g], summary(groups[g])
        miss = "/".join(pct(s["missing"][p]) for p in "1234")
        print(f"| {g} | {c['steps_attempts_checked']} | {pct(s['step_agreement']['1'])} | {pct(s['step_agreement']['2'])} | "
              f"{pct(s['step_agreement']['3'])} | {pct(s['step_agreement']['pooled'])} | {pct(s['step_balanced_accuracy'])} | "
              f"{pct(s['sure_correct'])} ({s['sure_n']}) | {pct(s['likely_reachable'])} | {miss} | "
              f"{c['out_of_range_steps']}/{c['out_of_range_answer']} |")

    print("\n## Judge answer score against the strict checker, and the two checkers (judged runs)\n")
    print("| Condition | 10 & solved | 10 & unsolved (valid, not 24; empty) | 0 & solved | 0 & unsolved | other | Precision | Recall | Strict / authors solved | Strict only / authors only | Empty answers, mean total |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for g in judged:
        c, s = groups[g], summary(groups[g])
        a = c["answer"]
        empty_mean = share(c["empty_answer_total"], c["empty_answers"])
        print(f"| {g} | {a['10_solved']} | {a['10_unsolved']} ({c['answer_10_unsolved_valid_not_24']}; {c['answer_10_unsolved_empty']}) | "
              f"{a['0_solved']} | {a['0_unsolved']} | {a['other_solved'] + a['other_unsolved']} | {pct(s['answer_precision'])} | "
              f"{pct(s['answer_recall'])} | {c['strict_solved']} / {c['authors_solved']} | {c['strict_only']} / {c['authors_only']} | "
              f"{c['empty_answers']}, {'-' if empty_mean is None else f'{empty_mean:.2f}'} |")

    print("\n## Missing scores that hid a reachable step, valid answers that miss 24, unusual expressions\n")
    print("| Condition | Missing and reachable s1/s2/s3 | Valid, not 24: all / judged 10 / of which claim = 24 | Expression with a decimal / other character |")
    print("| --- | --- | --- | --- |")
    for g in judged:
        c = groups[g]
        hidden = "/".join(str(c["missing_reachable"][p]) for p in "123")
        print(f"| {g} | {hidden} | {c['valid_not_24']} / {c['valid_not_24_judged_10']} / {c['valid_not_24_judged_10_claims_24']} | "
              f"{c['expr_decimal']} / {c['expr_other_operator']} |")

    unjudged = [g for g in order if g not in judged_groups]
    print("\n## Checkers on runs without a judge\n")
    print("| Condition | Strict / authors solved | Strict only / authors only | Expression with a decimal / other character |")
    print("| --- | --- | --- | --- |")
    for g in unjudged:
        c = groups[g]
        print(f"| {g} | {c['strict_solved']} / {c['authors_solved']} | {c['strict_only']} / {c['authors_only']} | "
              f"{c['expr_decimal']} / {c['expr_other_operator']} |")

    if args.json:
        args.json.write_text(json.dumps({
            "conditions": {g: {"seeds": sorted(seeds[g]), "judged": g in judged_groups,
                               "counts": groups[g], "summary": summary(groups[g])} for g in order},
            "runs": per_run,
        }, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
