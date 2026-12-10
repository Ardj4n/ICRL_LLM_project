"""Tests of C8's oracle (pilot/oracle.py). Standard library only, no GPU.
    python pilot/tests/test_oracle.py [ATTEMPTS_JSONL]
1. Unit cases of the protocol (2026-12-10).
2. On C1's stored seed-0 attempts (default: the results branch of the r50 run), the oracle's answer score against
   solved_authors_strict, on every attempt where both apply; every disagreement is printed.
"""
import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pilot"))
import oracle  # noqa: E402
from judge_quality import reachable  # noqa: E402

C1_RUN = "game24_qwen3-8b-bf16_C1_even_s0_r50"


def V(*numbers):
    return reachable(tuple(sorted(Fraction(n) for n in numbers)))


def reasons(answer, question):
    return oracle.check(answer, question)


def unit():
    # V*
    assert V(4, 6, 8, 12) and not V(1, 1, 1, 1)
    assert V(3, 3, 8, 8), "8 / (3 - 8/3) = 24 needs fractions"
    assert V(Fraction(8, 3), 3, 8)       # the state after 8 / 3, exact
    assert not V(Fraction(267, 100), 3, 8)  # the decimal 2.67 written as exact would not reach 24
    assert V(0, 4, 6) and V(24) and not V(23)  # zero in the state: no crash
    print("ok  V*: {4,6,8,12} solvable, {1,1,1,1} not, 3 3 8 8 through 8/3, zero in the state")

    q = "4 6 8 12"
    good = "**Response** Step1: 8 - 6 = 2 (left: 2 4 12) Step2: 12 / 2 = 6 (left: 4 6) Step3: 4 * 6 = 24 (left: 24) **Answer**: 12 / (8 - 6) * 4 = 24"
    assert oracle.scores(good, q) == [3, 3, 3, 10], reasons(good, q)
    dead = good.replace("Step1: 8 - 6 = 2 (left: 2 4 12)", "Step1: 12 + 8 = 20 (left: 4 6 20)")
    assert not V(4, 6, 20)
    assert oracle.scores(dead, q)[0] == 0 and reasons(dead, q)[0][1] == "valid, 24 not reachable"
    assert oracle.scores("**Response** Step1: 1 + 1 = 2 (left: 1 1 2) **Answer**: 1", "1 1 1 1") == [0, 0, 0, 0]
    print("ok  a full solution scores 3 3 3 10; a valid step from which 24 is out of reach scores 0")

    q = "3 3 8 8"
    frac = ("**Response** Step1: 8 / 3 = 2.67 (left: 2.67 3 8) Step2: 3 - 2.67 = 0.33 (left: 0.33 8) "
            "Step3: 8 / 0.33 = 24 (left: 24) **Answer**: 8 / (3 - 8 / 3) = 24")
    assert oracle.scores(frac, q) == [3, 3, 3, 10], reasons(frac, q)
    exact = frac.replace("2.67", "8/3").replace("0.33", "1/3")
    assert oracle.scores(exact, q) == [3, 3, 3, 10], reasons(exact, q)
    dots = frac.replace("2.67", "2.666...").replace("0.33", "0.333...").replace("= 24 (left", "≈ 24 (left")
    assert oracle.scores(dots, q) == [3, 3, 3, 10], reasons(dots, q)
    off = frac.replace("= 2.67 (left: 2.67", "= 2.6 (left: 2.6")
    assert oracle.scores(off, q)[0] == 0 and reasons(off, q)[0][1] == "wrong result"
    print("ok  3 3 8 8: decimals within 0.01, '...', '≈' and a/b accepted; 2.6 for 8/3 rejected")

    q = "4 4 6 8"
    zero = "**Response** Step1: 4 - 4 = 0 (left: 0 6 8) Step2: 6 / 0 = 0 (left: 0 8) Step3: 8 + 0 = 8 (left: 8) **Answer**: 4"
    s = reasons(zero, q)
    assert not V(0, 6, 8) and s[0][1] == "valid, 24 not reachable"
    assert [x for x, _ in s] == [0, 0, 0, 0] and s[1][1] == "division by zero" and s[2][1] == "after an invalid or missing step", s
    print("ok  division by zero: invalid, and every later step 0")

    q = "4 6 8 12"
    wrong = good.replace("8 - 6 = 2", "8 - 6 = 3")
    assert oracle.scores(wrong, q)[:3] == [0, 0, 0] and reasons(wrong, q)[0][1] == "wrong result"
    absent = good.replace("Step1: 8 - 6", "Step1: 9 - 6").replace("= 2 (left: 2 4 12)", "= 3 (left: 3 4 12)")
    assert reasons(absent, q)[0][1] == "operand not in the current state"
    twice = good.replace("Step2: 12 / 2 = 6 (left: 4 6)", "Step2: 2 / 2 = 1 (left: 1 4)")
    assert reasons(twice, q)[1][1] == "operand not in the current state", "one 2 in the state cannot be used twice"
    two_ops = good.replace("Step1: 8 - 6 = 2", "Step1: 12 / (8 - 6) = 6").replace("(left: 2 4 12)", "(left: 4 6)")
    assert reasons(two_ops, q)[0][1] == "not one operation 'x op y = z'"
    missing = good.replace("Step2:", "Next:")
    assert oracle.scores(missing, q) == [3, 0, 0, 10] and reasons(missing, q)[1][1] == "missing"
    print("ok  invalid steps: wrong result, operand not in the state (also used twice), two operations, missing step")

    left = good.replace("(left: 2 4 12)", "(left: 2 4 8)")
    assert oracle.scores(left, q)[:3] == [0, 0, 0] and "left" in reasons(left, q)[0][1]
    short = good.replace("(left: 2 4 12)", "(left: 2 12)")
    assert oracle.scores(short, q)[0] == 0
    reordered = good.replace("(left: 2 4 12)", "(left: 12, 2, 4)")
    assert oracle.scores(reordered, q) == [3, 3, 3, 10]
    negative = "**Response** Step1: 4 - 6 = -2 (left: -2 8 12) Step2: 8 * -2 = -16 (left: -16 12) Step3: 12 - (-16) = 28 (left: 28) **Answer**: 1"
    assert [x for x, _ in reasons(negative, q)][:2] == [0, 0] and reasons(negative, q)[2][1] == "valid, 24 not reachable"
    print("ok  a wrong 'left' (other numbers or count) is invalid; order and commas are not; negatives are read")

    assert oracle.scores("**Response** Step1: 8 - 6 = 2 (left: 2 4 12) **Answer**: 12 / (8 - 6) * 4.0 = 24", q)[3] == 0
    assert oracle.scores("**Answer**: 12 / (8 - 6) * 4 = 24", q) == [0, 0, 0, 10]
    assert oracle.scores("**Answer**: 12 * 8 / 4 = 24", q)[3] == 0, "6 not used"
    assert oracle.scores("", q) == [0, 0, 0, 0]
    print("ok  answer: exactly the 4 inputs, integers and + - * / ( ) only")


def agreement(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    both = [r for r in rows if "**Answer**:" in r["answer"] and r["answer"].rsplit("**Answer**:", 1)[1].split("=")[0].strip()]
    disagree = [r for r in both if (oracle.scores(r["answer"], r["question"])[3] == 10) != r["solved_authors_strict"]]
    print(f"    C1 seed 0: {len(rows)} attempts, {len(both)} with an Answer expression (where both apply), "
          f"{sum(r['solved_authors_strict'] for r in both)} solved by the authors' check")
    for r in disagree:
        expr = r["answer"].rsplit("**Answer**:", 1)[1].strip()
        print(f"    DISAGREE round {r['round']} problem {r['problem']} ({r['question']}): oracle "
              f"{oracle.scores(r['answer'], r['question'])[3]}, solved_authors_strict {r['solved_authors_strict']}: {expr[:90]!r}")
    steps = [s for r in rows for s in oracle.check(r["answer"], r["question"])[:3]]
    print(f"    steps scored 3: {sum(s == 3 for s, _ in steps)} of {len(steps)}")
    return disagree


def main():
    unit()
    if len(sys.argv) > 1:
        path = Path(sys.argv[1])
    else:
        ref = f"refs/remotes/origin/results/{C1_RUN}"
        subprocess.run(["git", "-C", str(ROOT), "fetch", "-q", "origin", f"+refs/heads/results/{C1_RUN}:{ref}"], check=False)
        text = subprocess.run(["git", "-C", str(ROOT), "show", f"{ref}:pilot/results/{C1_RUN}/attempts.jsonl"],
                              capture_output=True, check=True, text=True).stdout
        path = ROOT / "pilot" / "runs" / "_oracle_c1_s0.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    disagree = agreement(path)
    print(f"{'ok' if not disagree else 'NOTE'}  answer score against solved_authors_strict: {len(disagree)} disagreement(s)")
    print("all passed")


if __name__ == "__main__":
    main()
