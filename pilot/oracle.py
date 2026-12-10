"""C8's exact oracle: the four scores of one attempt, in place of the self-judge (PROTOCOL_GAME24.md, 2026-12-10).

    scores(answer, question) -> [step1, step2, step3, answer], each 3 or 0 for steps, 10 or 0 for the answer
    check(answer, question)  -> the same, with the reason for every step

`answer` is the text the judge would see: the policy's reply inside the first <answer>...</answer>.
Standard library only.
"""
import re
from fractions import Fraction

from judge_quality import reachable   # V*: exact, memoized; the protocol's "V"
from strict_checker import solved     # the answer score is the strict success metric

STEP_SCORE, ANSWER_SCORE = 3, 10
TOLERANCE = Fraction(1, 100)          # for numbers written with a decimal point
_NUM = r"\(?\s*-?\d+(?:\.\d+)?(?:\.\.\.)?(?:/\d+)?\s*\)?"
EQUATION = re.compile(rf"\s*({_NUM})\s*([-+*/])\s*({_NUM})\s*(?:=|≈)\s*({_NUM})\s*")
NUMBER = re.compile(r"-?\d+(?:\.\d+)?(?:\.\.\.)?(?:/\d+)?")
OPS = {"+": lambda a, b: a + b, "-": lambda a, b: a - b, "*": lambda a, b: a * b,
       "/": lambda a, b: a / b if b != 0 else None}


class Written:
    """A number as the model wrote it: its value, and whether it was written with a decimal point."""

    def __init__(self, text):
        text = text.strip().strip("()").strip()
        self.text = text
        self.approx = "." in text.replace("...", "")
        body = text.replace("...", "")
        if "/" in body:
            num, den = body.split("/")
            self.value = Fraction(int(num), int(den)) if int(den) else None
        else:
            self.value = Fraction(body)

    def matches(self, exact):
        if self.value is None:
            return False
        return abs(self.value - exact) <= TOLERANCE if self.approx else self.value == exact


def match_multiset(written, state):
    """Indices of `state` matched one to one with `written`, or None. Backtracking: at most 4 numbers."""
    def go(i, used):
        if i == len(written):
            return []
        for j, x in enumerate(state):
            if j not in used and written[i].matches(x):
                rest = go(i + 1, used | {j})
                if rest is not None:
                    return [j] + rest
        return None
    return go(0, frozenset())


def steps_of(answer):
    """{k: (equation text, left text)} for k = 1, 2, 3: the first 'Step k:' of each, before the first **Answer**."""
    text = answer.split("**Answer**")[0]
    found = {}
    for m in re.finditer(r"Step\s*([123])\s*:(.*?)\(left:\s*([^)]*)\)", text, re.S):
        found.setdefault(int(m[1]), (m[2], m[3]))
    return found


def apply_step(state, equation, left):
    """(new state, None) if the step is valid, else (None, reason)."""
    m = EQUATION.fullmatch(equation)
    if not m:
        return None, "not one operation 'x op y = z'"
    try:
        x, y, z = Written(m[1]), Written(m[3]), Written(m[4])
        lefts = [Written(t) for t in NUMBER.findall(left)]
    except (ValueError, ZeroDivisionError):
        return None, "unreadable number"
    # operands: two different elements of the state; try every pair that matches, x first
    wrong_left = False
    for i, a in enumerate(state):
        if not x.matches(a):
            continue
        for j, b in enumerate(state):
            if j == i or not y.matches(b):
                continue
            exact = OPS[m[2]](a, b)
            if exact is None:
                return None, "division by zero"
            if not z.matches(exact):
                continue
            new = [s for k, s in enumerate(state) if k not in (i, j)] + [exact]
            if len(lefts) == len(new) and match_multiset(lefts, new) is not None:
                return new, None
            wrong_left = True
    if wrong_left:
        return None, "'left' does not match the true remaining numbers"
    if any(x.matches(a) and y.matches(b) for i, a in enumerate(state) for j, b in enumerate(state) if i != j):
        return None, "wrong result"
    return None, "operand not in the current state"


def check(answer, question):
    """[(score, reason)] for steps 1-3, then the answer."""
    state = [Fraction(int(n)) for n in question.split()]
    found = steps_of(answer)
    out, alive = [], True
    for k in (1, 2, 3):
        if not alive:
            out.append((0, "after an invalid or missing step"))
            continue
        if k not in found:
            out.append((0, "missing"))
            alive = False
            continue
        new, reason = apply_step(state, *found[k])
        if new is None:
            out.append((0, reason))
            alive = False
            continue
        state = new
        value = reachable(tuple(sorted(state)))
        out.append((STEP_SCORE if value else 0, "valid, 24 reachable" if value else "valid, 24 not reachable"))
    ok = solved(answer, question)
    out.append((ANSWER_SCORE if ok else 0, "exactly 24 with the 4 inputs" if ok else "not a strict solution"))
    return out


def scores(answer, question):
    return [s for s, _ in check(answer, question)]
