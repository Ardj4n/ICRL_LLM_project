"""Hand-checked cases for the checker and the metrics. Standard library only."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import analyse  # noqa: E402
from strict_checker import solved  # noqa: E402

Q = "4 5 6 10"
A = "**Response** Step1: 1 **Answer**: "
for text, question, expected in [
    ("(10 - 6) * 5 + 4 = 24", Q, True), ("4 * 6 = 24", Q, False), ("(10 - 6) * 5 + 4", Q, True),
    ("(10 − 6) * 5 + 4 = 24", Q, False), ("4! * 1 * 1 * 1 = 24", "1 1 1 4", False), ("2 ** 3 * 3 * 1", "1 2 3 3", False),
    ("8 / (3 - 8 / 3) = 24", "3 3 8 8", True), ("8 / (3 - 8 / 3) = 24", "3 3 8 9", False), ("1 / (4 - 4) * 24 = 24", "1 4 4 24", False),
    ("24 = (10 - 6) * 5 + 4", Q, False), ("5 * (5 - 1 / 5) = 24", "1 5 5 5", True), ("-4 + 28", "4 28", False),
    ("46 - 22 = 24", "4 6 2 2", False), ("", Q, False), ("(1 + 2", "1 2", False)]:
    assert solved(A + text, question) is expected, text
assert not solved("no answer", Q)


def row(problem, rnd, strict, step1, total, score=0.0, mode="explore"):
    return {"problem": problem, "round": rnd, "strict": strict, "step1": step1, "total": str(total), "judged": True,
            "scores": ["0", "0", "0", str(score)], "mode": mode, "memory_len": rnd}


rows = [row(1, 0, False, "a", 0), row(1, 1, True, "b", 16, 10), row(1, 2, False, "b", 3), row(1, 3, False, "a", 0),
        row(2, 0, False, "x", 5), row(2, 1, False, "y", 5), row(2, 2, False, None, 5), row(2, 3, False, "x", 5, 10)]
assert analyse.running_max(rows) == [0, 0.5, 0.5, 0.5] and analyse.per_round(rows) == [0, 0.5, 0, 0]
m = analyse.novelty_and_imitation(rows)
assert m["novel_step1"] == 4 / 7
# Ranks use readable Step1s only. Problem 1: round 2 repeats b, the best of {0, 16} -> 1.0. Round 3 repeats a, the worst of {0, 16, 3} -> 0.0.
# Problem 2: all totals equal, not counted.
assert m["imitation_n"] == 2 and m["imitation_percentile"] == 0.5 and m["imitation_repeats_best"] == 0.5
j = analyse.judge(rows)
assert j["precision"] == 0.5 and j["recall"] == 1.0
runs = {("C1", 0): rows, ("C2", 0): [dict(r, strict=True) for r in rows]}
b = analyse.bootstrap(runs, "C2", "C1")
assert b["difference"] == 0.5 and b["ci95"] == [0.0, 1.0]

# A reward-blind policy whose popular Step1s earn more: rank far above 0.5, excess about 0.
# A policy that repeats the best earlier Step1: clear excess.
import random  # noqa: E402

rng = random.Random(0)
value = {"a": 12, "b": 8, "c": 3, "d": 1, "e": 6}


def simulate(imitate):
    made = []
    for p in range(200):
        past = []
        for k in range(12):
            if imitate and past and rng.random() < 0.5:
                step1 = max(past, key=lambda x: x[1])[0]
            elif imitate:
                step1 = str(rng.randrange(40))
            else:
                step1 = rng.choices("abcde", [6, 3, 1, 1, 1])[0]
            total = value.get(step1, 0) + rng.choice([0, 1]) if not imitate else (hash_of(step1, p))
            past.append((step1, total))
            made.append(row(p, k, False, step1, total))
    return made


def hash_of(step1, p):
    return random.Random(f"{step1}-{p}").randrange(20)


blind, good = (analyse.novelty_and_imitation(simulate(x)) for x in (False, True))
assert blind["imitation_percentile"] > 0.55 and abs(blind["imitation_excess"]) < 0.03, blind
assert good["imitation_excess"] > 0.05, good
print("imitation: reward-blind", {k: round(v, 3) for k, v in blind.items()}, "\nimitating", {k: round(v, 3) for k, v in good.items()})
print("all passed")
