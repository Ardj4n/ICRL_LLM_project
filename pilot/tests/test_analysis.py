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


# H4 (PROTOCOL_GAME24.md, 2026-12-03) on made-up outcomes.
import contextlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import tempfile  # noqa: E402


def mode_of(condition, p, k, seed):
    if condition == "C1":
        return "exploit" if k % 2 else "explore"
    return "explore" if random.Random(f"{seed}-{k}-{p}").random() < max(0.1, 1 - k / 25) else "exploit"


def h4_runs(success, n=50, problems=50, seeds=(0, 1, 2)):
    """success(condition, seed, problem, round, mode) -> solved"""
    return {(c, s): [row(p, k, bool(success(c, s, p, k, mode_of(c, p, k, s))), "a", 0, mode=mode_of(c, p, k, s))
                     for p in range(problems) for k in range(n)] for c in ("C1", "C7") for s in seeds}


def chance(*key):
    return random.Random(repr(key)).random()


# The numbers, against a separate count.
runs = h4_runs(lambda c, s, p, k, mode: chance(c, s, p, k) < (0.03 if mode == "explore" else 0.08 if c == "C1" else 0.2))
for n, first in ((25, 13), (50, 25)):
    cut = {key: [r for r in rows if r["round"] < n] for key, rows in runs.items()}
    h = analyse.h4(cut)
    assert h["horizon"] == n and h["window"] == [first, n - 1] and h["best"] == analyse.bootstrap(cut, "C7", "C1")
    for name, keep in (("late", lambda r: True), ("late_exploit_only", lambda r: r["mode"] == "exploit")):
        value = {}
        for c in ("C1", "C7"):
            for p in range(50):
                per_seed = []
                for s in (0, 1, 2):
                    hits = [r["strict"] for r in runs[c, s] if r["problem"] == p and first <= r["round"] < n and keep(r)]
                    if hits:
                        per_seed.append(sum(hits) / len(hits))
                value[c, p] = sum(per_seed) / len(per_seed)
        expected = sum(value["C7", p] - value["C1", p] for p in range(50)) / 50
        assert abs(h[name]["difference"] - expected) < 1e-12 and h[name]["problems"] == 50, (name, n)
        assert h[name]["ci95"][0] < expected < h[name]["ci95"][1]
    explored = [r["mode"] == "explore" for s in (0, 1, 2) for r in runs["C7", s] if first <= r["round"] < n]
    assert abs(h["explore_share_in_window"]["C7"] - sum(explored) / len(explored)) < 1e-12
    assert h["explore_share_in_window"]["C1"] == (6 / 12 if n == 25 else 12 / 25)  # even rounds
    assert h["verdict"] == "supported", h["verdict"]

# Round 12 is outside the window at 25, and rounds from 25 on are outside the horizon.
only = analyse.h4(h4_runs(lambda c, s, p, k, mode: c == "C7" and k == 12, n=25))
assert only["late"]["difference"] == 0 and only["best"]["difference"] == 1
got = analyse.h4(h4_runs(lambda c, s, p, k, mode: c == "C7" and k == 13, n=25))["late"]["difference"]
assert abs(got - 1 / 12) < 1e-12, got

# Each verdict.
null = analyse.h4(h4_runs(lambda c, s, p, k, mode: False))
assert null["verdict"] == "partly supported: part 1 not refuted; part 2 failed, its CI contains 0"
worse = analyse.h4(h4_runs(lambda c, s, p, k, mode: c == "C1" and p < 30 and k == 49))
assert worse["verdict"] == "refuted"
# Worse at the best result but better late: refuted comes first.
both = analyse.h4(h4_runs(lambda c, s, p, k, mode: (c == "C1" and k == 3) or (c == "C7" and p < 30 and k > 30)))
assert analyse.side(both["late"]["ci95"]) == "above" and both["verdict"] == "refuted"
same_best_worse_late = analyse.h4(h4_runs(lambda c, s, p, k, mode: k == 3 or (c == "C1" and k > 30)))
assert same_best_worse_late["verdict"].endswith("part 2 failed, its CI is entirely below 0")
assert analyse.h4(h4_runs(lambda c, s, p, k, mode: k == 3 or (c == "C7" and k > 30)))["verdict"] == "supported"
assert [analyse.side(x) for x in ([-.2, -.1], [-.2, 0.0], [-.2, -1e-17], [0.0, .1], [.1, .2])] == ["below", "contains 0", "contains 0", "contains 0", "above"]
# The control: C7 is better late only because it explores less. Exploit rounds alone show nothing.
schedule = analyse.h4(h4_runs(lambda c, s, p, k, mode: mode == "exploit"))
assert schedule["verdict"] == "supported" and schedule["late_exploit_only"]["difference"] == 0
# A problem without an exploit round in the window is left out.
few = h4_runs(lambda c, s, p, k, mode: False, problems=3)
for s in (0, 1, 2):
    for r in few["C7", s]:
        if r["problem"] == 1:
            r["mode"] = "explore"
assert analyse.h4(few)["late_exploit_only"]["problems"] == 2 and analyse.h4(few)["late"]["problems"] == 3

# The text.
assert "PRELIMINARY" in analyse.h4_report(analyse.h4(h4_runs(lambda *_: False, seeds=(0, 1)))) and "31%" in analyse.h4_report(null)
mixed = analyse.h4(h4_runs(lambda c, s, p, k, mode: k == 3 and chance(c, s, p) < 0.5, n=25))
low, high = mixed["best"]["ci95"]
assert analyse.side((low, high)) == "contains 0"
text = analyse.h4_report(mixed)
assert "no detectable difference" in text and f"worse by more than {-100 * low:.1f} points, or better by more than {100 * high:.1f}" in text
assert "primary horizon" in text and "31%" not in text and "PRELIMINARY" not in text

# From files, with --horizon: C7 is better only from round 25 on, so the two horizons differ.
with tempfile.TemporaryDirectory() as tmp:
    for (c, s), made in h4_runs(lambda c, s, p, k, mode: k == 3 or (c == "C7" and k >= 25), problems=6).items():
        folder = Path(tmp) / f"game24_x_{c}_even_s{s}_r50"
        folder.mkdir()
        (folder / "run.json").write_text(json.dumps({"status": "completed", "problems": "even", "rounds_requested": 50, "condition": c, "seed": s}))
        (folder / "attempts.jsonl").write_text("".join(json.dumps(
            {**r, "question": Q, "answer": A + ("(10 - 6) * 5 + 4 = 24" if r["strict"] else "4 * 6 = 24"), "judge_gave_score": [True] * 4,
             "solved_authors_strict": r["strict"], "finish": "stop", "accuracy_reward": "0", "format_reward": "0"}) + "\n" for r in made))
    got = {}
    for n, extra in ((25, ["--horizon", "25"]), (50, [])):
        sys.argv = ["analyse.py", "--results", tmp, "--out", f"{tmp}/out{n}", "--rounds", "50", *extra]
        with contextlib.redirect_stdout(io.StringIO()):
            analyse.main()
        got[n] = json.loads(Path(f"{tmp}/out{n}/metrics.json").read_text())["h4"]
        assert f"## H4: C7 against C1, {n} rounds" in Path(f"{tmp}/out{n}/summary.md").read_text()
    assert got[25]["late"]["difference"] == 0 and got[25]["verdict"].startswith("partly") and got[50]["verdict"] == "supported"
print("ok  H4: numbers, windows, every verdict, control, text, both horizons from files")
print("all passed")
