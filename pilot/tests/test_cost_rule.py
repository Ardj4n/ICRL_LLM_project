"""The cost rule on the 3 November run and on made-up runtimes. Standard library only.
    python pilot/tests/test_cost_rule.py
"""
import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pilot"))
import cost_rule  # noqa: E402

NOVEMBER = ROOT / "pilot" / "results" / "20261103-1314_1xgeforce-rtx-3060_qwen3-8b-awq_chat_s0"


def report(path, *extra):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        cost_rule.main([str(path), *extra])
    return out.getvalue()


def stops(function, word):
    try:
        function()
    except SystemExit as exc:
        assert word in str(exc.code), exc.code
        return
    raise AssertionError("did not stop")


# 3 November, 3 rounds: the table of journal/2026-12-02_game24_checks.md, section 9, written before this script.
# Its loading line assumed 43-191 s per run; here it is measured, so loading and total differ.
policy, judge, info = cost_rule.load(NOVEMBER, 3)
model = cost_rule.fit(policy, judge)
expected = {15: ["2.3-2.7", "2.2-2.3", "2.4-3.0", "2.3-2.7", "2.3-2.7", "2.3-2.7", "4.5-5.4"],
            25: ["4.0-5.5", "3.7-3.8", "4.4-6.0", "4.0-5.5", "4.0-5.5", "4.0-5.5", "8.1-11.0"]}
for rounds, table in expected.items():
    rows = cost_rule.queue_hours(model, rounds)
    assert [f"{a:.1f}-{b:.1f}" for _, a, b in rows[:7]] == table, (rounds, rows)
    assert abs(rows[-1][2] - sum(r[2] for r in rows[:-1])) < 1e-9
text = report(NOVEMBER, "--fit-rounds", "3")
assert "NOT A DECISION" in text and "fitted on 3 rounds" in text
stops(lambda: report(NOVEMBER), "rounds [3, 4]")


def made_up(folder, base, per_m, judge_s, n=5, count=50, model="/tmp/game24-models/qwen3-8b", seed=0, skipped=False, **more):
    rows, t = [], 100.0
    for r in range(n):
        for phase, seconds in (("policy", base + per_m * r), ("judge", judge_s)):
            t += seconds
            rows.append({"round": r, "phase": phase, "elapsed_s": t, "seconds": seconds, "gap_before_s": 0.0 if rows else None,
                         "n_prompts": count * (1 if phase == "policy" else 4), "prompt_tokens_sum": 1000 * (base + per_m * r),  # both estimates agree
                         "kv_cache_peak": 0.5, "preemptions": 0, **({"skipped": True} if skipped and phase == "judge" else {})})
    folder = Path(folder)
    (folder / "rounds.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows) + '{"round": 5, "pha')
    (folder / "run.json").write_text(json.dumps({"run_id": "x", "model": model, "condition": "C1", "problems": "even",
                                                 "seed": seed, "dry_run": False} | more))
    return folder


with tempfile.TemporaryDirectory() as tmp:
    # An exact line: C1's 25 rounds can be added up by hand. 10 + 2r policy, 60 judge.
    folder = made_up(tmp, 10, 2, 60)
    m = cost_rule.fit(*cost_rule.load(folder, 5)[:2])
    assert abs(cost_rule.condition_hours(m, "C1", 25)[1] - (25 * 70 + 2 * 300) / 3600) < 1e-9
    assert abs(cost_rule.condition_hours(m, "C3", 25)[1] - 25 * 10 / 3600) < 1e-9
    assert abs(cost_rule.condition_hours(m, "C2", 25)[1] - (25 * 70 + 2 * (0 + 1 + 2 + 3 * 22)) / 3600) < 1e-9
    assert abs(cost_rule.condition_hours(m, "C5", 25)[1] - (25 * 10 + 2 * 300) / 3600) < 1e-9
    assert abs(m["load"] - 100) < 1e-9
    assert abs(cost_rule.condition_hours(m, "C1", 50)[1] - (50 * 70 + 2 * 1225) / 3600) < 1e-9
    low, high = cost_rule.experiment_hours(m, "h1-memory", 50)
    c2, c3 = (50 * 70 + 2 * (0 + 1 + 2 + 3 * 47)) / 3600, 50 * 10 / 3600
    assert abs(high - 3 * (c2 + c3) - 6 * 100 / 3600) < 1e-9 and low <= high
    # 100 problems cost half as much per 50.
    half = cost_rule.fit(*cost_rule.load(made_up(tmp, 10, 2, 60, count=100), 5)[:2])
    assert abs(cost_rule.condition_hours(half, "C1", 25)[1] * 2 - cost_rule.condition_hours(m, "C1", 25)[1]) < 1e-9

    fast = report(made_up(tmp, 10, 2, 60))
    assert "-> Qwen3-8B (bf16)" in fast and "-> R = 25" in fast and "NOT A DECISION" not in fast, fast
    slow = report(made_up(tmp, 60, 15, 300))
    assert "-> Qwen3-8B-AWQ" in slow and "R rule: open" in slow and "R = 25\n" not in slow.split("R rule")[1], slow
    awq = dict(model="/home/renku/work/hf/models/qwen3-8b-awq", seed=99)
    assert "R rule (AWQ timing run)" in report(made_up(tmp, 10, 2, 60, **awq)) and "-> R = 25" in report(made_up(tmp, 10, 2, 60, **awq))
    assert "-> R = 15" in report(made_up(tmp, 60, 15, 300, **awq))
    # Any other run is refused as a decision.
    for wrong in (dict(seed=1), dict(condition="C6"), dict(problems="all"), dict(dry_run=True)):
        assert "NOT A DECISION" in report(made_up(tmp, 10, 2, 60, **wrong)), wrong
    stops(lambda: report(made_up(tmp, 10, 2, 60, n=4)), "rounds [4]")
    stops(lambda: report(made_up(tmp, 10, 2, 60, skipped=True)), "skipped")
    # Exactly at the limit counts as fitting.
    assert "(bf16)" in cost_rule.decide(72.0, False)[0] and "AWQ" in cost_rule.decide(72.01, False)[0]
# The bf16 job run: the default, the rule's decision, and one job's hours.
out = io.StringIO()
with contextlib.redirect_stdout(out):
    cost_rule.main([])
    cost_rule.main(["--experiment", "h4-epsilon"])
out = out.getvalue()
assert "-> Qwen3-8B (bf16)" in out and "NOT A DECISION" not in out and "fitted on rounds 0-24" in out
assert all(f"| {name} |" in out for name in cost_rule.EXPERIMENTS) and "h at 25 rounds" in out and "h at 50 rounds" in out
print(out)
print("all passed")
