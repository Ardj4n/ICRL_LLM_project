"""Fake-backend tests of every condition. No GPU.
    pilot/runs/_deps/venv/bin/python pilot/tests/test_conditions.py [PYTHON]
Writes each condition's round-2 prompt (problem 900) to pilot/results/prompt_examples/.
The fake answers and scores are the same for every condition, so prompts can be compared.
"""
import json
import os
import random
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pilot"))
import conditions  # noqa: E402
import oracle  # noqa: E402
import patches  # noqa: E402

RUNS = ROOT / "pilot" / "runs"
EXAMPLES = ROOT / "pilot" / "results" / "prompt_examples"
NAMES = sorted(patches.CONDITIONS)
REWARD_TAG = re.compile(r"<Reward: (-?[\d.]+)>")
TOTAL_TAG = re.compile(r"\*\*Reward\*\*: (-?[\d.]+)\. \n")
MEMORY_START = "</attempt><attempt>\n**Prompt**: Input:"  # the demos end without a newline


def run(condition, rounds, problems="tiny", run_id=None, by_round=True, seed=0):
    run_id = run_id or f"TC_{condition}_{rounds}_{problems}"
    shutil.rmtree(RUNS / run_id, ignore_errors=True)
    return resume(condition, rounds, problems, run_id, by_round, seed)


def resume(condition, rounds, problems, run_id, by_round=True, seed=0):
    env = {**os.environ, "FAKE_BY_ROUND": "1" if by_round else "0", "PYTHONDONTWRITEBYTECODE": "1"}
    subprocess.run([sys.executable, str(ROOT / "pilot" / "run_game24_pilot.py"), "--dry-run", "--run-id", run_id,
                    "--condition", condition, "--seed", str(seed), "--rounds", str(rounds), "--problems", problems],
                   check=True, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return RUNS / run_id


def prompts(folder):
    """prompts[problem position][round], as sent by the authors' code."""
    return [[entry["prompt"] for entry in problem] for problem in json.loads((folder / "output_list.json").read_text())]


def rows(folder):
    return [json.loads(line) for line in (folder / "results" / "attempts.jsonl").read_text().splitlines()]


def split(prompt):
    """demos, memory, rest (instructions on)."""
    at = prompt.index("<instructions>\n")
    body = prompt[:at]
    cut = body.find(MEMORY_START)
    return (body, "", prompt[at:]) if cut < 0 else (body[:cut + len("</attempt>")], body[cut + len("</attempt>"):], prompt[at:])


def original_prompts(rounds):
    """Prompts of the authors' file with no patch at all, on the same fake answers (100 problems)."""
    code = f"""
import os, sys, json, types
sys.path.insert(0, {str(ROOT / 'pilot')!r})
import fake_backend; fake_backend.install()
os.chdir({str(ROOT / 'authors/experiments/game24')!r})
ns = types.ModuleType('original'); src = open('game24_icrl.py', encoding='utf-8').read()
got = {{}}
import builtins
def no_write(f, mode='r', *a, **k):
    return open(os.devnull, mode) if any(c in mode for c in 'wax+') else open(f, mode, *a, **k)
ns.__dict__['open'] = no_write
exec(compile(src, 'game24_icrl.py', 'exec'), ns.__dict__)
ns.os = types.SimpleNamespace(makedirs=lambda *_, **__: None)
ns.json = types.SimpleNamespace(dump=lambda out, f: got.update(out=out))
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
    ns.evaluate_checkpoint(n={rounds})
print(json.dumps([[e['prompt'] for e in p] for p in got['out']]))
"""
    env = {**os.environ, "FAKE_BY_ROUND": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-1500:]
    return json.loads(done.stdout.splitlines()[-1])


def main():
    EXAMPLES.mkdir(parents=True, exist_ok=True)
    small = {c: run(c, 3) for c in NAMES}
    P = {c: prompts(f) for c, f in small.items()}
    for c in NAMES:
        (EXAMPLES / f"{c}.txt").write_text(P[c][0][2], encoding="utf-8")
    flat = {c: [p for problem in P[c] for p in problem] for c in NAMES}

    # C1 is the authors' code: byte-identical prompts to the unpatched file.
    full = prompts(run("C1", 4, "all"))
    assert full == original_prompts(4)
    print("ok  C1 prompts are byte-identical to the unpatched authors' code (100 problems, 4 rounds)")

    for a, b in zip(flat["C1"], flat["C3"]):
        assert split(a)[0] + split(a)[2] == b and split(b)[1] == ""
    assert any(split(a)[1] for a in flat["C1"])
    print("ok  C3 is C1 without the memory block")

    for a, b in zip(flat["C1"], flat["C5"]):
        stripped = TOTAL_TAG.sub("\n", re.sub(r"<Reward: -?[\d.]+> ", "", conditions.DEMO_REWARD.sub("", split(a)[0] + split(a)[1])))
        assert stripped + split(a)[2] == b, (stripped[-300:], b[-900:])
        assert not re.search(r"Reward\W*\s*-?\d", split(b)[0] + split(b)[1]) and "Reward" not in split(b)[0] + split(b)[1]
    print("ok  C5 is C1 without any reward value, demos included")

    checked = odd = 0
    for a, b in zip(flat["C1"], flat["W1"]):
        (d1, m1, r1), (d2, m2, r2) = split(a), split(b)
        assert "reward" not in (d2 + m2 + r2).lower(), "W1 still says reward"
        assert d2 == d1.replace("**Reward**: 0", "**Regret**: 19")
        for tag, best, mark in ((r"<Reward: (-?[\d.]+)>", 3, "<Regret: {}>"), (r"\*\*Reward\*\*: (-?[\d.]+)\. ", 19, "**Regret**: {}. ")):
            before = [float(x) for x in re.findall(tag, m1)]
            after = [float(x) for x in re.findall(tag.replace("Reward", "Regret"), m2)]
            assert after == [best - x for x in before]
            checked += len(before)
            odd += sum(x not in (0, 1, 3) for x in before) if best == 3 else 0
        expected = re.sub(r"<Reward: (-?[\d.]+)>", lambda m: f"<Regret: {3 - float(m[1]):.2f}>", m1)
        expected = re.sub(r"\*\*Reward\*\*: (-?[\d.]+)\. ", lambda m: f"**Regret**: {19 - float(m[1]):.2f}. ", expected)
        assert m2 == expected
        assert r2 == (r1.replace("the Reward for each step of the Response, and a total Return", "the Regret for each step of the Response, and a total Regret")
                      .replace("the Rewards for each step", "the Regrets for each step").replace("achieve higher rewards", "achieve lower regret"))
    assert checked and odd
    print(f"ok  W1 transforms every value ({checked} checked, {odd} out of range); nothing else changes")

    def masked(prompt):
        return TOTAL_TAG.sub("**Reward**: T. \n", REWARD_TAG.sub("<Reward: x>", prompt))
    assert (EXAMPLES / "C8.txt").read_text(encoding="utf-8") != (EXAMPLES / "C1.txt").read_text(encoding="utf-8")
    assert masked(P["C8"][0][2]) == masked(P["C1"][0][2])
    differ = 0
    for a, b in zip(flat["C1"], flat["C8"]):
        assert masked(a) == masked(b)
        differ += a != b
    c8 = rows(small["C8"])
    for r in c8:
        assert [float(x) for x in r["scores"]] == oracle.scores(r["answer"], r["question"]), r
        assert float(r["total"]) == sum(oracle.scores(r["answer"], r["question"]))
        assert r["judged"] is False and r["oracle"] is True
        assert set(r) - set(rows(small["C1"])[0]) == {"oracle"}
    shown = [float(x) for p in flat["C8"] for x in REWARD_TAG.findall(split(p)[1])]
    assert shown and set(shown) <= {0.0, 3.0, 10.0} and 1.0 not in shown
    judge_rows = [json.loads(line) for line in (small["C8"] / "results" / "rounds.jsonl").read_text().splitlines()
                  if json.loads(line)["phase"] == "judge"]
    assert len(judge_rows) == 3 and all(j["oracle"] and j["skipped"] for j in judge_rows)
    print(f"ok  C8 differs from C1 in the reward values only ({differ} of {len(flat['C1'])} prompts differ), "
          f"its scores are the oracle's, records judged false and oracle true")

    for a, b in zip(flat["W2"], flat["W3"]):
        assert not re.search(r"(?i)explor|exploit", b)
        assert b == a.replace("exploration or exploitation", "Option A or Option B").replace("For exploration,", "For Option A,").replace("For exploitation,", "For Option B,")
        assert len(re.findall(r"(?i)explor\w*|exploit\w*", a)) == 4
    print("ok  W3 is W2 with the four words renamed; no explore/exploit word is left")
    assert all(split(a)[:2] == split(b)[:2] for a, b in zip(flat["C1"], flat["W2"]))
    print("ok  W2 differs from C1 in the instruction only")

    # Longer runs, where the memory conditions differ.
    long = {c: run(c, 8, "tiny") for c in ("C1", "C2", "C4", "C6", "C7")}
    L = {c: prompts(f) for c, f in long.items()}
    records = {c: {(r["problem"], r["round"]): r for r in rows(f)} for c, f in long.items()}
    totals = lambda p: [float(x) for x in TOTAL_TAG.findall(split(p)[1])]  # noqa: E731
    for i, problem in enumerate((900, 901, 902)):
        for r in range(8):
            past = [records["C1"][problem, k] for k in range(r)]
            c1 = [float(x["total"]) for x in past]
            assert totals(L["C1"][i][r]) == c1
            assert totals(L["C2"][i][r]) == c1[-3:]
            past4 = [records["C4"][problem, k] for k in range(r)]
            kept = [float(x["total"]) for x in past4 if float(x["scores"][3]) == 10]
            assert totals(L["C4"][i][r]) == kept and records["C4"][problem, r]["memory_len"] == len(kept)
            past6 = [records["C6"][problem, k] for k in range(r)]
            order = sorted(range(r), key=lambda k: (float(past6[k]["total"]), k))
            assert totals(L["C6"][i][r]) == [float(past6[k]["total"]) for k in order]
            shown = []
            for block in split(L["C6"][i][r])[1].split("<attempt>\n")[1:]:
                expression = re.search(r"\*\*Answer\*\*(.*?)\*\*Reward\*\*", block, re.S)
                steps = re.sub(r" ?<Reward: [^>]*>", "", block.split("Step1")[1].split("**Answer**")[0]) if "Step1" in block else ""
                shown.append((steps.strip(), expression[1].strip() if expression else ""))
            wanted = [past6[k]["answer"] for k in order]
            assert shown == [(t.split("Step1")[1].split("**Answer**")[0].strip(), t.split("**Answer**")[1].strip()) if t.strip() else ("", "")
                             for t in wanted], (shown, wanted)
    assert any(records["C4"][k]["memory_len"] not in (0, k[1]) for k in records["C4"])
    tie_seen = any(len(set(totals(L["C6"][i][7]))) < 7 for i in range(3))
    print(f"ok  C2 last 3, C4 judged successes, C6 sorted with ties chronological (ties present: {tie_seen})")

    again = {(r["problem"], r["round"]): r["mode"] for r in rows(run("C7", 8, "tiny", run_id="TC_again"))}
    modes = {k: r["mode"] for k, r in records["C7"].items()}
    assert again == modes and all(modes[p, 0] == "explore" for p in (900, 901, 902))
    for (p, r), mode in modes.items():
        draw = random.Random(f"0-{r}-{p}").random()
        expected = "explore" if r == 0 or draw < max(0.1, 1 - r / 8) else "exploit"
        assert mode == expected
        text = L["C7"][p - 900][r]
        assert ("completely different" in split(text)[2]) == (mode == "explore")
    print("ok  C7 draws reproduce, and match the instruction sent")
    for rounds in (15, 25):
        h = conditions.Hooks("C7", 0, rounds)
        share = sum(h.explore_probability(m) for m in range(rounds)) / rounds
        print(f"    C7 expected explore share, R={rounds}: {share:.1%}; C1: {-(-rounds // 2) / rounds:.1%}")

    for c in NAMES:
        folder = run(c, 6, "tiny", run_id=f"TC_res_{c}", by_round=False)
        reference = rows(folder)
        path = folder / "results" / "attempts.jsonl"
        path.write_text("".join(line + "\n" for line in path.read_text().splitlines()[:10]))  # 3 rounds and a torn one
        info = folder / "results" / "run.json"
        info.write_text(info.read_text().replace('"completed"', '"running"', 1))
        resume(c, 6, "tiny", f"TC_res_{c}", by_round=False)
        assert rows(folder) == reference, c
        assert json.loads(info.read_text())["resumed"] == ["resumed at round 3"]
        assert all(r["judged"] == (c not in patches.NO_JUDGE | patches.ORACLE) for r in reference)
    print(f"ok  resume reproduces the records exactly: {', '.join(NAMES)}")
    for folder in RUNS.glob("TC_*"):
        shutil.rmtree(folder)
    print("all passed")


if __name__ == "__main__":
    main()
