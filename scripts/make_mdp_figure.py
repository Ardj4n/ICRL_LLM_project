"""The Game-of-24 MDP figure (backward induction vs the LLM self-judge), every number computed here.

    python scripts/make_mdp_figure.py [--csv PATH] [--no-pdf]

Writes docs/figures/game24_mdp_values.json (every value, with its source), docs/figures/game24_mdp.tex (the
draft's layout, docs/figures/game24_mdp_draft.tex, filled from the JSON) and, with pdflatex, game24_mdp.pdf.
Prints every value that differs from the draft.

Sources, all in this repository or its results branches (git fetch origin first):
- V*: oracle.reachable, the function pilot/oracle.py uses (it is judge_quality.reachable), on Fraction states as
  oracle.check builds them.
- Moves of a state: the actions reachable() enumerates: unordered pairs of positions x the results
  a+b, a-b, b-a, a*b, a/b, b/a, equal results of one pair merged, division by 0 dropped.
- States: every distinct multiset of numbers reachable from the start set(s) by moves, the start and the
  1-number end states included; shared states counted once.
- 24.csv: the tree-of-thought-llm data file at the commit pilot/setup_renku.sh pins (cloned there if missing).
- Example: C1 seed 0, problem 902, from results/<run>/attempts.jsonl.
- Judge numbers: docs/oracle_vs_judge.json (pilot/oracle_vs_judge.py) and rounds.jsonl / attempts.jsonl of the
  judged C1 runs (seeds 0-2, 50 rounds).
"""
import argparse
import csv
import hashlib
import json
import re
import subprocess
import sys
import time
from fractions import Fraction
from itertools import combinations, combinations_with_replacement
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pilot"))
import oracle  # noqa: E402
from strict_checker import expression_of  # noqa: E402

FIG = ROOT / "docs" / "figures"
TOT = ROOT / "pilot" / "runs" / "_deps" / "tree-of-thought-llm"
TOT_URL = "https://github.com/princeton-nlp/tree-of-thought-llm"
TOT_COMMIT = re.search(r"TOT_COMMIT=(\w+)", (ROOT / "pilot" / "setup_renku.sh").read_text())[1]
C1_RUNS = [f"game24_qwen3-8b-bf16_C1_even_s{s}_r50" for s in (0, 1, 2)]
EXAMPLE_RUN, PROBLEM, R_RED, R_GREEN = C1_RUNS[0], 902, 0, 3
BATCH_A = range(900, 1000, 2)          # PROTOCOL_GAME24.md: 0-based rows of 24.csv
# The tree's other branches (layout choices, as in the draft): (state, x, op, y) -> the child shown
SIDE_MOVES = [("2 5 8 11", 2, "+", 5), ("4 5 11", 4, "+", 5), ("4 6", 4, "+", 6)]
EXPECTED_NODES = {"start": "2 5 8 11", "a1": "4 5 11", "a2": "2 3 5", "a3": "7 8 11",
                  "b1": "4 6", "b2": "9 11", "c1": "24", "c2": "10"}

# What the draft says, to list the differences (docs/figures/game24_mdp_draft.tex)
DRAFT = {
    "V*": {"2 5 8 11": 1, "4 5 11": 1, "2 3 5": 0, "7 8 11": 0, "4 6": 1, "9 11": 0, "24": 1, "10": 0},
    "more moves": {"2 5 8 11": 33, "4 5 11": 16, "4 6": 4},
    "max moves per state": 36,
    "red first step": "11 - 8 = 3",
    "green answer": "(8 / 2) * (11 - 5) = 24",
    "green steps": ["8 / 2 = 4", "11 - 5 = 6", "4 * 6 = 24"],
    "states, one problem": 378, "states, batch A": 19034, "states, all 1-13": 116876,
    "starting sets": 1820, "solvable starting sets": 1362, "24.csv rows": 1362,
    "judge max tokens": 1024,
    "judge cut, overall": "about 1 in 10",
    "judge cut, step 1": "1 in 4",
    "step agreement": "86-97%",
    "judge seconds per round": "about 45",
    "judge calls per round": 200,
    "oracle time": "milliseconds on a CPU",
}


def git(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, check=True, encoding="utf-8").stdout


def run_file(run, name):
    return git("show", f"origin/results/{run}:pilot/results/{run}/{name}")


def jsonl(text):
    rows = []
    for line in text.splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return rows


# ---------------------------------------------------------------- the MDP
def state(text):
    return tuple(sorted(Fraction(int(n)) for n in text.split()))


def show(s):
    return " ".join(str(x) for x in s)


def V(s):
    return int(oracle.reachable(tuple(sorted(s))))


def moves(s):
    """[(i, j, result)]: as reachable() enumerates them (pairs of positions, results of one pair as a set)."""
    out = []
    for i, j in combinations(range(len(s)), 2):
        a, b = s[i], s[j]
        results = {a + b, a - b, b - a, a * b}
        if b:
            results.add(a / b)
        if a:
            results.add(b / a)
        out += [(i, j, r) for r in sorted(results)]
    return out


def successors(s):
    return [tuple(sorted([s[k] for k in range(len(s)) if k not in (i, j)] + [r])) for i, j, r in moves(s)]


def closure(starts):
    seen, todo = set(), list(starts)
    while todo:
        s = todo.pop()
        if s not in seen:
            seen.add(s)
            if len(s) > 1:
                todo += successors(s)
    return seen


def apply(s, x, op, y):
    """The child of s after x op y, exactly as the oracle would accept the step."""
    exact = oracle.OPS[op](Fraction(x), Fraction(y))
    left = list(s)
    left.remove(Fraction(x))
    left.remove(Fraction(y))
    return tuple(sorted(left + [exact])), exact


def step_parts(equation):
    m = oracle.EQUATION.fullmatch(equation)
    return m[1].strip(), m[2], m[3].strip(), m[4].strip()


# ---------------------------------------------------------------- inputs
def data_csv(path):
    if path is None:
        path = TOT / "src" / "tot" / "data" / "24" / "24.csv"
        if not path.exists():
            subprocess.run(["git", "clone", "-q", TOT_URL, str(TOT)], check=True)
        subprocess.run(["git", "-C", str(TOT), "checkout", "-q", TOT_COMMIT], check=True)
    raw = Path(path).read_bytes()
    rows = list(csv.DictReader(raw.decode().splitlines()))
    return rows, hashlib.sha256(raw).hexdigest()


def judge_numbers():
    ovj = json.loads((ROOT / "docs" / "oracle_vs_judge.json").read_text())
    c1 = ovj["conditions"]["C1"]
    assert sorted(c1["seeds"]) == [0, 1, 2] and all(r in ovj["runs"] for r in C1_RUNS)
    judge_rows, no_score_1, judged = [], 0, 0
    per_run = {}
    for run in C1_RUNS:
        rows = [r for r in jsonl(run_file(run, "rounds.jsonl")) if r["phase"] == "judge" and not r.get("skipped")]
        assert sorted(r["round"] for r in rows) == list(range(50)), run   # one judge row per round
        judge_rows += rows
        per_run[run] = {"judge_seconds_mean": sum(r["seconds"] for r in rows) / len(rows),
                        "judge_cut": sum(r["finish_length"] for r in rows) / sum(r["n_prompts"] for r in rows)}
        for a in jsonl(run_file(run, "attempts.jsonl")):
            if a["judged"]:
                judged += 1
                no_score_1 += not a["judge_gave_score"][0]
    replies = sum(r["n_prompts"] for r in judge_rows)
    cut = sum(r["finish_length"] for r in judge_rows)
    assert (replies, cut) == (c1["counts"]["judge_replies"], c1["counts"]["judge_cut"])
    assert no_score_1 == c1["counts"]["missing"]["1"]
    max_tokens = {r["max_tokens"] for r in judge_rows}
    assert len(max_tokens) == 1
    judged_conditions = {k: v["summary"]["step_agreement"] for k, v in ovj["conditions"].items()
                         if v["judged"] and v["summary"]["step_agreement"]["pooled"] is not None and "(" not in k}
    per_step = [v[s] for v in judged_conditions.values() for s in ("1", "2", "3")]
    pooled = [v["pooled"] for v in judged_conditions.values()]
    no_score_all = sum(c1["counts"]["missing"].values())
    return {
        "runs": C1_RUNS,
        "judge_max_tokens": max_tokens.pop(),
        "judge_replies": replies,
        "judge_cut": {"n": cut, "share": cut / replies,
                      "source": "rounds.jsonl, judge rows: sum finish_length / sum n_prompts, C1 runs"},
        "no_score": {"overall": no_score_all / replies, "step1": no_score_1 / judged, "step1_n": no_score_1,
                     "attempts": judged,
                     "source": "attempts.jsonl judge_gave_score (no '**Answer**: <integer>', counted as 0 by the "
                               "authors' parser); equals docs/oracle_vs_judge.json C1 counts.missing"},
        "judge_cut_step1": None,
        "judge_cut_step1_note": "not recorded: rounds.jsonl has the cut count per round, not per reply; the "
                                "figure shows the step-1 share of replies with no score, which is the cut "
                                f"replies and the few that finished without a score ({cut} cut, "
                                f"{no_score_all} without a score, all positions)",
        "agreement_C1": c1["summary"]["step_agreement"],
        "agreement_source": "docs/oracle_vs_judge.json, C1 (seeds 0-2, r50): judge score > 0 against 24 "
                            "reachable from the step's '(left: ...)' numbers (judge_quality.reachable); "
                            "attempts with three readable steps",
        "agreement_conditions": sorted(judged_conditions),
        "agreement_range_per_step": [min(per_step), max(per_step)],
        "agreement_range_pooled": [min(pooled), max(pooled)],
        "judge_seconds_per_round": sum(r["seconds"] for r in judge_rows) / len(judge_rows),
        "judge_calls_per_round": replies / len(judge_rows),
        "judge_seconds_source": "rounds.jsonl, judge rows: mean 'seconds' (wall time of the judge's generate "
                                "call, one per round), C1 runs, 150 rounds",
        "per_run": per_run,
    }


def oracle_time():
    """Wall time of oracle.scores on all of C1 seed 0's attempts, empty cache, this machine's CPU."""
    rows = jsonl(run_file(EXAMPLE_RUN, "attempts.jsonl"))
    oracle.reachable.cache_clear()
    begin = time.perf_counter()
    for a in rows:
        oracle.scores(a["answer"], a["question"])
    seconds = time.perf_counter() - begin
    rounds = len({a["round"] for a in rows})
    return {"attempts": len(rows), "rounds": rounds, "seconds": seconds, "ms_per_round": 1000 * seconds / rounds,
            "source": f"{EXAMPLE_RUN}, oracle.scores on every attempt, cache cleared first, measured here"}


# ---------------------------------------------------------------- values
def compute(csv_path):
    rows, csv_sha = data_csv(csv_path)
    v = {"sources": {"V": "pilot/oracle.py: oracle.reachable (= pilot/judge_quality.py reachable), Fraction states",
                     "24.csv": {"repo": TOT_URL, "commit": TOT_COMMIT, "path": "src/tot/data/24/24.csv",
                                "sha256": csv_sha},
                     "repo_commit": git("rev-parse", "HEAD").strip()}}

    # the real example
    attempts = [a for a in jsonl(run_file(EXAMPLE_RUN, "attempts.jsonl")) if a["problem"] == PROBLEM]
    by_round = {a["round"]: a for a in attempts}
    red, green = by_round[R_RED], by_round[R_GREEN]
    start = state(green["question"])
    red_steps, green_steps = oracle.steps_of(red["answer"]), oracle.steps_of(green["answer"])
    v["example"] = {
        "run": EXAMPLE_RUN, "problem": PROBLEM, "question": green["question"],
        "red": {"round": R_RED, "mode": red["mode"], "answer": red["answer"],
                "first_step": " ".join(step_parts(red_steps[1][0])[:3]) + " = " + step_parts(red_steps[1][0])[3],
                "judge_scores": red["scores"], "judge_gave_score": red["judge_gave_score"],
                "judge_step1": float(red["scores"][0]), "judge_step1_given": red["judge_gave_score"][0],
                "oracle": oracle.check(red["answer"], red["question"])},
        "green": {"round": R_GREEN, "mode": green["mode"], "answer": green["answer"],
                  "expression": expression_of(green["answer"]) + " = " + green["answer"].rsplit("=", 1)[1].strip(),
                  "steps": [" ".join(step_parts(green_steps[k][0])[:3]) + " = " + step_parts(green_steps[k][0])[3]
                            for k in (1, 2, 3)],
                  "judge_scores": green["scores"], "solved_authors_strict": green["solved_authors_strict"],
                  "oracle": oracle.check(green["answer"], green["question"])}}

    # the tree: the green path and the red step from the data, the other branches as listed
    nodes, edges = {"start": start}, []
    s = start
    for k, name in zip((1, 2, 3), ("a1", "b1", "c1")):
        x, op, y, _ = step_parts(green_steps[k][0])
        child, r = apply(s, Fraction(x), op, Fraction(y))
        nodes[name] = child
        edges.append({"from": show(s), "to": show(child), "move": f"{x} {op} {y} = {r}", "kind": "green"})
        s = child
    x, op, y, _ = step_parts(red_steps[1][0])
    nodes["a2"], r = apply(start, Fraction(x), op, Fraction(y))
    edges.append({"from": show(start), "to": show(nodes["a2"]), "move": f"{x} {op} {y} = {r}", "kind": "red"})
    for name, (parent, x, op, y) in zip(("a3", "b2", "c2"), SIDE_MOVES):
        nodes[name], r = apply(state(parent), Fraction(x), op, Fraction(y))
        edges.append({"from": parent, "to": show(nodes[name]), "move": f"{x} {op} {y} = {r}", "kind": "other"})
    shown = {}
    for e in edges:
        shown[e["from"]] = shown.get(e["from"], 0) + 1
    v["tree"] = {"nodes": {k: {"state": show(n), "V*": V(n)} for k, n in nodes.items()}, "edges": edges,
                 "matches_listed_nodes": {k: show(n) for k, n in nodes.items()} == EXPECTED_NODES}
    v["moves"] = {
        "definition": "as oracle.reachable enumerates them: unordered pairs of positions x the 6 results "
                      "a+b, a-b, b-a, a*b, a/b, b/a; equal results of one pair merged (a set), division by 0 "
                      "dropped. The oracle's check accepts the same steps written 'x op y = z' for any order "
                      "of the pair.",
        "per_state": {show(st): {"moves": len(moves(st)), "distinct_successors": len(set(successors(st))),
                                 "shown": shown[show(st)], "more": len(moves(st)) - shown[show(st)]}
                      for st in (nodes["start"], nodes["a1"], nodes["b1"])}}

    # state counts
    all_starts = [tuple(map(Fraction, c)) for c in combinations_with_replacement(range(1, 14), 4)]
    solvable = {s for s in all_starts if V(s)}
    puzzles = [state(r["Puzzles"]) for r in rows]
    batch = [puzzles[i] for i in BATCH_A]
    seen_batch = {a["question"] for run in C1_RUNS for a in jsonl(run_file(run, "attempts.jsonl"))}
    assert {show(s) for s in batch} == {show(state(q)) for q in seen_batch}, "batch A is not the runs' problems"
    one = closure([start])
    v["states"] = {
        "definition": "distinct multisets reachable by moves from the start set(s), start and 1-number states "
                      "included; a state shared by several problems counted once",
        "one_problem": {"start": show(start), "states": len(one),
                        "by_size": {n: sum(len(s) == n for s in one) for n in (4, 3, 2, 1)}},
        "batch_A": {"problems": len(batch), "rows": "900, 902, ..., 998", "states": len(closure(batch))},
        "all_1_13": {"starting_sets": len(all_starts), "states": len(closure(all_starts)),
                     "solvable": len(solvable),
                     "max_moves": max(len(moves(s)) for s in all_starts)},
        "csv": {"rows": len(rows), "distinct_sets": len(set(puzzles)),
                "equals_solvable_sets": set(puzzles) == solvable,
                "solvable_not_in_csv": len(solvable - set(puzzles)),
                "csv_not_solvable": len(set(puzzles) - solvable)}}

    v["oracle_rule"] = {
        "source": "pilot/oracle.py, check() and apply_step()",
        "valid_step": "'Step k: x op y = z (left: ...)', one operation on two different numbers of the current "
                      "state, z its exact value (numbers written with a decimal point: within 0.01), and the "
                      "'left' numbers equal to the true remaining numbers",
        "step_score": "valid: 3 if 24 is still reachable (V* = 1), else 0",
        "after_invalid": "a missing or invalid step scores 0 and so does every later step",
        "answer_score": "10 if the answer is exactly 24 with the 4 inputs each used once (strict_checker.solved), "
                        "else 0",
        "scale": [oracle.STEP_SCORE, oracle.ANSWER_SCORE, 3 * oracle.STEP_SCORE + oracle.ANSWER_SCORE]}
    v["judge"] = judge_numbers()
    v["oracle_time"] = oracle_time()
    v["draft_differences"] = differences(v)
    return v


def differences(v):
    t, j, st = v["tree"], v["judge"], v["states"]
    new = {
        "V*": {n["state"]: n["V*"] for n in t["nodes"].values()},
        "more moves": {k: p["more"] for k, p in v["moves"]["per_state"].items()},
        "max moves per state": st["all_1_13"]["max_moves"],
        "red first step": v["example"]["red"]["first_step"],
        "green answer": v["example"]["green"]["expression"],
        "green steps": v["example"]["green"]["steps"],
        "states, one problem": st["one_problem"]["states"], "states, batch A": st["batch_A"]["states"],
        "states, all 1-13": st["all_1_13"]["states"], "starting sets": st["all_1_13"]["starting_sets"],
        "solvable starting sets": st["all_1_13"]["solvable"], "24.csv rows": st["csv"]["rows"],
        "judge max tokens": j["judge_max_tokens"],
        "judge cut, overall": f"{100 * j['judge_cut']['share']:.1f}%",
        "judge cut, step 1": f"not recorded; no score at step 1: {100 * j['no_score']['step1']:.1f}%",
        "step agreement": (f"C1 {', '.join(f'{100 * j['agreement_C1'][k]:.1f}' for k in '123')}% (steps 1-3), "
                           f"pooled {100 * j['agreement_C1']['pooled']:.1f}%; all judged conditions, per step "
                           f"{100 * j['agreement_range_per_step'][0]:.1f}-{100 * j['agreement_range_per_step'][1]:.1f}%"),
        "judge seconds per round": f"{j['judge_seconds_per_round']:.1f}",
        "judge calls per round": j["judge_calls_per_round"],
        "oracle time": f"{v['oracle_time']['ms_per_round']:.0f} ms per round of 50 attempts",
    }
    out = []
    for key, old in DRAFT.items():
        if isinstance(old, dict):
            for k, o in old.items():
                if new[key].get(k) != o:
                    out.append({"value": f"{key} ({k})", "draft": o, "new": new[key].get(k)})
        elif old != new[key]:
            out.append({"value": key, "draft": old, "new": new[key]})
    return out


# ---------------------------------------------------------------- TikZ
def nums(text):
    return r"\;\;".join(text.split())


def tex_move(move):
    return "$" + move.replace("*", r"\times").replace("/", r"\div") + "$"


def pct(x, d=0):
    return f"{100 * x:.{d}f}\\,\\%"


def fill(v):
    t, n, j, st, ex = v["tree"]["nodes"], v["moves"]["per_state"], v["judge"], v["states"], v["example"]
    edges = {e["to"]: e["move"] for e in v["tree"]["edges"]}
    a = j["agreement_C1"]
    red_judge = ("the judge gave no step-1 score, counted as 0" if not ex["red"]["judge_step1_given"]
                 else f"the judge's step-1 score: {ex['red']['judge_step1']:g}")
    keys = {
        **{f"{k}_nums": nums(t[k]["state"]) for k in t},
        **{f"{k}_V": str(t[k]["V*"]) for k in t},
        **{f"{k}_style": "W" if t[k]["V*"] else "L" for k in t},
        **{f"{k}_move": tex_move(edges[t[k]["state"]]) for k in t if k != "start"},
        "more_a": f"{n[t['start']['state']]['more']}", "more_b": f"{n[t['a1']['state']]['more']}",
        "more_c": f"{n[t['b1']['state']]['more']}",
        "max_moves": str(st["all_1_13"]["max_moves"]),
        "green_round": str(ex["green"]["round"]), "green_expr": tex_move(ex["green"]["expression"]),
        "red_round": str(ex["red"]["round"]), "red_step": tex_move(ex["red"]["first_step"]),
        "red_judge": red_judge, "problem": str(ex["problem"]),
        "max_tokens": f"{j['judge_max_tokens']:,}".replace(",", "{,}"),
        "cut": pct(j["judge_cut"]["share"], 1), "noscore1": pct(j["no_score"]["step1"], 1),
        "agree1": pct(a["1"]), "agree2": pct(a["2"]), "agree3": pct(a["3"]), "agreeP": pct(a["pooled"]),
        "agree_lo": f"{100 * j['agreement_range_pooled'][0]:.0f}", "agree_hi": pct(j["agreement_range_pooled"][1]),
        "n_conditions": str(len(j["agreement_conditions"])),
        "judge_s": f"{j['judge_seconds_per_round']:.0f}", "calls": f"{j['judge_calls_per_round']:.0f}",
        "oracle_ms": f"{v['oracle_time']['ms_per_round']:.0f}",
        "states_one": f"{st['one_problem']['states']:,}".replace(",", "{,}"),
        "states_A": f"{st['batch_A']['states']:,}".replace(",", "{,}"),
        "states_all": f"{st['all_1_13']['states']:,}".replace(",", "{,}"),
        "sets": f"{st['all_1_13']['starting_sets']:,}".replace(",", "{,}"),
        "solvable": f"{st['all_1_13']['solvable']:,}".replace(",", "{,}"),
        "csv_rows": f"{st['csv']['rows']:,}".replace(",", "{,}"),
        "csv_check": (r"= the rows of \texttt{24.csv}" if st["csv"]["equals_solvable_sets"]
                      else rf"; \texttt{{24.csv}} has {st['csv']['rows']} rows (differs)"),
        "scale_max": str(v["oracle_rule"]["scale"][2]),
    }
    out = TEMPLATE
    for k, val in keys.items():
        out = out.replace(f"<<{k}>>", val)
    left = re.findall(r"<<\w+>>", out)
    assert not left, left
    return out


TEMPLATE = r"""% Game of 24 as a small MDP: exact values by backward induction vs. the LLM self-judge.
% GENERATED by scripts/make_mdp_figure.py from docs/figures/game24_mdp_values.json: do not edit by hand.
% Layout from game24_mdp_draft.tex. Compile: pdflatex game24_mdp.tex
\documentclass[border=8pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage{amsmath}
\usepackage{tikz}
\usetikzlibrary{positioning,arrows.meta,calc,fit,backgrounds}

\definecolor{win}{HTML}{2E7D32}
\definecolor{winbg}{HTML}{E8F5E9}
\definecolor{lose}{HTML}{C62828}
\definecolor{losebg}{HTML}{FDECEA}
\definecolor{ink}{HTML}{222222}
\definecolor{mute}{HTML}{6B6B6B}
\definecolor{panel}{HTML}{F5F5F5}

\begin{document}
\begin{tikzpicture}[
  font=\sffamily\small, color=ink,
  state/.style={draw, rounded corners=3pt, line width=0.9pt, minimum height=8mm,
                minimum width=24mm, align=center, inner sep=3pt},
  W/.style={state, draw=win, fill=winbg},
  L/.style={state, draw=lose, fill=losebg},
  more/.style={align=center, text=mute, font=\sffamily\footnotesize\itshape},
  move/.style={-{Stealth[length=2.4mm]}, line width=0.8pt, draw=mute},
  best/.style={-{Stealth[length=2.6mm]}, line width=1.6pt, draw=win},
  red/.style={-{Stealth[length=2.6mm]}, line width=1.6pt, draw=lose},
  lab/.style={font=\sffamily\footnotesize, fill=white, inner sep=1.2pt},
  head/.style={font=\sffamily\bfseries, text=ink},
  box/.style={draw=mute!60, fill=panel, rounded corners=4pt, align=left,
              inner sep=6pt, text width=78mm, font=\sffamily\footnotesize},
]

% ---------------------------------------------------------------- levels
\node[head] at (0, 1.15) {4 numbers};
\node[head] at (5.2, 1.15) {3 numbers left};
\node[head] at (10.4, 1.15) {2 numbers left};
\node[head] at (15.6, 1.15) {1 number left};

% start
\node[<<start_style>>] (s0) at (0,-2.6) {\textbf{<<start_nums>>}\\[1pt]$V^{*}=<<start_V>>$};

% level 1
\node[<<a1_style>>] (a1) at (5.2, 0)    {\textbf{<<a1_nums>>}\\[1pt]$V^{*}=<<a1_V>>$};
\node[<<a2_style>>] (a2) at (5.2,-2.6)  {\textbf{<<a2_nums>>}\\[1pt]$V^{*}=<<a2_V>>$};
\node[<<a3_style>>] (a3) at (5.2,-5.2)  {\textbf{<<a3_nums>>}\\[1pt]$V^{*}=<<a3_V>>$};
\node[more] (a4) at (5.2,-6.05) {\dots\ <<more_a>> more moves};

\draw[best] (s0.east) to[out=40,in=180]  node[lab, pos=0.55] {<<a1_move>>} (a1.west);
\draw[red] (s0.east) -- node[lab] {<<a2_move>>} (a2.west);
\draw[move] (s0.east) to[out=-40,in=180] node[lab, pos=0.55] {<<a3_move>>} (a3.west);

% level 2
\node[<<b1_style>>] (b1) at (10.4, 0)    {\textbf{<<b1_nums>>}\\[1pt]$V^{*}=<<b1_V>>$};
\node[<<b2_style>>] (b2) at (10.4,-2.0)  {\textbf{<<b2_nums>>}\\[1pt]$V^{*}=<<b2_V>>$};
\node[more] (b3) at (10.4,-3.4) {\dots\ <<more_b>> more moves};

\draw[best] (a1.east) -- node[lab] {<<b1_move>>} (b1.west);
\draw[move] (a1.east) to[out=-30,in=180] node[lab, pos=0.55] {<<b2_move>>} (b2.west);

% level 3 (terminal)
\node[<<c1_style>>] (c1) at (15.6, 0)   {\textbf{<<c1_nums>>}\\[1pt]$V^{*}=<<c1_V>>$};
\node[<<c2_style>>] (c2) at (15.6,-2.0) {\textbf{<<c2_nums>>}\\[1pt]$V^{*}=<<c2_V>>$};
\node[more] (c3) at (15.6,-3.4) {\dots\ <<more_c>> more moves};

\draw[best] (b1.east) -- node[lab] {<<c1_move>>} (c1.west);
\draw[move] (b1.east) to[out=-30,in=180] node[lab, pos=0.55] {<<c2_move>>} (c2.west);

% backward-induction arrow
\draw[-{Stealth[length=3mm]}, line width=1.4pt, draw=win!70!black]
  (17.6,-0.2) -- (17.6,-6.7) -- (-1.6,-6.7) -- (-1.6,-3.4);
\node[font=\sffamily\footnotesize\bfseries, text=win!70!black, fill=white, inner sep=2pt]
  at (8.0,-6.7) {Backward induction: values are computed from the last step back to the start};

% formula
\node[align=left, font=\small, anchor=north west, text width=190mm] (f) at (-1.6,-7.2) {%
  $V^{*}(\{x\}) = 1$ if $x = 24$, else $0$
  \qquad
  $V^{*}(s) = \max\limits_{a}\, V^{*}\big(s'(s,a)\big)$\\[2pt]
  {\sffamily\footnotesize\color{mute}deterministic moves, $\gamma = 1$, at most <<max_moves>> moves per state:
   6 pairs $\times$ 6 results ($a{+}b,\ a{-}b,\ b{-}a,\ a{\times}b,\ a{\div}b,\ b{\div}a$), equal results of a pair merged}};

\node[align=left, font=\sffamily\footnotesize, anchor=north west, text width=190mm] (ex)
  at ($(f.south west)+(0,-0.15)$) {%
  Problem <<problem>> (C1, seed 0).
  \textcolor{win}{\textbf{Green path}}: the model's correct answer in round <<green_round>>, <<green_expr>>.
  \textcolor{lose}{\textbf{Red}}: its round-<<red_round>> first step <<red_step>> already makes 24 unreachable
  (<<red_judge>>).\\[3pt]
  \textbf{Oracle step score} (C8): a step is valid if it is one operation on two numbers still left, with the exact
  result and the true numbers left. Valid: 3 if 24 is still reachable ($V^{*}=1$), else 0 (never 1, ``likely'').
  After a missing or invalid step, every later step scores 0. \textbf{Answer}: 10 if exactly 24 with the 4 inputs,
  else 0. Total 0--<<scale_max>>.};

% ---------------------------------------------------------------- panels
\node[box, anchor=north west, text width=92mm] (judge) at ($(ex.south west)+(0,-0.3)$) {%
  {\bfseries\normalsize LLM self-judge (the paper's reward)}\\[3pt]
  $\bullet$ reasons in words, then writes its score at the end\\
  $\bullet$ budget of <<max_tokens>> tokens per reply\\
  $\bullet$ <<cut>> of replies cut at the budget, before the score $\rightarrow$ 0\\
  $\bullet$ at step 1 (3 numbers left), <<noscore1>> of replies give no score $\rightarrow$ 0\\
  $\bullet$ agrees with $V^{*}$ on <<agree1>>, <<agree2>>, <<agree3>> of steps 1, 2, 3 (C1)\\
  \phantom{$\bullet$ }pooled <<agreeP>>; <<agree_lo>>--<<agree_hi>> across the <<n_conditions>> judged conditions\\
  $\bullet$ about <<judge_s>>\,s per round on the GPU, wall time (<<calls>> calls)};

\node[box, anchor=north east, text width=86mm] (table) at ($(judge.north west)+(19.2,0)$) {%
  {\bfseries\normalsize Exact oracle (backward induction)}\\[3pt]
  $\bullet$ computes $V^{*}$ of the state: no text, nothing to cut\\
  $\bullet$ always right, always the same answer\\
  $\bullet$ about <<oracle_ms>>\,ms per round (50 attempts) on a CPU\\[3pt]
  {\bfseries Size}\quad one problem: <<states_one>> states\quad our 50: <<states_A>>\\
  every problem with numbers 1--13: \textbf{<<states_all>> states}\\
  <<sets>> starting sets, \textbf{<<solvable>> solvable} <<csv_check>>};

\end{tikzpicture}
\end{document}
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--csv", type=Path, help="24.csv (default: the pinned tree-of-thought-llm checkout)")
    parser.add_argument("--no-pdf", action="store_true")
    args = parser.parse_args()
    v = compute(args.csv)
    assert v["tree"]["matches_listed_nodes"], v["tree"]["nodes"]
    (FIG / "game24_mdp_values.json").write_text(json.dumps(v, indent=1, default=str) + "\n")
    (FIG / "game24_mdp.tex").write_text(fill(v))
    if not args.no_pdf:
        for _ in range(2):
            subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "game24_mdp.tex"],
                           cwd=FIG, check=True, capture_output=True)
        for ext in ("aux", "log"):
            (FIG / f"game24_mdp.{ext}").unlink(missing_ok=True)
    print("Differences from the draft:")
    for d in v["draft_differences"]:
        print(f"- {d['value']}: draft {d['draft']!r} -> {d['new']!r}")


if __name__ == "__main__":
    main()
