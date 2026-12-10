"""Every metric of PROTOCOL_GAME24.md, from the committed attempts.jsonl files.
    python pilot/analyse.py [--results DIR] [--out DIR] [--problems even] [--rounds N] [--horizon H]
--rounds keeps the runs of N rounds, --horizon only their first H. Primary: --rounds 50 --horizon 25; the paper's: --rounds 50.
Give each its own --out, or the second overwrites the first.
Standard library only. Writes metrics.json, summary.md and running_max.svg.
Only completed runs count. Seeds above 2 (timing) are left out.
"""
import argparse
import json
import random
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from strict_checker import evaluate, expression_of, solved  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
ORDER = ["C1", "C2", "C3", "C4", "C5", "C6", "C7", "W1", "W2", "W3", "C8"]  # C8: extension of 2026-12-10
NAMES = {"C1": "All (reference)", "C2": "Last 3", "C3": "None", "C4": "Successes only", "C5": "Rewards removed",
         "C6": "Sorted, best last", "C7": "Epsilon-greedy", "W1": "Regret", "W2": "Autonomous",
         "W3": "Autonomous, neutral", "C8": "Exact oracle"}
COMPARE = [(c, "C1") for c in ORDER[1:8]] + [("W3", "W2"), ("C8", "C1")]  # H6 is W3 against W2 only; H7 C8 against C1
RESAMPLES = 10_000
PERMUTATIONS = 100
STEP1 = re.compile(r"Step\s*1\s*:(.*?)(?:\(left|Step\s*2)", re.S)


def load(results, problems, rounds, include_timing, horizon=None):
    runs = {}
    for folder in sorted(Path(results).glob("game24_*")):
        info_path, path = folder / "run.json", folder / "attempts.jsonl"
        if not info_path.exists() or not path.exists():
            continue
        info = json.loads(info_path.read_text())
        if info["status"] != "completed" or info["problems"] != problems:
            continue
        if rounds and info["rounds_requested"] != rounds:
            continue
        if info["seed"] > 2 and not include_timing:
            continue
        key = (info["condition"], info["seed"])
        if key in runs:
            sys.exit(f"Two runs for {key}: give --rounds to choose")
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        rows = [r for r in rows if horizon is None or r["round"] < horizon]
        for r in rows:
            r["strict"] = solved(r["answer"], r["question"])
            match = STEP1.search(r["answer"])
            r["step1"] = re.sub(r"\s+", "", match[1]) if match else None
        runs[key] = rows
    return runs


def mean_se(values):
    values = [v for v in values if v is not None]
    if not values:
        return None, None
    return statistics.mean(values), (statistics.stdev(values) / len(values) ** 0.5 if len(values) > 1 else None)


def grid(rows):
    by = defaultdict(dict)
    for r in rows:
        by[r["problem"]][r["round"]] = r
    return by


def running_max(rows):
    """[round] -> share of problems solved at least once."""
    by = grid(rows)
    n = max(r["round"] for r in rows) + 1
    return [sum(any(p[k]["strict"] for k in range(r + 1)) for p in by.values()) / len(by) for r in range(n)]


def per_round(rows):
    n = max(r["round"] for r in rows) + 1
    hits = defaultdict(list)
    for r in rows:
        hits[r["round"]].append(r["strict"])
    return [statistics.mean(hits[k]) for k in range(n)]


def final_by_problem(runs, condition, seeds):
    """problem -> share of seeds in which it was solved at least once."""
    out = defaultdict(list)
    for s in seeds:
        for p, rounds in grid(runs[condition, s]).items():
            out[p].append(any(r["strict"] for r in rounds.values()))
    return {p: statistics.mean(v) for p, v in out.items()}


def bootstrap(runs, a, b):
    seeds = sorted({s for c, s in runs if c == a} & {s for c, s in runs if c == b})
    if not seeds:
        return None
    return {"against": b, "seeds": seeds, **paired(final_by_problem(runs, a, seeds), final_by_problem(runs, b, seeds))}


def paired(fa, fb):
    """problem -> value, for two conditions: the mean difference and its bootstrap CI over problems."""
    diff = [fa[p] - fb[p] for p in sorted(set(fa) & set(fb))]
    if not diff:
        return None
    rng = random.Random(0)
    means = sorted(statistics.fmean(rng.choices(diff, k=len(diff))) for _ in range(RESAMPLES))
    return {"problems": len(diff), "difference": statistics.fmean(diff),
            "ci95": [means[int(0.025 * RESAMPLES)], means[int(0.975 * RESAMPLES) - 1]]}


# ---- H4, PROTOCOL_GAME24.md, 2026-12-03 ------------------------------------------------------------

def late_by_problem(runs, condition, seeds, start, mode=None):
    """problem -> strict success over the rounds from `start` on (of one mode), mean over rounds, then over seeds.
    A seed without such a round for the problem is left out; a problem without any is missing."""
    out = defaultdict(list)
    for s in seeds:
        for p, rounds in grid(runs[condition, s]).items():
            values = [r["strict"] for k, r in rounds.items() if k >= start and mode in (None, r["mode"])]
            if values:
                out[p].append(statistics.fmean(values))
    return {p: statistics.fmean(v) for p, v in out.items()}


def side(ci):
    """Where the whole CI is. Rounded: a bound that is 0 up to floating point contains 0."""
    low, high = (round(x, 9) for x in ci)
    return "below" if high < 0 else "above" if low > 0 else "contains 0"


def h4(runs):
    seeds = sorted({s for c, s in runs if c == "C7"} & {s for c, s in runs if c == "C1"})
    if not seeds:
        return None
    n = max(r["round"] for r in runs["C7", seeds[0]]) + 1
    start = (n + 1) // 2  # 13 of 25, 25 of 50
    best = bootstrap(runs, "C7", "C1")
    late, exploit = (paired(*(late_by_problem(runs, c, seeds, start, mode) for c in ("C7", "C1"))) for mode in (None, "exploit"))
    share = {c: statistics.fmean(r["mode"] == "explore" for s in seeds for r in runs[c, s] if r["round"] >= start) for c in ("C7", "C1")}
    refuted, better_late = side(best["ci95"]) == "below", side(late["ci95"]) == "above"
    if refuted:
        verdict = "refuted"
    elif better_late:
        verdict = "supported"
    else:
        where = "is entirely below 0" if side(late["ci95"]) == "below" else "contains 0"
        verdict = f"partly supported: part 1 not refuted; part 2 failed, its CI {where}"
    return {"horizon": n, "window": [start, n - 1], "seeds": seeds, "best": best, "late": late, "late_exploit_only": exploit,
            "explore_share_in_window": share, "verdict": verdict}


def h4_report(h):
    def ci(x):
        return f"{100 * x['difference']:+.1f} ({100 * x['ci95'][0]:+.1f} to {100 * x['ci95'][1]:+.1f})"

    low, high = h["best"]["ci95"]
    where = side(h["best"]["ci95"])
    if where == "contains 0":
        reading = (f"no detectable difference, which is not equivalence. The CI rules out C7 being worse by more than "
                   f"{100 * max(-low, 0):.1f} points, or better by more than {100 * max(high, 0):.1f}")
    else:
        reading = "refuted, C7 is worse" if where == "below" else "not refuted, C7 is better"
    name = {25: "primary horizon", 50: "secondary horizon"}.get(h["horizon"], "NOT A PRE-REGISTERED HORIZON")
    first, last = h["window"]
    late = {"above": "supported", "below": "not supported, the whole CI is below 0"}.get(side(h["late"]["ci95"]), "not supported, the CI contains 0")
    exploit = h["late_exploit_only"]
    lines = ["", f"## H4: C7 against C1, {h['horizon']} rounds ({name})", "",
             f"C7 - C1 in points, 95% CI, bootstrap over problems ({RESAMPLES:,} resamples, seeds {h['seeds']} averaged per problem).", ""]
    if h["seeds"] != [0, 1, 2]:
        lines += ["**PRELIMINARY: not all of seeds 0, 1, 2.**", ""]
    lines += [f"1. Same best result, solved at least once by round {last}: {ci(h['best'])}: {reading}.",
              f"2. Higher success in later episodes, rounds {first}-{last}: {ci(h['late'])}: {late}.",
              f"3. Descriptive, not part of the verdict. The same on exploit rounds only: "
              + (f"{ci(exploit)}, {exploit['problems']} of {h['best']['problems']} problems." if exploit else "no exploit round in both conditions.")
              + f" Explore rounds in {first}-{last}: C7 {pct(h['explore_share_in_window']['C7'])}%, C1 {pct(h['explore_share_in_window']['C1'])}%.",
              f"4. **Verdict: {h['verdict']}.**"]
    if h["horizon"] == 50:
        lines += ["", "Declared caveat at 50 rounds: C7 also explores less in total (31% against C1's 50%)."]
    return "\n".join(lines) + "\n"


def imitation(attempts):
    """Ranks for one problem's attempts, in order: a list of (percentile, repeats a best one).
    When a Step1 repeats earlier attempts, the percentile rank by judge total (0 worst, 1 best, ties in
    the middle) of those attempts among all earlier ones, averaged. Only attempts with a readable Step1
    count: the others score low and can never be repeated, which alone would lift every rank.
    Regret 19-T orders attempts exactly as T, so W1 needs no separate formula.
    """
    out, past = [], []
    for step1, total in attempts:
        totals = [t for _, t in past]
        same = [t for s, t in past if s == step1]
        if same and len(set(totals)) > 1:
            out.append((statistics.fmean((sum(t < x for t in totals) + (sum(t == x for t in totals) - 1) / 2)
                                         / (len(totals) - 1) for x in same), max(totals) in same))
        past.append((step1, total))
    return out


def novelty_and_imitation(rows):
    """Novelty: share of readable Step1s not seen earlier for the problem. Imitation: see above, beside a
    baseline with the order of each problem's attempts permuted. A reward-blind policy gives the baseline,
    which is not 0.5: a Step1 that is popular anyway may also earn more.
    """
    new = readable = 0
    problems = []
    for rounds in grid(rows).values():
        seen = set()
        for k in sorted(rounds):
            step1 = rounds[k]["step1"]
            if step1 is not None:
                readable += 1
                new += step1 not in seen
                seen.add(step1)
        problems.append([(rounds[k]["step1"], float(rounds[k]["total"])) for k in sorted(rounds)
                         if rounds[k]["step1"] is not None and rounds[k]["judged"]])
    observed = [x for p in problems for x in imitation(p)]
    rng = random.Random(0)
    permuted = [x for _ in range(PERMUTATIONS) for p in problems for x in imitation(rng.sample(p, len(p)))]

    def share(values, i):
        return statistics.fmean(v[i] for v in values) if values else None

    rank, base = share(observed, 0), share(permuted, 0)
    return {"novel_step1": new / readable if readable else None, "readable_step1": readable / len(rows),
            "imitation_percentile": rank, "imitation_baseline": base,
            "imitation_excess": rank - base if observed and permuted else None,
            "imitation_repeats_best": share(observed, 1), "imitation_n": len(observed)}


def judge(rows):
    rows = [r for r in rows if r["judged"]]
    if not rows:
        return {"precision": None, "recall": None}
    said = [float(r["scores"][3]) == 10 for r in rows]
    tp = sum(s and r["strict"] for s, r in zip(said, rows))
    solved_n = sum(r["strict"] for r in rows)
    return {"precision": tp / sum(said) if sum(said) else None, "recall": tp / solved_n if solved_n else None,
            "said_10": sum(said), "solved": solved_n}


def malformed(answer):
    return bool(answer.strip()) and len(re.findall(r"Step\s*\d\s*:", answer)) < 3


def flaws(rows):
    """Rates of the declared flaws. Numbers as in journal/2026-12-02_game24_checks.md."""
    judged = [r for r in rows if r["judged"]]
    steps = [float(x) for r in judged for x in r["scores"][:3]]
    answers = [float(r["scores"][3]) for r in judged]
    gave = [g for r in judged for g in r["judge_gave_score"]]

    def rate(values):
        values = list(values)
        return sum(values) / len(values) if values else None

    def not_24(r):
        text = expression_of(r["answer"])
        try:
            return evaluate(text)[0] != 24 if text else False
        except ValueError:
            return False

    return {
        "1 judge 10, value not 24": rate(not_24(r) for r in judged if float(r["scores"][3]) == 10),
        "5 fewer than 3 steps": rate(malformed(r["answer"]) for r in rows),
        "10 step score not 0/1/3": rate(x not in (0, 1, 3) for x in steps),
        "10 answer score not 0/10": rate(x not in (0, 10) for x in answers),
        "10 no score, read as 0": rate(not g for g in gave),
        "11 empty answer": rate(not r["answer"].strip() for r in rows),
        "11 empty answer, total above 0": rate(float(r["total"]) > 0 for r in judged if not r["answer"].strip()),
        "12 authors' checker yes, strict no": rate(r["solved_authors_strict"] and not r["strict"] for r in rows),
        "12 authors' checker no, strict yes": rate(r["strict"] and not r["solved_authors_strict"] for r in rows),
        "checkers agree": rate(r["strict"] == r["solved_authors_strict"] for r in rows),
    }


def analyse(runs):
    out = {}
    for c in ORDER:
        seeds = sorted(s for k, s in runs if k == c)
        if not seeds:
            continue
        curves = [running_max(runs[c, s]) for s in seeds]
        rounds = [per_round(runs[c, s]) for s in seeds]
        pooled = [r for s in seeds for r in runs[c, s]]
        modes = {m: mean_se([statistics.fmean([r["strict"] for r in runs[c, s] if r["mode"] == m] or [0])
                             if any(r["mode"] == m for r in runs[c, s]) else None for s in seeds])
                 for m in ("explore", "exploit")}
        out[c] = {
            "seeds": seeds, "rounds": len(curves[0]), "problems": len(grid(runs[c, seeds[0]])),
            "running_max": [mean_se([x[k] for x in curves]) for k in range(len(curves[0]))],
            "per_round": [mean_se([x[k] for x in rounds]) for k in range(len(rounds[0]))],
            "success_by_mode": modes,
            "explore_share": None if c in ("W2", "W3") else statistics.fmean([r["mode"] == "explore" for r in pooled]),
            "memory_len_mean": statistics.fmean([r["memory_len"] for r in pooled]),
            "judge": judge(pooled), "flaws": flaws(pooled),
            **novelty_and_imitation_mean([novelty_and_imitation(runs[c, s]) for s in seeds]),
        }
    comparisons = {a: bootstrap(runs, a, b) for a, b in COMPARE if a in out and b in out}
    return out, comparisons


def novelty_and_imitation_mean(parts):
    keys = [k for k in parts[0] if k != "imitation_n"]
    merged = {k: mean_se([p[k] for p in parts]) for k in keys}
    merged["imitation_n"] = sum(p["imitation_n"] for p in parts)
    return merged


def pct(pair, digits=1):
    mean, se = pair if isinstance(pair, (tuple, list)) else (pair, None)
    if mean is None:
        return "–"
    return f"{100 * mean:.{digits}f}" + (f" ± {100 * se:.{digits}f}" if se is not None else "")


def report(out, comparisons):
    lines = ["# Game of 24: results", "", "Percent, mean ± SE over seeds. Generated by pilot/analyse.py.", ""]
    for c, m in out.items():
        lines.append(f"- {c} {NAMES[c]}: seeds {m['seeds']}, {m['rounds']} rounds, {m['problems']} problems")
    lines += ["", "## Outcome", "",
              "| | Condition | Solved at least once, final | Last round | Explore rounds | Exploit rounds | Explore share | Mean memory |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for c, m in out.items():
        lines.append(f"| {c} | {NAMES[c]} | {pct(m['running_max'][-1])} | {pct(m['per_round'][-1])} | "
                     f"{pct(m['success_by_mode']['explore'])} | {pct(m['success_by_mode']['exploit'])} | "
                     f"{pct(m['explore_share'])} | {m['memory_len_mean']:.1f} |")
    lines += ["", "## Paired differences at the final round", "",
              f"Points, bootstrap over problems ({RESAMPLES:,} resamples, seeds averaged). Not corrected for the number of comparisons.", "",
              "| | Against | Difference | 95% CI | Seeds | Problems |", "| --- | --- | --- | --- | --- | --- |"]
    for c, b in comparisons.items():
        if b:
            lines.append(f"| {c} | {b['against']} | {100 * b['difference']:+.1f} | "
                         f"{100 * b['ci95'][0]:+.1f} to {100 * b['ci95'][1]:+.1f} | {len(b['seeds'])} | {b['problems']} |")
    lines += ["", "## Judge, novelty, imitation", "",
              "Imitation: rank by reward of the earlier attempts whose Step1 is repeated (0 worst, 100 best), among all earlier",
              "attempts of the problem, also those a condition hides. Baseline: the same with attempt order permuted.",
              "Only the excess over the baseline speaks for imitation of good attempts.", "",
              "| | Judge precision | Judge recall | Novel Step1 | Readable Step1 | Imitation rank | Baseline | Excess | Repeats a best attempt | Repeats ranked |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for c, m in out.items():
        lines.append(f"| {c} | {pct(m['judge']['precision'])} | {pct(m['judge']['recall'])} | {pct(m['novel_step1'])} | "
                     f"{pct(m['readable_step1'])} | {pct(m['imitation_percentile'])} | {pct(m['imitation_baseline'])} | "
                     f"{pct(m['imitation_excess'])} | {pct(m['imitation_repeats_best'])} | {m['imitation_n']} |")
    names = list(next(iter(out.values()))["flaws"])
    lines += ["", "## Flaw rates", "", "| | " + " | ".join(names) + " |", "| --- |" + " --- |" * len(names)]
    for c, m in out.items():
        lines.append(f"| {c} | " + " | ".join(pct(m["flaws"][n], 2) for n in names) + " |")
    return "\n".join(lines) + "\n"


def svg(out):
    """Small multiples: each condition in blue against the reference in grey (W3 against W2)."""
    shown = [c for c in ORDER if c in out]
    cols, w, h, left, top = 5, 190, 150, 46, 78
    rows = -(-len(shown) // cols)
    width, height = left + cols * w + 10, top + rows * (h + 46) + 10
    n = max(m["rounds"] for m in out.values())
    peak = max((v + (s or 0)) for m in out.values() for v, s in m["running_max"])
    ymax = next(t for t in (0.2, 0.4, 0.6, 0.8, 1.0) if peak <= t or t == 1.0)
    blue, grey, ink, soft, line = "#257de0", "#8a8a8a", "#191919", "#666666", "#e7e7e7"
    e = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
         f'font-family="system-ui, sans-serif" font-size="11"><rect width="100%" height="100%" fill="#ffffff"/>',
         f'<text x="{left}" y="22" font-size="15" font-weight="600" fill="{ink}">Problems solved at least once, by round</text>',
         f'<text x="{left}" y="39" fill="{soft}">Mean over seeds, band ± 1 SE. Percent of problems.</text>',
         f'<line x1="{left}" y1="55" x2="{left + 18}" y2="55" stroke="{blue}" stroke-width="2"/>'
         f'<text x="{left + 24}" y="59" fill="{soft}">Condition</text>'
         f'<line x1="{left + 100}" y1="55" x2="{left + 118}" y2="55" stroke="{grey}" stroke-width="2"/>'
         f'<text x="{left + 124}" y="59" fill="{soft}">Reference: C1 (W3: W2; C1 and W2: none)</text>']
    for i, c in enumerate(shown):
        x0, y0 = left + (i % cols) * w, top + 20 + (i // cols) * (h + 46)
        plot_w, plot_h = w - 24, h - 22

        def x(k):
            return x0 + plot_w * k / max(n - 1, 1)

        def y(v):
            return y0 + plot_h * (1 - v / ymax)

        e.append(f'<text x="{x0}" y="{y0 - 7}" font-weight="600" fill="{ink}">{c} {NAMES[c]}</text>')
        for k in range(5):
            v = ymax * k / 4
            e.append(f'<line x1="{x0}" y1="{y(v):.1f}" x2="{x0 + plot_w}" y2="{y(v):.1f}" stroke="{line}"/>')
            if i % cols == 0:
                e.append(f'<text x="{x0 - 6}" y="{y(v) + 4:.1f}" text-anchor="end" fill="{soft}">{100 * v:.0f}</text>')
        for k in sorted({0, (n - 1) // 2, n - 1}):
            e.append(f'<text x="{x(k):.1f}" y="{y0 + plot_h + 15}" text-anchor="middle" fill="{soft}">{k + 1}</text>')
        reference = {"W3": "W2", "W2": None, "C1": None}.get(c, "C1")
        for name, colour in ((reference, grey), (c, blue)):
            if name not in out:
                continue
            pts = out[name]["running_max"]
            if pts[0][1] is not None:
                upper = " ".join(f"{x(k):.1f},{y(min(v + s, ymax)):.1f}" for k, (v, s) in enumerate(pts))
                lower = " ".join(f"{x(k):.1f},{y(max(v - s, 0)):.1f}" for k, (v, s) in reversed(list(enumerate(pts))))
                e.append(f'<polygon points="{upper} {lower}" fill="{colour}" fill-opacity="0.12"/>')
            e.append(f'<polyline points="{" ".join(f"{x(k):.1f},{y(v):.1f}" for k, (v, _) in enumerate(pts))}" fill="none" '
                     f'stroke="{colour}" stroke-width="2" stroke-linejoin="round"><title>{name}: {100 * pts[-1][0]:.1f}%</title></polyline>')
        v = out[c]["running_max"][-1][0]
        below = reference in out and v < out[reference]["running_max"][-1][0] and v > 0.12 * ymax
        label_y = y(v) + (18 if below else -9)
        e.append(f'<circle cx="{x(len(out[c]["running_max"]) - 1):.1f}" cy="{y(v):.1f}" r="4" fill="{blue}" stroke="#ffffff" stroke-width="2"/>'
                 f'<text x="{x0 + plot_w}" y="{label_y:.1f}" text-anchor="end" font-weight="600" fill="{ink}">{100 * v:.0f}%</text>')
    e.append(f'<text x="{left + cols * w / 2}" y="{height - 4}" text-anchor="middle" fill="{soft}">Round</text></svg>')
    return "\n".join(e)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", default=str(ROOT / "pilot" / "results"))
    parser.add_argument("--out", default=str(ROOT / "pilot" / "results" / "analysis"))
    parser.add_argument("--problems", default="even", choices=["even", "odd", "all", "tiny"])
    parser.add_argument("--rounds", type=int, default=None)
    parser.add_argument("--horizon", type=int, default=None, help="count only rounds 0 to H-1 of each run")
    parser.add_argument("--include-timing", action="store_true", help="also seeds above 2; for testing only")
    args = parser.parse_args()
    runs = load(args.results, args.problems, args.rounds, args.include_timing, args.horizon)
    if not runs:
        sys.exit("No completed runs found")
    lengths = {max(r["round"] for r in rows) + 1 for rows in runs.values()}
    if len(lengths) > 1:
        sys.exit(f"Runs with different numbers of rounds: {sorted(lengths)}. Give --rounds")
    out, comparisons = analyse(runs)
    h = h4(runs)
    text = report(out, comparisons) + (h4_report(h) if h else "")
    folder = Path(args.out)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "metrics.json").write_text(json.dumps({"conditions": out, "paired": comparisons, "h4": h}, indent=1) + "\n")
    (folder / "summary.md").write_text(text, encoding="utf-8")
    (folder / "running_max.svg").write_text(svg(out), encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
