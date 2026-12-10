"""Figures and numbers for tex/, from attempts.jsonl files.

    python tex/scripts/make_figures.py RESULTS_DIR [FIGURES_DIR]

RESULTS_DIR holds one folder per run (game24_*_<COND>_even_s<SEED>_r50/ with
attempts.jsonl and run.json), e.g. the SwitchDrive copy or folders exported from the
results/<run> branches. Incomplete runs are used up to the last round they reached.
Check the SwitchDrive copy against the branches first: python pilot/jobs/check_drive.py

Writes FIGURES_DIR/<COND>_runmax.pdf, <COND>_perround.pdf (default tex/figures; the PDFs are
kept on SwitchDrive, icrl-game24/ablations/figures) and tex/stats/<COND>.tex (LaTeX macros
used by the experiment files).
Success is the strict checker of pilot/strict_checker.py (imported, not modified).
Needs matplotlib and numpy.
"""
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.dont_write_bytecode = True  # leave pilot/ untouched
HERE = Path(__file__).resolve().parent
DOCS = HERE.parent
ROOT = DOCS.parent  # tex/scripts/ -> tex/ -> repository
sys.path.insert(0, str(ROOT / "pilot"))
from strict_checker import solved  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROUNDS, PRIMARY = 50, 25
RESAMPLES = 10_000
# Comparator of each condition (PROTOCOL_GAME24.md: H6 compares W3 with W2 only).
COMPARE = {"C1": None, "C2": "C1", "C3": "C1", "C4": "C1", "C5": "C1", "C6": "C1",
           "C7": "C1", "W1": "C1", "W2": "C1", "W3": "W2", "C8": "C1"}  # C8: extension of 2026-12-10, H7
NAMES = {"C1": "All (reference)", "C2": "Last 3", "C3": "None", "C4": "Successes only",
         "C5": "Rewards removed", "C6": "Sorted, best last", "C7": "Epsilon-greedy",
         "W1": "Regret", "W2": "Autonomous", "W3": "Autonomous, neutral", "C8": "Exact oracle"}

# Chart ink: comparator recedes in neutral gray, the condition takes categorical slot 1.
BLUE, GRAY = "#257de0", "#8c8c8c"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
    "pdf.fonttype": 42,
})
RUN = re.compile(r"game24_.*_(?P<cond>[CW]\d)_even_s(?P<seed>\d+)_r50$")


def load(results):
    """{cond: {seed: {problem: [strict per round]}}}"""
    runs = defaultdict(dict)
    for folder in sorted(Path(results).iterdir()):
        m = RUN.match(folder.name)
        if not m or int(m["seed"]) > 2 or not (folder / "attempts.jsonl").exists():
            continue
        grid = defaultdict(dict)
        for line in (folder / "attempts.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            grid[r["problem"]][r["round"]] = solved(r["answer"], r["question"])
        n = min(len(g) for g in grid.values())  # rounds every problem reached
        runs[m["cond"]][int(m["seed"])] = {p: [g[k] for k in range(n)] for p, g in sorted(grid.items())}
    return runs


def curves(seeds):
    """Per seed: running max and per-round success, as arrays over the rounds it reached."""
    out = {}
    for seed, by in seeds.items():
        hits = np.array(list(by.values()), dtype=float)  # problems x rounds
        out[seed] = (np.maximum.accumulate(hits, axis=1).mean(0), hits.mean(0))
    return out


def mean_se(arrays):
    """Mean and SE over seeds at each round, using the seeds that reached it."""
    n = max(len(a) for a in arrays)
    mean, se, k = np.full(n, np.nan), np.full(n, np.nan), np.zeros(n, int)
    for r in range(n):
        v = np.array([a[r] for a in arrays if len(a) > r])
        k[r] = len(v)
        mean[r] = v.mean()
        se[r] = v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan
    return mean, se, k


def solved_by(seeds, horizon):
    """problem -> share of complete seeds that solved it by the horizon."""
    full = [by for by in seeds.values() if len(next(iter(by.values()))) >= horizon]
    if not full:
        return None, 0
    return {p: np.mean([any(by[p][:horizon]) for by in full]) for p in full[0]}, len(full)


def bootstrap(a, b):
    """Paired bootstrap over problems of mean(a - b), seeds averaged per problem."""
    diffs = np.array([a[p] - b[p] for p in a])
    rng = random.Random(0)
    n = len(diffs)
    boots = sorted(diffs[[rng.randrange(n) for _ in range(n)]].mean() for _ in range(RESAMPLES))
    return diffs.mean(), boots[int(0.025 * RESAMPLES)], boots[int(0.975 * RESAMPLES) - 1]


def top(runs):
    """One y-range for every figure, so pages compare at a glance."""
    peak = max(m.max() for seeds in runs.values() for c in curves(seeds).values() for m in c)
    return min(100, 10 * np.ceil(100 * peak / 10 + 0.5))


def plot(cond, ref, runs, which, ylabel, path, ymax):
    fig, ax = plt.subplots(figsize=(3.3, 1.8))
    series = ([(ref, GRAY, f"{ref} {NAMES[ref]}")] if ref else []) + [(cond, BLUE, f"{cond} {NAMES[cond]}")]
    for c, color, label in series:
        if c not in runs:
            continue
        cs = curves(runs[c])
        mean, se, k = mean_se([v[which] for v in cs.values()])
        x = np.arange(len(mean))
        n = f"n={max(k)} seed{'s' if max(k) > 1 else ''}"
        if len(mean) == ROUNDS and k[-1] < max(k):
            n += f", {k[-1]} at round {ROUNDS - 1}"
        ax.plot(x, 100 * mean, color=color, lw=1.6, label=f"{label} ({n})")
        if np.isfinite(se).any():
            ax.fill_between(x, 100 * (mean - se), 100 * (mean + se), color=color, alpha=0.18, lw=0)
    ax.axvline(PRIMARY - 1, color=TEXT2, lw=0.8, ls=(0, (3, 3)))
    ax.text(PRIMARY - 1, 0.98, " primary horizon", transform=ax.get_xaxis_transform(), va="top",
            ha="left", fontsize=6.5, color=TEXT2)
    ax.set_xlim(0, ROUNDS - 1)
    ax.set_ylim(0, ymax)
    ax.set_xlabel("Round")
    ax.set_ylabel(ylabel)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.02), ncol=1, fontsize=6.5, handlelength=1.5,
              borderaxespad=0)
    fig.tight_layout(pad=0.3)
    fig.savefig(path)
    plt.close(fig)


def pct(x):
    return f"{100 * x:.1f}"


def stats(cond, ref, runs):
    """LaTeX macros: \\StatSeeds, \\StatRounds, \\Stat{Cond,Ref,Diff}{A,B} (A = round 25, B = round 50)."""
    seeds = runs.get(cond, {})
    lines = [f"% generated by scripts/make_figures.py for {cond}"]
    lens = {s: len(next(iter(by.values()))) for s, by in seeds.items()}
    lines.append(r"\renewcommand{\StatSeeds}{" + (", ".join(f"{s} ({lens[s]} rounds)" for s in sorted(lens)) or "none yet") + "}")
    for tag, h in (("A", PRIMARY), ("B", ROUNDS)):
        a, na = solved_by(seeds, h) if seeds else (None, 0)
        cell = pct(np.mean(list(a.values()))) + (r"$^\dagger$" if 0 < na < 3 else "") if a else "n/a"
        lines.append(rf"\renewcommand{{\StatCond{tag}}}{{{cell}}}")
        if ref:
            b, nb = solved_by(runs[ref], h)
            lines.append(rf"\renewcommand{{\StatRef{tag}}}{{{pct(np.mean(list(b.values())))}{r'$^\dagger$' if nb < 3 else ''}}}")
            if a:
                d, lo, hi = bootstrap(a, b)
                lines.append(rf"\renewcommand{{\StatDiff{tag}}}{{{100 * d:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]}}")
            else:
                lines.append(rf"\renewcommand{{\StatDiff{tag}}}{{n/a}}")
    return "\n".join(lines) + "\n"


def main():
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    runs = load(sys.argv[1])
    figures = Path(sys.argv[2]) if len(sys.argv) == 3 else DOCS / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    (DOCS / "stats").mkdir(exist_ok=True)
    ymax = top(runs)
    for cond, ref in COMPARE.items():
        plot(cond, ref, runs, 0, "Solved at least once (%)", figures / f"{cond}_runmax.pdf", ymax)
        plot(cond, ref, runs, 1, "Solved in this round (%)", figures / f"{cond}_perround.pdf", ymax)
        (DOCS / "stats" / f"{cond}.tex").write_text(stats(cond, ref, runs))
        print(cond, {s: len(next(iter(by.values()))) for s, by in runs.get(cond, {}).items()})


if __name__ == "__main__":
    main()
