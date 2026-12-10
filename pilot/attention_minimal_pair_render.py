"""The poster's minimal pair, from pilot/attention_minimal_pair.py's minimal_pair.json:

    python pilot/attention_minimal_pair_render.py RUN_DIR OUT_DIR [--width CHARS]

Writes poster_minimal_pair.png (300 dpi), poster_minimal_pair.pdf and poster_minimal_pair_caption.txt.
Row 1: the trial with its label 1, row 2: with 10, each token coloured by the head's attention from the analysis's
query token (one sequential scale for both, clipped at the 99th percentile over both rows, query left out of
the scale and outlined). Row 3: row 2 minus row 1 per token, tokens aligned by text; the token only row 2 has
(the "0" of 10) is hatched, its value against nothing. Reward-number tokens are boxed in every row.
Needs matplotlib and numpy.
"""
import argparse
import difflib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from attention_highlight_render import DIVERGING, INK, MUTED, SEQUENTIAL, colour, ink_on  # noqa: E402

PERCENTILE = 99


def pct(x):
    return f"{100 * x:.2f}%" if abs(x) < 0.01 else f"{100 * x:.1f}%"


def chars(p):
    """(token, char) for the trial's characters, plus any characters up to the query token if it lies after the
    trial (the analysis's query can, A:56-73); a character two tokens share goes to the first."""
    c0, c1 = p["trial_chars"]
    hi = max(c1, p["offsets"][p["query"]][1])
    owner = {}
    for t, (a, b) in enumerate(p["offsets"]):
        for c in range(max(a, c0), min(b, hi)):
            owner.setdefault(c, t)
    return [(owner[c], p["text"][c], c >= c1) for c in range(c0, hi)]


def shares(p):
    row, reward = np.array(p["row"]), set(p["reward_tokens"])
    rest = [t for t in p["trial_tokens"] if t not in reward and t != p["query"] and t < len(row)]
    return float(row[list(reward)].sum()), float(row[rest].sum()), float(row[p["query"]])


def align(a, b):
    """token of b -> token of a, over the trial tokens, for identical tokens in order."""
    ta, tb = a["trial_tokens"], b["trial_tokens"]
    sm = difflib.SequenceMatcher(None, [a["ids"][t] for t in ta], [b["ids"][t] for t in tb], autojunk=False)
    return {tb[j + k]: ta[i + k] for i, j, n in sm.get_matching_blocks() for k in range(n)}


def wrap(cells, width):
    lines, line = [], []
    for cell in cells:
        if cell[1] == "\n":
            lines.append(line)
            line = []
            continue
        line.append(cell)
        if len(line) >= width:
            cut = max((j for j, c in enumerate(line) if c[1] == " "), default=len(line) - 1)
            lines.append(line[:cut + 1])
            line = line[cut + 1:]
    return lines + ([line] if line else [])


def draw_row(ax, y, lines, value_of, vmax, diverging, boxed, query, hatched=()):
    """Characters on a grid; one background per character, one outline per token run. Returns the next y."""
    for row, line in enumerate(lines):
        yy = y + row
        for col, (t, c, outside) in enumerate(line):
            v = value_of(t)
            bg = "#ffffff" if v is None or outside else colour(v, vmax, diverging)
            ax.add_patch(Rectangle((col, yy), 1, 0.92, color=bg, lw=0))
            if t in hatched:
                ax.add_patch(Rectangle((col, yy), 1, 0.92, fill=False, hatch="////", ec=MUTED, lw=0))
            if c != " ":
                ax.text(col + 0.5, yy + 0.5, c, ha="center", va="center", family="DejaVu Sans Mono", fontsize=7.9,
                        color=MUTED if outside else ink_on(bg))
        col = 0
        while col < len(line):
            t = line[col][0]
            end = col
            while end < len(line) and line[end][0] == t:
                end += 1
            if t in boxed:
                ax.add_patch(Rectangle((col, yy), end - col, 0.92, fill=False, ec=INK, lw=1.3))
            elif t == query:
                ax.add_patch(Rectangle((col, yy), end - col, 0.92, fill=False, ec=INK, lw=0.8, ls=(0, (2, 1.5))))
            col = end
    return y + len(lines)


def render(data, out_dir, width):
    a, b = data["pair"]["label_1"], data["pair"]["label_10"]
    ra, rb = np.array(a["row"]), np.array(b["row"])
    to_a = align(a, b)
    scale_tokens = [(ra, t) for t in a["trial_tokens"] if t != a["query"]] + [(rb, t) for t in b["trial_tokens"] if t != b["query"]]
    vmax = float(np.percentile([r[t] for r, t in scale_tokens], PERCENTILE))
    diff = {t: float(rb[t] - ra[to_a[t]]) if t in to_a else float(rb[t]) for t in b["trial_tokens"] if t < len(rb)}
    dmax = float(np.percentile([abs(v) for t, v in diff.items() if t != b["query"] and t in to_a], PERCENTILE))
    only_b = {t for t in b["trial_tokens"] if t not in to_a}

    la, lb = wrap(chars(a), width), wrap(chars(b), width)
    sa, sb = shares(a), shares(b)
    sel = data["selection"]
    heights = len(la) + len(lb) + len(lb) + 3 * 1.6 + 2 * 1.0
    fig_w = 0.066 * width + 0.3      # 4.75 pt per character: DejaVu Sans Mono at 7.9 pt
    fig_h = 0.15 * heights + 0.95
    fig = plt.figure(figsize=(fig_w, fig_h))
    top, bars = 0.08, 0.8
    ax = fig.add_axes([0.15 / fig_w, bars / fig_h, 1 - 0.3 / fig_w, 1 - (bars + top) / fig_h])
    ax.set_xlim(0, width)
    ax.set_ylim(heights, 0)
    ax.axis("off")

    def label(y, text):
        ax.text(0, y + 0.55, text, fontsize=7.5, fontweight="bold", color=INK, va="center")

    def note(y, s):
        ax.text(0, y + 0.45, f"Reward number: {pct(s[0])} of the head's attention    rest of the trial: {pct(s[1])}",
                fontsize=6.8, color=MUTED, va="center")

    y = 0.0
    label(y, "Label 1  (\"**Reward**: 1\")")
    y = draw_row(ax, y + 1.1, la, lambda t: ra[t] if t < len(ra) else None, vmax, False, set(a["reward_tokens"]), a["query"])
    note(y, sa)
    y += 1.5
    label(y, f"Label 10  (\"**Reward**: 10\"), same colour scale")
    y = draw_row(ax, y + 1.1, lb, lambda t: rb[t] if t < len(rb) else None, vmax, False, set(b["reward_tokens"]), b["query"])
    note(y, sb)
    y += 1.5
    label(y, "Difference, label 10 minus label 1")
    draw_row(ax, y + 1.1, lb, lambda t: diff.get(t), dmax, True, set(b["reward_tokens"]), b["query"], only_b)

    for k, (stops, lo, hi, text) in enumerate((
            (SEQUENTIAL, 0, vmax, "attention from the query token, rows 1-2"),
            (DIVERGING, -dmax, dmax, "row 3: red = more with label 10, blue = less"))):
        cax = fig.add_axes([0.05 + 0.5 * k, 0.33 / fig_h, 0.4, 0.09 / fig_h])
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(lo, hi), cmap=LinearSegmentedColormap.from_list("c", stops)),
                          cax=cax, orientation="horizontal")
        ticks = np.linspace(lo, hi, 3)
        cb.set_ticks(ticks, labels=["0" if v == 0 else f"{v:.1e}" for v in ticks])
        cb.ax.tick_params(labelsize=6, colors=MUTED, length=2)
        cb.outline.set_edgecolor("#cccccc")
        cb.ax.set_title(text, fontsize=6.2, color=MUTED, pad=3)
    for ext, kw in (("png", {"dpi": 300}), ("pdf", {})):
        fig.savefig(out_dir / f"poster_minimal_pair.{ext}", **kw)
    plt.close(fig)

    caption = (
        f"Attention of head (layer {data['layer']}, head {data['head']}) of Qwen3-8B, the most label-sensitive head of "
        f"the last 18 layers (r = {data['r']:.3f}), on one earlier attempt shown with \"Reward: 1\" (top) and "
        f"\"Reward: 10\" (middle), everything else in the prompt identical; the bottom row is the difference "
        f"(red: more attention with 10). The example was chosen to illustrate the effect: among the "
        f"{sel['label10_trials']} label-10 trials it has the largest change in attention for this head, rank "
        f"{sel['rank_abs_adjusted']} of {sel['trials']} trials overall "
        f"(|adjusted| {abs(sel['adjusted']):.2e}, median {sel['median_abs_adjusted']:.2e}). "
        f"The evidence is not this example but the count of heads: {pct(data['heads_share']['labels'])} of the heads "
        f"in the last 18 layers correlate with the label (p < 0.05), against {pct(data['heads_share']['null'])} for "
        f"labels never shown.\n\n"
        "Notes\n"
        f"- Question {sel['question_idx']} of the analysis (seed {sel['seed']}, problem {sel['problem']}, "
        f"\"{sel['question']}\"), trial {sel['trial']} of 5; the other labels as in the analysis's test prompt: "
        f"{sel['test_labels']}. The prompt is the analysis's (the 5 attempts only, A:101-103).\n"
        f"- Query: the token the analysis reads for this trial (A:83), \"{b['query_token']}\", dashed outline; left out "
        f"of the colour scales. It attends to itself with {pct(sa[2])} (label 1) and {pct(sb[2])} (label 10).\n"
        "- Trial tokens: the exact ones, from the tokenizer's offsets, not the analysis's spans, which drift by up to "
        "4 tokens (PROTOCOL_GAME24.md, 2026-12-10). A token shared with the previous attempt (\"><\") is shown by its "
        "characters in this attempt only.\n"
        f"- Colour scales clipped at the {PERCENTILE}th percentile: rows 1-2 share one, over both rows' trial tokens; "
        "the query is left out of both.\n"
        "- Boxed: the reward-number tokens. \"10\" is two tokens; the \"0\" has no counterpart with label 1 and is "
        "hatched in row 3, its value taken against nothing.\n"
        f"- Shares are of the head's whole attention from the query: reward number {pct(sa[0])} -> {pct(sb[0])}, "
        f"rest of the trial {pct(sa[1])} -> {pct(sb[1])}.\n"
        "- The two prompts differ in length by one token, so bf16 rounding differs too; measured on the analysis, "
        "the adjusted value of an attempt whose text is identical in both prompts has median |value| 1.3e-4 "
        "(PROTOCOL_GAME24.md).\n")
    if data.get("reproduces_stored_raw_abs_diff") is None:
        caption = "FAKE ATTENTION: a test of the rendering, not a result.\n\n" + caption
    (out_dir / "poster_minimal_pair_caption.txt").write_text(caption)
    return vmax, dmax, sa, sb


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--width", type=int, default=64, help="characters per line: the poster column")
    args = parser.parse_args()
    data = json.loads((args.run_dir / "minimal_pair.json").read_text())
    args.out_dir.mkdir(parents=True, exist_ok=True)
    vmax, dmax, sa, sb = render(data, args.out_dir, args.width)
    print(f"scales: attention 0-{vmax:.3g}, difference +-{dmax:.3g}; reward share {sa[0]:.3f} -> {sb[0]:.3f}, "
          f"rest {sa[1]:.3f} -> {sb[1]:.3f}")
    print("written:", *sorted(p.name for p in args.out_dir.glob("poster_minimal_pair*")))


if __name__ == "__main__":
    main()
