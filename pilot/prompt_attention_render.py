"""One plain figure from pilot/prompt_attention.py's prompt_attention.json: the whole prompt, each token's background
its attention from the last prompt token (mean over all heads of the last 18 layers).

    python pilot/prompt_attention_render.py RUN_DIR OUT_DIR [--width CHARS]

Writes prompt_attention.png (300 dpi), .pdf, .html (hover: each token's value) and prompt_attention_caption.txt.
Scale: one sequential colormap, white = 0, clipped at the 99th percentile without the first token and the
tokenizer's special tokens, which are grey. Needs matplotlib and numpy.
"""
import argparse
import html
import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from attention_highlight_render import INK, MUTED, SEQUENTIAL, SINK_BG, SINK_FG, colour, ink_on  # noqa: E402
from attention_minimal_pair_render import wrap  # noqa: E402

PERCENTILE = 99


def cells(d):
    """(token, char, False) for every character of the prompt, from the tokenizer's offsets."""
    owner = {}
    for t, (a, b) in enumerate(d["offsets"]):
        for c in range(a, b):
            owner.setdefault(c, t)
    return [(owner.get(c), ch, False) for c, ch in enumerate(d["text"])]


def numbers(d):
    v = np.array(d["values"])
    sinks = sorted({0, *d["special"]})
    rest = [t for t in range(len(v)) if t not in sinks]
    return v, set(sinks), float(np.percentile(v[rest], PERCENTILE)), float(v[sinks].sum())


def title_of(d):
    answer = d["round3_answer"].rsplit("**Answer**:", 1)[-1].strip()
    return (f"C1, seed 0, problem {d['problem']} ({d['question']}), round {d['round']} ({d['mode']}), "
            f"3 attempts in memory. Round-{d['round']} answer: {answer}")


def sink_line(d, share):
    names = ", ".join(sorted({d["tokens"][t] for t in d["special"]}))
    return (f"Grey: the first token and the special tokens ({names}), attention sinks: {100 * share:.1f}% of the "
            "attention, left out of the colour scale.")


def ticks(vmax):
    return [(float(v), "0" if v == 0 else f"{v:.1e}") for v in np.linspace(0, vmax, 5)]


def write_png_pdf(d, out_dir, width):
    v, sinks, vmax, share = numbers(d)
    lines = wrap(cells(d), width)
    head = textwrap.wrap(title_of(d), int(width * 0.95))
    sub = textwrap.wrap(sink_line(d, share), int(width * 1.15))
    header = 0.15 + 0.14 * len(head) + 0.12 * len(sub) + 0.15
    fig_w = 0.066 * width + 0.3
    fig_h = 0.15 * len(lines) + header + 0.65
    fig = plt.figure(figsize=(fig_w, fig_h))
    ax = fig.add_axes([0.15 / fig_w, 0.62 / fig_h, 1 - 0.3 / fig_w, 1 - (0.62 + header) / fig_h])
    ax.set_xlim(0, width)
    ax.set_ylim(len(lines), 0)
    ax.axis("off")
    for row, line in enumerate(lines):
        for col, (t, c, _) in enumerate(line):
            if t is None:
                continue
            sink = t in sinks
            bg = SINK_BG if sink else colour(v[t], vmax, False)
            ax.add_patch(Rectangle((col, row), 1, 0.92, color=bg, lw=0))
            if c != " ":
                ax.text(col + 0.5, row + 0.5, c, ha="center", va="center", family="DejaVu Sans Mono", fontsize=7.9,
                        color=SINK_FG if sink else ink_on(bg))
    y = 0.12
    for line in head:
        y += 0.14
        fig.text(0.15 / fig_w, 1 - y / fig_h, line, fontsize=7.5, fontweight="bold", color=INK, va="baseline")
    for line in sub:
        y += 0.12
        fig.text(0.15 / fig_w, 1 - y / fig_h, line, fontsize=6.6, color=MUTED, va="baseline")
    cax = fig.add_axes([0.25, 0.28 / fig_h, 0.5, 0.09 / fig_h])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0, vmax), cmap=LinearSegmentedColormap.from_list("s", SEQUENTIAL)),
                      cax=cax, orientation="horizontal")
    cb.set_ticks([t for t, _ in ticks(vmax)], labels=[s for _, s in ticks(vmax)])
    cb.ax.tick_params(labelsize=6, colors=MUTED, length=2)
    cb.outline.set_edgecolor("#cccccc")
    cb.ax.set_title(f"attention from the last prompt token, mean over the heads of the last 18 layers "
                    f"(clipped at the {PERCENTILE}th percentile)", fontsize=6.2, color=MUTED, pad=3)
    for ext, kw in (("png", {"dpi": 300}), ("pdf", {})):
        fig.savefig(out_dir / f"prompt_attention.{ext}", **kw)
    plt.close(fig)
    return vmax, share


def write_html(d, out_dir, width):
    v, sinks, vmax, share = numbers(d)
    runs = []
    for t, c, _ in cells(d):
        if runs and runs[-1][0] == t:
            runs[-1][1] += c
        else:
            runs.append([t, c])
    spans = []
    for t, s in runs:
        if t is None:
            spans.append(html.escape(s))
            continue
        sink = t in sinks
        bg = SINK_BG if sink else colour(v[t], vmax, False)
        tip = f"token {t} {d['tokens'][t]!r}: {v[t]:.3e}" + (" (sink, not in the scale)" if sink else "")
        spans.append(f'<span style="background:{bg};color:{SINK_FG if sink else ink_on(bg)}" '
                     f'title="{html.escape(tip)}">{html.escape(s)}</span>')
    tick_html = "".join(f'<span style="left:{100 * k / 4:.0f}%">{lab}</span>' for k, (_, lab) in enumerate(ticks(vmax)))
    page = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Prompt attention</title><style>
body{{font-family:system-ui,sans-serif;color:{INK};max-width:{width * 9 + 40}px;margin:24px auto;padding:0 16px}}
h1{{font-size:15px}} .note{{color:{MUTED};font-size:12px}}
.text{{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:13px;white-space:pre-wrap;word-break:break-word;width:{width}ch}}
.text span:hover{{outline:2px solid {INK}}}
.cbar{{margin:16px auto;width:420px}} .grad{{height:12px;border:1px solid #ccc;background:linear-gradient(to right,{",".join(SEQUENTIAL)})}}
.ticks{{position:relative;height:16px;font-size:11px;color:{MUTED}}} .ticks span{{position:absolute;transform:translateX(-50%)}}
</style></head><body><h1>{html.escape(title_of(d))}</h1><p class="note">{html.escape(sink_line(d, share))}</p>
<div class="text">{"".join(spans)}</div>
<div class="cbar"><div class="note">attention from the last prompt token, mean over the heads of the last 18 layers
(clipped at the {PERCENTILE}th percentile)</div><div class="grad"></div><div class="ticks">{tick_html}</div></div>
</body></html>"""
    (out_dir / "prompt_attention.html").write_text(page)


def describe(d, t):
    a, b = d["offsets"][t]
    before = d["text"][max(0, a - 18):a].replace("\n", "\\n")
    return f"after '...{before}'" if t < len(d["values"]) - 1 else "the query, the last prompt token"


def write_caption(d, out_dir, share, fake):
    v = np.array(d["values"])
    end = min((t for t in d["special"] if t > 0), default=len(v))       # the first special token after the start
    tail = float(v[end:].sum())
    order = [t for t in np.argsort(-v) if t not in {0, *d["special"]}][:3]
    top = "; ".join(f"token {t} {d['tokens'][t]!r} ({describe(d, t)}) {100 * v[t]:.0f}%" for t in order)
    text = (f"The prompt Qwen3-8B saw in condition C1 (seed 0, problem {d['problem']}, {d['question']}) at round "
            f"{d['round']}, an exploit round with its 3 earlier attempts and their rewards in memory, rebuilt with "
            "C1's own code and identical to the stored prompt (sha " + d["prompt_sha"] + "); each token is coloured by "
            "the attention it receives from the last prompt token, where the answer starts, averaged over all heads "
            "of the last 18 of 36 layers. The problem was chosen by a fixed rule: the first problem in index order "
            "whose 3 attempts in memory have different totals (" + ", ".join(d["memory_totals"]) + ") and whose "
            f"round-{d['round']} answer is correct.\n\n"
            f"Notes: chat template as in the runs (thinking off); grey are the first token and the tokenizer's special "
            f"tokens, {100 * share:.1f}% of the attention together; <think> and </think> are not special tokens and "
            f"are coloured. Rule as applied: {d['rule']}.\n"
            f"Largest values (all at the top of the clipped scale): {top}. The last {len(d['values']) - end} tokens, "
            f"from <|im_end|> on (the template's closing tokens, the query among them), take {100 * tail:.0f}% "
            "of the attention.\n")
    (out_dir / "prompt_attention_caption.txt").write_text(("FAKE VALUES: a test of the rendering.\n\n" if fake else "") + text)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--width", type=int, default=90, help="characters per line: the poster column")
    args = parser.parse_args()
    d = json.loads((args.run_dir / "prompt_attention.json").read_text())
    fake = json.loads((args.run_dir / "run.json").read_text()).get("fake")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    vmax, share = write_png_pdf(d, args.out_dir, args.width)
    write_html(d, args.out_dir, args.width)
    write_caption(d, args.out_dir, share, fake)
    print(f"{'FAKE VALUES. ' if fake else ''}scale 0-{vmax:.3g}, sinks {100 * share:.1f}%;",
          *sorted(p.name for p in args.out_dir.glob("prompt_attention*")))


if __name__ == "__main__":
    main()
