"""Attention highlighted on the prompt text, from pilot/attention_highlight.py's highlight.json:

    python pilot/attention_highlight_render.py RUN_DIR OUT_DIR [--no-pdf] [--no-png]

Per example: example_K_s{seed}_p{problem}.html (hover a token: raw, baseline, adjusted) and .pdf (LaTeX, xcolor
\\colorbox, needs pdflatex); and poster_example_1.png (matplotlib), the view of the head with the largest |r|.

What is shown is what the analysis averages (A = authors/analysis/attention_analysis/analyze_all_questions.py):
per trial, the attention row of the query the analysis reads (A:83, the last token of the trial's span), over the
trial's span [start, end) from A:56-73, exactly as A defines them, so the drift of those spans is visible.
Adjusted = test minus baseline (A:225), per token: the test and baseline spans are aligned token by token
(they differ only in the reward digits); a test token with no baseline counterpart (the "0" of a 10) has no
adjusted value. The margin bar is the analysis's own number for the trial: mean over the test span minus mean
over the baseline span (A:84-85, A:225).

Colour scale per view: symmetric, clipped at the 99th percentile of |value| over the trial tokens, without
the sinks (first token, special tokens: grey), the query tokens (outlined) and tokens without baseline.
"""
import argparse
import difflib
import html
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

# blue <-> red with a white midpoint ("no change"); raw attention: one hue, orange, white -> dark
DIVERGING = ["#0f4a96", "#257de0", "#84b9f3", "#cce3fd", "#ffffff", "#fcd3d3", "#f59a9a", "#ec4647", "#b01e20"]
SEQUENTIAL = ["#ffffff", "#fde0cc", "#f9b38a", "#f47230", "#b84a14"]
SINK_BG, SINK_FG, INK, MUTED = "#e3e3e3", "#8a8a8a", "#191919", "#6b6b6b"
LOW, HIGH = 1, 10
PERCENTILE = 99


# ---- colours ------------------------------------------------------------------------------------------

def _rgb(h):
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], float)


def ramp(stops, x):
    """x in [0, 1] -> hex, linear between equally spaced stops."""
    x = float(np.clip(x, 0, 1)) * (len(stops) - 1)
    i = min(int(x), len(stops) - 2)
    c = _rgb(stops[i]) * (1 - (x - i)) + _rgb(stops[i + 1]) * (x - i)
    return "#" + "".join(f"{int(round(v)):02x}" for v in c)


def colour(value, vmax, diverging):
    if diverging:
        return ramp(DIVERGING, 0.5 + 0.5 * value / vmax if vmax > 0 else 0.5)
    return ramp(SEQUENTIAL, value / vmax if vmax > 0 else 0)


def ink_on(bg):
    r, g, b = _rgb(bg) / 255
    lum = 0.2126 * r ** 2.2 + 0.7152 * g ** 2.2 + 0.0722 * b ** 2.2
    return "#ffffff" if lum < 0.3 else INK


def fmt(v, signed=False):
    if v is None:
        return "n/a"
    return f"{v:+.2e}" if signed else f"{v:.2e}"


# ---- the numbers ----------------------------------------------------------------------------------------

def align(test_ids, base_ids):
    """test position -> baseline position, for identical tokens in order (the spans differ in the reward only)."""
    m = {}
    sm = difflib.SequenceMatcher(None, test_ids, base_ids, autojunk=False)
    for a, b, n in sm.get_matching_blocks():
        for k in range(n):
            m[a + k] = b + k
    return m


def char_segments(text, offsets, start, end):
    """Characters of tokens [start, end) as (token index, string) runs, from the tokenizer's offsets. A character
    claimed by two tokens (a byte-level split) goes to the first."""
    lo, hi = offsets[start][0], offsets[end - 1][1]
    owner = [None] * (hi - lo)
    for t in range(start, end):
        a, b = offsets[t]
        for c in range(max(a, lo), min(b, hi)):
            if owner[c - lo] is None:
                owner[c - lo] = t
    runs = []
    for c, t in enumerate(owner):
        if runs and runs[-1][0] == t:
            runs[-1][1] += text[lo + c]
        else:
            runs.append([t, text[lo + c]])
    return runs


def view_data(ex, key):
    """Per trial: tokens with raw / baseline / adjusted, the analysis's values, and where the query's attention goes."""
    tp, bp = ex["prompts"]["test"], ex["prompts"]["baseline"]
    rows_t, rows_b = ex["views"][key]["test"], ex["views"][key]["baseline"]
    sinks = {0, *tp["special"]}
    trials = []
    for i, ((s, e), (bs, be)) in enumerate(zip(tp["boundaries"], bp["boundaries"])):
        rt, rb = np.array(rows_t[i]), np.array(rows_b[i])
        q = tp["queries"][i]
        m = align(tp["ids"][s:e], bp["ids"][bs:be])
        toks = {}
        for t in range(s, e):
            b = bs + m[t - s] if (t - s) in m else None
            base = float(rb[b]) if b is not None else None
            kind = "sink" if t in sinks else "query" if t == q else "nobase" if b is None else "token"
            toks[t] = {"tok": tp["tokens"][t], "raw": float(rt[t]), "base": base,
                       "adj": float(rt[t]) - base if base is not None else None, "kind": kind}
        trials.append({
            "label": ex["test_rewards"][i], "span": (s, e), "query": q, "query_token": tp["tokens"][q],
            "tokens": toks, "segments": char_segments(tp["text"], tp["offsets"], s, e),
            "raw_mean": float(rt[s:e].mean()), "base_mean": float(rb[bs:be].mean()),
            "adjusted": float(rt[s:e].mean() - rb[bs:be].mean()),           # A:84-85, A:225
            "sink_share": float(rt[0]), "own_share": float(rt[s:e].sum()),
            "earlier_share": float(rt[1:s].sum()) if s > 0 else 0.0, "self_share": float(rt[q])})
    plain = [t for tr in trials for t in tr["tokens"].values() if t["kind"] == "token"]
    scale = {"adj": float(np.percentile([abs(t["adj"]) for t in plain], PERCENTILE)),
             "raw": float(np.percentile([t["raw"] for t in plain], PERCENTILE)),
             "n_scale_tokens": len(plain)}
    return trials, scale


def cell(t, mode, scale):
    """Background, text colour and outline of one token in one panel."""
    if t["kind"] == "sink":
        return SINK_BG, SINK_FG, None
    v = t["adj"] if mode == "adj" else t["raw"]
    if v is None:
        return "#ffffff", INK, "dashed"
    bg = colour(v, scale[mode], mode == "adj")
    return bg, ink_on(bg), "solid" if t["kind"] == "query" else None


def context_line(trials):
    sink = np.mean([tr["sink_share"] for tr in trials])
    earlier = np.mean([tr["earlier_share"] for tr in trials[1:]])
    own = np.mean([tr["own_share"] for tr in trials])
    return (f"Context before the trials: none (the analysis's prompt has no instruction, demos or chat template, "
            f"A:101-103). First token (sink, grey): {100 * sink:.1f}% of the queries' attention on average; "
            f"earlier trials: {100 * earlier:.1f}% (trials 2-5); the trial's own span: {100 * own:.1f}%.")


def panel_caption(mode, scale):
    what = ("Adjusted attention: test minus baseline (all labels 1), per token. Red = more than baseline, "
            "blue = less, white = no change." if mode == "adj" else "Raw test attention, per token.")
    return (f"{what} Scale clipped at the {PERCENTILE}th percentile of |value| over {scale['n_scale_tokens']} trial "
            f"tokens (sinks, query tokens and tokens without baseline left out). Outlined: the query token the "
            f"analysis reads (A:83). Dashed: no baseline token. Bar: the analysis's value for the trial "
            f"({'mean test - mean baseline over the span' if mode == 'adj' else 'mean test attention over the span'}).")


def ticks(vmax, diverging):
    vals = np.linspace(-vmax, vmax, 5) if diverging else np.linspace(0, vmax, 5)
    return [(float(v), fmt(float(v), diverging) if v != 0 else "0") for v in vals]


def views_of(data):
    keys = [v["key"] for v in data["views"]]
    titles = {v["key"]: v["title"] for v in data["views"]}
    return keys, titles


def example_title(ex, k):
    labels = " ".join("high" if r == HIGH else "low" for r in ex["test_rewards"])
    return (f"Example {k}: seed {ex['seed']}, problem {ex['problem']} ({ex['question']}), question "
            f"{ex['question_idx']} of the analysis. Labels in the test prompt: {labels}")


# ---- HTML -----------------------------------------------------------------------------------------------

CSS = """
body{font-family:system-ui,sans-serif;color:#191919;max-width:1100px;margin:24px auto;padding:0 16px;line-height:1.4}
h1{font-size:20px} h2{font-size:16px;margin-top:36px;border-top:1px solid #ddd;padding-top:12px} h3{font-size:14px;margin:18px 0 4px}
.note{color:#6b6b6b;font-size:13px} .ctx{color:#6b6b6b;background:#f3f3f3;padding:4px 8px;font-size:13px;margin:6px 0}
.trial{display:flex;gap:12px;margin:6px 0;align-items:flex-start}
.margin{flex:0 0 170px;font-size:12px;color:#191919}
.margin .sub{color:#6b6b6b;font-size:11px}
.bar{position:relative;height:8px;width:120px;background:#f3f3f3;margin:3px 0}
.bar .mid{position:absolute;left:60px;top:-2px;height:12px;border-left:1px solid #6b6b6b}
.bar .fill{position:absolute;top:0;height:8px;border-radius:2px}
.text{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:13px;white-space:pre-wrap;word-break:break-word;flex:1}
.text span{border-radius:2px}
.text span:hover{outline:2px solid #191919}
.q{outline:1.5px solid #191919} .nb{outline:1px dashed #6b6b6b}
.cbar{margin:8px 0 4px 182px;width:420px}
.cbar .grad{height:12px;border:1px solid #ccc}
.cbar .ticks{position:relative;height:16px;font-size:11px;color:#6b6b6b}
.cbar .ticks span{position:absolute;transform:translateX(-50%)}
table{border-collapse:collapse;font-size:12px} td,th{padding:2px 8px;border-bottom:1px solid #eee;text-align:right}
"""


def html_bar(value, vmax, diverging):
    w = 60 * min(abs(value) / vmax, 1) if vmax > 0 else 0
    if diverging:
        left = 60 if value >= 0 else 60 - w
        col = DIVERGING[-2] if value >= 0 else DIVERGING[1]
        return (f'<div class="bar"><div class="fill" style="left:{left:.1f}px;width:{w:.1f}px;background:{col}"></div>'
                f'<div class="mid"></div></div>')
    return f'<div class="bar"><div class="fill" style="left:0;width:{2 * w:.1f}px;background:{SEQUENTIAL[3]}"></div></div>'


def html_panel(trials, scale, mode):
    diverging = mode == "adj"
    bar_key = "adjusted" if diverging else "raw_mean"
    bar_max = max(abs(tr[bar_key]) for tr in trials)
    out = [f'<p class="note">{html.escape(panel_caption(mode, scale))}</p>']
    for i, tr in enumerate(trials):
        spans = []
        for t, s in tr["segments"]:
            tok = tr["tokens"][t]
            bg, fg, line = cell(tok, mode, scale)
            cls = {"solid": ' class="q"', "dashed": ' class="nb"'}.get(line, "")
            tip = (f"token {t} {tok['tok']!r} ({tok['kind']})\nraw test {fmt(tok['raw'])}\nbaseline {fmt(tok['base'])}"
                   f"\nadjusted {fmt(tok['adj'], True)}")
            spans.append(f'<span{cls} style="background:{bg};color:{fg}" title="{html.escape(tip)}">{html.escape(s)}</span>')
        label = "high" if tr["label"] == HIGH else "low"
        out.append(
            f'<div class="trial"><div class="margin"><b>Trial {i + 1}</b> &middot; {label} ({tr["label"]})'
            f'{html_bar(tr[bar_key], bar_max, diverging)}{fmt(tr[bar_key], diverging)}'
            f'<div class="sub">query {tr["query_token"]!r} &middot; sink {100 * tr["sink_share"]:.0f}% &middot; '
            f'earlier {100 * tr["earlier_share"]:.0f}% &middot; own {100 * tr["own_share"]:.0f}%</div></div>'
            f'<div class="text">{"".join(spans)}</div></div>')
    vmax = scale[mode]
    stops = DIVERGING if diverging else SEQUENTIAL
    grad = ",".join(stops)
    tick_html = "".join(f'<span style="left:{100 * (k / 4):.0f}%">{html.escape(lab)}</span>'
                        for k, (_, lab) in enumerate(ticks(vmax, diverging)))
    out.append(f'<div class="cbar"><div class="grad" style="background:linear-gradient(to right,{grad})"></div>'
               f'<div class="ticks">{tick_html}</div></div>')
    return "\n".join(out)


def write_html(data, ex, k, path):
    keys, titles = views_of(data)
    parts = [f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Attention, example {k}</title>"
             f"<style>{CSS}</style></head><body>", f"<h1>{html.escape(example_title(ex, k))}</h1>",
             '<p class="note">Qwen3-8B bf16. Per trial, the attention of the query the analysis reads (A:83) over the '
             "trial's span as the analysis cuts it (A:56-73). Those spans drift: in the whole prompt "
             "\"&gt;&lt;\" is one token, so trials 2-4 end 1-3 tokens into the next trial and trial 5 starts 4 tokens "
             "late. Hover a token for its values.</p>"]
    for key in keys:
        trials, scale = view_data(ex, key)
        parts.append(f"<h2>{html.escape(titles[key])}</h2>")
        parts.append(f'<div class="ctx">{html.escape(context_line(trials))}</div>')
        for mode, name in (("adj", "Adjusted (test - baseline)"), ("raw", "Raw test attention, for reference")):
            parts.append(f"<h3>{name}</h3>")
            parts.append(html_panel(trials, scale, mode))
        rows = "".join(f"<tr><td>{i + 1}</td><td>{tr['label']}</td><td>{fmt(tr['raw_mean'])}</td>"
                       f"<td>{fmt(tr['base_mean'])}</td><td>{fmt(tr['adjusted'], True)}</td></tr>"
                       for i, tr in enumerate(trials))
        parts.append("<h3>The analysis's numbers for these trials (table view)</h3><table><tr><th>Trial</th>"
                     "<th>Label</th><th>Mean test</th><th>Mean baseline</th><th>Adjusted</th></tr>"
                     f"{rows}</table>")
    parts.append("</body></html>")
    path.write_text("\n".join(parts))


# ---- LaTeX / PDF ----------------------------------------------------------------------------------------

TEX_ESC = {"\\": r"\textbackslash{}", "{": r"\{", "}": r"\}", "$": r"\$", "&": r"\&", "#": r"\#", "^": r"\^{}",
           "_": r"\_", "%": r"\%", "~": r"\textasciitilde{}", " ": r"\ ", "≈": r"\ensuremath{\approx}",
           "<": r"\textless{}", ">": r"\textgreater{}", "-": "-{}", "'": r"\textquotesingle{}"}


def tex(s):
    return "".join(TEX_ESC.get(c, c if c.isascii() else "?") for c in s)


def tex_token(text, bg, fg, line):
    hx = lambda c: c[1:].upper()  # noqa: E731
    pieces = text.split("\n")
    boxes = []
    for j, p in enumerate(pieces):
        if p:
            body = rf"\textcolor[HTML]{{{hx(fg)}}}{{\strut {tex(p)}}}"
            if line == "solid":
                boxes.append(rf"\fcolorbox[HTML]{{191919}}{{{hx(bg)}}}{{{body}}}")
            elif line == "dashed":
                boxes.append(rf"\fcolorbox[HTML]{{AAAAAA}}{{{hx(bg)}}}{{{body}}}")
            else:
                boxes.append(rf"\colorbox[HTML]{{{hx(bg)}}}{{{body}}}")
        if j < len(pieces) - 1:
            boxes.append(r"\newline ")
    return r"\allowbreak ".join(boxes)


def tex_bar(value, vmax, diverging):
    w = 12 * min(abs(value) / vmax, 1) if vmax > 0 else 0   # mm, half width 12 mm
    if diverging:
        col = DIVERGING[-2] if value >= 0 else DIVERGING[1]
        left = 12 if value >= 0 else 12 - w
        return (rf"\makebox[24mm][l]{{\hspace{{{left:.2f}mm}}\textcolor[HTML]{{{col[1:].upper()}}}"
                rf"{{\rule{{{w:.2f}mm}}{{1.6mm}}}}}}\llap{{\makebox[12mm][l]{{\rule[-0.4mm]{{0.2pt}}{{2.4mm}}}}}}")
    return rf"\makebox[24mm][l]{{\textcolor[HTML]{{{SEQUENTIAL[3][1:].upper()}}}{{\rule{{{2 * w:.2f}mm}}{{1.6mm}}}}}}"


def tex_panel(trials, scale, mode):
    diverging = mode == "adj"
    bar_key = "adjusted" if diverging else "raw_mean"
    bar_max = max(abs(tr[bar_key]) for tr in trials)
    out = [rf"{{\footnotesize\color[HTML]{{6B6B6B}} {tex(panel_caption(mode, scale))}\par}}\smallskip"]
    for i, tr in enumerate(trials):
        toks = r"\allowbreak ".join(tex_token(s, *cell(tr["tokens"][t], mode, scale)) for t, s in tr["segments"])
        label = "high" if tr["label"] == HIGH else "low"
        out.append(
            rf"\noindent\begin{{minipage}}[t]{{0.19\linewidth}}\footnotesize\textbf{{Trial {i + 1}}} $\cdot$ {label} "
            rf"({tr['label']})\\ {tex_bar(tr[bar_key], bar_max, diverging)}\\ {tex(fmt(tr[bar_key], diverging))}\\"
            rf"{{\scriptsize\color[HTML]{{6B6B6B}}query {tex(repr(tr['query_token']))}\\ sink {100 * tr['sink_share']:.0f}\%,"
            rf" earlier {100 * tr['earlier_share']:.0f}\%}}\end{{minipage}}\hfill"
            rf"\begin{{minipage}}[t]{{0.79\linewidth}}\raggedright\ttfamily\footnotesize\setlength{{\fboxsep}}{{0.3pt}}"
            rf"\setlength{{\fboxrule}}{{0.5pt}}{toks}\end{{minipage}}\par\medskip")
    stops = DIVERGING if diverging else SEQUENTIAL
    n = 60
    cells = "".join(rf"\textcolor[HTML]{{{ramp(stops, j / (n - 1))[1:].upper()}}}{{\rule{{1.5mm}}{{3mm}}}}"
                    for j in range(n))
    tick_boxes = r"\hfill".join(rf"\makebox[0pt]{{\scriptsize {tex(lab)}}}" for _, lab in ticks(scale[mode], diverging))
    out.append(rf"\noindent\hspace*{{0.21\linewidth}}\begin{{minipage}}{{90mm}}\setlength{{\fboxsep}}{{0pt}}"
               rf"\fbox{{{cells}}}\\[-0.5mm]\makebox[90mm]{{{tick_boxes}}}\end{{minipage}}\par\bigskip")
    return "\n".join(out)


def write_pdf(data, ex, k, path):
    keys, titles = views_of(data)
    body = [rf"\section*{{\large {tex(example_title(ex, k))}}}",
            r"{\small Qwen3-8B bf16. Per trial, the attention of the query the analysis reads (A:83) over the trial's "
            r"span as the analysis cuts it (A:56--73). Those spans drift: in the whole prompt ``\texttt{\textgreater"
            r"\textless}'' is one token, so trials 2--4 end 1--3 tokens into the next trial and trial 5 starts 4 "
            r"tokens late.\par}"]
    for key in keys:
        trials, scale = view_data(ex, key)
        body.append(rf"\subsection*{{\normalsize {tex(titles[key])}}}")
        body.append(rf"\colorbox[HTML]{{F3F3F3}}{{\parbox{{\dimexpr\linewidth-2\fboxsep}}{{\footnotesize"
                    rf"\color[HTML]{{6B6B6B}} {tex(context_line(trials))}}}}}\par\medskip")
        for mode, name in (("adj", "Adjusted (test $-$ baseline)"), ("raw", "Raw test attention, for reference")):
            body.append(rf"\paragraph{{{name}}}\mbox{{}}\\")
            body.append(tex_panel(trials, scale, mode))
    doc = (r"\documentclass[10pt]{article}\usepackage[a4paper,margin=14mm]{geometry}\usepackage[T1]{fontenc}"
           r"\usepackage{lmodern}\usepackage{textcomp}\usepackage[table]{xcolor}\usepackage[utf8]{inputenc}"
           r"\setlength{\parindent}{0pt}\begin{document}" + "\n" + "\n".join(body) + "\n" + r"\end{document}")
    tmp = Path(tempfile.mkdtemp())
    (tmp / "x.tex").write_text(doc)
    path.with_suffix(".tex").write_text(doc)
    r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "x.tex"], cwd=tmp,
                       capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"pdflatex failed for {path.name}:\n" + r.stdout[-3000:])
    shutil.copy(tmp / "x.pdf", path)
    shutil.rmtree(tmp)


# ---- PNG (poster) ---------------------------------------------------------------------------------------

def wrap(segments, width):
    """(token, text) runs -> lines of (token, char), broken at spaces where possible, at newlines always."""
    chars = [(t, c) for t, s in segments for c in s]
    lines, line = [], []
    for t, c in chars:
        if c == "\n":
            lines.append(line)
            line = []
            continue
        line.append((t, c))
        if len(line) >= width:
            cut = max((j for j, (_, ch) in enumerate(line) if ch == " "), default=len(line) - 1)
            lines.append(line[:cut + 1])
            line = line[cut + 1:]
    if line:
        lines.append(line)
    return lines


def write_png(data, ex, key, path, mode="adj", width=100):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.patches import Rectangle

    trials, scale = view_data(ex, key)
    title = {v["key"]: v["title"] for v in data["views"]}[key]
    wrapped = [wrap(tr["segments"], width) for tr in trials]
    n_lines = sum(len(w) for w in wrapped) + 1.4 * len(trials)
    cw, lh, margin = 1.0, 2.0, 24.0
    fig_w = 11.0
    fig_h = 1.7 + n_lines * 0.2
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=200)
    ax = fig.add_axes([0.01, 0.95 / fig_h, 0.98, 1 - 1.9 / fig_h])
    total_h = n_lines * lh
    ax.set_xlim(0, margin + width * cw + 1)
    ax.set_ylim(total_h, 0)
    ax.axis("off")
    diverging = mode == "adj"
    bar_key = "adjusted" if diverging else "raw_mean"
    bar_max = max(abs(tr[bar_key]) for tr in trials)
    y = 0.3 * lh
    for i, (tr, lines) in enumerate(zip(trials, wrapped)):
        label = "high" if tr["label"] == HIGH else "low"
        ax.text(0, y + 0.75 * lh, f"Trial {i + 1} · {label} ({tr['label']})", fontsize=10, fontweight="bold",
                va="center", color=INK)
        bw = 7.0 * min(abs(tr[bar_key]) / bar_max, 1)
        x0 = 8.0 if tr[bar_key] >= 0 else 8.0 - bw
        ax.add_patch(Rectangle((x0, y + 1.3 * lh), bw, 0.45 * lh,
                               color=DIVERGING[-2] if tr[bar_key] >= 0 else DIVERGING[1]))
        ax.plot([8.0, 8.0], [y + 1.2 * lh, y + 1.85 * lh], color=MUTED, lw=0.8)
        ax.text(15.6, y + 1.52 * lh, fmt(tr[bar_key], diverging), fontsize=7.5, va="center", color=MUTED)
        for row, line in enumerate(lines):
            yy = y + row * lh
            for col, (t, c) in enumerate(line):
                bg, fg, outline = cell(tr["tokens"][t], mode, scale)
                x = margin + col * cw
                ax.add_patch(Rectangle((x, yy + 0.15 * lh), cw, 0.85 * lh, color=bg, lw=0))
                if c != " ":
                    ax.text(x + cw / 2, yy + 0.6 * lh, c, fontsize=10, family="monospace", ha="center",
                            va="center", color=fg)
            col = 0
            while col < len(line):   # one outline per token run on the line
                t = line[col][0]
                end = col
                while end < len(line) and line[end][0] == t:
                    end += 1
                outline = cell(tr["tokens"][t], mode, scale)[2]
                if outline:
                    ax.add_patch(Rectangle((margin + col * cw, yy + 0.15 * lh), (end - col) * cw, 0.85 * lh,
                                           fill=False, lw=1.0, ec=INK if outline == "solid" else MUTED,
                                           ls="-" if outline == "solid" else ":"))
                col = end
        y += (len(lines) + 1.4) * lh
    fig.text(0.01, 1 - 0.32 / fig_h, title, fontsize=12, fontweight="bold", color=INK, va="center")
    sub = (f"Seed {ex['seed']}, problem {ex['problem']} ({ex['question']}). Red: more attention than with all labels "
           f"low; blue: less.\nGrey: first token (sink, {100 * np.mean([t['sink_share'] for t in trials]):.0f}% of "
           f"the attention). Outlined: the token whose attention is read. Dotted: no baseline token.")
    fig.text(0.01, 1 - 0.72 / fig_h, sub, fontsize=8.5, color=MUTED, va="center", linespacing=1.4)
    cax = fig.add_axes([0.3, 0.38 / fig_h, 0.4, 0.16 / fig_h])
    cmap = LinearSegmentedColormap.from_list("d", DIVERGING if diverging else SEQUENTIAL)
    vmax = scale[mode]
    norm = Normalize(-vmax, vmax) if diverging else Normalize(0, vmax)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
    cb.set_ticks([v for v, _ in ticks(vmax, diverging)], labels=[lab for _, lab in ticks(vmax, diverging)])
    cb.ax.tick_params(labelsize=7.5, colors=MUTED)
    cb.outline.set_edgecolor("#cccccc")
    cb.set_label("adjusted attention (test - baseline), clipped at the 99th percentile" if diverging
                 else "raw attention", fontsize=8, color=MUTED)
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ---- main -----------------------------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--no-pdf", action="store_true")
    parser.add_argument("--no-png", action="store_true")
    args = parser.parse_args()
    data = json.loads((args.run_dir / "highlight.json").read_text())
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fake = json.loads((args.run_dir / "run.json").read_text()).get("fake")
    if fake:
        print("FAKE ATTENTION: these files test the rendering only")
    for k, ex in enumerate(data["examples"], 1):
        stem = args.out_dir / f"example_{k}_s{ex['seed']}_p{ex['problem']}"
        write_html(data, ex, k, stem.with_suffix(".html"))
        if not args.no_pdf:
            write_pdf(data, ex, k, stem.with_suffix(".pdf"))
        print(stem.name, "written")
    if not args.no_png:
        # the poster view, a fixed rule: example 1, adjusted, the single head with the largest |r|
        strongest = max((v for v in data["views"] if "r" in v), key=lambda v: abs(v["r"]))
        write_png(data, data["examples"][0], strongest["key"], args.out_dir / "poster_example_1.png")
        print("poster_example_1.png:", strongest["title"])
    diff = data.get("reproduces_stored_values_max_abs_diff")
    if diff is not None:
        print(f"the job's per-trial values against the analysis's stored ones: max |difference| {diff:.3g}")


if __name__ == "__main__":
    main()
