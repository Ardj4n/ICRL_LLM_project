"""Figures for the attention-head run (pilot/attention_heads.py), three PDFs:

    python pilot/attention_heads_plot.py RUN_DIR OUT_DIR

attention_heads.pdf          The reproduction: the paper's Fig. 16, significant heads per layer.
attention_correlations.pdf   Correlations with rewards: the authors' per-head plot for the strongest heads,
                             and r over all heads against the labels that never entered a prompt.
attention_considerations.pdf What limits the reading: chance level, trial position, size of the effect.

Authors' code (authors/analysis/attention_analysis/): P = plot_significant_heads_bar.py, C = calculate_correlation.py.
Where a figure copies theirs, the lines are named. Needs matplotlib and numpy.
"""
import csv
import json
import sys
import tarfile
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

NEG, POS = "#c75544", "#3889b7"            # P:82-83
LOW_BOX, HIGH_BOX = "lightblue", "lightgreen"  # C:175-176
NULL_C, INK = "#8c8c8c", "#191919"
TOP = 4                                    # strongest heads shown in the correlation plots


def read_csv(path):
    rows = list(csv.DictReader(open(path)))
    for r in rows:
        r.update(layer=int(r["layer"]), head=int(r["head"]), r=float(r["r"]), p=float(r["p"]),
                 significant=r["significant"] == "1", in_last_half=r["in_last_half"] == "1")
    return rows


def read_heads(run):
    """The authors' per-head files (A:235-250), from the archive: (layer, head) -> dict."""
    heads = {}
    with tarfile.open(run / "per_head_json.tar.gz") as tar:
        for member in tar.getmembers():
            if member.name.endswith(".json"):
                d = json.load(tar.extractfile(member))
                parts = Path(member.name).stem.split("_")  # attention_analysis_layer_L_head_H
                heads[int(parts[3]), int(parts[5])] = d
    return heads


def flat(d, key):
    """C:44-54: all questions x trials, None left out; returns (values, rewards, trial positions)."""
    values, rewards, positions = [], [], []
    for q, attentions in enumerate(d[key]):
        for i, a in enumerate(attentions):
            if a is not None:
                values.append(a)
                rewards.append(d["test_rewards_per_question"][q][i])
                positions.append(i)
    return np.array(values), np.array(rewards), np.array(positions)


# ---- 1. the reproduction ----------------------------------------------------------------------------

def reproduction(summary, rows, null, path):
    """P:46-99 with what it hard-codes replaced (P:14-18: folder, layers -1 to -32, 64 heads; P:96: Qwen3-32B),
    plus the empirical null and the last half marked."""
    NUM_HEADS, ALPHA = summary["heads_per_layer"], summary["alpha"]
    LAYERS = list(range(-1, -summary["layers"] - 1, -1))
    half = summary["layers"] // 2
    pos_counts = np.array([sum(r["significant"] and r["r"] > 0 for r in rows if r["layer"] == l) for l in LAYERS])
    neg_counts = np.array([sum(r["significant"] and r["r"] <= 0 for r in rows if r["layer"] == l) for l in LAYERS])
    total_counts = pos_counts + neg_counts
    null_per_layer = sum(r["significant"] for r in null) / len(LAYERS)

    fig, ax = plt.subplots(figsize=(16, 5))
    x = np.arange(len(LAYERS))
    ax.axvspan(-0.5, half - 0.5, color="#f2f2f2", zorder=0, label=f"Last half (-1 to -{half}), as the paper's last 32 of 64")
    ax.bar(x, neg_counts, color=NEG, label="Negative (attend to low-reward trials)")
    ax.bar(x, pos_counts, bottom=neg_counts, color=POS, label="Positive (attend to high-reward trials)")
    chance = NUM_HEADS * ALPHA
    ax.axhline(y=chance, color="black", linestyle="--", linewidth=1, label=f"Chance level (p = {ALPHA})")
    ax.axhline(y=null_per_layer, color=NULL_C, linestyle=":", linewidth=1.5,
               label=f"Empirical null: random labels never shown ({null_per_layer:.1f} per layer)")
    ax.set_xticks(x)
    ax.set_xticklabels([str(l) for l in LAYERS], fontsize=8)
    ax.set_xlabel("Layer (relative to output; −1 = last layer)", fontsize=12)
    ax.set_ylabel(f"Number of significant heads (out of {NUM_HEADS})", fontsize=12)
    ax.set_title(f"Reward-sensitive attention heads across Qwen3-8B layers (Game of 24, C1 attempts, "
                 f"{summary['questions']} questions x {summary['trials_per_question']} trials)", fontsize=14)
    ax.legend(loc="upper right", fontsize=10)
    ax.set_ylim(0, max(total_counts.max(), chance, null_per_layer) + 5)
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight")
    plt.close(fig)
    total = int(total_counts.sum())  # P:101-104
    print(f"{path.name}: {total} / {len(LAYERS) * NUM_HEADS} significant ({int(pos_counts.sum())} +, "
          f"{int(neg_counts.sum())} -)")


# ---- 2. correlations with rewards --------------------------------------------------------------------

def head_plot(axes, d, layer, head, r, p):
    """C:141-187 for one head: attention against reward with its trend line, and low against high."""
    att, rew, _ = flat(d, "adjusted_attentions")
    ax1, ax2 = axes
    ax1.scatter(rew + np.random.default_rng(0).uniform(-0.3, 0.3, len(rew)), att, alpha=0.3, s=8)
    z = np.polyfit(rew, att, 1)
    ax1.plot([1, 10], np.poly1d(z)([1, 10]), "r-", alpha=0.8, label="Trend line")
    ax1.set_xticks([1, 10])
    ax1.set_xlabel("Reward in the prompt")
    ax1.set_ylabel("Adjusted attention")
    ax1.set_title(f"Layer {layer}, head {head}: r = {r:.3f}, p = {p:.1e}", fontsize=10)
    ax1.legend(fontsize=8)
    low, high = att[rew == 1], att[rew == 10]
    bp = ax2.boxplot([low, high], tick_labels=["Low reward (1)", "High reward (10)"], patch_artist=True)  # C:170: labels=, renamed in matplotlib 3.9
    bp["boxes"][0].set_facecolor(LOW_BOX)
    bp["boxes"][1].set_facecolor(HIGH_BOX)
    ax2.scatter([1, 2], [low.mean(), high.mean()], color="red", marker="D", s=40, zorder=5, label="Mean")
    ax2.set_ylabel("Adjusted attention")
    ax2.set_title(f"Low n = {len(low)}, high n = {len(high)}", fontsize=10)
    ax2.legend(fontsize=8)
    for ax in axes:
        ax.grid(True, alpha=0.3)


def correlations(summary, rows, null, heads, path):
    with PdfPages(path) as pdf:
        # page 1: r over all heads, real labels against the null labels, last half and all layers
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
        for ax, half in zip(axes, (True, False)):
            real = [r["r"] for r in rows if r["in_last_half"] or not half]
            fake = [r["r"] for r in null if r["in_last_half"] or not half]
            bins = np.linspace(min(real + fake), max(real + fake), 41)
            ax.hist(fake, bins=bins, color=NULL_C, alpha=0.6, label="Null labels (never in a prompt)")
            ax.hist(real, bins=bins, color=POS, alpha=0.6, label="Rewards in the prompt")
            ax.axvline(0, color=INK, linewidth=0.8)
            ax.set_xlabel("Pearson r, adjusted attention against reward")
            ax.set_ylabel("Heads")
            ax.set_title(("Last half" if half else "All layers") + f" ({len(real)} heads)", fontsize=11)
            ax.legend(fontsize=8)
        fig.suptitle("Correlation with the reward, every head: real labels against labels the model never saw")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
        # pages 2-3: the strongest heads in the last half, by p; positive and negative
        last = sorted((r for r in rows if r["in_last_half"]), key=lambda r: r["p"])
        for title, pick in (("positive", [r for r in last if r["r"] > 0][:TOP]),
                            ("negative", [r for r in last if r["r"] <= 0][:TOP])):
            if not pick:
                continue
            fig, axes = plt.subplots(len(pick), 2, figsize=(12, 3.4 * len(pick)), squeeze=False)
            for ax_row, r in zip(axes, pick):
                head_plot(ax_row, heads[r["layer"], r["head"]], r["layer"], r["head"], r["r"], r["p"])
            fig.suptitle(f"Strongest {title} heads in the last half (calculate_correlation.py's plot)")
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)
    print(f"{path.name}: written")


# ---- 3. considerations -------------------------------------------------------------------------------

def considerations(summary, rows, null, heads, path):
    n_layers, alpha = summary["layers"], summary["alpha"]
    layers = list(range(-1, -n_layers - 1, -1))
    with PdfPages(path) as pdf:
        # chance level: p-values should be uniform without an effect; significant heads per layer, real and null
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
        bins = np.linspace(0, 1, 21)
        axes[0].hist([r["p"] for r in null], bins=bins, color=NULL_C, alpha=0.6, label="Null labels")
        axes[0].hist([r["p"] for r in rows], bins=bins, color=POS, alpha=0.6, label="Rewards in the prompt")
        axes[0].axhline(len(rows) / 20, color=INK, linestyle="--", linewidth=1, label="Uniform (no effect)")
        axes[0].set_xlabel("p-value")
        axes[0].set_ylabel("Heads")
        axes[0].set_title("p-values of every head: a pile-up near 0 is the effect", fontsize=11)
        axes[0].legend(fontsize=8)
        real = [sum(r["significant"] for r in rows if r["layer"] == l) for l in layers]
        fake = [sum(r["significant"] for r in null if r["layer"] == l) for l in layers]
        x = np.arange(n_layers)
        axes[1].bar(x - 0.2, real, 0.4, color=POS, label="Rewards in the prompt")
        axes[1].bar(x + 0.2, fake, 0.4, color=NULL_C, label="Null labels")
        axes[1].axhline(summary["heads_per_layer"] * alpha, color=INK, linestyle="--", linewidth=1,
                        label=f"Nominal {alpha:.0%}")
        axes[1].set_xticks(x[::3])
        axes[1].set_xticklabels([str(l) for l in layers[::3]])
        axes[1].set_xlabel("Layer (−1 = last)")
        axes[1].set_ylabel("Significant heads")
        axes[1].set_title("Chance level: what p < 0.05 gives on labels the model never saw", fontsize=11)
        axes[1].legend(fontsize=8)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        # trial position: the 5 trials sit at fixed places; attention depends on place as well as on reward
        sig = [r for r in rows if r["significant"] and r["in_last_half"]] or [r for r in rows if r["in_last_half"]]
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
        base = np.array([[np.mean([q[i] for q in heads[r["layer"], r["head"]]["baseline_attentions"] if q[i] is not None])
                          for i in range(5)] for r in rows if r["in_last_half"]])
        axes[0].boxplot([base[:, i] for i in range(5)], tick_labels=[str(i + 1) for i in range(5)])
        axes[0].set_xlabel("Trial position in the prompt")
        axes[0].set_ylabel("Baseline attention (all rewards 1)")
        axes[0].set_title("Attention before any label, by position (heads of the last half)", fontsize=11)
        for sign, color, name in ((1, POS, "positive"), (-1, NEG, "negative")):
            group = [r for r in sig if (r["r"] > 0) == (sign > 0)]
            if not group:
                continue
            for label, style in ((10, "-"), (1, "--")):
                means = []
                for i in range(5):
                    vals = []
                    for r in group:
                        att, rew, pos = flat(heads[r["layer"], r["head"]], "adjusted_attentions")
                        vals += list(att[(pos == i) & (rew == label)])
                    means.append(np.mean(vals) if vals else np.nan)
                axes[1].plot(range(1, 6), means, style, color=color, marker="o",
                             label=f"{name} heads ({len(group)}), reward {label}")
        axes[1].axhline(0, color=INK, linewidth=0.8)
        axes[1].set_xlabel("Trial position in the prompt")
        axes[1].set_ylabel("Adjusted attention (test - baseline)")
        axes[1].set_title("Is the reward effect the same at every position? (significant heads, last half)", fontsize=11)
        axes[1].legend(fontsize=7)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        # size: the shift between high and low, against the attention the trial gets anyway
        fig, ax = plt.subplots(figsize=(8, 4.2))
        ratios = []
        for r in rows:
            if not r["in_last_half"]:
                continue
            d = heads[r["layer"], r["head"]]
            att, rew, _ = flat(d, "adjusted_attentions")
            b, _, _ = flat(d, "baseline_attentions")
            if (rew == 10).any() and (rew == 1).any() and b.mean() > 0:
                ratios.append((att[rew == 10].mean() - att[rew == 1].mean()) / b.mean())
        ratios = 100 * np.array(ratios)
        ax.hist(ratios, bins=40, color=POS)
        ax.axvline(0, color=INK, linewidth=0.8)
        ax.set_xlabel("Mean(high) - mean(low) of adjusted attention, in % of the trial's baseline attention")
        ax.set_ylabel("Heads (last half)")
        ax.set_title("How large the reward effect is: a significant r can be a tiny shift", fontsize=11)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
    print(f"{path.name}: written")


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    run, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    summary = json.loads((run / "summary.json").read_text())
    rows, null = read_csv(run / "heads.csv"), read_csv(run / "heads_null.csv")
    reproduction(summary, rows, null, out / "attention_heads.pdf")
    heads = read_heads(run)
    correlations(summary, rows, null, heads, out / "attention_correlations.pdf")
    considerations(summary, rows, null, heads, out / "attention_considerations.pdf")


if __name__ == "__main__":
    main()
