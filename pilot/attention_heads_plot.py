"""The paper's Fig. 16 for our run: significant heads per layer, from attention_heads.py's heads.csv.

    python pilot/attention_heads_plot.py RUN_DIR OUT.pdf

The drawing is main() of authors/analysis/attention_analysis/plot_significant_heads_bar.py (P), lines 46-104,
with what it hard-codes replaced (P:14-18: data folder, layers -1 to -32, 64 heads; P:84-85 and P:96: titles
naming Qwen3-32B) and one line added: the empirical null. Needs matplotlib and numpy.
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    run, output_path = Path(sys.argv[1]), Path(sys.argv[2])
    summary = json.loads((run / "summary.json").read_text())
    NUM_HEADS = summary["heads_per_layer"]                     # P:18 (64)
    LAYERS = list(range(-1, -summary["layers"] - 1, -1))       # P:17 (-1 to -32 of 64); here every layer
    ALPHA = summary["alpha"]                                   # P:19
    half = summary["layers"] // 2

    def read(name):
        return [row for row in csv.DictReader(open(run / name))]

    # P:50-70: count positive and negative significant heads per layer (p < alpha, sign of r)
    pos_counts, neg_counts = [], []
    rows = read("heads.csv")
    for layer in LAYERS:
        sel = [r for r in rows if int(r["layer"]) == layer and r["significant"] == "1"]
        pos_counts.append(sum(r["sign"] == "positive" for r in sel))
        neg_counts.append(sum(r["sign"] == "negative" for r in sel))
    pos_counts, neg_counts = np.array(pos_counts), np.array(neg_counts)
    total_counts = pos_counts + neg_counts
    null = read("heads_null.csv")
    null_per_layer = sum(r["significant"] == "1" for r in null) / len(LAYERS)  # ours: the empirical chance level

    # P:76-99
    fig, ax = plt.subplots(figsize=(16, 5))
    x = np.arange(len(LAYERS))
    labels = [str(l) for l in LAYERS]
    ax.axvspan(-0.5, half - 0.5, color="#f2f2f2", zorder=0,
               label=f"Last half (layers -1 to -{half}), as the paper's last 32 of 64")  # ours
    ax.bar(x, neg_counts, color="#c75544", label="Negative (attend to low-reward trials)")
    ax.bar(x, pos_counts, bottom=neg_counts, color="#3889b7", label="Positive (attend to high-reward trials)")
    chance = NUM_HEADS * ALPHA
    ax.axhline(y=chance, color="black", linestyle="--", linewidth=1, label=f"Chance level (p = {ALPHA})")
    ax.axhline(y=null_per_layer, color="#666666", linestyle=":", linewidth=1.5,
               label=f"Empirical null: random labels never shown ({null_per_layer:.1f} per layer)")  # ours
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_xlabel("Layer (relative to output; −1 = last layer)", fontsize=12)
    ax.set_ylabel(f"Number of significant heads (out of {NUM_HEADS})", fontsize=12)
    ax.set_title(f"Reward-sensitive attention heads across Qwen3-8B layers (Game of 24, C1 attempts, "
                 f"{summary['questions']} questions x {summary['trials_per_question']} trials)", fontsize=14)
    ax.legend(loc="upper right", fontsize=10)
    ax.set_ylim(0, max(total_counts.max(), chance, null_per_layer) + 5)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, bbox_inches="tight")
    print(f"Saved to {output_path}")

    # P:101-104
    total_sig = int(pos_counts.sum() + neg_counts.sum())
    print(f"\nTotal significant heads: {total_sig} / {len(LAYERS) * NUM_HEADS} "
          f"({100 * total_sig / (len(LAYERS) * NUM_HEADS):.1f}%)")
    print(f"Positive: {int(pos_counts.sum())}, Negative: {int(neg_counts.sum())}")


if __name__ == "__main__":
    main()
