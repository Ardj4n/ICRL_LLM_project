"""A minimal pair for the poster: one head, one trial, its own label 1 against 10, everything else equal.

    python pilot/attention_minimal_pair.py --model DIR --out DIR [--heads-run DIR] [--fake]

No new analysis. Inputs from the attention-heads run (pilot/attention_heads.py), as in attention_highlight.py:
the same prompts (A:101-103), labels, model, attention code and layers (every layer eager, as the analysis).

- Head: (-18, 26), the strongest of the last half (r = -0.583 in heads.csv; checked below).
- Trial, fixed rule: among the analysis's trials with label 10 in the test prompt, the largest |adjusted| of
  this head (per_head_json.tar.gz); its rank among all trials and the median |adjusted| are recorded.
- Two prompts: the question's test prompt (B, the trial's label 10) and the same with that label 1 (A).
- Query: the analysis's (A:83, from the spans of A:56-73) in each prompt. Trial tokens: the exact ones, from the
  tokenizer's offsets (the analysis's spans drift, see PROTOCOL_GAME24.md, 2026-12-10).

Output: minimal_pair.json, run.json. Figure: pilot/attention_minimal_pair_render.py. --fake: made-up attention,
--model is then the tokenizer folder.
"""
import argparse
import csv
import datetime
import io
import json
import statistics
import sys
import time
from pathlib import Path

import attention_highlight as ah   # the same inputs, stand-ins and fake model as the highlight figures
import numpy as np
import torch
import transformers
from analyze_all_questions import extract_responses, find_trial_boundaries

LAYER, HEAD = -18, 26
NUM_TRIALS = ah.NUM_TRIALS


def trial_chars(texts, rewards, i):
    """[start, end) of trial i in the prompt, and of its reward number, in characters (A:101-103)."""
    start = sum(len(f"<attempt>{t}**Reward**: {r}</attempt>") for t, r in zip(texts[:i], rewards[:i]))
    whole = f"<attempt>{texts[i]}**Reward**: {rewards[i]}</attempt>"
    number_end = start + len(whole) - len("</attempt>")
    return (start, start + len(whole)), (number_end - len(str(rewards[i])), number_end)


def overlapping(offsets, lo, hi):
    return [t for t, (a, b) in enumerate(offsets) if a < hi and b > lo]


def one_prompt(visualizer, texts, rewards, i, target_layers):
    prompt = ah.prompt_of(texts, rewards)
    attentions, tokens = visualizer.get_attention_weights(prompt, max_length=ah.MAX_LENGTH, target_layers=target_layers)
    bounds = find_trial_boundaries(texts, rewards, tokens, visualizer.tokenizer)   # A:112-114
    query = bounds[i][1] - 1                                                       # A:83
    row = attentions[LAYER][0, HEAD].cpu().float().numpy()[query, :query + 1]
    enc = visualizer.tokenizer(prompt, max_length=ah.MAX_LENGTH, truncation=True, return_offsets_mapping=True)
    assert visualizer.tokenizer.convert_ids_to_tokens(enc["input_ids"]) == list(tokens)
    offsets = [list(o) for o in enc["offset_mapping"]]
    (c0, c1), (n0, n1) = trial_chars(texts, rewards, i)
    assert prompt[n0:n1] == str(rewards[i]) and prompt[c0:c1].startswith("<attempt>")
    s, e = bounds[i]
    del attentions
    return {"text": prompt, "rewards": rewards, "ids": enc["input_ids"], "tokens": list(tokens), "offsets": offsets,
            "trial_chars": [c0, c1], "reward_chars": [n0, n1],
            "trial_tokens": overlapping(offsets, c0, c1), "reward_tokens": overlapping(offsets, n0, n1),
            "query": query, "query_token": tokens[query], "analysis_span": [s, e],
            "row": row.astype(np.float32).tolist(),
            "analysis_value": float(row[s:e].mean())}   # A:84-85 for this head, trial and prompt


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", type=Path, required=True, help="Qwen3-8B, bf16; with --fake, its tokenizer only")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--heads-run", type=Path, help="a local copy of the attention-heads run (default: its branch)")
    parser.add_argument("--fake", action="store_true", help="made-up attention, no model: tests the renderer")
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    run_info = {"run_id": out.name, "status": "running", "kind": "attention_minimal_pair", "fake": args.fake,
                "started": datetime.datetime.now().isoformat(timespec="seconds"), "argv": sys.argv,
                "git_commit": ah.git("rev-parse", "HEAD").strip(),
                "git_dirty": bool(ah.git("status", "--porcelain", "--", "pilot"))}
    (out / "run.json").write_text(json.dumps(run_info, indent=2) + "\n")

    files, heads_commit = ah.heads_run_files(args.heads_run)
    summary = json.loads(files["summary.json"])
    assert not summary["skipped_questions"], "questions were skipped: indices differ"
    rows = list(csv.DictReader(io.StringIO(files["heads.csv"].decode())))
    last_half = [r for r in rows if r["in_last_half"] == "1" and r["significant"] == "1"]
    strongest = max(last_half, key=lambda r: abs(float(r["r"])))
    assert (int(strongest["layer"]), int(strongest["head"])) == (LAYER, HEAD), strongest
    stored = ah.stored_values(files["per_head_json.tar.gz"])[LAYER, HEAD]   # (raw, baseline) per question x trial

    # the rule: largest |adjusted| among the label-10 trials; rank among all trials
    trials = [(abs(raw - base), q, i) for q, (rq, bq) in enumerate(zip(*stored)) for i, (raw, base) in enumerate(zip(rq, bq))]
    labels = [q["test_rewards"] for q in summary["questions_list"]]
    chosen = max(t for t in trials if labels[t[1]][t[2]] == 10)
    ranked = sorted(trials, reverse=True)
    _, question_idx, trial = chosen
    q = summary["questions_list"][question_idx]
    selection = {
        "rule": "among the analysis's trials with label 10 in the test prompt, the largest |adjusted| of this head",
        "question_idx": question_idx, "seed": q["seed"], "problem": q["problem"], "question": q["question"],
        "trial": trial + 1, "test_labels": labels[question_idx],
        "adjusted": stored[0][question_idx][trial] - stored[1][question_idx][trial],
        "rank_abs_adjusted": ranked.index(chosen) + 1, "trials": len(trials),
        "label10_trials": sum(labels[t[1]][t[2]] == 10 for t in trials),
        "median_abs_adjusted": statistics.median(t[0] for t in trials)}
    print(json.dumps(selection, indent=1))

    json_path = out / "output_list.json"
    json_path.write_bytes(files["output_list.json"])
    texts = extract_responses(json_path, question_idx=question_idx)[0][:NUM_TRIALS]   # A:192, A:204
    json_path.unlink()

    begin = time.monotonic()
    if args.fake:
        visualizer = ah.FakeVisualizer(args.model)
    else:  # as attention_heads.py:114-115
        from visualize_qwen3_attention import Qwen3AttentionVisualizer
        visualizer = Qwen3AttentionVisualizer(model_name=str(args.model), device_map=None, load_in_4bit=False)
        visualizer.model.to("cuda")
    load_s = time.monotonic() - begin
    target_layers = list(range(-1, -visualizer.num_layers - 1, -1))   # every layer, as the analysis

    begin = time.monotonic()
    with_10 = labels[question_idx]
    with_1 = [1 if k == trial else r for k, r in enumerate(with_10)]
    pair = {"label_1": one_prompt(visualizer, texts, with_1, trial, target_layers),
            "label_10": one_prompt(visualizer, texts, with_10, trial, target_layers)}
    forward_s = time.monotonic() - begin
    # label_10 is the analysis's test prompt: its value for this trial must be the stored one
    diff = abs(pair["label_10"]["analysis_value"] - stored[0][question_idx][trial])
    print(f"stored raw value reproduced: |difference| {diff:.3g}" + (" (fake attention: meaningless)" if args.fake else ""))

    data = {"layer": LAYER, "head": HEAD, "r": float(strongest["r"]), "selection": selection, "pair": pair,
            "reproduces_stored_raw_abs_diff": None if args.fake else diff,
            "heads_run": ah.HEADS_RUN, "heads_run_commit": heads_commit,
            "heads_share": {k: summary["last_half_layers"][k]["share_significant"] for k in ("labels", "null")},
            "model": str(args.model), "model_load_s": round(load_s, 1), "forward_s": round(forward_s, 1),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "torch": torch.__version__, "transformers": transformers.__version__}
    revision = args.model / "REVISION"
    data["model_revision"] = revision.read_text().strip() if revision.exists() else None
    (out / "minimal_pair.json").write_text(json.dumps(data))
    print(f"2 forward passes, {forward_s:.0f} s, model load {load_s:.0f} s")
    run_info.update(status="completed" if not args.fake else "test",
                    finished=datetime.datetime.now().isoformat(timespec="seconds"))
    (out / "run.json").write_text(json.dumps(run_info, indent=2) + "\n")


if __name__ == "__main__":
    main()
