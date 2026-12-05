"""Reward-sensitive attention heads (the paper's Appendix C.2), with the authors' own code, on our Game of 24 attempts.

    python pilot/attention_heads.py --model DIR --out DIR [--questions N]

The analysis is theirs, unchanged: the functions are imported from authors/analysis/attention_analysis/
(A = analyze_all_questions.py, V = visualize_qwen3_attention.py, P = plot_significant_heads_bar.py).
This file only replaces what their scripts hard-code (data path, model, layers, number of heads), and every
such line says where it comes from. Deviations: PROTOCOL_GAME24.md, 2026-12-05, "Attention heads".

Outputs in --out: heads.csv (per layer and head: r, p, significant, sign), heads_null.csv (the same against
labels that never entered a prompt), summary.json, per_head_json.tar.gz (A's per-head files, A:235-250),
output_list.json (the attempts in the authors' format). The figure: pilot/attention_heads_plot.py.
"""
import argparse
import datetime
import importlib.util
import io
import json
import shutil
import subprocess
import sys
import tarfile
import time
import types
from pathlib import Path

PILOT = Path(__file__).resolve().parent
ROOT = PILOT.parent
AUTHORS = ROOT / "authors" / "analysis" / "attention_analysis"
sys.path.insert(0, str(AUTHORS))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import transformers  # noqa: E402,F401  before the stand-ins below: it looks for matplotlib when imported

# V:8-9 imports matplotlib and seaborn for its plotting CLI (V:208-235), which is not used here; neither is in
# the job's pinned environment. Empty stand-ins let the file import unchanged. P:9 imports matplotlib too.
for _package, _names in (("matplotlib", ("matplotlib", "matplotlib.pyplot")), ("seaborn", ("seaborn",))):
    if importlib.util.find_spec(_package) is None:
        for _name in _names:
            sys.modules[_name] = types.ModuleType(_name)

from analyze_all_questions import extract_responses, find_trial_boundaries, forward_pass_all_heads  # noqa: E402
from plot_significant_heads_bar import ALPHA, compute_correlation  # noqa: E402
from visualize_qwen3_attention import Qwen3AttentionVisualizer  # noqa: E402

SEEDS = (0, 1, 2)
RUN_OF_SEED = "game24_qwen3-8b-bf16_C1_even_s{}_r50"
NUM_TRIALS = 5          # A:161
LABEL_SEED = 0          # A:198 draws unseeded; seeded here so that the run can be repeated
NULL_SEED = 1           # labels that never enter a prompt (not in the paper): the empirical chance level


def git(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, check=True, text=True).stdout


def write_output_list(path):
    """C1's attempts, seeds 0-2, from the results/<run> branches, in the format A:17-53 reads: one list per
    question, one entry per round, with 'generated_text', 'reward' and 'prompt'. A question is a problem x seed."""
    data, questions, runs = [], [], {}
    for seed in SEEDS:
        run = RUN_OF_SEED.format(seed)
        ref = f"refs/remotes/origin/results/{run}"
        subprocess.run(["git", "-C", str(ROOT), "fetch", "-q", "origin", f"+refs/heads/results/{run}:{ref}"],
                       check=False, timeout=180)
        info = json.loads(git("show", f"{ref}:pilot/results/{run}/run.json"))
        assert info["status"] == "completed" and info["condition"] == "C1", f"{run}: {info['status']}"
        runs[run] = git("rev-parse", ref).strip()
        by = {}
        for line in git("show", f"{ref}:pilot/results/{run}/attempts.jsonl").splitlines():
            r = json.loads(line)
            by.setdefault(r["problem"], []).append(r)
        for problem, rows in sorted(by.items()):
            rows.sort(key=lambda r: r["round"])
            # 'generated_text' is the policy's answer, as the memory shows it; 'reward' the judge's total.
            # Neither the reward nor the prompt is used by A: the rewards in the prompt are synthetic (A:198-199).
            data.append([{"generated_text": r["answer"], "reward": r["total"], "prompt": r["question"]} for r in rows])
            questions.append({"seed": seed, "problem": problem, "question": rows[0]["question"]})
    path.write_text(json.dumps(data))
    return questions, runs


def boundary_check(tokenizer, trials, rewards):
    """A:56-73 counts each trial's tokens on its own and adds them up. Tokens can merge across two trials when
    the prompt is tokenized whole: report how far the last boundary is from the true length (0 = aligned)."""
    prompt = "".join(f"<attempt>{t}**Reward**: {r}</attempt>" for t, r in zip(trials, rewards))  # A:101-103
    whole = len(tokenizer(prompt)["input_ids"])
    tokens = [None] * whole
    bounds = find_trial_boundaries(trials, rewards, tokens, tokenizer)
    return whole - bounds[-1][1]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", type=Path, required=True, help="Qwen3-8B, bf16 (A:176-179: Qwen3-32B in 4 bit)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--questions", type=int, default=0, help="first N questions only, for tests")
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    # run.json as the other runs have it: the job reads "status", and copies and pushes the folder
    run_info = {"run_id": out.name, "status": "running", "kind": "attention_heads",
                "started": datetime.datetime.now().isoformat(timespec="seconds"), "argv": sys.argv,
                "git_commit": git("rev-parse", "HEAD").strip(), "git_dirty": bool(git("status", "--porcelain", "--", "pilot"))}
    (out / "run.json").write_text(json.dumps(run_info, indent=2) + "\n")
    json_path = out / "output_list.json"
    questions, runs = write_output_list(json_path)
    n_questions = args.questions or len(questions)

    begin = time.monotonic()
    # A:176-179, with our model, not quantized. device_map=None and .to("cuda"): V's default "auto" needs
    # accelerate, which the pinned environment does not have. V:31-37 otherwise as written: bf16, sdpa.
    visualizer = Qwen3AttentionVisualizer(model_name=str(args.model), device_map=None, load_in_4bit=False)
    visualizer.model.to("cuda")
    load_s = time.monotonic() - begin
    n_layers, n_heads = visualizer.num_layers, visualizer.num_heads
    # A:147 and the paper's last 32 of 64 layers (run_all_layers.sh, P:17): here every layer, -1 to -36; the
    # last half (-1 to -18) is reported apart.
    target_layers = list(range(-1, -n_layers - 1, -1))

    np.random.seed(LABEL_SEED)
    null_rng = np.random.RandomState(NULL_SEED)
    all_results, kept, skipped, misaligned = {}, [], [], []
    begin = time.monotonic()
    # A:186-230, unchanged except the null labels and the bookkeeping lines marked "ours"
    for question_idx in range(n_questions):
        trials, original_rewards = extract_responses(json_path, question_idx=question_idx)
        if len(trials) < NUM_TRIALS:
            skipped.append(questions[question_idx])  # ours
            continue

        test_rewards = np.random.choice([1, 10], size=NUM_TRIALS).tolist()
        baseline_rewards = [1, 1, 1, 1, 1]
        null_rewards = null_rng.choice([1, 10], size=NUM_TRIALS).tolist()  # ours: never in a prompt

        test_results = forward_pass_all_heads(trials[:NUM_TRIALS], test_rewards, visualizer, target_layers)
        baseline_results = forward_pass_all_heads(trials[:NUM_TRIALS], baseline_rewards, visualizer, target_layers)

        for key in test_results:
            if key not in all_results:
                all_results[key] = {"test_attentions": [], "baseline_attentions": [], "adjusted_attentions": [],
                                    "test_rewards": [], "null_rewards": []}
            test_att = np.array(test_results[key])
            base_att = np.array(baseline_results[key])
            adjusted = (test_att - base_att).tolist()
            all_results[key]["test_attentions"].append(test_results[key])
            all_results[key]["baseline_attentions"].append(baseline_results[key])
            all_results[key]["adjusted_attentions"].append(adjusted)
            all_results[key]["test_rewards"].append(test_rewards)
            all_results[key]["null_rewards"].append(null_rewards)  # ours
        kept.append({**questions[question_idx], "test_rewards": test_rewards, "null_rewards": null_rewards})  # ours
        misaligned.append(boundary_check(visualizer.tokenizer, trials[:NUM_TRIALS], test_rewards))  # ours
        if question_idx % 10 == 0 or question_idx == n_questions - 1:
            print(f"question {question_idx + 1}/{n_questions}: {time.monotonic() - begin:.0f} s", flush=True)
    forward_s = time.monotonic() - begin

    # A:233-250: one JSON per layer and head, same keys (plus null_rewards_per_question), kept in one archive
    heads_dir = out / "per_head_json"
    heads_dir.mkdir(exist_ok=True)
    rows, null_rows = [], []
    for (layer_idx, head_idx), data in sorted(all_results.items(), key=lambda kv: (-kv[0][0], kv[0][1])):
        output = {
            "num_questions_processed": len(data["adjusted_attentions"]),
            "num_trials_per_question": NUM_TRIALS,
            "test_rewards_per_question": data["test_rewards"],
            "baseline_rewards": [1, 1, 1, 1, 1],
            "raw_attentions": data["test_attentions"],
            "baseline_attentions": data["baseline_attentions"],
            "adjusted_attentions": data["adjusted_attentions"],
            "null_rewards_per_question": data["null_rewards"],
        }
        path = heads_dir / f"attention_analysis_layer_{layer_idx}_head_{head_idx}.json"
        path.write_text(json.dumps(output))
        # P:22-44 and P:73-80: Pearson over all questions x trials, significant if p < 0.05, positive if r > 0
        for target, kind in ((rows, "test_rewards_per_question"), (null_rows, "null_rewards_per_question")):
            if kind == "test_rewards_per_question":
                r, p = compute_correlation(path)
            else:  # the same function, on a copy whose rewards are the null labels
                tmp = out / "null_tmp.json"
                tmp.write_text(json.dumps({**output, "test_rewards_per_question": data["null_rewards"]}))
                r, p = compute_correlation(tmp)
            target.append({"layer": layer_idx, "layer_index": n_layers + layer_idx, "head": head_idx,
                           "r": float(r), "p": float(p), "significant": int(p < ALPHA),
                           "sign": "positive" if r > 0 else "negative",
                           "in_last_half": int(layer_idx >= -(n_layers // 2))})
    (out / "null_tmp.json").unlink(missing_ok=True)
    with tarfile.open(out / "per_head_json.tar.gz", "w:gz") as tar:
        tar.add(heads_dir, arcname="per_head_json")
    shutil.rmtree(heads_dir)  # kept in the archive only: the job pushes every file of the folder

    fields = ["layer", "layer_index", "head", "r", "p", "significant", "sign", "in_last_half"]
    for name, table in (("heads.csv", rows), ("heads_null.csv", null_rows)):
        text = io.StringIO()
        text.write(",".join(fields) + "\n")
        for row in table:
            text.write(",".join(f"{row[k]:.6g}" if isinstance(row[k], float) else str(row[k]) for k in fields) + "\n")
        (out / name).write_text(text.getvalue())

    def count(table, half):
        sel = [r for r in table if r["in_last_half"] or not half]
        sig = [r for r in sel if r["significant"]]
        pos = sum(r["sign"] == "positive" for r in sig)
        return {"heads": len(sel), "significant": len(sig), "positive": pos, "negative": len(sig) - pos,
                "share_significant": len(sig) / len(sel) if sel else None}

    summary = {
        "paper": "Appendix C.2, Fig. 16: reward-sensitive heads, authors/analysis/attention_analysis",
        "model": str(args.model), "layers": n_layers, "heads_per_layer": n_heads,
        "last_half": f"-1 to -{n_layers // 2}", "alpha": ALPHA, "nominal_heads_per_layer": n_heads * ALPHA,
        "questions": len(kept), "skipped_questions": skipped, "trials_per_question": NUM_TRIALS,
        "observations_per_head": len(kept) * NUM_TRIALS,
        "last_half_layers": {"labels": count(rows, True), "null": count(null_rows, True)},
        "all_layers": {"labels": count(rows, False), "null": count(null_rows, False)},
        "label_seed": LABEL_SEED, "null_seed": NULL_SEED,
        "high_reward_share": float(np.mean([r == 10 for q in kept for r in q["test_rewards"]])),
        "trial_boundaries_off_by_tokens": {"aligned_questions": sum(m == 0 for m in misaligned),
                                          "max": max(misaligned) if misaligned else None,
                                          "min": min(misaligned) if misaligned else None},
        "source_runs": runs, "questions_list": kept,
        "model_load_s": round(load_s, 1), "forward_s": round(forward_s, 1),
        "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
        "transformers": __import__("transformers").__version__,
    }
    revision = args.model / "REVISION"
    summary["model_revision"] = revision.read_text().strip() if revision.exists() else None
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for half, key in ((True, "last_half_layers"), (False, "all_layers")):
        a, b = summary[key]["labels"], summary[key]["null"]
        print(f"{key}: {a['significant']}/{a['heads']} significant ({a['positive']} +, {a['negative']} -), "
              f"null {b['significant']}/{b['heads']}")
    print(f"{len(kept)} questions, {forward_s:.0f} s of forward passes, model load {load_s:.0f} s")
    run_info.update(status="completed" if not args.questions else "test",
                    finished=datetime.datetime.now().isoformat(timespec="seconds"))
    (out / "run.json").write_text(json.dumps(run_info, indent=2) + "\n")


if __name__ == "__main__":
    main()
