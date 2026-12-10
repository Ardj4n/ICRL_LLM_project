"""Token-level attention for 3 examples of the attention-head run: the data behind pilot/attention_highlight_render.py.

    python pilot/attention_highlight.py --model DIR --out DIR [--heads-run DIR] [--fake]

No new analysis: the same prompts, labels, model, attention code and query positions as pilot/attention_heads.py,
whose run (branch results/attention-heads_qwen3-8b-bf16_C1_even_s012) gives the inputs. A, V: as in that file.

Which attention is read (A:83-85): for trial i, the row of the trial's own last token (query = end_i - 1, the ">"
of "</attempt>"), over the trial's own tokens [start_i, end_i), with the boundaries of A:56-73 (called at A:112).
Here the whole row of that query is kept, so the renderer can colour every token the analysis averages, and say
how much of the query's attention goes outside the trial.

Examples, fixed rule: in the analysis's question order (seed, then problem), the first 3 whose 5 test labels
have at least two 1s and two 10s. Views: the strongest positive and negative head of the last half (largest
and smallest r in heads.csv), and the mean over all significant positive / negative heads of the last half.

--fake: no model, made-up attention with the real tokenizer (--model is then the tokenizer folder), to test
the renderer. Output: highlight.json, run.json.
"""
import argparse
import csv
import datetime
import importlib.util
import io
import json
import subprocess
import sys
import tarfile
import time
import types
import zlib
from pathlib import Path

PILOT = Path(__file__).resolve().parent
ROOT = PILOT.parent
AUTHORS = ROOT / "authors" / "analysis" / "attention_analysis"
sys.path.insert(0, str(AUTHORS))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import transformers  # noqa: E402,F401  before the stand-ins: it looks for matplotlib when imported

for _package, _names in (("matplotlib", ("matplotlib", "matplotlib.pyplot")), ("seaborn", ("seaborn",))):
    if importlib.util.find_spec(_package) is None:  # as in attention_heads.py:36-41
        for _name in _names:
            sys.modules[_name] = types.ModuleType(_name)

from analyze_all_questions import extract_responses, extract_trial_attentions, find_trial_boundaries  # noqa: E402

HEADS_RUN = "attention-heads_qwen3-8b-bf16_C1_even_s012"
NUM_TRIALS = 5            # A:161
BASELINE = [1, 1, 1, 1, 1]  # A:199
EXAMPLES = 3
MAX_LENGTH = 131072       # A:106


def git(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, check=True, text=True).stdout


def heads_run_files(local):
    """output_list.json, summary.json, heads.csv and the per-head archive of the attention-heads run."""
    names = ("output_list.json", "summary.json", "heads.csv", "per_head_json.tar.gz")
    if local:
        return {n: (local / n).read_bytes() for n in names}, None
    ref = f"refs/remotes/origin/results/{HEADS_RUN}"
    subprocess.run(["git", "-C", str(ROOT), "fetch", "-q", "origin", f"+refs/heads/results/{HEADS_RUN}:{ref}"],
                   check=False, timeout=180)
    files = {n: subprocess.run(["git", "-C", str(ROOT), "show", f"{ref}:pilot/results/{HEADS_RUN}/{n}"],
                               capture_output=True, check=True).stdout for n in names}
    return files, git("rev-parse", ref).strip()


def prompt_of(texts, rewards):
    """A:101-103, as written."""
    prompt = ""
    for text, reward in zip(texts, rewards):
        prompt += f"<attempt>{text}**Reward**: {reward}</attempt>"
    return prompt


def choose_views(heads_csv):
    rows = list(csv.DictReader(io.StringIO(heads_csv)))
    sig = [(int(r["layer"]), int(r["head"]), float(r["r"])) for r in rows
           if r["in_last_half"] == "1" and r["significant"] == "1"]
    pos = sorted([s for s in sig if s[2] > 0], key=lambda s: -s[2])
    neg = sorted([s for s in sig if s[2] <= 0], key=lambda s: s[2])
    return [
        {"key": "pos_head", "title": f"Strongest positive head of the last half: layer {pos[0][0]}, head {pos[0][1]} "
                                     f"(r = {pos[0][2]:+.3f})", "heads": [pos[0][:2]], "r": pos[0][2]},
        {"key": "neg_head", "title": f"Strongest negative head of the last half: layer {neg[0][0]}, head {neg[0][1]} "
                                     f"(r = {neg[0][2]:+.3f})", "heads": [neg[0][:2]], "r": neg[0][2]},
        {"key": "pos_mean", "title": f"Mean over the {len(pos)} significant positive heads of the last half",
         "heads": [s[:2] for s in pos]},
        {"key": "neg_mean", "title": f"Mean over the {len(neg)} significant negative heads of the last half",
         "heads": [s[:2] for s in neg]},
    ]


class FakeVisualizer:
    """Stands in for V's Qwen3AttentionVisualizer: the real tokenizer, made-up causal attention with a sink on
    the first token and, for half of the heads, more weight on the reward digits of a trial labelled 10."""

    num_layers, num_heads = 36, 32

    def __init__(self, tokenizer_dir):
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(str(tokenizer_dir))

    def get_attention_weights(self, prompt, max_length, target_layers):
        ids = self.tokenizer(prompt, max_length=max_length, truncation=True)["input_ids"]
        tokens = self.tokenizer.convert_ids_to_tokens(ids)
        n = len(ids)
        digits = np.array([t.isdigit() for t in tokens])
        tens = np.array([tokens[i] == "0" and i > 0 and tokens[i - 1] == "1" for i in range(n)])
        rng = np.random.RandomState(zlib.crc32(prompt.encode()))

        class Lazy(dict):
            def __missing__(_, layer):
                logits = rng.normal(0, 1, (self.num_heads, n, n))
                logits[:, :, 0] += 4.0
                sign = np.where(np.arange(self.num_heads) % 2 == 0, 1.0, -1.0)[:, None, None]
                logits += sign * (1.5 * digits + 2.0 * (tens | np.roll(tens, -1)))[None, None, :]
                logits[:, np.triu(np.ones((n, n), bool), 1)] = -np.inf
                w = np.exp(logits - logits.max(-1, keepdims=True))
                return torch.tensor(w / w.sum(-1, keepdims=True))[None].float()

        return Lazy(), tokens


def forward(visualizer, texts, rewards, target_layers):
    """A:94-128 with the whole row of each query kept. Returns the prompt's tokens and boundaries, the analysis's
    per-trial values for every head (A:125-128), and the query rows for every head."""
    prompt = prompt_of(texts, rewards)
    attentions, tokens = visualizer.get_attention_weights(prompt, max_length=MAX_LENGTH, target_layers=target_layers)
    bounds = find_trial_boundaries(texts, rewards, tokens, visualizer.tokenizer)  # A:112-114
    queries = [end - 1 for _, end in bounds]  # A:83
    enc = visualizer.tokenizer(prompt, max_length=MAX_LENGTH, truncation=True, return_offsets_mapping=True)
    assert visualizer.tokenizer.convert_ids_to_tokens(enc["input_ids"]) == list(tokens), "offsets for other tokens"
    values, rows = {}, {}
    for layer in target_layers:
        layer_att = attentions[layer]
        for head in range(layer_att.shape[1]):
            head_np = layer_att[0, head].cpu().float().numpy()   # A:124
            values[layer, head] = extract_trial_attentions(head_np, bounds, len(texts))  # A:125-127
            rows[layer, head] = [head_np[q, :q + 1] for q in queries]
    del attentions
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    special = set(visualizer.tokenizer.all_special_ids)
    prompt_info = {"text": prompt, "ids": enc["input_ids"], "tokens": list(tokens),
                   "offsets": [list(o) for o in enc["offset_mapping"]], "boundaries": [list(b) for b in bounds],
                   "queries": queries, "special": [i for i, t in enumerate(enc["input_ids"]) if t in special],
                   "query_tokens": [tokens[q] for q in queries]}
    return prompt_info, values, rows


def stored_values(archive_bytes):
    """The analysis's own per-trial values (A:241-243), from per_head_json.tar.gz: (layer, head) -> dict."""
    out = {}
    with tarfile.open(fileobj=io.BytesIO(archive_bytes)) as tar:
        for member in tar.getmembers():
            if member.name.endswith(".json"):
                parts = Path(member.name).stem.split("_")
                d = json.load(tar.extractfile(member))
                out[int(parts[3]), int(parts[5])] = (d["raw_attentions"], d["baseline_attentions"])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", type=Path, required=True, help="Qwen3-8B, bf16; with --fake, its tokenizer only")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--heads-run", type=Path, help="a local copy of the attention-heads run (default: its branch)")
    parser.add_argument("--fake", action="store_true", help="made-up attention, no model: tests the renderer")
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    run_info = {"run_id": out.name, "status": "running", "kind": "attention_highlight", "fake": args.fake,
                "started": datetime.datetime.now().isoformat(timespec="seconds"), "argv": sys.argv,
                "git_commit": git("rev-parse", "HEAD").strip(), "git_dirty": bool(git("status", "--porcelain", "--", "pilot"))}
    (out / "run.json").write_text(json.dumps(run_info, indent=2) + "\n")

    files, heads_commit = heads_run_files(args.heads_run)
    summary = json.loads(files["summary.json"])
    # questions_list holds the kept questions only; with none skipped its index is that of output_list.json
    assert not summary["skipped_questions"], "questions were skipped: indices differ"
    json_path = out / "output_list.json"   # A's input format; written to a file because A:33-36 reads a path
    json_path.write_bytes(files["output_list.json"])
    views = choose_views(files["heads.csv"].decode())
    for v in views:
        print(v["title"])

    # the fixed rule; the labels are those the analysis drew (summary.json, questions_list)
    chosen = [i for i, q in enumerate(summary["questions_list"])
              if 2 <= sum(r == 10 for r in q["test_rewards"]) <= NUM_TRIALS - 2][:EXAMPLES]
    print("examples (question index in the analysis):", chosen)

    begin = time.monotonic()
    if args.fake:
        visualizer = FakeVisualizer(args.model)
    else:  # as attention_heads.py:114-115
        from visualize_qwen3_attention import Qwen3AttentionVisualizer
        visualizer = Qwen3AttentionVisualizer(model_name=str(args.model), device_map=None, load_in_4bit=False)
        visualizer.model.to("cuda")
    load_s = time.monotonic() - begin
    target_layers = list(range(-1, -visualizer.num_layers - 1, -1))   # as attention_heads.py:120: every layer
    stored = stored_values(files["per_head_json.tar.gz"])

    examples, max_diff = [], 0.0
    begin = time.monotonic()
    for question_idx in chosen:
        q = summary["questions_list"][question_idx]
        trials, _ = extract_responses(json_path, question_idx=question_idx)   # A:192
        texts = trials[:NUM_TRIALS]                                             # A:204
        ex = {"question_idx": question_idx, "seed": q["seed"], "problem": q["problem"], "question": q["question"],
              "test_rewards": q["test_rewards"], "baseline_rewards": BASELINE, "prompts": {}, "views": {}}
        rows = {}
        for kind, rewards, k in (("test", q["test_rewards"], 0), ("baseline", BASELINE, 1)):
            info, values, rows[kind] = forward(visualizer, texts, rewards, target_layers)
            ex["prompts"][kind] = info
            # the analysis's stored values for this question (same index: no question was skipped), against these
            for key, vals in values.items():
                diff = np.abs(np.array(vals) - np.array(stored[key][k][question_idx]))
                max_diff = max(max_diff, float(diff.max()))
        for v in views:
            heads = [tuple(h) for h in v["heads"]]
            ex["views"][v["key"]] = {
                kind: [np.mean([rows[kind][h][i] for h in heads], axis=0).astype(np.float32).tolist()
                       for i in range(NUM_TRIALS)] for kind in ("test", "baseline")}
        examples.append(ex)
        print(f"question {question_idx}: seed {q['seed']}, problem {q['problem']}, labels {q['test_rewards']}, "
              f"{len(ex['prompts']['test']['ids'])} tokens, {time.monotonic() - begin:.0f} s", flush=True)
    forward_s = time.monotonic() - begin

    data = {"query_rule": "per trial, the row of the trial's own last token (A:83-85), boundaries A:56-73",
            "heads_run": HEADS_RUN, "heads_run_commit": heads_commit, "views": views, "examples": examples,
            "selection_rule": "first 3 questions in the analysis's order with >= 2 labels 1 and >= 2 labels 10",
            "reproduces_stored_values_max_abs_diff": max_diff if not args.fake else None,
            "model": str(args.model), "model_load_s": round(load_s, 1), "forward_s": round(forward_s, 1),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "torch": torch.__version__, "transformers": transformers.__version__}
    revision = args.model / "REVISION"
    data["model_revision"] = revision.read_text().strip() if revision.exists() else None
    (out / "highlight.json").write_text(json.dumps(data))
    json_path.unlink()
    print(f"per-trial values against the analysis's stored ones: max |difference| {max_diff:.3g}"
          + (" (fake attention: meaningless)" if args.fake else ""))
    print(f"{len(examples)} examples, {forward_s:.0f} s of forward passes, model load {load_s:.0f} s")
    run_info.update(status="completed" if not args.fake else "test",
                    finished=datetime.datetime.now().isoformat(timespec="seconds"))
    (out / "run.json").write_text(json.dumps(run_info, indent=2) + "\n")


if __name__ == "__main__":
    main()
