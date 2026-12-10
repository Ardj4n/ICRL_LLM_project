"""One C1 prompt with 3 attempts in memory, and the attention from its last token: the data for one plain figure.

    python pilot/prompt_attention.py --model DIR --out DIR [--attempts FILE] [--fake]

Prompt: rebuilt with C1's own code path (the authors' file patched as in every run, patches.py), restoring the
memory from the run's records exactly as a resumed run does (attempts.restore_memory), and checked against the
stored prompt_sha. Then the chat template as in the runs (run_game24_pilot.py, _format_prompts: thinking off).

Problem, fixed rule: C1, seed 0, the first problem in index order whose 3 attempts in memory (rounds 0-2) have
three different totals and whose round-3 answer is solved (strict checker); without one, the solved condition
is dropped. Round 3 is an exploit round in C1.

Attention: one forward pass, Qwen3-8B bf16, eager attention in every layer (the authors' Qwen3AttentionVisualizer,
every layer as a target, as pilot/attention_heads.py). Query: the last token of the templated prompt, from which
the first answer token is generated. Value per token: its attention from the query, mean over the 32 heads of
each of the last 18 of 36 layers. Runs on CPU or GPU. --fake: made-up values, --model is then the tokenizer folder.

Output: prompt_attention.json, run.json. Figure: pilot/prompt_attention_render.py.
"""
import argparse
import datetime
import hashlib
import json
import os
import subprocess
import sys
import time
import types
from pathlib import Path

PILOT = Path(__file__).resolve().parent
ROOT = PILOT.parent
sys.path.insert(0, str(PILOT))

RUN = "game24_qwen3-8b-bf16_C1_even_s0_r50"
ROUND = 3


class Captured(Exception):
    pass


def rebuild(attempts_path, problem):
    """In a separate process (the fake modules replace transformers): the round-3 policy prompt of `problem`."""
    import attempts
    import conditions
    import fake_backend
    import patches
    import run_game24_pilot as pilot

    rows = [json.loads(line) for line in Path(attempts_path).read_text(encoding="utf-8").splitlines()]
    mine = sorted((r for r in rows if r["problem"] == problem), key=lambda r: r["round"])
    question = mine[0]["question"]
    fake_backend.install()                                   # no model, no ToT: only the prompt is wanted
    sys.modules["tot.tasks"].get_task = lambda _: types.SimpleNamespace(
        get_input=lambda idx: question if idx == problem else None)

    class LLM:
        def __init__(self, **_):
            pass

        def generate(self, prompts, sampling_params, **_):
            raise Captured(prompts)

    sys.modules["vllm"].LLM = LLM
    source, sha = patches.patched_source(pilot.AUTHORS_FILE.read_bytes().replace(b"\r\n", b"\n").decode("utf-8"), "C1")
    hooks = conditions.Hooks("C1", 0, conditions.PRIMARY_ROUNDS)

    def restore(samples):
        hooks.problem_of[samples[0]["question"]] = problem
        attempts.restore_memory(samples, [[r] for r in mine[:ROUND]])

    os.chdir(pilot.AUTHORS_DIR)   # the authors read game24_3steps.txt from the working directory
    module = pilot.import_authors_module(source, PROBLEM_OFFSETS=[problem - 900], START_ROUND=ROUND,
                                         RESTORE_MEMORY=restore, HOOKS=hooks)
    import tempfile
    pilot.redirect_writes(module, Path(tempfile.mkdtemp()))   # nothing is written before the capture
    import contextlib
    import io
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            module.evaluate_checkpoint(base_model_id="none", n=ROUND + 1)
    except Captured as got:
        prompt = got.args[0][0]
    else:
        raise SystemExit("no policy call")
    return {"prompt": prompt, "patched_source_sha256": sha, "mode": hooks.log[problem]["mode"],
            "memory_len": hooks.log[problem]["memory_len"]}


def choose(rows):
    from strict_checker import solved
    by = {}
    for r in rows:
        by.setdefault(r["problem"], {})[r["round"]] = r
    distinct = [p for p in sorted(by) if len({float(by[p][k]["total"]) for k in range(ROUND)}) == ROUND]
    good = [p for p in distinct if solved(by[p][ROUND]["answer"], by[p][ROUND]["question"])]
    return (good or distinct)[0], bool(good), by


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", type=Path, required=True, help="Qwen3-8B, bf16; with --fake, its tokenizer only")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--attempts", type=Path, help="C1 seed 0's attempts.jsonl (default: its results branch)")
    parser.add_argument("--fake", action="store_true")
    parser.add_argument("--rebuild", nargs=2, metavar=("ATTEMPTS", "PROBLEM"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.rebuild:
        print(json.dumps(rebuild(args.rebuild[0], int(args.rebuild[1]))))
        return

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    git = lambda *a: subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True).stdout  # noqa: E731
    run_info = {"run_id": out.name, "status": "running", "kind": "prompt_attention", "fake": args.fake,
                "started": datetime.datetime.now().isoformat(timespec="seconds"), "argv": sys.argv,
                "git_commit": git("rev-parse", "HEAD").strip(), "git_dirty": bool(git("status", "--porcelain", "--", "pilot"))}
    (out / "run.json").write_text(json.dumps(run_info, indent=2) + "\n")
    path = args.attempts
    if path is None:
        ref = f"refs/remotes/origin/results/{RUN}"
        subprocess.run(["git", "-C", str(ROOT), "fetch", "-q", "origin", f"+refs/heads/results/{RUN}:{ref}"], check=False)
        path = out / "c1_attempts.jsonl"
        path.write_text(git("show", f"{ref}:pilot/results/{RUN}/attempts.jsonl"), encoding="utf-8")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert {r["condition"] for r in rows} == {"C1"} and {r["seed"] for r in rows} == {0}
    problem, solved_rule, by = choose(rows)
    built = json.loads(subprocess.run([sys.executable, __file__, "--model", ".", "--out", ".", "--rebuild", str(path), str(problem)],
                                      capture_output=True, text=True, check=True).stdout.splitlines()[-1])
    if path.parent == out:
        path.unlink()
    prompt, stored = built["prompt"], by[problem][ROUND]["prompt_sha"]
    sha = hashlib.sha256(prompt.encode()).hexdigest()[:12]
    assert sha == stored, f"rebuilt prompt {sha} is not the stored {stored}"
    assert built["mode"] == "exploit" and built["memory_len"] == ROUND
    print(f"problem {problem}: prompt rebuilt, sha {sha} = stored; mode {built['mode']}, memory {built['memory_len']}")

    import numpy as np
    import torch
    import transformers
    begin = time.monotonic()
    if args.fake:
        tokenizer, model = transformers.AutoTokenizer.from_pretrained(str(args.model)), None
    else:
        sys.path.insert(0, str(ROOT / "authors" / "analysis" / "attention_analysis"))
        for name in ("matplotlib", "matplotlib.pyplot", "seaborn"):   # as attention_heads.py:36-41
            sys.modules.setdefault(name, types.ModuleType(name))
        from visualize_qwen3_attention import Qwen3AttentionVisualizer
        visualizer = Qwen3AttentionVisualizer(model_name=str(args.model), device_map=None, load_in_4bit=False)
        if torch.cuda.is_available():
            visualizer.model.to("cuda")
        tokenizer, model = visualizer.tokenizer, visualizer.model
    load_s = time.monotonic() - begin
    # run_game24_pilot.py, _format_prompts, policy: the model's template, thinking off
    text = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)
    enc = tokenizer(text, return_offsets_mapping=True)
    ids, n = enc["input_ids"], len(enc["input_ids"])
    tokens = tokenizer.convert_ids_to_tokens(ids)
    special = sorted(i for i, t in enumerate(ids) if t in set(tokenizer.all_special_ids)
                     or (t in tokenizer.added_tokens_decoder and tokenizer.added_tokens_decoder[t].special))
    layers = 36
    last_half = list(range(-1, -layers // 2 - 1, -1))
    begin = time.monotonic()
    if args.fake:
        rng = np.random.RandomState(0)
        logits = rng.normal(0, 1, n) + 1.5 * np.array([t.strip("Ġ").isdigit() for t in tokens])
        logits[0] += 6
        logits[special] += 2
        per_layer = {l: np.exp(logits) / np.exp(logits).sum() for l in last_half}
    else:
        attentions, check = visualizer.get_attention_weights(text, max_length=131072,
                                                             target_layers=list(range(-1, -layers - 1, -1)))
        assert list(check) == tokens
        per_layer = {l: attentions[l][0, :, -1, :].float().mean(0).cpu().numpy() for l in last_half}  # heads' mean
        del attentions
    forward_s = time.monotonic() - begin
    values = np.mean([per_layer[l] for l in last_half], axis=0)
    r3 = by[problem][ROUND]
    data = {"run": RUN, "problem": problem, "question": r3["question"], "round": ROUND, "mode": built["mode"],
            "rule": "C1, seed 0: first problem in index order whose 3 attempts in memory have different totals"
                    + (" and whose round-3 answer is solved (strict)" if solved_rule else " (none solved: dropped)"),
            "memory_totals": [by[problem][k]["total"] for k in range(ROUND)],
            "round3_answer": r3["answer"], "round3_total": r3["total"], "prompt_sha": sha,
            "patched_source_sha256": built["patched_source_sha256"],
            "layers": last_half, "heads": "all 32, mean", "query": n - 1, "query_token": tokens[-1],
            "text": text, "ids": ids, "tokens": tokens, "offsets": [list(o) for o in enc["offset_mapping"]],
            "special": special, "values": values.astype(np.float32).tolist(),
            "model": str(args.model), "model_load_s": round(load_s, 1), "forward_s": round(forward_s, 1),
            "device": "cuda" if (model is not None and next(model.parameters()).is_cuda) else "cpu",
            "torch": torch.__version__, "transformers": transformers.__version__}
    revision = args.model / "REVISION"
    data["model_revision"] = revision.read_text().strip() if revision.exists() else None
    (out / "prompt_attention.json").write_text(json.dumps(data))
    print(f"{n} tokens, forward {forward_s:.0f} s on {data['device']}, load {load_s:.0f} s")
    run_info.update(status="completed" if not args.fake else "test",
                    finished=datetime.datetime.now().isoformat(timespec="seconds"))
    (out / "run.json").write_text(json.dumps(run_info, indent=2) + "\n")


if __name__ == "__main__":
    main()
