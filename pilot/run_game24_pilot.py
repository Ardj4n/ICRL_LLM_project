"""Run the authors' Game of 24 experiment unchanged and measure what it costs.

authors/experiments/game24/game24_icrl.py is imported as it is. Before the
import, vllm.LLM is replaced by a wrapper that overrides the hard-coded model,
GPU count and seed, and times every generate call. After the import, the module's
`open` and `os` are replaced so that its hard-coded output path lands in pilot/runs/.

Measurements are flushed after every call, so they survive a killed session.
"""
import argparse
import ast
import contextlib
import hashlib
import json
import builtins
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
import types
from datetime import datetime
from pathlib import Path

try:
    import resource
except ImportError:  # Windows, for --dry-run only
    resource = None

PILOT = Path(__file__).resolve().parent
ROOT = PILOT.parent
sys.path.insert(0, str(PILOT))
import attempts  # noqa: E402
import conditions  # noqa: E402
import oracle  # noqa: E402
import patches  # noqa: E402
import probe_system  # noqa: E402

AUTHORS_DIR = ROOT / "authors" / "experiments" / "game24"
AUTHORS_FILE = AUTHORS_DIR / "game24_icrl.py"
DEFAULT_TOT = PILOT / "runs" / "_deps" / "tree-of-thought-llm" / "src"
GPU_SAMPLE_SECONDS = 10
KV_POLL_SECONDS = 5
GPU_FIELDS = ["index", "utilization.gpu", "memory.used", "memory.total", "power.draw", "temperature.gpu"]
THROTTLE_FIELD = "clocks_throttle_reasons.active"
JUDGE_PROMPTS = ("first step", "second step", "third step", "solution")  # the authors' order
ANSWER_TAG = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)  # the authors' parse of the policy's reply (icrl:259-265)


class BudgetReached(Exception):
    """Raised at the start of a round when --max-minutes has passed."""


def progress(message):
    # sys.stderr is redirected to the log during the run.
    print(f"[pilot {datetime.now():%H:%M:%S}] {message}", file=sys.__stderr__, flush=True)


class GpuSampler:
    """Write `nvidia-smi -l` output to JSONL from a background thread."""

    def __init__(self, path):
        self.path = path
        self.process = None
        self.thread = None

    def start(self):
        fields = list(GPU_FIELDS)
        # Newer drivers may drop the old field name; an unknown field fails the whole query.
        if probe_system.run(["nvidia-smi", f"--query-gpu={THROTTLE_FIELD}", "--format=csv,noheader"]) is not None:
            fields.append(THROTTLE_FIELD)
        try:
            self.process = subprocess.Popen(
                ["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits",
                 "-l", str(GPU_SAMPLE_SECONDS)],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
            )
        except OSError:
            progress("nvidia-smi not found: no GPU samples")
            return
        self.thread = threading.Thread(target=self._write, args=(fields,), daemon=True)
        self.thread.start()

    def _write(self, fields):
        start = time.monotonic()
        with builtins.open(self.path, "w") as f:
            for line in self.process.stdout:
                values = [probe_system.to_number(v.strip()) for v in line.split(",")]
                row = {"t": round(time.monotonic() - start), **dict(zip(fields, values))}
                f.write(json.dumps(row) + "\n")
                f.flush()

    def stop(self):
        if self.process:
            self.process.terminate()
            self.thread.join(timeout=5)


def fenced(text):
    """A code block that the text itself cannot close."""
    longest = max((len(run) for run in re.findall(r"`+", text)), default=0)
    fence = "`" * max(3, longest + 1)
    return f"{fence}text\n{text}\n{fence}\n"


def write_prompt_md(prompts_dir, run_id, round_index, phase, i, finish, prompt, response):
    """One file per problem and round: its policy request, then its four judge requests."""
    folder = prompts_dir / f"round_{round_index:03d}"
    problem = i if phase == "policy" else i // len(JUDGE_PROMPTS)
    if phase == "policy":
        folder.mkdir(parents=True, exist_ok=True)
        section = f"# Round {round_index}, problem {problem}\n\nRun: `{run_id}`\n\n## Policy\n"
    else:
        section = f"## Judge: {JUDGE_PROMPTS[i % len(JUDGE_PROMPTS)]}\n"
    path = folder / f"prompt_{problem:03d}.md"
    with builtins.open(path, "w" if phase == "policy" else "a", encoding="utf-8") as f:
        f.write(f"{section}\nFinish: `{finish}`\n\n### Prompt\n\n{fenced(prompt)}\n### Response\n\n{fenced(response)}\n")


class Recorder:
    """Collect one record per generate call, into rounds.jsonl."""

    def __init__(self, path, raw_dir, prompts_dir, run_id, start, max_seconds, start_round):
        mode = "a" if start_round else "w"
        self.file = builtins.open(path, mode)
        self.generations = builtins.open(raw_dir / "generations.log", mode)  # .log: not in raw_bytes
        self.last_policy = []
        self.questions = []  # in the order of the authors' samples, for the oracle (C8)
        self.prompts_dir = prompts_dir
        self.prompts_cleared = start_round > 0  # a resumed run keeps its earlier prompts
        self.run_id = run_id
        self.raw_dir = raw_dir
        self.start = start
        self.max_seconds = max_seconds
        self.round = start_round - 1
        self.last_end = None
        self.metrics_error = None

    def raw_bytes(self):
        return sum(p.stat().st_size for p in self.raw_dir.iterdir() if p.is_file() and p.suffix != ".log")

    def write(self, record):
        self.file.write(json.dumps(record) + "\n")
        self.file.flush()

    def save_prompt(self, phase, i, finish, prompt, response):
        """Replace the previous run of this model; pilot/runs keeps the responses of each run."""
        if not self.prompts_cleared:
            # Not earlier: a run that crashes while loading keeps the previous files.
            shutil.rmtree(self.prompts_dir, ignore_errors=True)
            self.prompts_cleared = True
        write_prompt_md(self.prompts_dir, self.run_id, self.round, phase, i, finish, prompt, response)


def read_engine_metrics(llm, recorder):
    """Return (preemptions, kv_cache_usage), or (None, None) if vLLM does not expose them."""
    try:
        metrics = llm.get_metrics()
    except Exception as exc:
        recorder.metrics_error = f"{type(exc).__name__}: {exc}"
        return None, None
    preemptions, usage = None, None
    for metric in metrics:
        if "num_preemptions" in metric.name:
            preemptions = (preemptions or 0) + getattr(metric, "value", 0)
        elif "cache_usage_perc" in metric.name:
            usage = getattr(metric, "value", None)
    return preemptions, usage


class InstrumentedLLM:
    def __init__(self, real_llm, recorder, args):
        self.llm = real_llm
        self.recorder = recorder
        self.args = args

    def _poll_kv_cache(self, stop, peaks):
        while not stop.wait(KV_POLL_SECONDS):
            _, usage = read_engine_metrics(self.llm, self.recorder)
            if usage is not None:
                peaks.append(usage)

    def _format_prompts(self, prompts, phase):
        if self.args.prompt_format == "raw":
            return prompts
        tokenizer = self.llm.get_tokenizer()
        thinking = phase == "judge" and self.args.judge_thinking
        # Templates without a thinking mode, such as Phi-4's, ignore enable_thinking.
        return [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": p}],
                tokenize=False, add_generation_prompt=True, enable_thinking=thinking,
            )
            for p in prompts
        ]

    def _save_and_clean(self, prompts, outputs, phase):
        """Keep the raw text, which the authors overwrite before saving, and hide thinking from their parser."""
        rec = self.recorder
        if phase == "policy":
            rec.last_policy = [(o.outputs[0].text, o.outputs[0].finish_reason) for o in outputs]
        for i, (prompt, output) in enumerate(zip(prompts, outputs)):
            completion = output.outputs[0]
            rec.generations.write(json.dumps({
                "round": rec.round, "phase": phase, "i": i,
                "finish": completion.finish_reason, "text": completion.text,
            }) + "\n")
            rec.save_prompt(phase, i, completion.finish_reason, prompt, completion.text)
            if phase == "judge" and self.args.judge_thinking:
                # Cut off while thinking means no score, as for any other truncated response.
                completion.text = completion.text.split("</think>")[-1] if "</think>" in completion.text else ""
        rec.generations.flush()

    def _skip_judge(self, prompts, sampling_params):
        """The policy never sees these scores: empty replies, which the authors' parser turns into 0."""
        rec = self.recorder
        rec.last_end = time.monotonic()
        rec.write({
            "round": rec.round, "phase": "judge", "skipped": True, "elapsed_s": round(rec.last_end - rec.start, 2),
            "seconds": 0.0, "gap_before_s": None, "n_prompts": len(prompts), "max_tokens": sampling_params.max_tokens,
            "prompt_tokens_sum": 0, "prompt_tokens_max": 0, "gen_tokens_sum": 0, "gen_tokens_max": 0,
            "gen_tok_per_s": None, "finish_length": 0, "finish_stop": 0, "preemptions": 0, "kv_cache_peak": None,
            "peak_rss_gb": None, "raw_output_bytes": rec.raw_bytes(),
        })
        return [types.SimpleNamespace(outputs=[types.SimpleNamespace(text="")]) for _ in prompts]

    def _oracle_judge(self, prompts, sampling_params):
        """C8: the authors' 4 judge prompts per attempt are answered by the exact oracle, as '**Answer**: <score>',
        which the authors' parser reads like a judge's reply. Each group is checked to be the attempt's own."""
        rec = self.recorder
        begin = time.monotonic()
        group = len(JUDGE_PROMPTS)
        assert len(prompts) == group * len(rec.last_policy) == group * len(rec.questions), "judge prompts and attempts differ"
        texts = []
        for k, ((raw, _), question) in enumerate(zip(rec.last_policy, rec.questions)):
            assert f"four numbers, {question}, the first step" in prompts[group * k], "judge prompts out of order"
            found = ANSWER_TAG.findall(raw)
            texts += [f"**Answer**: {score}" for score in oracle.scores(found[0] if found else "", question)]
        for i, (prompt, text) in enumerate(zip(prompts, texts)):
            rec.generations.write(json.dumps({"round": rec.round, "phase": "judge", "i": i, "finish": "oracle", "text": text}) + "\n")
            rec.save_prompt("judge", i, "oracle", prompt, text)
        rec.generations.flush()
        rec.last_end = time.monotonic()
        rec.write({
            "round": rec.round, "phase": "judge", "skipped": True, "oracle": True,
            "elapsed_s": round(rec.last_end - rec.start, 2), "seconds": round(rec.last_end - begin, 3),
            "gap_before_s": None, "n_prompts": len(prompts), "max_tokens": sampling_params.max_tokens,
            "prompt_tokens_sum": 0, "prompt_tokens_max": 0, "gen_tokens_sum": 0, "gen_tokens_max": 0,
            "gen_tok_per_s": None, "finish_length": 0, "finish_stop": 0, "preemptions": 0, "kv_cache_peak": None,
            "peak_rss_gb": None, "raw_output_bytes": rec.raw_bytes(),
        })
        progress(f"round {rec.round}: oracle {rec.last_end - begin:.1f}s, elapsed {(rec.last_end - rec.start) / 60:.1f} min")
        return [types.SimpleNamespace(outputs=[types.SimpleNamespace(text=t)]) for t in texts]

    def generate(self, prompts, sampling_params, **kwargs):
        rec = self.recorder
        # The authors use temperature 0.6 for the policy and 0.0 for the judge.
        phase = "policy" if sampling_params.temperature > 0 else "judge"
        if phase == "policy":
            if time.monotonic() - rec.start > rec.max_seconds:
                raise BudgetReached()
            rec.round += 1
        elif self.args.method == "best-of-n":
            sampling_params.max_tokens = 1  # Best-of-N never shows the judge's scores to the policy
        elif self.args.judge_max_tokens is not None:
            sampling_params.max_tokens = self.args.judge_max_tokens
        if phase == "judge" and self.args.condition in patches.NO_JUDGE:
            return self._skip_judge(prompts, sampling_params)
        if phase == "judge" and self.args.condition in patches.ORACLE:
            return self._oracle_judge(prompts, sampling_params)
        prompts = self._format_prompts(prompts, phase)

        begin = time.monotonic()
        gap = begin - rec.last_end if rec.last_end is not None else None
        preempt_before, _ = read_engine_metrics(self.llm, rec)
        stop, peaks = threading.Event(), []
        poller = threading.Thread(target=self._poll_kv_cache, args=(stop, peaks), daemon=True)
        poller.start()
        kwargs.setdefault("use_tqdm", False)
        try:
            outputs = self.llm.generate(prompts, sampling_params, **kwargs)
        finally:
            stop.set()
            poller.join()
        seconds = time.monotonic() - begin
        rec.last_end = time.monotonic()
        preempt_after, _ = read_engine_metrics(self.llm, rec)

        prompt_tokens = [len(o.prompt_token_ids) for o in outputs]
        gen_tokens = [len(o.outputs[0].token_ids) for o in outputs]
        reasons = [o.outputs[0].finish_reason for o in outputs]
        self._save_and_clean(prompts, outputs, phase)
        record = {
            "round": rec.round,
            "phase": phase,
            "elapsed_s": round(rec.last_end - rec.start, 2),
            "seconds": round(seconds, 3),
            "gap_before_s": round(gap, 3) if gap is not None else None,
            "n_prompts": len(prompts),
            "max_tokens": sampling_params.max_tokens,
            "prompt_tokens_sum": sum(prompt_tokens),
            "prompt_tokens_max": max(prompt_tokens),
            "gen_tokens_sum": sum(gen_tokens),
            "gen_tokens_max": max(gen_tokens),
            "gen_tok_per_s": round(sum(gen_tokens) / seconds, 1) if seconds else None,
            "finish_length": reasons.count("length"),
            "finish_stop": reasons.count("stop"),
            "preemptions": (
                preempt_after - preempt_before
                if preempt_after is not None and preempt_before is not None else None
            ),
            "kv_cache_peak": max(peaks) if peaks else None,
            "peak_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2, 2) if resource else None,
            "raw_output_bytes": rec.raw_bytes(),
        }
        rec.write(record)
        if phase == "judge":
            progress(
                f"round {rec.round}: judge {seconds:.0f}s, {sum(gen_tokens)} tokens, "
                f"{reasons.count('length')}/{len(reasons)} hit max_tokens, "
                f"elapsed {(rec.last_end - rec.start) / 60:.1f} min"
            )
        else:
            progress(
                f"round {rec.round}: policy {seconds:.0f}s, prompt max {max(prompt_tokens)} tokens, "
                f"{reasons.count('length')}/{len(reasons)} hit max_tokens"
            )
        return outputs


def patch_llm(args, recorder, run_info, engine_seed):
    """Replace vllm.LLM, recording the values the authors hard-coded and what we used instead."""
    import vllm

    real_llm_class = vllm.LLM

    def make_llm(*_, **authors_kwargs):
        run_info["authors_llm_kwargs"] = authors_kwargs
        kwargs = dict(
            model=args.model,
            tensor_parallel_size=args.gpus,
            gpu_memory_utilization=args.gpu_mem_util,
            seed=engine_seed,
            disable_log_stats=False,  # needed by get_metrics()
        )
        if args.max_model_len is not None:
            kwargs["max_model_len"] = args.max_model_len
        run_info["llm_kwargs"] = kwargs
        progress(f"loading {args.model} on {args.gpus} GPU(s)...")
        begin = time.monotonic()
        llm = real_llm_class(**kwargs)
        run_info["model_load_s"] = round(time.monotonic() - begin, 1)
        write_run_info(args.results_dir, run_info)
        progress(f"model loaded in {run_info['model_load_s']}s")
        return InstrumentedLLM(llm, recorder, args)

    vllm.LLM = make_llm


def import_authors_module(source, **names):
    """Run the patched source as a module. `names` are the globals the patches refer to."""
    module = types.ModuleType("game24_icrl")
    module.__file__ = str(AUTHORS_FILE)
    module.__dict__.update(names)
    exec(compile(source, str(AUTHORS_FILE), "exec"), module.__dict__)
    return module


def record_attempts(module, path, problems, questions, run_info, recorder, hooks):
    """The authors save all rounds once per round: keep the new one, one line per problem."""
    def dump(output_list, file):
        json.dump(output_list, file)
        lines = [
            json.dumps(attempts.record(entries[-1], problem, questions[problem], run_info, hooks.log.get(problem, {"mode": None, "memory_len": None}), *raw))
            for problem, entries, raw in zip(problems, output_list, recorder.last_policy)
        ]
        with builtins.open(path, "a", encoding="utf-8") as f:
            f.write("".join(line + "\n" for line in lines))
            f.flush()
            os.fsync(f.fileno())

    module.json = types.SimpleNamespace(dump=dump)


def redirect_writes(module, raw_dir):
    def redirected_open(file, mode="r", *args, **kwargs):
        if any(flag in mode for flag in "wax+"):
            file = raw_dir / Path(file).name
        return builtins.open(file, mode, *args, **kwargs)

    module.open = redirected_open
    module.os = types.SimpleNamespace(makedirs=lambda *_, **__: None)


SAME_WHEN_RESUMED = [
    "model", "model_revision", "seed", "method", "prompt_format", "judge_thinking", "judge_max_tokens", "condition",
    "problems", "overrides", "gpu_mem_util", "max_model_len", "rounds_requested", "dry_run",
    "authors_file_sha256", "patched_source_sha256", "conditions_sha256", "epsilon_rounds",
]


def check_same_settings(results_dir, run_info):
    previous = json.loads((results_dir / "run.json").read_text())
    changed = [k for k in SAME_WHEN_RESUMED if previous.get(k) != run_info[k]]
    if changed:
        sys.exit(f"Not resumed, settings differ from the interrupted run: {', '.join(changed)}")
    return previous


def code_version():
    """The commit, and whether code (not results) differs from it."""
    def git(*words):
        return probe_system.run(["git", "-C", str(ROOT), *words])

    changed = git("status", "--porcelain", "--", ".", ":(exclude)pilot/results")
    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(changed) if changed is not None else None, "changed": changed}


def write_run_info(results_dir, run_info):
    (results_dir / "run.json").write_text(json.dumps(run_info, indent=2, default=str) + "\n")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="Qwen/Qwen3-32B")
    parser.add_argument("--gpus", type=int, default=None, help="default: all GPUs visible to nvidia-smi")
    parser.add_argument("--gpu-mem-util", type=float, default=0.95, help="the authors use 0.95")
    parser.add_argument("--max-model-len", type=int, default=None,
                        help="the authors leave it to the model's limit; needed when the KV cache cannot fit one such request")
    parser.add_argument("--prompt-format", choices=["raw", "chat"], default="raw",
                        help="raw: as the authors' code. chat: the model's chat template, thinking off")
    parser.add_argument("--judge-thinking", action="store_true",
                        help="with chat: thinking on for the judge only, removed before the authors' parser")
    parser.add_argument("--judge-max-tokens", type=int, default=None, help="the authors use 1024")
    parser.add_argument("--method", choices=["icrl", "best-of-n"], default="icrl",
                        help="best-of-n: the authors' rejection_sampling, with judge calls cut to one token")
    parser.add_argument("--label", default="", help="added to the run id, to tell variants apart")
    parser.add_argument("--rounds", type=int, default=51, help="the authors use 51")
    parser.add_argument("--max-minutes", type=float, default=float("inf"), help="stop cleanly at the next round")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tot-path", type=Path, default=DEFAULT_TOT, help="tree-of-thought-llm/src")
    parser.add_argument("--condition", choices=sorted(patches.CONDITIONS), default="C1", help="see PROTOCOL_GAME24.md")
    parser.add_argument("--problems", choices=["even", "odd", "all", "tiny"], default="all",
                        help="even: batch A (900, 902, ...), odd: batch B, tiny: 3 problems, with --dry-run only")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="NAME=VALUE",
                        help="set one of the authors' module settings, such as num_weak_demo=3")
    parser.add_argument("--run-id", default=None, help="fixed folder name: rerunning the same id resumes it")
    parser.add_argument("--dry-run", action="store_true", help="fake backend, no GPU, nothing for git")
    return parser.parse_args()


def main():
    args = parse_args()
    # Otherwise a new terminal without HF_HOME silently downloads the model again into ~/.cache.
    if not args.dry_run and "HF_HOME" not in os.environ and not Path(args.model).exists():
        sys.exit("Set HF_HOME, or pass a local folder as --model: see 'Where the model lives' in pilot/README.md")
    if args.problems == "tiny" and not args.dry_run:
        sys.exit("--problems tiny is for --dry-run only")
    start = time.monotonic()
    system = probe_system.collect(disk_test_mb=0 if args.dry_run else 256, query_network=False)
    if args.gpus is None:
        args.gpus = max(system["gpu"]["count"], 1)

    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    model_slug = args.model.rstrip("/").split("/")[-1].lower()
    label = f"_{args.label}" if args.label else ""
    run_id = args.run_id or f"{stamp}_{probe_system.gpu_slug(system)}_{model_slug}{label}_s{args.seed}"
    raw_dir = PILOT / "runs" / run_id
    # A dry run is only a test of this tool: it stays out of the folder committed to git.
    args.results_dir = (raw_dir / "results") if args.dry_run else (PILOT / "results" / run_id)
    prompts_dir = (raw_dir / "prompts") if args.dry_run else (ROOT / "ignored" / "game24" / (args.run_id or f"{model_slug}{label}"))
    raw_dir.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)

    offsets = list(range(0, 100))[{"even": slice(0, None, 2), "odd": slice(1, None, 2), "all": slice(None), "tiny": slice(0, 3)}[args.problems]]
    problems = [900 + offset for offset in offsets]
    attempts_path, rounds_path = args.results_dir / "attempts.jsonl", args.results_dir / "rounds.jsonl"
    complete = attempts.load_complete_rounds(attempts_path, problems) if args.run_id else []
    start_round = len(complete)
    # A new engine restarts its random stream: without an offset, conditions with a fixed prompt
    # would repeat the samples of round 0.
    engine_seed = args.seed + 1_000_003 * start_round
    source, patched_sha = patches.patched_source(
        AUTHORS_FILE.read_bytes().replace(b"\r\n", b"\n").decode("utf-8"), args.condition)
    overrides = {}
    for item in args.overrides:
        name, _, value = item.partition("=")
        overrides[name] = ast.literal_eval(value)
    session = {
        "started": datetime.now().isoformat(timespec="seconds"),
        "start_round": start_round, "engine_seed": engine_seed,
        "git": code_version(),
    }
    (args.results_dir / f"system{'' if not start_round else f'_resumed_{start_round}'}.json").write_text(
        json.dumps(system, indent=2) + "\n")

    revision = Path(args.model) / "REVISION"  # written next to a model kept as a plain folder
    run_info = {
        "run_id": run_id,
        "status": "running",  # left as is if the session is killed
        "dry_run": args.dry_run,
        "argv": sys.argv,
        "started": datetime.now().isoformat(timespec="seconds"),
        "rounds_requested": args.rounds,
        "max_minutes": None if args.max_minutes == float("inf") else args.max_minutes,
        "model": args.model,
        "model_revision": revision.read_text().strip() if revision.exists() else None,
        "seed": args.seed,
        "method": args.method,
        "prompt_format": args.prompt_format,
        "judge_thinking": args.judge_thinking,
        "judge_max_tokens": args.judge_max_tokens,
        "condition": args.condition,
        "judge_skipped": args.condition in patches.NO_JUDGE,
        "oracle": args.condition in patches.ORACLE,  # the judge's scores come from oracle.py
        "epsilon_rounds": min(args.rounds, conditions.PRIMARY_ROUNDS),  # C7 only; rounds 0-24 do not depend on --rounds
        "problems": args.problems,
        "problem_indices": problems,
        "overrides": overrides,
        "gpu_mem_util": args.gpu_mem_util,
        "max_model_len": args.max_model_len,
        "patched_source_sha256": patched_sha,
        "conditions_sha256": hashlib.sha256((PILOT / "conditions.py").read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        "git_commit": session["git"]["commit"],
        "git_dirty": session["git"]["dirty"],
        "sessions": [session],
        "raw_dir": raw_dir.relative_to(ROOT).as_posix(),
        # LF first: the same file must give the same hash on a Windows checkout.
        "authors_file_sha256": hashlib.sha256(AUTHORS_FILE.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
    }
    previous = check_same_settings(args.results_dir, run_info) if start_round else None
    if previous:
        run_info["started"] = previous["started"]
        run_info["sessions"] = previous["sessions"] + [session]
        run_info["resumed"] = previous.get("resumed", []) + [f"resumed at round {start_round}"]
    if args.run_id:
        attempts.keep_complete(attempts_path, rounds_path, complete)
    write_run_info(args.results_dir, run_info)
    progress(f"run {run_id}, results in {args.results_dir}"
             + (f", resumed at round {start_round}" if start_round else ""))

    recorder = Recorder(rounds_path, raw_dir, prompts_dir, run_id, start, args.max_minutes * 60, start_round)
    sampler = GpuSampler(args.results_dir / f"gpu_samples{'' if not start_round else f'_resumed_{start_round}'}.jsonl")
    sampler.start()

    os.environ.setdefault("VLLM_LOGGING_LEVEL", "WARNING")
    sys.path.insert(0, str(args.tot_path))
    if args.dry_run:
        import fake_backend

        fake_backend.install()
    os.chdir(AUTHORS_DIR)  # the authors read game24_3steps.txt from the working directory

    try:
        # Explicit encoding: the authors print non-ASCII characters and the locale may not be UTF-8.
        with builtins.open(raw_dir / "authors_output.log", "a" if start_round else "w", encoding="utf-8", errors="replace") as log:
            with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                patch_llm(args, recorder, run_info, engine_seed)
                questions = {}
                hooks = conditions.Hooks(args.condition, args.seed, run_info["epsilon_rounds"])

                def restore(samples):
                    questions.update(zip(problems, (s["question"] for s in samples)))
                    recorder.questions = [s["question"] for s in samples]
                    hooks.problem_of.update((q, p) for p, q in questions.items())
                    assert len(hooks.problem_of) == len(problems), "two problems have the same numbers"
                    attempts.restore_memory(samples, complete)

                module = import_authors_module(
                    source, PROBLEM_OFFSETS=offsets, START_ROUND=start_round, RESTORE_MEMORY=restore, HOOKS=hooks)
                redirect_writes(module, raw_dir)
                record_attempts(module, attempts_path, problems, questions, run_info, recorder, hooks)
                module.rejection_sampling = int(args.method == "best-of-n")
                for name, value in overrides.items():
                    if not hasattr(module, name):
                        raise ValueError(f"--set {name}: the authors' module has no such setting")
                    setattr(module, name, value)
                module.evaluate_checkpoint(base_model_id=args.model, n=args.rounds)
        run_info["status"] = "completed"
    except BudgetReached:
        run_info["status"] = "budget_reached"
    except BaseException as exc:
        # An out-of-memory crash is a result too: keep it in the record.
        run_info["status"] = "crashed"
        run_info["error"] = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))[-4000:]
        progress(run_info["error"])
    finally:
        sampler.stop()
        run_info["finished"] = datetime.now().isoformat(timespec="seconds")
        run_info["total_seconds"] = round(time.monotonic() - start, 1)
        run_info["rounds_completed"] = recorder.round + 1 if run_info["status"] != "crashed" else None
        run_info["last_round_started"] = recorder.round
        run_info["tail_seconds_after_last_generate"] = (
            round(time.monotonic() - recorder.last_end, 2) if recorder.last_end else None
        )
        run_info["metrics_error"] = recorder.metrics_error
        run_info["raw_output_bytes"] = recorder.raw_bytes()
        write_run_info(args.results_dir, run_info)
        progress(f"{run_info['status']} after {run_info['total_seconds'] / 60:.1f} min")
        progress(f"next: python pilot/summarize.py {args.results_dir}")
    return 0 if run_info["status"] in ("completed", "budget_reached") else 1


if __name__ == "__main__":
    sys.exit(main())
