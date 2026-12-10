"""Per-attempt records in pilot/results/<run>/attempts.jsonl, and resuming from them.

One line per problem and round, written when a round ends. Scores and rewards are kept as the
authors' strings, so that the memory can be rebuilt exactly.
"""
import hashlib
import json
import os
import re

SCORE = re.compile(r"\*\*Answer\*\*\s*:\s*([+-]?\d+)")  # the authors' parser


def record(entry, problem, question, run, hook_log, raw_text, finish):
    return {
        "round": entry["round"], "problem": problem, "question": question,
        "condition": run["condition"], "seed": run["seed"],
        "mode": hook_log["mode"], "memory_len": hook_log["memory_len"],
        "answer": entry["model_answer"],
        "scores": entry["gpt_eval_reward_list"], "total": entry["gpt_eval_return"],
        # judged: scores from the LLM judge; otherwise placeholders, or the oracle's (C8)
        "judged": run["method"] != "best-of-n" and not run["judge_skipped"] and not run.get("oracle"),
        "judge_gave_score": [bool(SCORE.search(t)) for t in entry["gpt_eval_response"]],
        "accuracy_reward": entry["accuracy_reward"], "format_reward": entry["format_reward"],
        "solved_authors_strict": float(entry["accuracy_reward"]) == 0 and float(entry["format_reward"]) == 0,
        "prompt_sha": hashlib.sha256(entry["prompt"].encode()).hexdigest()[:12],
        "finish": finish,
        # The raw text matters only when the answer could not be read from it.
        "raw": raw_text if not entry["model_answer"].strip() else None,
        **({"oracle": True} if run.get("oracle") else {}),
    }


def load_complete_rounds(path, problems):
    """Rounds that hold every problem once, in order from 0. A killed run can end mid-line or mid-round."""
    rounds = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                break
            rounds.setdefault(row["round"], []).append(row)
    complete = []
    while [r["problem"] for r in rounds.get(len(complete), [])] == problems:
        complete.append(rounds[len(complete)])
    return complete


def rewrite(path, lines):
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    os.replace(tmp, path)


def keep_complete(attempts_path, rounds_path, complete):
    rewrite(attempts_path, [json.dumps(r) for rows in complete for r in rows])
    if rounds_path.exists():
        kept = []
        for line in rounds_path.read_text().splitlines():
            try:
                if json.loads(line)["round"] < len(complete):
                    kept.append(line)
            except json.JSONDecodeError:
                pass
        rewrite(rounds_path, kept)


def restore_memory(samples, complete):
    for rows in complete:
        for sample, row in zip(samples, rows):
            assert sample["question"] == row["question"], "attempts.jsonl is for other problems"
            sample["weak_demos"].append({
                "prompt": row["question"], "answer": row["answer"],
                "accuracy_reward": row["accuracy_reward"], "format_reward": row["format_reward"],
                "gpt_eval_reward_list": row["scores"], "gpt_eval_return": row["total"],
            })
