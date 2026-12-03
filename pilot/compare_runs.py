"""How far sampling is reproducible: two runs of the same condition, seed and problems, over their common rounds.
    python pilot/compare_runs.py RUN_FOLDER_A RUN_FOLDER_B [--rounds 25]
Equality only: prompts (hash), answers and judge scores. No score, success or solved value is printed.
Once one answer differs, the prompts of later rounds differ too (C1's memory), so later rows compare different inputs.
Standard library only.
"""
import argparse
import json
import sys
from pathlib import Path


def load(folder, rounds):
    rows = {}
    for line in (Path(folder) / "attempts.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if rounds is None or row["round"] < rounds:
            rows[row["round"], row["problem"]] = row
    return rows


def compare(a, b):
    """[(round, attempts, same prompt, same answer, same answer among same prompts, same scores among same answers)]"""
    keys = sorted(set(a) & set(b))
    out = []
    for r in sorted({k[0] for k in keys}):
        mine = [(a[k], b[k]) for k in keys if k[0] == r]
        same_prompt = [(x, y) for x, y in mine if x["prompt_sha"] == y["prompt_sha"]]
        same_answer = [(x, y) for x, y in mine if x["answer"] == y["answer"]]
        out.append((r, len(mine), len(same_prompt), len(same_answer),
                    sum(x["answer"] == y["answer"] for x, y in same_prompt),
                    sum(x["scores"] == y["scores"] for x, y in same_answer)))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("a")
    parser.add_argument("b")
    parser.add_argument("--rounds", type=int, default=None, help="only rounds 0 to N-1")
    args = parser.parse_args()
    infos = [json.loads((Path(f) / "run.json").read_text()) for f in (args.a, args.b)]
    differs = [k for k in ("condition", "seed", "problems", "model_revision", "prompt_format") if infos[0].get(k) != infos[1].get(k)]
    if differs:
        sys.exit(f"Not the same experiment: {', '.join(differs)} differ")
    print(f"{infos[0]['run_id']} and {infos[1]['run_id']}\n")
    print("| Round | Attempts | Same prompt | Same answer | Same answer, same prompt | Same scores, same answer |\n| --- | --- | --- | --- | --- | --- |")
    table = compare(load(args.a, args.rounds), load(args.b, args.rounds))
    for r, n, prompt, answer, both, scores in table:
        print(f"| {r} | {n} | {prompt} | {answer} | {both} of {prompt} | {scores} of {answer} |")
    for name, k in (("prompt", 2), ("answer", 3)):
        first = next((row[0] for row in table if row[k] < row[1]), None)
        print(f"\nFirst round with a different {name}: {'none' if first is None else first}")


if __name__ == "__main__":
    main()
