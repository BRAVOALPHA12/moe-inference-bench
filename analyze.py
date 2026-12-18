"""Pair Qwen4 completion logs by task and ID without executing model output."""

import argparse
import json
from pathlib import Path
from statistics import mean, median

MODES = ("phone-k4", "phone-k8", "q8-k4", "q8-k8")
TASKS = ("gsm8k", "mmlu", "humaneval", "mbpp")


def index_file(path):
    index = {}
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            record = json.loads(line)
            key = str(record["id"])
            if key in index:
                raise ValueError(f"{path}:{number} duplicate ID {key}")
            if type(record["tokens"]) is not int or record["tokens"] < 0:
                raise ValueError(f"{path}:{number} invalid token count")
            if type(record["ok"]) is not bool:
                raise ValueError(f"{path}:{number} invalid pass flag")
            index[key] = record
    if not index:
        raise ValueError(f"Empty input {path}")
    return index


def pair_task(root, task):
    logs = {m: index_file(root / m / f"{task}.jsonl") for m in MODES}
    reference = logs[MODES[0]]
    if any(index.keys() != reference.keys() for index in logs.values()):
        raise ValueError(f"{task} has unmatched IDs")
    pairs = []
    for key, first in reference.items():
        records = {m: index[key] for m, index in logs.items()}
        for record in records.values():
            if record["prompt"] != first["prompt"] or record.get("gold") != first.get(
                "gold"
            ):
                raise ValueError(f"{task}/{key} has different prompts or labels")
        pairs.append(records)
    return pairs


def ratio(numerator, denominator, digits=3):
    return round(numerator / denominator, digits) if denominator else None


def summarize(records):
    lengths = [r["tokens"] for r in records]
    passes = sum(r["ok"] for r in records)
    return {
        "passes": passes,
        "total": sum(lengths),
        "median": median(lengths) if lengths else None,
        "mean": round(mean(lengths), 2) if lengths else None,
        "tokens_per_pass": ratio(sum(lengths), passes, 2),
        "length_limit": sum(r["finish"] == "length" for r in records),
    }


def compare(pairs):
    result = {"n": len(pairs)}
    for variant in ("phone", "q8"):
        matched = [(p[f"{variant}-k4"], p[f"{variant}-k8"]) for p in pairs]
        subsets = {
            "all": matched,
            "both_pass": [(a, b) for a, b in matched if a["ok"] and b["ok"]],
            "neither_capped": [
                (a, b)
                for a, b in matched
                if a["finish"] != "length" and b["finish"] != "length"
            ],
        }
        for name, subset in subsets.items():
            four = summarize([a for a, _ in subset])
            eight = summarize([b for _, b in subset])
            result[f"{variant}_{name}"] = {
                "n": len(subset),
                "k4": four,
                "k8": eight,
                "token_ratio": ratio(four["total"], eight["total"]),
                "k4_longer": sum(a["tokens"] > b["tokens"] for a, b in subset),
            }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path, help="Local qwen4-phone checkout")
    parser.add_argument("--out", type=Path, help="Optional aggregate JSON report")
    args = parser.parse_args()
    root = args.checkout / "bench" / "results"
    report = {task: compare(pair_task(root, task)) for task in TASKS}
    print("Task       Weights    N    Passes 4/8    Output tokens 4/8    Ratio 4/8")
    for task, result in report.items():
        for variant in ("phone", "q8"):
            row = result[f"{variant}_all"]
            a, b = row["k4"], row["k8"]
            passes = f"{a['passes']}/{b['passes']}"
            tokens = f"{a['total']}/{b['total']}"
            value = row["token_ratio"]
            label = f"{value:.3f}" if value is not None else "undefined"
            print(
                f"{task:10} {variant:7} {row['n']:4} {passes:>13} {tokens:>20} {label:>10}"
            )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
