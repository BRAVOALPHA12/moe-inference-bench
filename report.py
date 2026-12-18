"""Summarize matched requests, optionally merging offline MBPP grades."""

import argparse
import hashlib
import json
import statistics
from collections import Counter
from pathlib import Path

from bench import now, paired, save, stats


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def ratio(a, b):
    return a / b if a is not None and b else None


def compare(left, right):
    if not left or [x["id"] for x in left] != [x["id"] for x in right]:
        raise ValueError("Need aligned nonempty pairs")
    metrics = [stats(rows) for rows in (left, right)]
    deltas = [a["wall_s"] - b["wall_s"] for a, b in zip(left, right)]
    correct = [d for d, a, b in zip(deltas, left, right) if a["passed"] and b["passed"]]
    return {
        "n": len(left),
        "first_faster": sum(d < 0 for d in deltas),
        "median_paired_delta_s": statistics.median(deltas),
        "both_pass": len(correct)
        if all(m["scored"] == len(left) for m in metrics)
        else None,
        "median_delta_both_pass_s": statistics.median(correct) if correct else None,
        "ratios": {
            key: ratio(metrics[0][key], metrics[1][key])
            for key in (
                "total_s",
                "total_tokens",
                "seconds_per_pass",
                "tokens_per_pass",
                "median_decode_tps",
            )
        },
    }


def report(folder):
    manifest = read(folder / "manifest.json")
    arms = [arm["name"] for arm in manifest["arms"]]
    items = read(folder / "tasks.json")
    if (
        hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()
        != manifest["task_sha256"]
    ):
        raise ValueError("Task manifest changed")
    data = {a: {} for a in arms}
    for item in items:
        key = item["id"]
        for a in arms:
            path = folder / a / (key + ".json")
            if not path.exists():
                continue
            row = read(path)
            if (row["arm"], row["id"], row["task"]) != (a, key, item["task"]):
                raise ValueError("Checkpoint mismatch")
            if row["task"] == "mbpp" and item["metric"] == "unscored":
                grade = folder / "grades" / (a + "-" + key + ".json")
                row["grade"] = "pending"
                if grade.exists():
                    result = read(grade)
                    if (
                        hashlib.sha256(row["output"].encode()).hexdigest()
                        != result["sha256"]
                    ):
                        raise ValueError("Stale MBPP grade")
                    row["grade"] = result["status"]
                    if row["grade"] in (
                        "pass",
                        "failed",
                        "early_exit",
                        "resource_limit",
                        "trap",
                    ):
                        row["passed"] = row["grade"] == "pass"
            data[a][key] = row
    result = paired(data, arms)
    result.update(
        created=now(),
        expected_pairs=len(items),
        completed_by_arm={a: len(data[a]) for a in arms},
    )
    result["comparisons"] = {}
    result["grading"] = {}
    common = set.intersection(*(set(rows) for rows in data.values()))
    for task in result["tasks"]:
        keys = sorted(k for k in common if data[arms[0]][k]["task"] == task)
        rows = {a: [data[a][key] for key in keys] for a in arms}
        result["grading"][task] = {
            a: dict(Counter(r["grade"] for r in rows[a] if "grade" in r)) for a in arms
        }
        valid = [k for k in keys if all(data[a][k]["passed"] is not None for a in arms)]
        # Keep all latencies and cap counts even if the grading runtime lacks a library.
        # Cost per success uses only IDs with an available grade under every setting.
        for a in arms:
            result["tasks"][task][a]["jointly_scored"] = (
                stats([data[a][k] for k in valid]) if valid else None
            )
        result["comparisons"][task] = {}
        for other in arms[1:]:
            comparison = compare(rows[arms[0]], rows[other])
            if valid:
                comparison["jointly_scored"] = compare(
                    *[[data[a][k] for k in valid] for a in (arms[0], other)]
                )
            result["comparisons"][task][arms[0] + "/" + other] = comparison
    result["state"] = "complete" if result["paired"] == len(items) else "partial"
    result["pending_mbpp"] = sum(
        r.get("grade") == "pending" for rows in data.values() for r in rows.values()
    )
    return result


def show(result):
    def fmt(x):
        return "-" if x is None else f"{x:.2f}"

    print(
        result["state"],
        result["paired"],
        "of",
        result["expected_pairs"],
        "matched prompts.",
        result["pending_mbpp"],
        "coding outputs awaiting grades.",
    )
    print(
        "Task         Arm       N   Hits/scored    Caps   Median s   Decode t/s   s/pass    Tokens/pass"
    )
    for task, arms in result["tasks"].items():
        for arm, r in arms.items():
            scored = r["jointly_scored"] or {}
            hits = f"{scored['passed']}/{scored['n']}" if scored else "-"
            print(
                f"{task:12} {arm:7} {r['n']:4} {hits:>13} {r['capped']:7} {fmt(r['median_s']):>10} "
                f"{fmt(r['median_decode_tps']):>12} {fmt(scored.get('seconds_per_pass')):>8} "
                f"{fmt(scored.get('tokens_per_pass')):>14}"
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--save", action="store_true")
    args = p.parse_args()
    result = report(args.run)
    show(result)
    if args.save:
        save(args.run / "report.json", result)
