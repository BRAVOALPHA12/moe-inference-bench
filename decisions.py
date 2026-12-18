"""Replay review and deadline policies using paired observations. No inference."""

import argparse
import hashlib
import json
import math
import re
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from statistics import NormalDist

ARMS = ("k4", "k8")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def numeric(text):
    line = (
        (text.strip().splitlines() or [""])[-1]
        .replace("*", "")
        .replace(chr(96), "")
        .strip()
    )
    match = re.fullmatch(
        r"Answer\s*:\s*([+-]?(?:\d+(?:\.\d+)?|\.\d+))\.?", line, re.IGNORECASE
    )
    return (
        Decimal(match[1]).quantize(Decimal(".01"), rounding=ROUND_HALF_UP)
        if match
        else None
    )


def observations(folder):
    """Export IDs, times and indicators only, after checking prompt and grade lineage."""
    items = read(folder / "tasks.json")
    digest = hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()
    if digest != read(folder / "manifest.json")["task_sha256"]:
        raise ValueError("Task file changed")
    by_id = {r["id"]: r for r in read(folder / "measurements.json")}
    evidence = []
    for item in items:
        task = item["task"]
        if task not in ("finqa", "humaneval"):
            continue
        key = item["id"]
        entry = {"task": task, "id": key}
        values = []
        for arm in ARMS:
            obs = by_id[key][arm]
            raw = read(folder / arm / (key + ".json"))
            grade = read(folder / "domain-grades" / (arm + "-" + key + ".json"))
            if (
                raw["id"] != key
                or raw["arm"] != arm
                or raw["task"] != task
                or grade["sha256"] != hashlib.sha256(raw["output"].encode()).hexdigest()
                or obs["wall_s"] != raw["wall_s"]
                or obs["grade"] != grade["grade"]
                or (grade["grade"] == "pass") != obs["ok"]
            ):
                raise ValueError(f"Checkpoint mismatch for {key}")
            valid = True
            if task == "finqa":
                val = numeric(raw["output"])
                values.append(val)
                valid = val is not None
                if (
                    valid != (grade["grade"] != "format_error")
                    or (val == Decimal(item["gold"])) != obs["ok"]
                ):
                    raise ValueError(f"Numeric grade mismatch for {key}")
            entry[arm] = {"s": raw["wall_s"], "ok": obs["ok"], "valid": valid}
        if task == "finqa":
            entry["agree"] = values[0] is not None and values[0] == values[1]
        evidence.append(entry)
    validate(evidence)
    return evidence


def validate(rows):
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Require unique, paired observations")
    for r in rows:
        if r["task"] not in ("finqa", "humaneval"):
            raise ValueError("Unknown task")
        for arm in ARMS:
            v = r[arm]
            if (
                type(v["s"]) not in (float, int)
                or not math.isfinite(v["s"])
                or v["s"] <= 0
                or type(v["ok"]) is not bool
                or type(v["valid"]) is not bool
                or (v["ok"] and not v["valid"])
            ):
                raise ValueError("Invalid observation")
        if r["task"] == "finqa" and (
            type(r["agree"]) is not bool
            or (
                r["agree"]
                and (
                    not all(r[a]["valid"] for a in ARMS)
                    or r["k4"]["ok"] != r["k8"]["ok"]
                )
            )
            or (all(r[a]["ok"] for a in ARMS) and not r["agree"])
        ):
            raise ValueError("Inconsistent numeric agreement")


def wilson(bad, n):
    if not n:
        return None
    z = NormalDist().inv_cdf(0.975)
    p = bad / n
    center = p + z * z / (2 * n)
    delta = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [
        max(0, (center - delta) / (1 + z * z / n)),
        min(1, (center + delta) / (1 + z * z / n)),
    ]


def review(rows, deadline=None, extra=0):
    """Choose reviews without accessing correct-answer labels. Count outcomes afterward."""

    def eligible(sec):
        return deadline is None or sec <= deadline

    both = {
        r["id"]
        for r in rows
        if r["agree"] and eligible(r["k4"]["s"] + r["k8"]["s"] + extra)
    }
    times = {a: sum(r[a]["s"] for r in rows) for a in ARMS}

    def tally(sent, arm, seconds):
        bad = sum(r["id"] in sent and not r[arm]["ok"] for r in rows)
        return {
            "released": len(sent),
            "matched": len(sent) - bad,
            "mismatched": bad,
            "review": len(rows) - len(sent),
            "mismatch_interval": wilson(bad, len(sent)),
            "seconds": seconds,
        }

    report = {}
    for a in ARMS:
        queue = sorted(
            (r for r in rows if r[a]["valid"] and eligible(r[a]["s"])),
            key=lambda r: (r[a]["s"], r["id"]),
        )
        report[a] = tally({r["id"] for r in queue}, a, times[a])
        if a == "k8":
            report["k8_budget"] = tally(
                {r["id"] for r in queue[: len(both)]}, a, times[a]
            )
    report["agreement"] = tally(both, "k8", sum(times.values()) + len(rows) * extra)
    return report


def coding(rows, deadline):
    out = {}
    for a in ARMS:
        on_time = [r[a] for r in rows if r[a]["s"] <= deadline]
        passed = sum(v["ok"] for v in on_time)
        out[a] = {
            "passed": passed,
            "failed": len(on_time) - passed,
            "late": len(rows) - len(on_time),
        }
    return out


def sensitivity(rows, changes):
    """Change outcome indicators only, keeping timings, agreement and eligibility fixed."""
    lookup = {r["id"]: r for r in rows}
    revised = []
    if not changes or not set(changes) <= lookup.keys():
        raise ValueError("Unknown or missing case in sensitivity file")
    for r in rows:
        changed = changes.get(r["id"], {})
        if r["id"] in changes and (not changed or not set(changed) <= set(ARMS)):
            raise ValueError("Expected case ID and arm labels")
        revised.append(
            {**r, **{a: {**r[a], "ok": value} for a, value in changed.items()}}
        )
    validate(revised)
    return revised


def render(rows, deadlines, extra, changes=None):
    validate(rows)
    finance = [r for r in rows if r["task"] == "finqa"]
    code = [r for r in rows if r["task"] == "humaneval"]
    lines = ["# Decision replay", ""]
    if finance:
        lines.extend(
            [
                f"## Financial tables · {len(finance)} cases",
                "",
                "Released means the rule would skip review. A mismatch is a released value that differs from the dataset label. The interval estimates the mismatch fraction among released cases (95% Wilson).",
                "",
                f"Sequential replay adds {extra:g} seconds per pair for configuration changes. Total time includes all requests, even late ones. Human work is excluded.",
                "",
                "| Deadline | Rule | Released | Matched | Mismatched | Review | Mismatch interval | Request min |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for deadline in [None, *deadlines]:
            label = f"{deadline:g} s" if deadline is not None else "None"
            stats = review(finance, deadline, extra)
            for key, name in [
                ("k4", "Four"),
                ("k8", "Eight"),
                ("k8_budget", "Eight, same review count"),
                ("agreement", "Agreement"),
            ]:
                r = stats[key]
                interval = r["mismatch_interval"]
                ci = " to ".join(f"{x:.1%}" for x in interval) if interval else "n/a"
                lines.append(
                    f"| {label} | {name} | {r['released']} | {r['matched']} | {r['mismatched']} | {r['review']} | {ci} | {r['seconds'] / 60:.2f} |"
                )
        lines.extend(
            [
                "",
                "For the matched review count, release the fastest valid eight-expert replies in the batch up to the number released by agreement. The batch ranking is retrospective. Agreement requires two parseable matching values. These are two settings of the same model. Intervals do not capture label errors or selection bias.",
                "",
            ]
        )
        if changes is not None:
            revised = sensitivity(finance, changes)
            lines.extend(
                [
                    "## Label sensitivity · no deadline",
                    "",
                    f"Edited labels for {len(changes)} cases after inspecting the outputs. All routing decisions stay fixed. The original results above remain primary.",
                    "",
                    "| Rule | Review | Mismatches before | Mismatches after |",
                    "| --- | ---: | ---: | ---: |",
                ]
            )
            old, new = review(finance), review(revised)
            for key, title in [
                ("k8_budget", "Eight, same review count"),
                ("agreement", "Agreement"),
            ]:
                lines.append(
                    f"| {title} | {old[key]['review']} | {old[key]['mismatched']} | {new[key]['mismatched']} |"
                )
            lines.append("")
    elif changes is not None:
        raise ValueError("Label sensitivity needs financial records")
    if code:
        lines.extend(
            [
                f"## Python assistant · {len(code)} functions",
                "",
                "The time limit applies to receiving the full generation. Tests grade the outputs offline. Each row splits the same attempts into three mutually exclusive outcomes.",
                "",
                "| Deadline | Experts | Passed on time | Failed on time | Late |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for deadline in deadlines:
            for a, r in coding(code, deadline).items():
                lines.append(
                    f"| {deadline:g} s | {a[1:]} | {r['passed']} | {r['failed']} | {r['late']} |"
                )
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "source", type=Path, help="Domain run directory or exported observations JSON"
    )
    p.add_argument("--export", type=Path, help="Write new observations file")
    p.add_argument("--deadlines", nargs="+", type=float, default=[5, 15, 30])
    p.add_argument("--switch-seconds", type=float, default=0)
    p.add_argument(
        "--sensitivity",
        type=Path,
        help="Optional JSON with alternative per-case pass flags",
    )
    p.add_argument("--report", type=Path)
    args = p.parse_args()
    if (
        any(not math.isfinite(t) or t <= 0 for t in args.deadlines)
        or not math.isfinite(args.switch_seconds)
        or args.switch_seconds < 0
    ):
        p.error("Deadlines must be positive and switching overhead nonnegative")
    rows = observations(args.source) if args.source.is_dir() else read(args.source)
    content = render(
        rows,
        args.deadlines,
        args.switch_seconds,
        read(args.sensitivity) if args.sensitivity else None,
    )
    if args.export:
        with args.export.open("x", encoding="utf8") as f:
            f.write(
                "[\n"
                + ",\n".join(json.dumps(r, sort_keys=True) for r in rows)
                + "\n]\n"
            )
    if args.report:
        with args.report.open("x", encoding="utf8") as f:
            f.write(content)
    else:
        print(content)


if __name__ == "__main__":
    main()
