"""Run a checksum-pinned workload after a prior experiment and its postprocessing."""

import argparse
import contextlib
import hashlib
import json
import os
import re
import tempfile
import time
from collections import Counter
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from pathlib import Path

import httpx
from bench import now, run, save, tasks
from prepare_domains import SIZES, SOURCES, checked, human_rows
from report import read

INPUT_HASH = "1ec93b64a8a91a1ec4c1ba9d4855aead14f586c039bdfa4eca00120f06136bde"
ARMS = ("k4", "k8")


def filehash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def ready(prior):
    if not prior:
        return True
    if (
        not (prior / "status.json").exists()
        or not (prior / "analysis/status.json").exists()
    ):
        return False
    state = read(prior / "status.json")
    return (
        state["state"] == "complete"
        and state["completed"] == state["total"]
        and read(prior / "analysis/status.json")["stage"] == "complete"
        and (prior / "analysis/contrasts.json").is_file()
    )


def settings(args):
    manifest = read(args.base / "manifest.json")
    options = argparse.Namespace(**manifest["options"])
    options.source = None
    options.tasks = args.data / "suite.ndjson"
    options.out = args.dest
    options.server = Path(options.server)
    options.model = list(map(Path, options.model))
    if (
        options.experts != [4, 8]
        or filehash(options.server) != manifest["server_sha256"]
    ):
        raise ValueError("Expected the same k4/k8 baseline and server")
    if filehash(options.tasks) != INPUT_HASH:
        raise ValueError("Task file differs from the frozen suite")
    if [
        options.model[0].stat().st_size,
        options.model[0].stat().st_mtime_ns,
    ] != manifest["model_stats"][0]:
        raise ValueError("Model file changed")
    for name in SOURCES:
        checked(args.data, name)
    items = tasks(options)
    if Counter(x["task"] for x in items) != SIZES:
        raise ValueError("Wrong sample counts")
    for a, b in [("arc_direct", "arc_explain"), ("sciq_closed", "sciq_context")]:
        labels = [
            {x["pair"]: x["gold"] for x in items if x["task"] == k} for k in (a, b)
        ]
        if labels[0] != labels[1] or len(labels[0]) != SIZES[a]:
            raise ValueError("Unpaired science questions")
    return options


def answer(item, text):
    last = text.strip().splitlines()[-1].strip() if text.strip() else ""
    last = last.replace("*", "").replace(chr(96), "").strip()
    if item["task"] == "finqa":
        match = re.fullmatch(
            r"Answer\s*:\s*([+-]?(?:\d+(?:\.\d+)?|\.\d+))\.?", last, re.IGNORECASE
        )
        if not match:
            return "format_error"
        try:
            pred = Decimal(match[1]).quantize(Decimal(".01"), rounding=ROUND_HALF_UP)
        except InvalidOperation:
            return "format_error"
        correct = pred == Decimal(item["gold"])
    else:
        match = re.fullmatch(
            r"(?:Answer\s*:\s*)?\(?([ABCD])\)?[.]?", last, re.IGNORECASE
        )
        if not match:
            return "format_error"
        correct = match[1].upper() == item["gold"]
    return "pass" if correct else "incorrect"


def program(ref, candidate=None):
    from grade_mbpp import extract

    if candidate is None:
        body = ref["prompt"] + ref["canonical_solution"]
    else:
        code = extract(candidate)
        # The supplied stub preserves imports and any helper definitions.
        body = ref["prompt"] + "\n\n" + code
    return body + "\n\n" + ref["test"] + "\n\ncheck(" + ref["entry_point"] + ")\n"


def grade_suite(args, progress):
    from audit import measurements, structure
    from grade_mbpp import Sandbox

    data = args.dest
    refs = human_rows(args.data)
    items = {x["id"]: x for x in read(data / "tasks.json")}
    rows = measurements(data, data)
    grades = data / "domain-grades"
    grades.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=data) as lib:
        box = Sandbox(args.archive, Path(lib))
        if (
            box.check("assert True") != "pass"
            or box.check("assert False") != "failed"
            or box.check("open('/runtime/lib/write','w')") == "pass"
        ):
            raise RuntimeError("WASI check failed")
        for i, row in enumerate(rows):
            item = items[row["id"]]
            row["pair"] = item["pair"]
            he = item["task"] == "humaneval"
            if he:
                ref = refs[item["pair"]]
                if not item["prompt"].endswith(ref["prompt"]):
                    raise ValueError("HumanEval prompt mismatch")
                reference = box.check(program(ref))
            for arm in ARMS:
                result = read(data / arm / (item["id"] + ".json"))
                text = result["output"]
                if he:
                    outcome = (
                        box.check(program(ref, text))
                        if reference == "pass"
                        else "reference_failed"
                    )
                    row[arm].update(structure(text))
                else:
                    outcome = answer(item, text)
                row[arm]["ok"] = (
                    None if outcome == "reference_failed" else outcome == "pass"
                )
                row[arm]["grade"] = outcome
                save(
                    grades / (arm + "-" + item["id"] + ".json"),
                    {
                        "grade": outcome,
                        "sha256": hashlib.sha256(text.encode()).hexdigest(),
                    },
                )
            if (i + 1) % 20 == 0:
                progress("grading", graded_pairs=i + 1)
    return rows


def effects(rows):
    from audit import summarize

    out = {}
    for left, right in [("arc_explain", "arc_direct"), ("sciq_context", "sciq_closed")]:
        by_task = {
            t: {r["pair"]: r for r in rows if r["task"] == t} for t in (left, right)
        }
        if by_task[left].keys() != by_task[right].keys():
            raise ValueError("Missing control")
        for arm in ARMS:
            matched = [
                {
                    "block": i,
                    "a": by_task[left][key][arm],
                    "b": by_task[right][key][arm],
                }
                for i, key in enumerate(sorted(by_task[left]))
            ]
            result = summarize(matched, "a", "b")
            # Prompt variants may run in different blocks. Use question resampling here.
            result.pop("block_ci95", None)
            out[f"{arm} {left}/{right}"] = result
    return out


def practical(rows):
    """Count all jointly gradable attempts, including late or incorrect answers."""
    import numpy as np
    from audit import DRAWS, SEED, interval

    def estimate(diff):
        x = np.asarray(diff, dtype=float) * 100
        rng = np.random.default_rng(SEED)
        sampled = rng.choice(x, size=(DRAWS, len(x))).mean(axis=1)
        return {"delta_pp": float(x.mean()), "ci95": interval(sampled)}

    deadlines = {}
    for task in SIZES:
        group = [
            r
            for r in rows
            if r["task"] == task and all(r[a]["ok"] is not None for a in ARMS)
        ]
        if not group:
            continue
        deadlines[task] = {}
        for limit in (5, 15, 30):
            hits = [
                [int(r[a]["ok"] and r[a]["wall_s"] <= limit) for a in ARMS]
                for r in group
            ]
            deadlines[task][str(limit)] = {
                "n": len(group),
                "passes": list(map(sum, zip(*hits))),
                **estimate([x - y for x, y in hits]),
            }
    interaction = {}
    for left, right in [("arc_explain", "arc_direct"), ("sciq_context", "sciq_closed")]:

        def gap(t):
            return {
                r["pair"]: int(r["k4"]["ok"]) - int(r["k8"]["ok"])
                for r in rows
                if r["task"] == t
            }

        x, y = gap(left), gap(right)
        if x.keys() != y.keys():
            raise ValueError("Unmatched science conditions")
        if x:
            interaction[left + " minus " + right] = estimate(
                [x[k] - y[k] for k in sorted(x)]
            )
    return deadlines, interaction


def render(summary, control, counts, deadlines, interaction):
    def fmt(v):
        return "n/a" if v is None else f"{v:.2f}"

    lines = [
        "# Routing across workloads",
        "",
        "Each row compares four experts with eight. Cost includes elapsed request time for failed attempts. A ratio above one favors eight experts on time per passing answer.",
        "",
        "| Workload | Graded pairs | Passes 4 / 8 | Seconds per pass 4 / 8 | Ratio and 95% paired interval |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name in SIZES:
        if name not in summary["tasks"]:
            lines.append(f"| {name} | 0 | unavailable | unavailable | unavailable |")
            continue
        result = summary["tasks"][name]["primary"]
        lo, hi = result["paired_ci95"].get("seconds_per_pass_ratio", [None, None])
        a, b = result["seconds_per_pass"]
        lines.append(
            f"| {name} | {result['n']} | {result['passes'][0]} / {result['passes'][1]} | {fmt(a)} / {fmt(b)} | {fmt(result['seconds_per_pass_ratio'])} ({fmt(lo)} to {fmt(hi)}) |"
        )
    lines.extend(
        [
            "",
            "## Matched science questions",
            "",
            "Compare explanation with direct response, and supplied evidence with no passage. A positive change in accuracy favors the first condition.",
            "",
            "| Comparison | Accuracy change in percentage points | Paired 95% interval | Time per success ratio |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for name, m in control.items():
        lo, hi = m["paired_ci95"]["accuracy_delta_pp"]
        lines.append(
            f"| {name} | {m['accuracy_delta_pp']:+.2f} | {lo:+.2f} to {hi:+.2f} | {fmt(m['seconds_per_pass_ratio'])} |"
        )
    lines.extend(
        [
            "",
            "## How many answers were correct and on time?",
            "",
            "Counts show four / eight experts. Late and incorrect answers both count as misses. The 15 s column is the main deadline. The others show sensitivity.",
            "",
            "| Task | Attempts per setting | 5 s | 15 s | 30 s | 15 s difference in points (95% interval) |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for name, limits in deadlines.items():

        def hits(limit, limits=limits):
            return " / ".join(map(str, limits[limit]["passes"]))

        v = limits["15"]
        lo, hi = v["ci95"]
        lines.append(
            f"| {name} | {v['n']} | {hits('5')} | {hits('15')} | {hits('30')} | {v['delta_pp']:+.2f} ({lo:+.2f} to {hi:+.2f}) |"
        )
    lines.extend(
        [
            "",
            "## Does the prompt change the accuracy gap?",
            "",
            "Positive values mean the first prompt condition helped four experts more than eight, measured in percentage points. Each resampled question keeps all four responses together.",
            "",
        ]
    )
    for name, v in interaction.items():
        lo, hi = v["ci95"]
        lines.append(f"- {name} {v['delta_pp']:+.2f} ({lo:+.2f} to {hi:+.2f})")
    lines.extend(["", "## Scoring coverage", ""])
    for name, arms in counts.items():
        for arm, status in arms.items():
            lines.append(
                f"- {name} {arm} — "
                + ", ".join(f"{k} {n}" for k, n in sorted(status.items()))
            )
    lines.extend(
        [
            "",
            "These are local single-run comparisons on fixed examples. Intervals resample paired questions. HumanEval uses hidden tests under WASI. The selected FinQA cases use a custom numeric scorer. No aggregate leaderboard score is implied.",
        ]
    )
    return "\n".join(lines) + "\n"


def analyze_suite(rows, dest):
    from audit import analyze

    counts = {
        name: {
            arm: dict(Counter(row[arm]["grade"] for row in rows if row["task"] == name))
            for arm in ARMS
        }
        for name in SIZES
    }
    result = analyze(rows)
    for item in result["tasks"].values():
        item["sensitivity"].pop("omit_resumed_block_6", None)
    control = effects(rows)
    deadlines, interaction = practical(rows)
    save(
        dest / "domain-report.json",
        {
            "routing": result,
            "science_controls": control,
            "outcomes": counts,
            "deadlines": deadlines,
            "interactions": interaction,
        },
    )
    (dest / "RESULTS.md").write_text(
        render(result, control, counts, deadlines, interaction), encoding="utf-8"
    )


def execute(args):
    args.dest.mkdir(parents=True, exist_ok=True)

    def note(stage, **extra):
        status = {
            "pid": os.getpid(),
            "stage": stage,
            "updated": now(),
            "total": sum(SIZES.values()) * 2,
            "after": str(args.after) if args.after else None,
            **extra,
        }
        save(args.dest / "queue.json", status)
        print(json.dumps(status), flush=True)

    try:
        from grade_mbpp import WASI_SHA
        from grade_mbpp import checked as checked_zip

        checked_zip(args.archive, WASI_SHA)
        opts = settings(args)
        save(
            args.dest / "sources.json",
            {"files": SOURCES, "sha256": INPUT_HASH, "counts": SIZES},
        )
        if args.check:
            print("Preflight OK", flush=True)
            return
        note("waiting")
        while not ready(args.after):
            if (args.dest / "STOP").exists():
                note("paused")
                return
            time.sleep(20)
        if args.after:
            opts = settings(args)
        if (args.dest / "STOP").exists():
            note("paused")
            return
        for attempt in range(3):
            note("inference", attempt=attempt + 1)
            try:
                run(opts)
                break
            except (OSError, RuntimeError, httpx.TransportError) as exc:
                if attempt == 2:
                    raise
                note("retry", error=type(exc).__name__)
                time.sleep(45)
        if read(args.dest / "status.json")["state"] != "complete":
            note("paused")
            return
        note("grading")
        rows = grade_suite(args, note)
        save(args.dest / "measurements.json", rows)
        note("analysis")
        analyze_suite(rows, args.dest)
        note("complete", completed=len(rows) * 2)
    except BaseException as exc:
        note("failed", error=type(exc).__name__)
        raise


@contextlib.contextmanager
def exclusive(dest):
    import psutil

    lock = dest / "queue.lock"
    if lock.exists():
        prior = read(lock)
        if (
            psutil.pid_exists(prior["pid"])
            and psutil.Process(prior["pid"]).create_time() == prior["started"]
        ):
            raise RuntimeError("Queue already active")
        lock.unlink()
    with lock.open("x", encoding="utf-8") as stream:
        json.dump(
            {"pid": os.getpid(), "started": psutil.Process().create_time()}, stream
        )
    try:
        yield
    finally:
        lock.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "data", "archive", "dest"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--after", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    args.dest.mkdir(parents=True, exist_ok=True)
    with exclusive(args.dest):
        execute(args)


if __name__ == "__main__":
    main()
