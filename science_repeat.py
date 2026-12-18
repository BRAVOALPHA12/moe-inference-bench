"""Repeat only the science conditions, preserving the source checkpoints."""

import argparse
import hashlib
import json
import os
import re
import time
from collections import Counter
from pathlib import Path

import httpx
from bench import now, run, save, tasks
from domains import ARMS, answer, exclusive, filehash, settings
from report import read

COUNTS = {"arc_direct": 96, "arc_explain": 96, "sciq_closed": 64, "sciq_context": 64}
METRICS = ("strict", "replay", "guarded")
LEGACY = re.compile(r"(?im)^\s*(?:answer\s*:\s*([abcd])\b|([abcd])[).](?=\s))")
CLAIM = re.compile(
    r"(?i)\b(?:answer\s*(?:is|:)|correct (?:choice|option)\s*(?:is|:))\s*\(?([a-d])\b"
)
LEAD = re.compile(r"(?i)^(?:answer\s*:\s*\(?([a-d])\b|([a-d])[).](?=\s))")
LAST = re.compile(r"(?i)(?:answer\s*:\s*)?\(?([a-d])\)?\.?")


def predict(text, finish):
    """No gold label or settings are available at extraction time."""
    clean = text.replace("*", "").replace(chr(96), "").strip()
    lines = clean.splitlines() or [""]
    # Preserve the original final-line rule including empty Markdown fences.
    tail = (
        (text.strip().splitlines() or [""])[-1]
        .replace("*", "")
        .replace(chr(96), "")
        .strip()
    )
    hit = LAST.fullmatch(tail)
    strict = hit[1].upper() if hit else None
    choices = {v.upper() for pair in LEGACY.findall(clean) for v in pair if v}
    replay = strict or (next(iter(choices)) if len(choices) == 1 else None)
    evidence = choices | {v.upper() for v in CLAIM.findall(clean)}
    if strict:
        evidence.add(strict)
    leading = LEAD.match(lines[0])
    lead = (leading[1] or leading[2]).upper() if leading else None
    candidate = strict or lead
    issue = (
        "truncated"
        if finish != "stop"
        else "conflicting"
        if len(evidence) > 1
        else "unclear"
        if not candidate
        else None
    )
    return {
        "strict": strict,
        "replay": replay,
        "guarded": None if issue else candidate,
        "issue": issue,
    }


def freeze(path, data):
    if path.exists():
        if read(path) != data:
            raise ValueError(f"Frozen evidence has changed in {path.name}")
    else:
        save(path, data)


def score(folder, items, original):
    rows = []
    servers = {}
    for item in items:
        key = item["id"]
        row = {"id": key, "task": item["task"], "pair": item["pair"]}
        for arm in ARMS:
            raw = read(folder / arm / (key + ".json"))
            if raw["run"] not in servers:
                servers[raw["run"]] = read(folder / (raw["run"] + ".json"))
            meta = servers[raw["run"]]
            if (
                raw["id"] != key
                or raw["task"] != item["task"]
                or raw["arm"] != arm
                or meta["active_experts"] != int(arm[1:])
                or meta["arm"] != arm
                or meta["block"] != raw["block"]
                or raw["wall_s"] <= 0
                or raw["tokens"] <= 0
            ):
                raise ValueError(f"Bad checkpoint {key}")
            if row.setdefault("block", raw["block"]) != raw["block"]:
                raise ValueError("Unpaired blocks")
            text = raw["output"]
            digest = hashlib.sha256(text.encode()).hexdigest()
            pred = predict(text, raw["finish"])
            grade = answer(item, text)
            expected = (
                "format_error"
                if pred["strict"] is None
                else ("pass" if pred["strict"] == item["gold"] else "incorrect")
            )
            if grade != expected:
                raise ValueError("Independent final-line check failed")
            if original and read(folder / "domain-grades" / f"{arm}-{key}.json") != {
                "grade": grade,
                "sha256": digest,
            }:
                raise ValueError(f"Stale original grade {key}")
            row[arm] = {
                "sha256": digest,
                "prediction": pred,
                "wall_s": raw["wall_s"],
                "tokens": raw["tokens"],
                **{k: pred[k] == item["gold"] for k in METRICS},
            }
        rows.append(row)
    return rows


def summarize(rows):
    from audit import summarize as paired

    result = {}
    for task in COUNTS:
        group = [r for r in rows if r["task"] == task]
        result[task] = {metric: paired(group, *ARMS, metric) for metric in METRICS}
        result[task]["issues"] = {
            a: dict(Counter(r[a]["prediction"]["issue"] or "clear" for r in group))
            for a in ARMS
        }
    return result


def compare(old, new):
    changes = {}
    for task in COUNTS:
        for arm in ARMS:
            pairs = [
                (x[arm], y[arm])
                for x, y in zip(old, new, strict=True)
                if x["task"] == task
            ]
            changes[f"{task} {arm}"] = {
                "n": len(pairs),
                "identical": sum(a["sha256"] == b["sha256"] for a, b in pairs),
                **{
                    m: sum(a["prediction"][m] != b["prediction"][m] for a, b in pairs)
                    for m in METRICS
                },
            }
    return changes


def report(dest, old, new):
    result = {
        "original": summarize(old),
        "repeat": summarize(new),
        "agreement": compare(old, new),
    }
    save(dest / "comparison.json", result)
    lines = [
        "# Science repeat",
        "",
        "Counts show correct answers for four / eight experts. The final-line rule is primary. The two other columns are sensitivity checks on the same questions. Unresolved cases count as misses.",
        "",
        "| Sample | Task | N per setting | Final line | Earlier fallback | Guarded |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for sample in ("original", "repeat"):
        for task, n in COUNTS.items():
            cells = [
                " / ".join(map(str, result[sample][task][m]["passes"])) for m in METRICS
            ]
            lines.append(f"| {sample} | {task} | {n} | " + " | ".join(cells) + " |")
    same = sum(v["identical"] for v in result["agreement"].values())
    lines.extend(
        [
            "",
            f"{same} of {2 * len(new)} decoded texts matched exactly across runs. The repeated prompts do not increase the independent question count.",
            "",
            "The fallback was designed after seeing the first run. Review flagged answers before making claims about knowledge. The JSON report includes paired intervals and prediction changes.",
        ]
    )
    (dest / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf8")


def execute(args):
    dest = args.dest

    def update(stage, **extra):
        save(
            dest / "queue.json",
            {
                "stage": stage,
                "updated": now(),
                "pid": os.getpid(),
                "total": 640,
                **extra,
            },
        )

    try:
        update("preflight")
        opts = settings(args)
        raw = tasks(opts)
        if (
            raw != read(args.base / "tasks.json")
            or read(args.base / "queue.json")["stage"] != "complete"
        ):
            raise ValueError("Incomplete or modified source")
        items = [r for r in raw if r["task"] in COUNTS]
        if Counter(r["task"] for r in items) != COUNTS:
            raise ValueError("Wrong workload")
        opts.tasks = dest / "science.ndjson"
        encoded = "".join(json.dumps(r, sort_keys=True) + "\n" for r in items).encode()
        if opts.tasks.exists() and opts.tasks.read_bytes() != encoded:
            raise ValueError("Changed science subset")
        opts.tasks.write_bytes(encoded)
        files = [
            Path(__file__),
            *[
                Path(__file__).with_name(n + ".py")
                for n in ("bench", "domains", "audit", "report")
            ],
        ]
        freeze(
            dest / "protocol.json",
            {
                "files": {f.name: filehash(f) for f in files},
                "input": filehash(opts.tasks),
                "baseline": filehash(args.base / "manifest.json"),
                "metrics": list(METRICS),
                "counts": COUNTS,
            },
        )
        old = score(args.base, items, True)
        freeze(dest / "original.json", old)
        if args.check:
            update("checked")
            return
        for attempt in range(3):
            update("inference", attempt=attempt + 1)
            try:
                run(opts)
                break
            except (OSError, RuntimeError, httpx.TransportError):
                if attempt == 2:
                    raise
                time.sleep(30)
        if read(dest / "status.json")["state"] != "complete":
            update("paused")
            return
        update("grading")
        if read(dest / "tasks.json") != items:
            raise ValueError("Prompt mismatch")
        new = score(dest, items, False)
        save(dest / "repeat.json", new)
        report(dest, old, new)
        update("complete", completed=2 * len(new))
    except BaseException as exc:
        update("failed", error=type(exc).__name__)
        raise


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("base", "data", "dest"):
        cli.add_argument(arg, type=Path)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if args.dest.resolve() == args.base.resolve():
        raise ValueError("Use a different destination")
    args.dest.mkdir(exist_ok=True, parents=True)
    with exclusive(args.dest):
        execute(args)


if __name__ == "__main__":
    main()
