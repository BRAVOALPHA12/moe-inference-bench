"""Test the MBPP stop intervention on paired HumanEval generations."""

import argparse
import os
import tempfile
import time
from pathlib import Path

import httpx
from audit import digest, measurements, structure
from bench import now, save, tasks
from domains import ARMS, exclusive, filehash, program, settings
from finish_trial import contrast
from first_block import first
from grade_mbpp import WASI_SHA, Sandbox, checked, extract
from prepare_domains import human_rows
from report import read
from trial import STOP, run_trial


def preflight(args):
    args.baseline = args.base
    opts = settings(args)
    source = tasks(opts)
    if source != read(args.base / "tasks.json"):
        raise ValueError("Baseline tasks changed")
    checked(args.archive, WASI_SHA)
    refs = human_rows(args.data)
    items = {x["id"]: x for x in source if x["task"] == "humaneval"}
    if len(items) != 164 or set(refs) != {i["pair"] for i in items.values()}:
        raise ValueError("Incomplete HumanEval set")
    for item in items.values():
        if not item["prompt"].endswith(refs[item["pair"]]["prompt"]):
            raise ValueError("HumanEval stub changed")
    protocol = {
        "stop": STOP,
        "primary": "first Python block",
        "sensitivity": "longest Python block",
        "paired_prompts": len(items),
        "baseline": filehash(args.base / "manifest.json"),
        "sources": {
            name: filehash(Path(__file__).with_name(name + ".py"))
            for name in (
                "trial",
                "bench",
                "first_block",
                "human_trial",
                "domains",
                "grade_mbpp",
                "audit",
                "finish_trial",
            )
        },
    }
    path = args.dest / "protocol.json"
    if path.exists() and read(path) != protocol:
        raise ValueError("Protocol changed")
    save(path, protocol)
    return items, refs


def grade(box, ref, text, reference):
    candidate = first(text)
    longest = extract(text)

    def evaluate(code):
        if reference != "pass":
            return "reference_failed"
        source = (
            ref["prompt"]
            + "\n\n"
            + code
            + "\n\n"
            + ref["test"]
            + "\n\ncheck("
            + ref["entry_point"]
            + ")\n"
        )
        return box.check(source)

    status = evaluate(candidate)
    alt = evaluate(longest) if candidate != longest else status
    return {
        **structure(text),
        "sha256": digest(text),
        "reference": reference,
        "grade": status,
        "longest_grade": alt,
        "first_ok": status == "pass" if reference == "pass" else None,
        "ok": alt == "pass" if reference == "pass" else None,
    }


def score(args, items, refs, note):
    rows = measurements(args.dest, args.dest)
    if len(rows) != 164:
        raise ValueError("Missing pairs")
    with tempfile.TemporaryDirectory(dir=args.dest) as lib:
        box = Sandbox(args.archive, Path(lib))
        if (
            box.check("assert True") != "pass"
            or box.check("assert False") != "failed"
            or box.check("open('/runtime/lib/write','w')") == "pass"
        ):
            raise RuntimeError("WASI self-test failed")
        for n, row in enumerate(rows, 1):
            key = row["id"]
            ref = refs[items[key]["pair"]]
            reference = box.check(program(ref))
            for arm in ARMS:
                texts = {}
                for policy in ("full", "stop"):
                    name = arm + "-" + policy
                    text = read(args.dest / name / (key + ".json"))["output"]
                    texts[policy] = text
                    row[name].update(grade(box, ref, text, reference))
                row[arm + "_prefix_match"] = (
                    texts["stop"].rstrip() == texts["full"].split(STOP[0])[0].rstrip()
                )
                row[arm + "_baseline_match"] = (
                    texts["full"] == read(args.base / arm / (key + ".json"))["output"]
                )
            if n % 10 == 0:
                note("grading", graded=n)
    return rows


def write_report(rows, out):
    result = contrast(rows)
    result["full_text_matches_prior_run"] = {
        a: sum(r[a + "_baseline_match"] for r in rows) for a in ARMS
    }
    save(out / "contrasts.json", result)
    lines = [
        "# HumanEval stopping trial",
        "",
        "Both settings use the first Python block and withheld tests. Time includes failed requests. The 95% intervals resample paired prompts. Ratios below one favor the first configuration.",
        "",
        "| Comparison | Graded pairs | Passed | Seconds per pass | Time ratio (95% interval) | Pass change in points (95% interval) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, v in result["comparisons"].items():
        m = v["first_block"]
        if not m["n"] or not all(m["passes"]):
            lines.append(
                f"| {name} | {m['n']} | {m.get('passes', [])} | unavailable | unavailable | unavailable |"
            )
            continue
        lo, hi = m["paired_ci95"]["seconds_per_pass_ratio"]
        al, ah = m["paired_ci95"]["accuracy_delta_pp"]
        x, y = m["seconds_per_pass"]
        lines.append(
            f"| {name} | {m['n']} | {m['passes'][0]} / {m['passes'][1]} | {x:.2f} / {y:.2f} | {m['seconds_per_pass_ratio']:.3f} ({lo:.3f} to {hi:.3f}) | {m['accuracy_delta_pp']:+.2f} ({al:+.2f} to {ah:+.2f}) |"
        )
    for arm in ARMS:
        lines.extend(
            [
                "",
                f"{arm} matched the control prefix on {result['prefix_matches'][arm]}/{len(rows)} prompts. Full outputs matched the previous run on {result['full_text_matches_prior_run'][arm]}/{len(rows)} prompts.",
            ]
        )
    lines.extend(
        [
            "",
            "The stop sequence is a newline and three backticks. It can truncate an opening fence after a preamble. See contrasts.json for alternative extraction and block intervals. The intervention originated on MBPP. These HumanEval tasks were also measured earlier without the stop rule.",
        ]
    )
    (out / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "data", "archive", "dest"):
        p.add_argument(key, type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if args.dest.resolve() == args.base.resolve():
        raise ValueError("Use a fresh directory")
    args.dest.mkdir(parents=True, exist_ok=True)
    out = args.dest / "analysis"
    out.mkdir(exist_ok=True)

    def note(stage, **extra):
        save(
            out / "status.json",
            {"stage": stage, "pid": os.getpid(), "updated": now(), **extra},
        )

    with exclusive(args.dest):
        try:
            items, refs = preflight(args)
            if args.check:
                print("Preflight passed", len(items))
                return
            for i in range(3):
                note("generating", attempt=i + 1)
                try:
                    run_trial(args, "humaneval")
                    break
                except (OSError, RuntimeError, httpx.TransportError):
                    if i == 2:
                        raise
                    time.sleep(45)
            state = read(args.dest / "status.json")
            if state["state"] != "complete" or state["completed"] != 4 * len(items):
                note("paused")
                return
            note("grading")
            rows = score(args, items, refs, note)
            save(out / "measurements.json", rows)
            note("analysis")
            write_report(rows, out)
            note("complete", graded=len(rows))
        except BaseException as exc:
            note("failed", error=type(exc).__name__)
            raise


if __name__ == "__main__":
    main()
