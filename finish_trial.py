"""Wait for every condition before grading the fence intervention and computing contrasts."""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from bench import now, save
from report import read


def contrast(rows):
    from audit import diagnose, summarize

    output = {"n": len(rows), "prefix_matches": {}, "comparisons": {}}
    for arm in ("k4", "k8"):
        output["prefix_matches"][arm] = sum(r[arm + "_prefix_match"] for r in rows)
    for left, right in [
        ("k4-stop", "k4-full"),
        ("k8-stop", "k8-full"),
        ("k4-stop", "k8-stop"),
        ("k4-full", "k8-full"),
    ]:
        output["comparisons"][left + "/" + right] = {
            "first_block": summarize(rows, left, right, "first_ok"),
            "longest_block": summarize(rows, left, right, "ok", False),
            "timing": diagnose(rows, left, right),
        }
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("tests", type=Path)
    p.add_argument("--wait", action="store_true")
    args = p.parse_args()
    dest = args.run / "analysis"
    dest.mkdir(exist_ok=True, parents=True)

    def note(stage):
        save(
            dest / "status.json", {"stage": stage, "pid": os.getpid(), "updated": now()}
        )
        print(stage, flush=True)

    try:
        note("waiting")
        while True:
            state = read(args.run / "status.json")
            if state["state"] == "complete" and state["completed"] == state["total"]:
                break
            if not args.wait or state["state"] != "running":
                note("incomplete")
                return
            time.sleep(20)
        for script, other in [("grade_mbpp", []), ("first_block", [dest])]:
            note(script)
            subprocess.run(
                [
                    sys.executable,
                    Path(__file__).with_name(script + ".py"),
                    args.run,
                    args.archive,
                    args.tests,
                    *other,
                ],
                check=True,
            )
        note("paired_analysis")
        from audit import measurements

        rows = measurements(args.run, dest)
        save(dest / "measurements.json", rows)
        result = contrast(rows)
        save(dest / "contrasts.json", result)
        lines = [
            "# Does stopping after the first code block help?",
            "",
            (
                "Ratios compare the first configuration with the second. Values below one favor the first on time. "
                "The main analysis scores the first Python block in both policies. The 95% intervals resample matched prompts."
            ),
            "",
            "| Comparison | Graded pairs | Passes | Seconds per pass | Time ratio (95% interval) | Accuracy change in points (95% interval) |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for name, values in result["comparisons"].items():
            m = values["first_block"]
            lo, hi = m["paired_ci95"]["seconds_per_pass_ratio"]
            al, ah = m["paired_ci95"]["accuracy_delta_pp"]
            left, right = m["seconds_per_pass"]
            lines.append(
                f"| {name} | {m['n']} | {m['passes'][0]} / {m['passes'][1]} | {left:.2f} / {right:.2f} | {m['seconds_per_pass_ratio']:.3f} ({lo:.3f} to {hi:.3f}) | {m['accuracy_delta_pp']:+.2f} ({al:+.2f} to {ah:+.2f}) |"
            )
        lines.extend(
            [
                "",
                f"Trimmed stopped output matched the expected control prefix for {result['prefix_matches']['k4']}/{len(rows)} four-expert prompts and {result['prefix_matches']['k8']}/{len(rows)} eight-expert prompts.",
                "",
                "The same tasks motivated this intervention. These results apply to the tested model, hardware and visible tests. See contrasts.json for block intervals, raw timings and the alternative extraction rule.",
            ]
        )
        (dest / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        note("complete")
    except BaseException:
        note("failed")
        raise


if __name__ == "__main__":
    main()
