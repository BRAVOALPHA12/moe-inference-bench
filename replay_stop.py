"""Recompute the first-block early-stop comparisons without running model code."""

import argparse
from pathlib import Path

from audit import summarize
from report import read


def replay(groups):
    for dataset, rows in groups.items():
        if not rows or len({r["id"] for r in rows}) != len(rows):
            raise ValueError(f"{dataset} needs one row per unique problem")
        for k in ("k4", "k8"):
            stop, full = k + "-stop", k + "-full"
            stats = summarize(rows, stop, full, "first_ok")
            if not stats["n"] or not all(stats["passes"]):
                raise ValueError(f"{dataset} {k} needs a pass under both policies")
            matches = sum(row[k + "_prefix_match"] for row in rows)
            yield dataset, k, matches, len(rows), stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "file", type=Path, nargs="?",
        default=Path(__file__).parent / "evidence" / "early-stop.json",
    )
    print("Full reply -> stop early. Time includes failures. CI resamples paired problems.")
    for name, k, matched, total, stats in replay(read(parser.parse_args().file)):
        early, normal = stats["seconds_per_pass"]
        new, old = stats["passes"]
        low, high = stats["paired_ci95"]["seconds_per_pass_ratio"]
        gain, loss = stats["wins_only"]
        print(
            f"{name} {k} | {stats['n']} graded | {normal:.2f} -> {early:.2f} s/pass | "
            f"{old} -> {new} passes (+{gain}, -{loss}) | "
            f"stop/full {early/normal:.3f} (95% CI {low:.3f} to {high:.3f}) | "
            f"{matched}/{total} recorded prefix matches"
        )


if __name__ == "__main__":
    main()
