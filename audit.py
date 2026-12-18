"""Paired inference statistics from private checkpoints or shareable measurements."""

import argparse
import hashlib
import re
from collections import Counter
from pathlib import Path

import numpy as np
from bench import save
from report import read, report
from scipy.stats import binomtest

DRAWS = 20000
SEED = 80973
FIELDS = (
    "wall_s",
    "tokens",
    "decode_tps",
    "prompt_ms",
    "decode_ms",
    "finish",
    "prompt_tokens",
)
FENCE = re.compile(
    r"\x60{3}(?:python|py)?[ \t]*\r?\n(.*?)\x60{3}", re.IGNORECASE | re.DOTALL
)


def structure(text):
    match = FENCE.search(text)
    return {
        "chars": len(text),
        "first_end": match.end() if match else None,
        "trailing_chars": len(text[match.end() :].strip()) if match else 0,
        "complete_blocks": len(FENCE.findall(text)),
    }


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def measurements(run, dest):
    summary = report(run)
    if summary["state"] != "complete" or summary["pending_mbpp"]:
        raise ValueError("Incomplete run or pending grades")
    arms = [a["name"] for a in read(run / "manifest.json")["arms"]]
    first = {
        a: read(dest / f"{a}-first.json")
        for a in arms
        if (dest / f"{a}-first.json").exists()
    }
    rows = []
    for task in read(run / "tasks.json"):
        key = task["id"]
        record = {"id": key, "task": task["task"]}
        blocks = set()
        text = {}
        for arm in arms:
            r = read(run / arm / (key + ".json"))
            blocks.add(r["block"])
            meta = read(run / (r["run"] + ".json"))
            expected = arm.split("-")[0]
            if expected in ("k4", "k8") and meta["active_experts"] != int(expected[1:]):
                raise ValueError("Unverified count")
            if (
                min(r["wall_s"], r["tokens"]) <= 0
                or r["prompt_ms"] is None
                or r["decode_ms"] is None
            ):
                raise ValueError("Missing time or empty completion")
            rec = {k: r[k] for k in FIELDS}
            rec["ok"] = r["passed"]
            if task["task"] == "mbpp":
                grade = read(run / "grades" / f"{arm}-{key}.json")
                if grade["sha256"] != digest(r["output"]):
                    raise ValueError("Grade mismatch")
                rec["ok"] = (
                    None if grade["reference"] != "pass" else grade["status"] == "pass"
                )
                rec["grade"] = grade["status"]
                if arm in first:
                    alt = first[arm][key]
                    if (
                        alt["sha256"] != grade["sha256"]
                        or alt["original"] != grade["status"]
                    ):
                        raise ValueError("Stale alternative grades")
                    rec["first_ok"] = (
                        None if rec["ok"] is None else alt["status"] == "pass"
                    )
                    rec["changed"] = alt["changed"]
                rec.update(structure(r["output"]))
                text[arm] = r["output"]
            record[arm] = rec
        if len(blocks) != 1:
            raise ValueError("Unmatched block")
        record["block"] = blocks.pop()
        for name in ("k4", "k8"):
            if name + "-stop" in text:
                full = text[name + "-full"]
                record[name + "_prefix_match"] = (
                    text[name + "-stop"].rstrip()
                    == full.split("\n" + chr(96) * 3)[0].rstrip()
                )
        rows.append(record)
    return rows


def interval(x):
    values = np.asarray(x)
    values = values[np.isfinite(values)]
    return np.quantile(values, [0.025, 0.975]).tolist() if len(values) else [None, None]


def median_intervals(rows, a, b):
    """Resample prompts jointly to keep both arms of each comparison together."""
    rates = np.array([[r[k]["decode_tps"] for k in (a, b)] for r in rows], dtype=float)
    diffs = np.array([r[a]["wall_s"] - r[b]["wall_s"] for r in rows])
    rng = np.random.default_rng(SEED)
    ratios = []
    deltas = []
    for start in range(0, DRAWS, 500):
        idx = rng.integers(len(rows), size=(min(500, DRAWS - start), len(rows)))
        med = np.median(rates[idx], axis=1)
        ratios.extend(med[:, 0] / med[:, 1])
        deltas.extend(np.median(diffs[idx], axis=1))
    return {
        "median_tps_ratio": interval(ratios),
        "median_wall_delta_s": interval(deltas),
    }


def fraction(x, y):
    return float(x / y) if y else None


def vector(rows, a, b, metric):
    return np.array(
        [
            [
                r[a]["wall_s"],
                r[b]["wall_s"],
                r[a][metric],
                r[b][metric],
                r[a]["tokens"],
                r[b]["tokens"],
                1.0,
            ]
            for r in rows
        ],
        dtype=float,
    )


def resample(v, blocks=None, draws=DRAWS):
    """Sample paired questions, or entire paired blocks, with replacement."""
    rng = np.random.default_rng(SEED)
    if blocks is not None:
        groups = np.unique(blocks, return_inverse=True)[1]
        grouped = np.zeros((groups.max() + 1, v.shape[1]))
        np.add.at(grouped, groups, v)
        v = grouped
    if len(v) < 2:
        return {}
    results = []
    for start in range(0, draws, 500):
        idx = rng.integers(len(v), size=(min(500, draws - start), len(v)))
        sums = v[idx].sum(axis=1).T
        x, y, p, q, t, u, n = sums
        with np.errstate(divide="ignore", invalid="ignore"):
            results.append(
                np.array(
                    [
                        np.where((p > 0) & (q > 0), x * q / (y * p), np.nan),
                        (p - q) * 100 / n,
                        x / y,
                        t / u,
                    ]
                )
            )
    values = np.concatenate(results, axis=1)
    return {
        name: interval(arr)
        for name, arr in zip(
            (
                "seconds_per_pass_ratio",
                "accuracy_delta_pp",
                "wall_ratio",
                "token_ratio",
            ),
            values,
            strict=True,
        )
    }


def summarize(rows, a, b, metric="ok", bootstrap=True):
    rows = [r for r in rows if r[a][metric] is not None and r[b][metric] is not None]
    if not rows:
        return {"n": 0}
    v = vector(rows, a, b, metric)
    x, y, p, q, t, u, n = v.sum(axis=0)
    diff = v[:, 0] - v[:, 1]
    left = int(np.sum(v[:, 2] > v[:, 3]))
    right = int(np.sum(v[:, 3] > v[:, 2]))
    result = {
        "n": int(n),
        "passes": [int(p), int(q)],
        "seconds": [float(x), float(y)],
        "tokens": [int(t), int(u)],
        "seconds_per_pass": [fraction(x, p), fraction(y, q)],
        "seconds_per_pass_ratio": fraction(x * q, y * p) if q else None,
        "accuracy_delta_pp": float(100 * (p - q) / n),
        "wall_ratio": fraction(x, y),
        "token_ratio": fraction(t, u),
        "wins_only": [left, right],
        "first_faster": int(np.sum(diff < 0)),
        "ties": int(np.sum(diff == 0)),
        "median_wall_delta_s": float(np.median(diff)),
    }
    if bootstrap:
        result["paired_ci95"] = resample(v)
        result["block_ci95"] = resample(v, [r["block"] for r in rows])
        result["mcnemar_p"] = (
            float(binomtest(left, left + right).pvalue) if left + right else 1.0
        )
        nonzero = int(np.sum(diff != 0))
        result["time_sign_p"] = (
            float(binomtest(int(np.sum(diff < 0)), nonzero).pvalue) if nonzero else 1.0
        )
    return result


def diagnose(rows, a, b):
    out = {}
    for arm in (a, b):
        rr = [r[arm] for r in rows]
        out[arm] = {
            "n": len(rr),
            "wall_s": sum(r["wall_s"] for r in rr),
            "tokens": sum(r["tokens"] for r in rr),
            "median_tps": float(np.median([r["decode_tps"] for r in rr])),
            "prefill_s": sum(r["prompt_ms"] for r in rr) / 1000,
            "decode_s": sum(r["decode_ms"] for r in rr) / 1000,
            "capped": sum(r["finish"] == "length" for r in rr),
        }
        if "trailing_chars" in rr[0]:
            out[arm].update(
                multi_block=sum(r["complete_blocks"] > 1 for r in rr),
                tail_gt20=sum(r["trailing_chars"] > 20 for r in rr),
                tail_chars=sum(r["trailing_chars"] for r in rr),
                chars=sum(r["chars"] for r in rr),
                grade_counts=dict(Counter(r["grade"] for r in rr)),
            )
    return out


def analyze(rows, a="k4", b="k8", metric="ok"):
    result = {
        "draws": DRAWS,
        "seed": SEED,
        "direction": [a, b],
        "scorer": metric,
        "tasks": {},
    }
    for task in sorted({row["task"] for row in rows}):
        all_rows = [r for r in rows if r["task"] == task]
        valid = [
            r for r in all_rows if r[a][metric] is not None and r[b][metric] is not None
        ]
        if not valid:
            continue
        subsets = {
            "neither_capped": [
                r for r in valid if all(r[k]["finish"] != "length" for k in (a, b))
            ],
            "both_pass": [r for r in valid if r[a][metric] and r[b][metric]],
            "even_blocks": [r for r in valid if r["block"] % 2 == 0],
            "odd_blocks": [r for r in valid if r["block"] % 2 == 1],
            "drop_slowest_decile": sorted(
                valid, key=lambda r: max(r[a]["wall_s"], r[b]["wall_s"])
            )[: int(len(valid) * 0.9)],
            "omit_resumed_block_6": [r for r in valid if r["block"] != 6],
        }
        if task == "mbpp":
            subsets["neither_tail_gt20"] = [
                r
                for r in valid
                if max(r[a]["trailing_chars"], r[b]["trailing_chars"]) <= 20
            ]
            subsets["first_tail_gt20"] = [
                r for r in valid if r[a]["trailing_chars"] > 20
            ]
        item = {
            "all_timings": diagnose(all_rows, a, b),
            "timing_ci95": median_intervals(all_rows, a, b),
            "primary": summarize(valid, a, b, metric),
            "sensitivity": {
                k: summarize(v, a, b, metric, False) for k, v in subsets.items()
            },
        }
        if task == "mbpp" and "first_ok" in valid[0][a] and metric == "ok":
            item["first_block_rescore"] = summarize(valid, a, b, "first_ok", False)
        result["tasks"][task] = item
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "input", type=Path, help="Finished benchmark folder or compact measurement JSON"
    )
    p.add_argument("dest", type=Path)
    p.add_argument("--arms", nargs=2, default=["k4", "k8"])
    args = p.parse_args()
    args.dest.mkdir(exist_ok=True, parents=True)
    if args.input.is_dir():
        rows = measurements(args.input, args.dest)
        save(args.dest / "measurements.json", rows)
    else:
        rows = read(args.input)
    result = analyze(rows, *args.arms)
    save(args.dest / "audit.json", result)
    for task, data in result["tasks"].items():
        m = data["primary"]
        print(
            task,
            m["n"],
            m["passes"],
            m["seconds_per_pass_ratio"],
            m["paired_ci95"]["seconds_per_pass_ratio"],
            flush=True,
        )


if __name__ == "__main__":
    main()
