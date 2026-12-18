"""Build a fixed mixed workload from four checksum-pinned public datasets."""

import argparse
import gzip
import hashlib
import json
import math
import random
import re
from collections import Counter
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

SEED = 20261216
SOURCES = json.loads(
    Path(__file__).with_name("domain_sources.json").read_text(encoding="utf-8")
)
SIZES = {
    "humaneval": 164,
    "arc_direct": 96,
    "arc_explain": 96,
    "sciq_closed": 64,
    "sciq_context": 64,
    "finqa": 64,
}


def checked(folder, name, download=False):
    path = folder / name
    url, expected = SOURCES[name]
    if not path.exists() and download:
        import httpx

        response = httpx.get(url, follow_redirects=True, timeout=90)
        response.raise_for_status()
        if hashlib.sha256(response.content).hexdigest() != expected:
            raise ValueError("Unexpected download digest")
        path.write_bytes(response.content)
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Unexpected digest for {name}")
    return path


def human_rows(folder):
    with gzip.open(checked(folder, "humaneval.jsonl.gz"), "rt", encoding="utf-8") as f:
        return {row["task_id"].replace("/", "-"): row for row in map(json.loads, f)}


def example(name, key, text, gold=None):
    return {
        "id": name + "-" + str(key),
        "task": name,
        "pair": str(key),
        "prompt": text,
        "metric": "unscored",
        "gold": gold,
    }


def question(text, options, explain=False, context=None):
    evidence = f"Supporting passage:\n{context}\n\n" if context else ""
    choices = "\n".join(
        f"{key}) {value}" for key, value in zip("ABCD", options, strict=True)
    )
    instruction = (
        "Give a short explanation, then end on a separate line with "
        if explain
        else "Give only "
    )
    return f"{evidence}{text.strip()}\n{choices}\n\n{instruction}'Answer: X', where X is one of A, B, C or D."


def numeric_target(row):
    qa = row["qa"]
    value = str(qa["answer"]).strip()
    if not (qa["gold_inds"] and all(k.startswith("table_") for k in qa["gold_inds"])):
        return None
    if len(str(row["table"])) >= 2200 or re.search(
        r"percent|ratio|rate|%|proportion|fraction", qa["question"], re.IGNORECASE
    ):
        return None
    if not re.fullmatch(r"-?\d+(?:\.\d+)?", value) or not isinstance(
        qa["exe_ans"], (float, int)
    ):
        return None
    if not math.isclose(float(value), qa["exe_ans"], rel_tol=1e-6, abs_tol=1e-6):
        return None
    return str(Decimal(value).quantize(Decimal(".01"), rounding=ROUND_HALF_UP))


def build(folder):
    import pyarrow.parquet as pq

    rows = []
    for key, row in human_rows(folder).items():
        prompt = (
            "Complete the Python function below. Include the signature, any required helpers and imports. "
            "Return one Python code block and no explanation.\n\n" + row["prompt"]
        )
        rows.append(example("humaneval", key, prompt))
    arc = pq.read_table(folder / "arc.parquet").to_pylist()
    candidates = [
        r
        for r in arc
        if r["choices"]["label"] == list("ABCD") and r["answerKey"] in list("ABCD")
    ]
    for i, r in enumerate(random.Random(SEED + 1).sample(candidates, 96)):
        for mode in ("direct", "explain"):
            item = example(
                "arc_" + mode,
                i,
                question(r["question"], r["choices"]["text"], mode == "explain"),
                r["answerKey"],
            )
            item["source_id"] = r["id"]
            rows.append(item)
    sciq = pq.read_table(folder / "sciq.parquet").to_pylist()
    pool = [
        (i, r)
        for i, r in enumerate(sciq)
        if 0 < len(r["support"].strip()) <= 1800
        and len(
            {
                r[k].strip().casefold()
                for k in ("correct_answer", "distractor1", "distractor2", "distractor3")
            }
        )
        == 4
    ]
    rng = random.Random(SEED + 2)
    # Reserve one alternate for a topic excluded before any inference.
    selected = [pair for pair in rng.sample(pool, 65) if pair[0] != 942][:64]
    for i, r in selected:
        choices = [r["correct_answer"]] + [r["distractor" + str(j)] for j in (1, 2, 3)]
        rng.shuffle(choices)
        answer = "ABCD"[choices.index(r["correct_answer"])]
        for mode in ("closed", "context"):
            prompt = question(
                r["question"],
                choices,
                context=r["support"] if mode == "context" else None,
            )
            rows.append(example("sciq_" + mode, i, prompt, answer))
    finance = json.loads((folder / "finqa.json").read_text(encoding="utf-8"))
    random.Random(SEED + 3).shuffle(finance)
    used = set()
    for r in finance:
        gold = numeric_target(r)
        if gold is None or r["filename"] in used:
            continue
        table = "\n".join(" | ".join(map(str, line)) for line in r["table"])
        if len(table.encode()) > 1650:
            continue
        prompt = (
            "Use only this financial table. Use the units in the question or table. "
            "Show the arithmetic briefly. End on a separate line with 'Answer: N', "
            "where N is a signed number rounded to two decimal places, without a currency symbol or commas.\n\n"
            + table
            + "\n\n"
            + r["qa"]["question"]
        )
        item = example("finqa", len(used), prompt, gold)
        item["source_id"] = r["id"]
        rows.append(item)
        used.add(r["filename"])
        if len(used) == 64:
            break
    random.Random(SEED + 4).shuffle(rows)
    if Counter(x["task"] for x in rows) != SIZES or len({x["id"] for x in rows}) != len(
        rows
    ):
        raise ValueError("Unexpected task mix")
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--download", action="store_true")
    args = p.parse_args()
    folder = args.folder
    folder.mkdir(parents=True, exist_ok=True)
    for name in SOURCES:
        checked(folder, name, args.download)
    rows = build(folder)
    raw = "".join(
        json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows
    ).encode()
    path = folder / "suite.ndjson"
    if path.exists() and path.read_bytes() != raw:
        raise ValueError("Input changed. Use a new folder.")
    path.write_bytes(raw)
    print(len(rows), hashlib.sha256(raw).hexdigest(), Counter(r["task"] for r in rows))
    print("Maximum prompt bytes", max(len(r["prompt"].encode()) for r in rows))


if __name__ == "__main__":
    main()
