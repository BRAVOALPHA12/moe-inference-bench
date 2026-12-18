"""Replay the coding prompts with and without a server-side newline/fence stop."""

import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path

from bench import now, request, save, server
from report import read

STOP = ["\n" + chr(96) * 3]


def schedule(rows, seed, block_size=12):
    if block_size < 1:
        raise ValueError("Empty block")
    items = sorted(rows, key=lambda r: r["id"])
    random.Random(seed).shuffle(items)
    # First block is a short end-to-end smoke check. Each prompt gets all conditions.
    batches = [items[:2]] + [
        items[i : i + block_size] for i in range(2, len(items), block_size)
    ]
    for b, batch in enumerate(batches):
        for name in ("k4", "k8") if b % 2 == 0 else ("k8", "k4"):
            todo = []
            for i, item in enumerate(batch):
                order = (
                    ("full", "stop")
                    if (i + b + (name == "k8")) % 2 == 0
                    else ("stop", "full")
                )
                todo.extend((name + "-" + condition, item) for condition in order)
            yield b, name, todo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    run_trial(args)


def run_trial(args, task="mbpp"):
    if task not in ("mbpp", "humaneval"):
        raise ValueError("Unsupported coding task")
    dest = args.dest
    dest.mkdir(exist_ok=True, parents=True)
    prior = read(args.baseline / "manifest.json")
    options = argparse.Namespace(**prior["options"])
    options.out = dest
    options.server = Path(options.server)
    if (
        hashlib.sha256(options.server.read_bytes()).hexdigest()
        != prior["server_sha256"]
    ):
        raise ValueError("Server binary changed")
    arms = {a["name"]: a for a in prior["arms"]}
    if set(arms) != {"k4", "k8"}:
        raise ValueError("Requires a k4/k8 run")
    for arm, expected in zip(prior["arms"], prior["model_stats"], strict=True):
        stat = Path(arm["path"]).stat()
        if [stat.st_size, stat.st_mtime_ns] != expected:
            raise ValueError("Model identity changed")
    original = read(args.baseline / "tasks.json")
    if (
        hashlib.sha256(json.dumps(original, sort_keys=True).encode()).hexdigest()
        != prior["task_sha256"]
    ):
        raise ValueError("Unexpected tasks")
    items = [x for x in original if x["task"] == task]
    if not items:
        raise ValueError("Missing coding tasks")
    configs = [
        dict(a, name=a["name"] + "-" + policy, stop=STOP if policy == "stop" else None)
        for a in arms.values()
        for policy in ("full", "stop")
    ]
    manifest = dict(
        prior,
        arms=configs,
        task_sha256=hashlib.sha256(
            json.dumps(items, sort_keys=True).encode()
        ).hexdigest(),
        count=len(items),
        design="paired-fence-v1",
        shuffle_seed=20261216,
    )
    manifest["options"]["out"] = str(dest)
    manifest["model_stats"] = [prior["model_stats"][0]] * 4
    path = dest / "manifest.json"
    if path.exists() and read(path) != manifest:
        raise ValueError("Destination contains a different experiment")
    save(path, manifest)
    save(dest / "tasks.json", items)
    for config in configs:
        (dest / config["name"]).mkdir(exist_ok=True)
    completed = sum(
        (dest / a["name"] / (x["id"] + ".json")).exists()
        for a in configs
        for x in items
    )
    state = {
        "started": now(),
        "state": "running",
        "total": 4 * len(items),
        "pid": os.getpid(),
    }

    def update(**changes):
        state.update(changes, completed=completed, updated=now())
        save(dest / "status.json", state)
        print(json.dumps(state), flush=True)

    try:
        for b, name, entries in schedule(
            items, manifest["shuffle_seed"], options.block
        ):
            todo = [
                (cond, item)
                for cond, item in entries
                if not (dest / cond / (item["id"] + ".json")).exists()
            ]
            if not todo:
                continue
            if (dest / "STOP").exists():
                update(state="paused")
                return
            run_id = f"block-{b:03}-{name}-{time.time_ns()}"
            update(phase="loading", block=b, arm=name, item=None, server_pid=None)
            with server(options, arms[name], b, run_id) as (client, meta):
                update(phase="warmup", server_pid=meta["pid"])
                for _ in range(2):
                    request(
                        client,
                        {
                            "id": "warm",
                            "task": "warm",
                            "prompt": "List the even numbers from 2 to 12, separated by commas.",
                            "metric": "unscored",
                        },
                        options,
                    )
                for cond, item in todo:
                    if (dest / "STOP").exists():
                        update(state="paused")
                        return
                    update(phase="measuring", arm=cond, item=item["id"])
                    stop = STOP if cond.endswith("-stop") else None
                    row = request(client, item, options, stop=stop)
                    row.update(arm=cond, block=b, run=run_id)
                    save(dest / cond / (item["id"] + ".json"), row)
                    completed += 1
        update(phase="finished", item=None, state="complete", server_pid=None)
    except BaseException as e:
        update(state="failed", error=type(e).__name__, server_pid=None)
        raise


if __name__ == "__main__":
    main()
