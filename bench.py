"""Run a paired, restartable benchmark of local GGUF models with llama-server."""

import argparse
import hashlib
import json
import os
import random
import re
import secrets
import socket
import statistics
import subprocess
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

import httpx
from analyze import pair_task


def now():
    return datetime.now(timezone.utc).isoformat()


def save(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    # On Windows a reader can briefly prevent replacement of an open file.
    # Keep the last complete JSON visible and retry only the atomic rename.
    for attempt in range(12):
        try:
            temp.replace(path)
            return
        except PermissionError:
            if attempt == 11:
                raise
            time.sleep(min(0.025 * 2**attempt, 1.0))


def tasks(args):
    if args.source:
        root = args.source / "bench/results"
        groups = {}
        for name, limit in (("mbpp", 257), ("gsm8k", 32), ("mmlu", 32)):
            rows = [p["phone-k8"] for p in pair_task(root, name)]
            random.Random(f"{args.seed}:{name}").shuffle(rows)
            groups[name] = [
                {
                    "id": f"{name}-{r['id']}",
                    "task": name,
                    "prompt": r["prompt"],
                    "metric": {"mbpp": "unscored", "mmlu": "choice", "gsm8k": "number"}[
                        name
                    ],
                    "gold": r.get("gold"),
                }
                for r in rows[:limit]
            ]
        # Start with one of each. Interleave the rest to make early pairs useful.
        result = []
        for i in range(len(groups["mbpp"])):
            result.append(groups["mbpp"][i])
            if i % 8 == 0 and i // 8 < len(groups["mmlu"]):
                for name in ("gsm8k", "mmlu"):
                    result.append(groups[name][i // 8])
    else:
        result = [
            json.loads(line)
            for line in args.tasks.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    if not result:
        raise ValueError("No tasks")
    seen = set()
    for item in result:
        item.setdefault("task", "custom")
        item.setdefault("metric", "exact" if "gold" in item else "unscored")
        key = str(item["id"])
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,100}", key) or key in seen:
            raise ValueError(
                "Use unique alphanumeric IDs with optional hyphens or underscores"
            )
        item["id"] = key
        seen.add(key)
        if not isinstance(item["prompt"], str) or not item["prompt"].strip():
            raise ValueError("Missing prompt")
        if item["metric"] not in ("number", "choice", "exact", "unscored"):
            raise ValueError("Unknown metric")
        if item["metric"] != "unscored" and item.get("gold") is None:
            raise ValueError("Missing gold answer")
    return result


def grade(item, text):
    metric = item["metric"]
    if metric == "unscored":
        return None
    gold = str(item["gold"]).strip()
    if metric == "exact":
        return text.strip() == gold
    if metric == "choice":
        found = re.findall(
            r"Answer\s*:\s*[*$\{(\\\s]*(?:text\{|textbf\{|boxed\{)?\s*\(?([ABCD])\b",
            text,
            re.IGNORECASE,
        )
        return bool(found) and found[-1].upper() == gold.upper()
    pattern = r"-?\$?\d[\d,]*(?:\.\d+)?"
    matches = re.findall(
        r"answer is[:\s]*\**\s*(" + pattern + r")", text, re.IGNORECASE
    ) or re.findall(pattern, text)

    def number(s):
        return Decimal(s.replace(",", "").replace("$", ""))

    return bool(matches) and number(matches[-1]) == number(gold)


def request(client, item, args, *, stop=None):
    body = {
        "messages": [{"role": "user", "content": item["prompt"]}],
        "seed": args.seed,
        "top_k": 1,
        "temperature": 0,
        "max_tokens": args.max_tokens,
        "cache_prompt": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if stop is not None:
        body["stop"] = stop
    start = time.perf_counter()
    response = client.post("/v1/chat/completions", json=body)
    seconds = time.perf_counter() - start
    response.raise_for_status()
    data = response.json()
    choice = data["choices"][0]
    text = choice["message"].get("content") or ""
    usage = data["usage"]
    timing = data.get("timings", {})
    if timing.get("cache_n", 0) or usage.get("prompt_tokens_details", {}).get(
        "cached_tokens", 0
    ):
        raise RuntimeError("Unexpected prompt cache reuse")
    return {
        "id": item["id"],
        "task": item["task"],
        "wall_s": seconds,
        "tokens": usage["completion_tokens"],
        "prompt_tokens": usage["prompt_tokens"],
        "finish": choice["finish_reason"],
        "decode_tps": timing.get("predicted_per_second"),
        "prompt_ms": timing.get("prompt_ms"),
        "decode_ms": timing.get("predicted_ms"),
        "output": text,
        "passed": grade(item, text),
        "at": now(),
    }


@contextmanager
def server(args, arm, block, run):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    cmd = [
        args.server,
        "-m",
        arm["path"],
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-c",
        str(args.ctx),
        "-np",
        "1",
        "-b",
        "128",
        "-ub",
        "64",
        "-t",
        str(args.threads),
        "-ngl",
        args.gpu_layers,
        "--no-warmup",
        "--no-webui",
        "--no-slots",
        "--no-cache-prompt",
        "--cache-ram",
        "0",
        "--reasoning",
        "off",
        "-lv",
        "4",
    ]
    if args.cpu_moe is not None:
        cmd += [
            "-ncmoe",
            str(args.cpu_moe),
            "--fit",
            "off",
            "--lazy-mode",
            "on",
            "--load-mode",
            "mmap",
            "--no-repack",
        ]
    if arm["k"] is not None:
        cmd += ["--override-kv", f"{args.expert_key}=int:{arm['k']}"]
    token = secrets.token_urlsafe(32)
    env = {k: v for k, v in os.environ.items() if not k.startswith("LLAMA_")}
    env["LLAMA_API_KEY"] = token
    logfile = args.out / f"{run}.log"
    with (
        logfile.open("wb") as stream,
        httpx.Client(
            base_url=f"http://127.0.0.1:{port}",
            headers={"Authorization": "Bearer " + token},
            trust_env=False,
            timeout=args.timeout,
        ) as client,
    ):
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=stream,
            stderr=stream,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        try:
            until = time.monotonic() + 300
            while time.monotonic() < until:
                if proc.poll() is not None:
                    raise RuntimeError(
                        f"Server exited {proc.returncode}, inspect {logfile.name}"
                    )
                try:
                    if client.get("/health", timeout=2).status_code == 200:
                        break
                except httpx.HTTPError:
                    pass
                time.sleep(1)
            else:
                raise TimeoutError("Server startup")
            info = logfile.read_text(encoding="utf-8", errors="replace")
            k = re.search(r"\bn_expert_used\s*=\s*(\d+)", info)
            if arm["k"] is not None and (not k or int(k[1]) != arm["k"]):
                raise RuntimeError("Active expert count not verified")
            gpu = re.search(r"using device (CUDA\d+) \(([^)]+)\)", info)
            mem = re.search(r"CUDA\d+ model buffer size\s*=\s*([\d.]+) MiB", info)
            if args.require_gpu and (
                not gpu
                or args.require_gpu not in gpu[2]
                or not mem
                or float(mem[1]) <= 0
            ):
                raise RuntimeError("Requested CUDA offload not verified")
            metadata = {
                "arm": arm["name"],
                "block": block,
                "run": run,
                "pid": proc.pid,
                "device": gpu[2] if gpu else None,
                "model_buffer_mib": float(mem[1]) if mem else None,
                "active_experts": int(k[1]) if k else None,
                "at": now(),
            }
            save(args.out / f"{run}.json", metadata)
            yield client, metadata
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def stats(rows):
    seconds = sum(r["wall_s"] for r in rows)
    tokens = sum(r["tokens"] for r in rows)
    scored = [r for r in rows if r["passed"] is not None]
    passes = sum(r["passed"] for r in scored)
    rates = [r["decode_tps"] for r in rows if r.get("decode_tps") is not None]
    return {
        "n": len(rows),
        "scored": len(scored),
        "passed": passes if scored else None,
        "total_s": seconds,
        "total_tokens": tokens,
        "median_s": statistics.median(r["wall_s"] for r in rows),
        "median_decode_tps": statistics.median(rates) if rates else None,
        "capped": sum(r["finish"] == "length" for r in rows),
        "seconds_per_pass": seconds / passes
        if passes and len(scored) == len(rows)
        else None,
        "tokens_per_pass": tokens / passes
        if passes and len(scored) == len(rows)
        else None,
    }


def paired(records, arms):
    common = set.intersection(*(set(records[a]) for a in arms))
    result = {}
    for task in sorted({records[arms[0]][key]["task"] for key in common}):
        keys = sorted(k for k in common if records[arms[0]][k]["task"] == task)
        result[task] = {a: stats([records[a][key] for key in keys]) for a in arms}
    return {"paired": len(common), "tasks": result}


def run(args):
    items = tasks(args)
    if args.experts:
        if (
            len(args.model) != 1
            or not args.expert_key
            or len(set(args.experts)) != len(args.experts)
        ):
            raise ValueError(
                "Expert sweep needs one model, distinct counts and --expert-key"
            )
        arms = [
            {"name": f"k{k}", "path": str(args.model[0].resolve()), "k": k}
            for k in args.experts
        ]
    else:
        arms = [
            {"name": f"model{i}", "path": str(p.resolve()), "k": None}
            for i, p in enumerate(args.model, 1)
        ]
    names = [a["name"] for a in arms]
    if not args.server.is_file() or not all(Path(a["path"]).is_file() for a in arms):
        raise FileNotFoundError("Check server and GGUF paths")
    args.out.mkdir(parents=True, exist_ok=True)
    config = {
        "options": vars(args),
        "arms": arms,
        "task_sha256": hashlib.sha256(
            json.dumps(items, sort_keys=True).encode()
        ).hexdigest(),
        "model_stats": [
            (Path(a["path"]).stat().st_size, Path(a["path"]).stat().st_mtime_ns)
            for a in arms
        ],
        "server_sha256": hashlib.sha256(args.server.read_bytes()).hexdigest(),
        "count": len(items),
    }
    config = json.loads(json.dumps(config, default=str))
    manifest = args.out / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")) != config:
        raise ValueError("Changed inputs or settings. Use a new output directory.")
    save(manifest, config)
    save(args.out / "tasks.json", items)
    records = {}
    for a in names:
        folder = args.out / a
        folder.mkdir(exist_ok=True)
        records[a] = {
            p.stem: json.loads(p.read_text(encoding="utf-8"))
            for p in folder.glob("*.json")
        }
    state = {
        "pid": os.getpid(),
        "total": len(items) * len(arms),
        "started": now(),
        "state": "running",
    }

    def update(**changes):
        state.update(changes, updated=now(), completed=sum(map(len, records.values())))
        save(args.out / "status.json", state)
        print(json.dumps(state), flush=True)

    try:
        warm = {
            "id": "warm",
            "task": "warm",
            "prompt": "List the even numbers from 2 to 12, separated by commas.",
            "metric": "unscored",
        }
        blocks = [items[:3]] + [
            items[i : i + args.block] for i in range(3, len(items), args.block)
        ]
        for b, group in enumerate(blocks):
            for arm in arms if b % 2 == 0 else arms[::-1]:
                name = arm["name"]
                todo = [r for r in group if r["id"] not in records[name]]
                if not todo:
                    continue
                if (args.out / "STOP").exists():
                    update(state="paused")
                    return
                run_id = f"block-{b:03}-{name}-{time.time_ns()}"
                update(block=b, arm=name, phase="loading", item=None)
                with server(args, arm, b, run_id) as (client, meta):
                    update(phase="warmup", server_pid=meta["pid"])
                    for _ in range(2):
                        request(client, warm, args)
                    for item in todo:
                        if (args.out / "STOP").exists():
                            update(state="paused")
                            return
                        update(phase="measuring", item=item["id"])
                        row = request(client, item, args)
                        row.update(arm=name, run=run_id, block=b)
                        save(args.out / name / (item["id"] + ".json"), row)
                        records[name][item["id"]] = row
                        save(args.out / "paired.json", paired(records, names))
        update(state="complete", phase="finished", item=None, server_pid=None)
    except BaseException as exc:
        update(state="failed", error=type(exc).__name__, server_pid=None)
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--server", type=Path, required=True)
    p.add_argument("--model", type=Path, nargs="+", required=True)
    p.add_argument("--expert-key")
    p.add_argument("--experts", type=int, nargs="+")
    p.add_argument("--cpu-moe", type=int)
    p.add_argument("--gpu-layers", default="auto")
    p.add_argument("--require-gpu")
    p.add_argument("--ctx", type=int, default=3072)
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--timeout", type=int, default=1800)
    p.add_argument("--block", type=int, default=12)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--source", type=Path)
    g.add_argument("--tasks", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if min(a.block, a.max_tokens, a.threads, a.timeout) <= 0 or a.max_tokens >= a.ctx:
        p.error("Use positive limits and leave room for the prompt")
    run(a)


if __name__ == "__main__":
    main()
