"""Regrade only changed MBPP submissions under a first-code-block policy."""

import argparse
import hashlib
import json
import re
import tempfile
from collections import Counter
from pathlib import Path

from bench import now, save
from grade_mbpp import TEST_SHA, Sandbox, checked, extract


def first(text):
    match = re.search(
        r"\x60{3}(?:python|py)?[ \t]*\r?\n(.*?)(?:\x60{3}|\Z)",
        text,
        re.DOTALL | re.IGNORECASE,
    )
    return match[1] if match else text


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("tests", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    args.dest.mkdir(exist_ok=True, parents=True)
    refs = {
        f"mbpp-{r['task_id']}": r
        for r in json.loads(checked(args.tests, TEST_SHA).read_text(encoding="utf-8"))
    }
    spec = json.loads((args.run / "manifest.json").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory(dir=args.dest) as lib:
        box = Sandbox(args.archive, Path(lib))
        if box.check("assert 1") != "pass" or box.check("assert False") != "failed":
            raise RuntimeError("WASI self-test")
        for arm in spec["arms"]:
            name = arm["name"]
            counts = Counter()
            results = {}
            for path in sorted((args.run / name).glob("mbpp-*.json")):
                source = json.loads(path.read_text(encoding="utf-8"))["output"]
                old = json.loads(
                    (args.run / "grades" / f"{name}-{path.name}").read_text()
                )
                if old["sha256"] != digest(source):
                    raise ValueError("Changed output")
                candidate = first(source)
                changed = candidate != extract(source)
                status = old["status"]
                if changed and old["reference"] == "pass":
                    test = refs[path.stem]
                    code = "\n".join(
                        test["test_imports"] + [candidate, ""] + test["test_list"]
                    )
                    status = box.check(code)
                counts[status] += 1
                results[path.stem] = {
                    "sha256": old["sha256"],
                    "changed": changed,
                    "status": status,
                    "original": old["status"],
                }
            save(args.dest / f"{name}-first.json", results)
            print(name, dict(counts), flush=True)
    save(args.dest / "first-complete.json", {"at": now(), "state": "complete"})


if __name__ == "__main__":
    main()
