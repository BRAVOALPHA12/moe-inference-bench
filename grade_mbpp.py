"""Grade MBPP in separate WebAssembly instances. Never exec completions on the host."""

import argparse
import hashlib
import json
import re
import threading
import time
import zipfile
from pathlib import Path

import wasmtime as wasm
from bench import now, save

WASI_SHA = "b8a63559c56760bbdc310dedb74fd69d10bcbafae26b705bea0ad353ad256888"
TEST_SHA = "ca95deaa9a01ef0a6f439f88bcf0dd3db3563d22f22aad6cae04ebb9a8d8c8e9"


def checked(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Unexpected SHA-256 for {path.name}")
    return path


def extract(text):
    parts = re.findall(
        r"\x60\x60\x60(?:python|py)?[ \t]*\r?\n(.*?)\x60\x60\x60",
        text,
        re.DOTALL | re.IGNORECASE,
    )
    if parts:
        return max(parts, key=len)
    return re.split(
        r"\x60\x60\x60(?:python|py)?[ \t]*\r?\n", text, maxsplit=1, flags=re.IGNORECASE
    )[-1]


class Sandbox:
    def __init__(self, archive, lib):
        with zipfile.ZipFile(checked(archive, WASI_SHA)) as z:
            for name in z.namelist():
                if name.startswith("lib/") and not name.endswith("/"):
                    path = lib / name[4:]
                    path.parent.mkdir(exist_ok=True, parents=True)
                    path.write_bytes(z.read(name))
            binary = z.read("python.wasm")
        self.lib = lib
        cfg = wasm.Config()
        cfg.consume_fuel = True
        cfg.epoch_interruption = True
        cfg.parallel_compilation = False
        self.engine = wasm.Engine(cfg)
        self.module = wasm.Module(self.engine, binary)
        self.linker = wasm.Linker(self.engine)
        self.linker.define_wasi()

    def check(self, source, seconds=15, fuel=5_000_000_000):
        wasi = wasm.WasiConfig()
        # Only the guest interpreter receives this program. Catch failures before
        # the guest spends its instruction budget formatting a traceback.
        program = (
            "try:\n    exec("
            + repr(source)
            + ", {})\nexcept BaseException:\n    raise SystemExit(1)\nraise SystemExit(42)"
        )
        wasi.argv = ["python", "-B", "-S", "-c", program]
        wasi.env = [
            ("PYTHONHOME", "/runtime"),
            ("PYTHONHASHSEED", "0"),
            ("PYTHONUTF8", "1"),
        ]
        wasi.preopen_dir(str(self.lib), "/runtime/lib", fs_mutable=False)
        # No inherited stdin, stdout, stderr, sockets, credentials or work directory.
        with wasm.Store(self.engine) as store:
            store.set_wasi(wasi)
            store.set_limits(memory_size=192 * 1024 * 1024, instances=1)
            store.set_fuel(fuel)
            store.set_epoch_deadline(1)
            timer = threading.Timer(seconds, self.engine.increment_epoch)
            timer.start()
            try:
                obj = self.linker.instantiate(store, self.module)
                obj.exports(store)["_start"](store)
                return "early_exit"
            except wasm.ExitTrap as exc:
                return "pass" if exc.code == 42 else "failed"
            except wasm.Trap as exc:
                return (
                    "resource_limit"
                    if exc.trap_code
                    in (wasm.TrapCode.OUT_OF_FUEL, wasm.TrapCode.INTERRUPT)
                    else "trap"
                )
            finally:
                timer.cancel()
                timer.join()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("tests", type=Path)
    p.add_argument("--wait", action="store_true")
    args = p.parse_args()
    run = args.run
    refs = {
        f"mbpp-{row['task_id']}": row
        for row in json.loads(checked(args.tests, TEST_SHA).read_text(encoding="utf-8"))
    }
    items = json.loads((run / "tasks.json").read_text(encoding="utf-8"))
    tests = {i["id"]: refs[i["id"]] for i in items if i["task"] == "mbpp"}
    if not tests or any(
        not all(t in i["prompt"] for t in tests[i["id"]]["test_list"])
        for i in items
        if i["task"] == "mbpp"
    ):
        raise ValueError("Test and prompt mismatch")
    if args.wait:
        while json.loads((run / "status.json").read_text())["state"] == "running":
            time.sleep(30)
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    out = run / "grades"
    out.mkdir(exist_ok=True)
    import tempfile

    with tempfile.TemporaryDirectory(dir=out) as folder:
        box = Sandbox(args.archive, Path(folder))
        if (
            box.check("assert 2+2==4") != "pass"
            or box.check("assert False") != "failed"
        ):
            raise RuntimeError("WASI self-test failed")
        if (
            box.check("open('/runtime/lib/test-write','w')") == "pass"
            or box.check("raise SystemExit(0)") == "pass"
        ):
            raise RuntimeError("Isolation or early exit check failed")
        for key, test in tests.items():
            candidates = [run / a["name"] / (key + ".json") for a in manifest["arms"]]
            if not any(p.exists() for p in candidates):
                continue

            def program(code, test=test):
                return "\n".join(test["test_imports"] + [code, ""] + test["test_list"])

            reference = box.check(program(test["code"]))
            for path in candidates:
                if not path.exists():
                    continue
                row = json.loads(path.read_text(encoding="utf-8"))
                target = out / (path.parent.name + "-" + key + ".json")
                digest = hashlib.sha256(row["output"].encode()).hexdigest()
                if (
                    target.exists()
                    and json.loads(target.read_text())["sha256"] == digest
                ):
                    continue
                status = (
                    box.check(program(extract(row["output"])))
                    if reference == "pass"
                    else "reference_failed"
                )
                save(
                    target,
                    {
                        "status": status,
                        "reference": reference,
                        "sha256": digest,
                        "at": now(),
                    },
                )
                print(path.parent.name, key, status, flush=True)
    from report import report, show

    result = report(run)
    save(run / "report.json", result)
    show(result)
    print("Grading complete", flush=True)


if __name__ == "__main__":
    main()
