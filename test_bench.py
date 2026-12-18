import contextlib
import io
import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import httpx
from bench import grade, paired, request, run, save, stats, tasks
from report import compare, report


def sample(key, elapsed, passed):
    return {
        "id": key,
        "task": "sample",
        "tokens": 10,
        "wall_s": elapsed,
        "passed": passed,
        "finish": "stop",
        "output": "result",
    }


class BenchmarkTests(unittest.TestCase):
    def test_retry_locked_status_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "status.json"
            save(path, {"completed": 144})
            replace = Path.replace
            attempts = []

            def locked_once(source, target):
                attempts.append(target)
                if len(attempts) == 1:
                    self.assertEqual(json.loads(path.read_text())["completed"], 144)
                    raise PermissionError("transient lock")
                return replace(source, target)

            with patch.object(Path, "replace", locked_once):
                save(path, {"completed": 145})
            self.assertEqual(attempts, [path, path])
            self.assertEqual(json.loads(path.read_text())["completed"], 145)

    def test_failure_cost_and_unscored(self):
        values = [sample("1", 1, True), sample("2", 3, False)]
        self.assertEqual(stats(values)["seconds_per_pass"], 4)
        self.assertEqual(stats(values)["tokens_per_pass"], 20)
        self.assertIsNone(stats(values[1:])["seconds_per_pass"])
        values[1]["passed"] = None
        self.assertIsNone(stats(values)["seconds_per_pass"])

    def test_pair_intersection_and_direction(self):
        first = sample("1", 1, True)
        second = sample("1", 4, True)
        results = {"x": {"1": first, "2": sample("2", 100, False)}, "y": {"1": second}}
        self.assertEqual(
            paired(results, ["x", "y"])["tasks"]["sample"]["x"]["total_s"], 1
        )
        result = compare([first], [second])
        self.assertEqual(result["median_delta_both_pass_s"], -3)
        self.assertEqual(result["ratios"]["total_s"], 0.25)
        with self.assertRaises(ValueError):
            compare([first], [sample("other", 1, True)])

    def test_metrics(self):
        self.assertTrue(
            grade({"metric": "number", "gold": 1500}, "The answer is $1,500.00.")
        )
        self.assertTrue(grade({"metric": "choice", "gold": "C"}, "Answer: **C**"))
        self.assertFalse(grade({"metric": "exact", "gold": "42"}, "Maybe 42"))
        self.assertIsNone(grade({"metric": "unscored"}, "anything"))

    def test_request_disallows_cached_tokens(self):
        def respond(req):
            body = json.loads(req.content)
            self.assertFalse(body["cache_prompt"])
            self.assertEqual(body["temperature"], 0)
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "hi"}}],
                    "usage": {},
                    "timings": {"cache_n": 1},
                },
            )

        with (
            httpx.Client(
                transport=httpx.MockTransport(respond), base_url="http://localhost"
            ) as client,
            self.assertRaises(RuntimeError),
        ):
            request(client, {"prompt": "hi"}, Namespace(seed=1, max_tokens=10))

    def test_multiple_models_resume_and_integrity(self):
        calls = []

        @contextlib.contextmanager
        def fake_server(args, arm, block, run):
            calls.append((block, arm["name"]))
            yield None, {"pid": 1}

        with (
            tempfile.TemporaryDirectory() as folder,
            patch("bench.server", fake_server),
            patch(
                "bench.request",
                side_effect=lambda client, item, args: dict(
                    sample(item["id"], 2, True), task=item["task"]
                ),
            ),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            root = Path(folder)
            source = Path(__file__).parent / "examples/smoke.ndjson"
            args = Namespace(
                source=None,
                tasks=source,
                server=source,
                model=[source, source],
                out=root,
                block=2,
                experts=None,
            )
            run(args)
            self.assertEqual(
                calls, [(0, "model1"), (0, "model2"), (1, "model2"), (1, "model1")]
            )
            self.assertEqual(report(root)["paired"], 4)
            calls.clear()
            run(args)
            self.assertFalse(calls)
            args.block = 3
            with self.assertRaises(ValueError):
                run(args)
            args.tasks = root / "bad.ndjson"
            args.tasks.write_text(source.read_text() * 2)
            with self.assertRaises(ValueError):
                tasks(args)
            (root / "tasks.json").write_text("[]")
            with self.assertRaises(ValueError):
                report(root)


if __name__ == "__main__":
    unittest.main()
