import ast
import importlib.util
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import domains
from bench import save
from prepare_domains import numeric_target


class TestDomains(unittest.TestCase):
    def test_waits_for_both_steps(self):
        with TemporaryDirectory() as folder:
            p = Path(folder)
            (p / "analysis").mkdir()
            self.assertFalse(domains.ready(p))
            save(p / "status.json", {"state": "complete", "completed": 8, "total": 8})
            save(p / "analysis/status.json", {"stage": "grading"})
            self.assertFalse(domains.ready(p))
            save(p / "analysis/status.json", {"stage": "complete"})
            self.assertFalse(domains.ready(p))
            save(p / "analysis/contrasts.json", {"comparisons": {}})
            self.assertTrue(domains.ready(p))
            save(p / "status.json", {"state": "running", "completed": 8, "total": 8})
            self.assertFalse(domains.ready(p))

    def test_parse(self):
        sci = {"task": "arc_direct", "gold": "C"}
        self.assertEqual(domains.answer(sci, "A is unlikely\n**Answer: C**"), "pass")
        self.assertEqual(domains.answer(sci, "Answer: C\nAnswer: D"), "incorrect")
        self.assertEqual(domains.answer(sci, "C or B"), "format_error")
        f = {"task": "finqa", "gold": "-4.13"}
        self.assertEqual(domains.answer(f, "Answer: -4.125"), "pass")
        self.assertEqual(domains.answer(f, "Answer: 4.13"), "incorrect")
        self.assertEqual(domains.answer(f, "$-4.13"), "format_error")

    def test_filter_labels(self):
        qa = {
            "question": "Total?",
            "gold_inds": {"table_1": "x"},
            "answer": "3",
            "exe_ans": 1,
        }
        item = {"qa": qa, "table": [["x", 3]]}
        self.assertIsNone(numeric_target(item))
        qa["exe_ans"] = 3
        self.assertEqual(numeric_target(item), "3.00")
        qa["gold_inds"] = {"text_1": "a"}
        self.assertIsNone(numeric_target(item))

    @unittest.skipUnless(importlib.util.find_spec("wasmtime"), "extras")
    def test_code_assembly(self):
        ref = {
            "prompt": "def f(x):\n    'Return x'\n",
            "canonical_solution": "    return x\n",
            "entry_point": "f",
            "test": "def check(f):\n    assert f(1)==1",
        }
        s = domains.program(
            ref, chr(96) * 3 + "python\ndef f(x): return 0\n" + chr(96) * 3
        )
        ast.parse(s)
        self.assertNotIn("return x", s)
        self.assertTrue(s.endswith("check(f)\n"))

    @unittest.skipUnless(importlib.util.find_spec("scipy"), "extras")
    def test_report(self):
        rows = []
        for task in domains.SIZES:
            for i in range(2):
                row = {"task": task, "pair": str(i), "block": i}
                for arm in domains.ARMS:
                    ok = task != "arc_direct" or arm == "k8"
                    row[arm] = {
                        "ok": ok,
                        "wall_s": 15 if arm == "k4" else 16,
                        "grade": "pass" if ok else "incorrect",
                        "tokens": 42,
                        "finish": "stop",
                        "decode_tps": 3,
                        "prompt_ms": 4,
                        "decode_ms": 15,
                    }
                rows.append(row)
        with TemporaryDirectory() as folder:
            p = Path(folder)
            domains.analyze_suite(rows, p)
            result = domains.read(p / "domain-report.json")
            self.assertEqual(result["deadlines"]["finqa"]["15"]["passes"], [2, 0])
            self.assertEqual(
                result["interactions"]["arc_explain minus arc_direct"]["delta_pp"], 100
            )
            self.assertIn("humaneval", (p / "RESULTS.md").read_text(encoding="utf-8"))

    @unittest.skipUnless(importlib.util.find_spec("wasmtime"), "extras")
    def test_stop_while_waiting(self):
        with TemporaryDirectory() as folder:
            p = Path(folder)
            args = SimpleNamespace(dest=p, after=p / "prior", check=False, archive=None)
            (p / "STOP").touch()
            with (
                patch("domains.settings"),
                patch("grade_mbpp.checked"),
                patch("domains.run") as infer,
                patch("builtins.print"),
            ):
                domains.execute(args)
            infer.assert_not_called()
            self.assertEqual(domains.read(p / "queue.json")["stage"], "paused")
