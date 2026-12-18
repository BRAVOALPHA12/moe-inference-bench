import unittest
from decimal import Decimal
from pathlib import Path

from decisions import coding, numeric, read, review, sensitivity, validate, wilson

HERE = Path(__file__).parent / "evidence"


class TestDecisions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows = read(HERE / "business.json")
        validate(rows)
        cls.finance = [r for r in rows if r["task"] == "finqa"]
        cls.code = [r for r in rows if r["task"] == "humaneval"]

    def test_parser(self):
        self.assertIsNone(numeric("I got 42"))
        self.assertEqual(numeric("Calculation\n**Answer: -1.125**"), Decimal("-1.13"))

    def test_label_effect(self):
        alt = sensitivity(self.finance, read(HERE / "finqa-sensitivity.json"))
        primary = review(self.finance)
        other = review(alt)
        for name, expected in (("agreement", 1), ("k8_budget", 3)):
            self.assertEqual(primary[name]["review"], 13)
            self.assertEqual(primary[name]["mismatched"], expected)
            self.assertEqual(other[name]["mismatched"], 1)
            self.assertEqual(other[name]["review"], 13)
            self.assertEqual(other[name]["seconds"], primary[name]["seconds"])

    def test_deadline_and_overhead(self):
        base = review(self.finance, 15)
        slow = review(self.finance, 15, 15)
        self.assertEqual(base["agreement"]["released"], 32)
        self.assertEqual(slow["agreement"]["released"], 0)
        self.assertEqual(slow["k8_budget"]["released"], 0)
        self.assertIsNone(slow["agreement"]["mismatch_interval"])
        self.assertGreater(wilson(0, 32)[1], 0.1)

    def test_inputs(self):
        with self.assertRaises(ValueError):
            validate(self.finance * 2)
        with self.assertRaises(ValueError):
            sensitivity(self.finance, {"unseen": {"k8": True}})

    def test_coding(self):
        for t, counts in ((5, [35, 6]), (15, [106, 127])):
            result = coding(self.code, t)
            self.assertEqual([r["passed"] for r in result.values()], counts)
            for arm in result.values():
                self.assertEqual(sum(arm.values()), 164)
