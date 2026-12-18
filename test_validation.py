"""Offline verification of the shareable results and intervention design."""

import importlib.util
import unittest
from pathlib import Path
from unittest.mock import patch

from report import read
from trial import schedule

ROOT = Path(__file__).parent
EXTRAS = all(importlib.util.find_spec(name) for name in ("scipy", "numpy", "wasmtime"))


class ScheduleTests(unittest.TestCase):
    def test_balanced_and_reproducible(self):
        inputs = [{"id": str(i)} for i in range(257)]
        blocks = list(schedule(inputs, 20261216))
        self.assertEqual(blocks, list(schedule(inputs[::-1], 20261216)))
        self.assertEqual([entry[1] for entry in blocks[:4]], ["k4", "k8", "k8", "k4"])
        expected = {
            (f"k{k}-{policy}", str(i))
            for i in range(257)
            for k in (4, 8)
            for policy in ("full", "stop")
        }
        entries = [
            (condition, item["id"])
            for _, _, group in blocks
            for condition, item in group
        ]
        self.assertEqual(len(entries), 1028)
        self.assertEqual(set(entries), expected)
        for i in range(0, len(blocks), 2):
            left, right = blocks[i][2], blocks[i + 1][2]
            self.assertEqual([r["id"] for _, r in left], [r["id"] for _, r in right])
            self.assertTrue(
                all(
                    a.split("-")[1] != b.split("-")[1]
                    for (a, _), (b, _) in zip(left, right, strict=True)
                )
            )


@unittest.skipUnless(
    EXTRAS, "Install requirements-extras.txt for the statistical checks"
)
class ValidationTests(unittest.TestCase):
    def test_code_boundaries(self):
        from audit import structure
        from first_block import first
        from grade_mbpp import extract

        f = chr(96) * 3
        s = f + "python\nx=1\n" + f + "\nLater\n" + f + "python\nx=10000\n" + f
        self.assertEqual(first(s), "x=1\n")
        self.assertEqual(first(s.split("\n" + f)[0]), "x=1")
        self.assertEqual(structure(s)["complete_blocks"], 2)
        self.assertEqual(extract(s), "x=10000\n")

    def test_bootstrap_preserves_pairs_and_blocks(self):
        import numpy as np
        from audit import resample

        data = np.array(
            [[2, 1, 1, 1, 6, 3, 1], [6, 3, 1, 1, 2, 1, 1], [8, 4, 1, 1, 8, 4, 1]],
            dtype=float,
        )
        for blocks in (None, [0, 0, 1]):
            report = resample(data, blocks, 500)
            self.assertEqual(report["seconds_per_pass_ratio"], [2.0, 2.0])
            self.assertEqual(report["accuracy_delta_pp"], [0.0, 0.0])
        data[:, 2] = 0
        self.assertEqual(
            resample(data, draws=300)["seconds_per_pass_ratio"], [None, None]
        )

    def test_independent_totals(self):
        from audit import summarize

        rows = read(ROOT / "evidence/rtx3060.json")
        self.assertEqual(len({r["id"] for r in rows}), 321)
        self.assertTrue(
            all(r["k4"]["prompt_tokens"] == r["k8"]["prompt_tokens"] for r in rows)
        )
        for r in rows:
            for arm in ("k4", "k8"):
                self.assertFalse(
                    set(r[arm]) & {"output", "prompt", "path", "at", "run", "gold"}
                )
        coding = [r for r in rows if r["task"] == "mbpp"]
        m = summarize(coding, "k4", "k8", bootstrap=False)
        self.assertEqual(
            (m["n"], m["passes"], m["wins_only"]), (256, [196, 213], [16, 33])
        )
        self.assertAlmostEqual(
            m["seconds_per_pass_ratio"], (2714.1278647 / 196) / (1596.250699 / 213)
        )
        self.assertEqual(
            summarize(coding, "k4", "k8", "first_ok", False)["passes"], [190, 213]
        )

    def test_followup_comparisons(self):
        from audit import summarize
        from finish_trial import contrast

        base = read(ROOT / "evidence/rtx3060.json")
        rows = [
            {
                **{
                    f"{arm}-{suffix}": r[arm]
                    for arm in ("k4", "k8")
                    for suffix in ("full", "stop")
                },
                "block": r["block"],
                "k4_prefix_match": True,
                "k8_prefix_match": True,
            }
            for r in base
            if r["task"] == "mbpp"
        ]

        def fast(pairs, a, b, metric, bootstrap=True):
            return summarize(pairs, a, b, metric, False)

        with patch("audit.summarize", fast):
            result = contrast(rows)
        self.assertEqual(
            result["comparisons"]["k4-stop/k4-full"]["first_block"][
                "seconds_per_pass_ratio"
            ],
            1,
        )
        self.assertEqual(
            result["comparisons"]["k4-stop/k8-stop"]["first_block"]["passes"],
            [190, 213],
        )


if __name__ == "__main__":
    unittest.main()
