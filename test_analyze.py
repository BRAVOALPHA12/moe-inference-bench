import json
import tempfile
import unittest
from pathlib import Path

from analyze import MODES, compare, pair_task


def record(key, tokens, ok=True, finish="stop"):
    return {"id": key, "prompt": str(key), "ok": ok, "tokens": tokens, "finish": finish}


class PairingTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        for mode in MODES:
            (self.root / mode).mkdir()
            rows = [record(1, 8), record(2, 6, False, "length")]
            self.write(
                mode, rows if mode.endswith("4") else [record(2, 3), record(1, 2)]
            )

    def write(self, mode, rows):
        path = self.root / mode / "test.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    def test_order_independent_and_failed_tokens_included(self):
        result = compare(pair_task(self.root, "test"))
        self.assertEqual(result["phone_all"]["token_ratio"], 2.8)
        self.assertEqual(result["phone_all"]["k4"]["tokens_per_pass"], 14)
        self.assertEqual(result["phone_both_pass"]["k8"]["median"], 2)
        self.assertEqual(result["q8_neither_capped"]["n"], 1)

    def test_invalid_pairs(self):
        for rows in (
            [record(1, 1)],
            [record(1, 1)] * 2,
            [dict(record(1, 1), prompt="changed"), record(2, 2)],
            [record(1, -1), record(2, 2)],
        ):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.write("q8-k8", rows)
                pair_task(self.root, "test")

    def test_no_passes_or_tokens(self):
        row = compare([{mode: record(1, 0, False) for mode in MODES}])
        self.assertIsNone(row["phone_all"]["k4"]["tokens_per_pass"])
        self.assertIsNone(row["phone_all"]["token_ratio"])
        self.assertIsNone(row["q8_both_pass"]["k8"]["median"])


if __name__ == "__main__":
    unittest.main()
