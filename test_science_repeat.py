import unittest

from domains import answer
from science_repeat import predict


class ScienceChecks(unittest.TestCase):
    def test_format(self):
        for s in ("Answer: D", "**Answer: D**", "why\n(d).", "D"):
            p = predict(s, "stop")
            self.assertEqual([p[m] for m in ("strict", "replay", "guarded")], ["D"] * 3)
            self.assertEqual(answer({"task": "arc_direct", "gold": "D"}, s), "pass")

    def test_choice_before_text(self):
        for s in ("**Answer: C**\n\nReasoning", "C) a label", "C. label"):
            p = predict(s, "stop")
            self.assertIsNone(p["strict"])
            self.assertEqual(p["replay"], "C")
            self.assertEqual(p["guarded"], "C")

    def test_conflicting(self):
        for s in ("Answer: D\nAnswer: A", "A) x\nB) y", "B) y\nThe answer is C."):
            p = predict(s, "stop")
            self.assertIsNone(p["guarded"])
            self.assertEqual(p["issue"], "conflicting")

    def test_boundary(self):
        for s in ("", "A cat", "Answer: Banana", "x\nB) middle\nx"):
            self.assertIsNone(predict(s, "stop")["guarded"])
        self.assertIsNone(predict("Answer: D", "length")["guarded"])
        self.assertEqual(predict("Answer: D", "length")["strict"], "D")
