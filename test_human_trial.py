import importlib.util
import unittest
from unittest.mock import Mock


@unittest.skipUnless(
    importlib.util.find_spec("wasmtime") and importlib.util.find_spec("scipy"), "extras"
)
class HumanTrialTests(unittest.TestCase):
    def test_first_block_pair(self):
        from human_trial import grade
        from trial import STOP

        box = Mock()
        box.check.return_value = "pass"
        ref = {
            "entry_point": "foo",
            "prompt": "def foo():\n    'Return one.'\n",
            "test": "def check(f):\n    assert f()==1",
        }
        fence = chr(96) * 3
        response = (
            fence
            + "python\ndef foo(): return 1\n"
            + fence
            + "\nExample\n"
            + fence
            + "python\ndef foo(): return 200000\n"
            + fence
        )
        full = grade(box, ref, response, "pass")
        first = box.check.call_args_list[0].args[0]
        self.assertIn("return 1", first)
        self.assertNotIn("return 200000", first)
        self.assertTrue(first.endswith("check(foo)\n"))
        self.assertIn("return 200000", box.check.call_args_list[1].args[0])
        cut = grade(box, ref, response.split(STOP[0])[0], "pass")
        self.assertEqual(full["first_ok"], cut["first_ok"])
        self.assertIn("return 1", box.check.call_args.args[0])
        box.reset_mock()
        missing = grade(box, ref, response, "failed")
        self.assertIsNone(missing["first_ok"])
        box.check.assert_not_called()
