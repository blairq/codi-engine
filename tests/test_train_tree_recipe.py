"""train-tree must not train a knowledge branch with the tool-call recipe."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.train.codi_train import _branch_recipe  # noqa: E402


class BranchRecipe(unittest.TestCase):
    def test_tool_branch_keeps_the_requested_settings(self):
        r = _branch_recipe({"mode": "tool"}, "toolpack_std", 3.5, 0.98, True)
        self.assertEqual((r["pack_mode"], r["profile"], r["epochs"], r["asvd_energy"]), ("tool", "toolpack_std", 3.5, 0.98))
        self.assertTrue(r["entropy_value_focus"])
        self.assertEqual(r["fact_token_weight"], 1.0)

    def test_knowledge_branch_gets_its_own_recipe(self):
        r = _branch_recipe({"mode": "knowledge"}, "toolpack_std", 3.5, 0.98, True)
        self.assertEqual((r["pack_mode"], r["profile"], r["epochs"], r["asvd_energy"]),
                         ("knowledge", "toolpack_knowledge", 4.0, 0.995))
        self.assertFalse(r["entropy_value_focus"])
        self.assertEqual(r["fact_token_weight"], 2.5)

    def test_explicit_profile_wins(self):
        self.assertEqual(_branch_recipe({"mode": "knowledge"}, "toolpack_full", 4.0, 0.0, False)["profile"], "toolpack_full")


if __name__ == "__main__":
    unittest.main()
