#!/usr/bin/env python3
"""Prose must not reason out loud: the scheduler closes a `<think>` opened by the base model."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from codi_runtime import CodiRuntime, ContinuousBatchScheduler  # noqa: E402

VOCAB = {1: "<think>", 2: "\n\n", 3: "</think>", 4: "reasoning", 5: "Hola", 9: ""}
EOS = 9


class ProseEmptyThink(unittest.TestCase):
    def run_once(self, first: int = 1, **kw):
        """Stub model: reasons after `<think>`, answers once the block is closed."""
        rt = CodiRuntime(mock=True)
        seen: list[int] = []

        def decode_batch(slot_ids, toks):
            seen.extend(toks)
            closed = 3 in seen or first != 1
            return [EOS if t == 5 else (5 if closed else 4) for t in toks]

        rt.eos_ids = {EOS}
        rt.has_verify_tokens = False
        rt.run_codi_batch = lambda slot_ids, **_: [first] * len(slot_ids)
        rt.decode_batch = decode_batch
        rt.decode = lambda ids, **_: "".join(VOCAB[i] for i in ids)
        rt.encode = lambda text, **_: [2, 3, 2] if text == "\n\n</think>\n\n" else [7]
        sched = ContinuousBatchScheduler(rt)
        sched.start()
        try:
            return sched.generate(max_tokens=8, include_epistemic=False, **kw), seen
        finally:
            sched.stop()

    def test_think_is_closed_empty(self):
        res, seen = self.run_once(messages=[{"role": "user", "content": "como andas"}])
        self.assertEqual(res.text, "Hola")
        self.assertEqual(seen, [1, 2, 3, 2, 5])

    def test_enable_thinking_keeps_reasoning(self):
        res, _ = self.run_once(messages=[{"role": "user", "content": "como andas"}], enable_thinking=True)
        self.assertIn("reasoning", res.text)

    def test_raw_prompt_untouched(self):
        res, _ = self.run_once(prompt="como andas")
        self.assertIn("reasoning", res.text)

    def test_plain_answer_untouched(self):
        res, seen = self.run_once(first=5, messages=[{"role": "user", "content": "hola"}])
        self.assertEqual((res.text, seen), ("Hola", [5]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
