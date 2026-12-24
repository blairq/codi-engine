#!/usr/bin/env python3
"""Unit tests for:
  1. `toolpack_knowledge` profile (`L10..L31` incl. MLP_GATE, MLP_UP, MLP_DOWN)
  2. `compute_knowledge_fact_weights` domain-agnostic factual token boosting
  3. `codi_train.py` CLI parser for `toolpack` flags
  4. Runtime State/Schema Grounding Validator (`codi_runtime.state_validator`)

100% CPU-only and 100% domain-agnostic.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "python")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from codi_runtime import (  # noqa: E402
    extract_allowed_options_from_state,
    parse_xml_tool_call,
    validate_tool_call_against_state,
)
from tools.train.codi_train import _build_toolpack_config, build_parser  # noqa: E402
from tools.train.toolpack_io import LoraTargetId  # noqa: E402
from tools.train.train_toolpack import (  # noqa: E402
    TOOLPACK_PROFILES,
    ToolpackTrainConfig,
    compute_knowledge_fact_weights,
    resolve_profile_layers_and_targets,
)


class _PieceTokenizer:
    """Minimal deterministic piece-level tokenizer for CPU unit tests."""

    def __init__(self, pieces: list[str]) -> None:
        self._pieces = list(pieces)

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return "".join(self._pieces[i] for i in ids)


class TestToolpackKnowledgeProfile(unittest.TestCase):
    def test_profile_exists_and_resolves_mid_upper_layers(self) -> None:
        self.assertIn("toolpack_knowledge", TOOLPACK_PROFILES)
        layers, targets, leaf_names = resolve_profile_layers_and_targets("toolpack_knowledge", num_layers=32)
        self.assertEqual(layers, list(range(10, 32)))
        self.assertEqual(
            set(targets),
            {
                LoraTargetId.GDN_OUT_PROJ,
                LoraTargetId.ATTN_O_PROJ,
                LoraTargetId.MLP_GATE,
                LoraTargetId.MLP_UP,
                LoraTargetId.MLP_DOWN,
            },
        )
        for leaf in ("out_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
            self.assertIn(leaf, leaf_names)

    def test_config_default_fact_token_weight(self) -> None:
        cfg = ToolpackTrainConfig()
        self.assertEqual(cfg.fact_token_weight, 1.0)


class TestComputeKnowledgeFactWeights(unittest.TestCase):
    def test_boosts_factual_tokens_and_keeps_stopwords_at_one(self) -> None:
        pieces = [
            "The",      # 0: first token + stopword -> 1.0
            " ",        # 1: whitespace -> 1.0
            "sensor",   # 2: lowercase noun -> 1.0
            " ",        # 3: whitespace -> 1.0
            "runs",     # 4: lowercase verb -> 1.0
            " ",        # 5: whitespace -> 1.0
            "at",       # 6: short lowercase -> 1.0
            " ",        # 7: whitespace -> 1.0
            "68.0",     # 8: digits -> 2.5
            "°C",       # 9: technical symbol -> 2.5
            " ",        # 10: whitespace -> 1.0
            "and",      # 11: EN stopword -> 1.0
            " ",        # 12: whitespace -> 1.0
            "65%",      # 13: digit + % -> 2.5
            " ",        # 14: whitespace -> 1.0
            "RH",       # 15: exact tech unit / uppercase -> 2.5
            ",",        # 16: punctuation -> 1.0
            " ",        # 17: whitespace -> 1.0
            "para",     # 18: ES stopword -> 1.0
            " ",        # 19: whitespace -> 1.0
            "CMD-RST-9",  # 20: hyphenated code + digit -> 2.5
            " ",        # 21: whitespace -> 1.0
            "with",     # 22: EN stopword -> 1.0
            " ",        # 23: whitespace -> 1.0
            "SKU-99A",  # 24: hyphenated code + digit -> 2.5
            " ",        # 25: whitespace -> 1.0
            "in",       # 26: lowercase -> 1.0
            " ",        # 27: whitespace -> 1.0
            "V_ref",    # 28: underscored identifier -> 2.5
            " ",        # 29: whitespace -> 1.0
            "Orion",    # 30: mid-sentence proper noun -> 2.5
            ". ",       # 31: sentence end -> 1.0
            "Next",     # 32: immediately after '. ' -> 1.0
            " ",        # 33: whitespace -> 1.0
            "como",     # 34: ES stopword -> 1.0
            " ",        # 35: whitespace -> 1.0
            "mbar",     # 36: exact technical unit -> 2.5
        ]
        tok = _PieceTokenizer(pieces)
        ids = list(range(len(pieces)))
        w = compute_knowledge_fact_weights(tok, ids, fact_weight=2.5)
        self.assertEqual(len(w), len(pieces))

        boosted_indices = {8, 9, 13, 15, 20, 24, 28, 30, 36}
        for idx in range(len(pieces)):
            expected = 2.5 if idx in boosted_indices else 1.0
            self.assertEqual(w[idx], expected, f"Mismatch at idx={idx} ({pieces[idx]!r}): got {w[idx]}")

    def test_weight_one_and_empty_returns_ones(self) -> None:
        tok = _PieceTokenizer(["68.0", "°C", "CMD-RST-9"])
        self.assertEqual(compute_knowledge_fact_weights(tok, [0, 1, 2], fact_weight=1.0), [1.0, 1.0, 1.0])
        self.assertEqual(compute_knowledge_fact_weights(tok, [], fact_weight=2.5), [])


class TestCodiTrainCLIParser(unittest.TestCase):
    def test_toolpack_subcommand_accepts_knowledge_and_flags(self) -> None:
        parser = build_parser()
        args = parser.parse_args(
            [
                "toolpack",
                "--bacodi",
                "base.bacodi",
                "--branch",
                "manual_branch",
                "--data",
                "branch.jsonl",
                "--output",
                "out.toolpack",
                "--profile",
                "toolpack_knowledge",
                "--fact-token-weight",
                "2.5",
                "--entropy-value-focus",
                "--permute-state-lists",
            ]
        )
        self.assertEqual(args.profile, "toolpack_knowledge")
        self.assertEqual(args.fact_token_weight, 2.5)
        self.assertTrue(args.entropy_value_focus)
        self.assertTrue(args.permute_state_lists)

        cfg = _build_toolpack_config(args, {})
        self.assertEqual(cfg.profile, "toolpack_knowledge")
        self.assertEqual(cfg.fact_token_weight, 2.5)
        self.assertTrue(cfg.entropy_value_focus)
        self.assertTrue(cfg.permute_state_lists)


class TestStateValidator(unittest.TestCase):
    def test_parse_xml_tool_call(self) -> None:
        fn, params = parse_xml_tool_call(
            "<tool_call>\n<function=switch_channel>\n<parameter=channel>main</parameter>\n"
            "<parameter=mode>fast</parameter>\n</function>\n</tool_call>"
        )
        self.assertEqual(fn, "switch_channel")
        self.assertEqual(params, {"channel": "main", "mode": "fast"})
        self.assertEqual(parse_xml_tool_call("Plain prose answer."), (None, {}))

    def test_valid_tool_call_in_available_channels(self) -> None:
        prompt = 'State: {"available_channels": ["main", "backup", "staging"]}\nSwitch to backup channel.'
        output = (
            "<tool_call>\n<function=switch_channel>\n"
            "<parameter=channel>backup</parameter>\n</function>\n</tool_call>"
        )
        res = validate_tool_call_against_state(prompt, output, auto_rewrite=True)
        self.assertTrue(res["valid"])
        self.assertEqual(res["function"], "switch_channel")
        self.assertEqual(res["violations"], [])
        self.assertIsNone(res["rewritten_text"])

    def test_invalid_value_flags_violation_and_rewrites(self) -> None:
        prompt = 'State: {"available_channels": ["main", "backup"]}\nSwitch to archive channel.'
        output = (
            "<tool_call>\n<function=switch_channel>\n"
            "<parameter=channel>archive</parameter>\n</function>\n</tool_call>"
        )
        res = validate_tool_call_against_state(prompt, output, auto_rewrite=True)
        self.assertFalse(res["valid"])
        self.assertEqual(len(res["violations"]), 1)
        v = res["violations"][0]
        self.assertEqual(v["type"], "out_of_state_option")
        self.assertEqual(v["param"], "channel")
        self.assertEqual(v["value"], "archive")
        self.assertEqual(v["allowed"], ["main", "backup"])

        rewritten = res["rewritten_text"]
        self.assertIsNotNone(rewritten)
        assert rewritten is not None
        r_fn, r_params = parse_xml_tool_call(rewritten)
        self.assertEqual(r_fn, "ask_clarification")
        self.assertEqual(r_params["missing"], "channel")
        self.assertIn("archive", r_params["question"])
        self.assertIn("main, backup", r_params["question"])

    def test_list_of_dicts_entries_match_id_and_name(self) -> None:
        prompt = 'State: {"available_services": [{"id": "e1", "name": "svc_a"}, {"id": "e2", "name": "svc_b"}]}\nRestart svc_a.'
        out_name = "<tool_call>\n<function=restart_service>\n<parameter=service>svc_a</parameter>\n</function>\n</tool_call>"
        out_id = "<tool_call>\n<function=restart_service>\n<parameter=service>e2</parameter>\n</function>\n</tool_call>"
        out_bad = "<tool_call>\n<function=restart_service>\n<parameter=service>svc_z</parameter>\n</function>\n</tool_call>"

        self.assertTrue(validate_tool_call_against_state(prompt, out_name)["valid"])
        self.assertTrue(validate_tool_call_against_state(prompt, out_id)["valid"])
        bad_res = validate_tool_call_against_state(prompt, out_bad)
        self.assertFalse(bad_res["valid"])
        self.assertEqual(bad_res["violations"][0]["param"], "service")

    def test_plural_to_singular_mapping(self) -> None:
        state = {
            "available_categories": ["hardware", "software"],
            "available_environments": ["dev", "prod"],
            "available_new_titles": ["Alpha", "Beta"],
            "available_presets": ["p1", "p2"],
        }
        opts = extract_allowed_options_from_state(state)
        self.assertEqual(opts["category"], ["hardware", "software"])
        self.assertEqual(opts["categories"], ["hardware", "software"])
        self.assertEqual(opts["environment"], ["dev", "prod"])
        self.assertEqual(opts["environments"], ["dev", "prod"])
        self.assertEqual(opts["new_title"], ["Alpha", "Beta"])
        self.assertEqual(opts["preset"], ["p1", "p2"])

        prompt = 'Estado: {"available_categories": ["hardware", "software"], "available_environments": ["dev", "prod"]}\nFilter.'
        out_ok = (
            "<tool_call>\n<function=filter_items>\n"
            "<parameter=category>hardware</parameter>\n"
            "<parameter=environment>prod</parameter>\n</function>\n</tool_call>"
        )
        out_bad = (
            "<tool_call>\n<function=filter_items>\n"
            "<parameter=category>unknown_cat</parameter>\n"
            "<parameter=environment>staging</parameter>\n</function>\n</tool_call>"
        )
        self.assertTrue(validate_tool_call_against_state(prompt, out_ok)["valid"])
        res_bad = validate_tool_call_against_state(prompt, out_bad)
        self.assertFalse(res_bad["valid"])
        self.assertEqual(len(res_bad["violations"]), 2)

    def test_clarification_or_prose_passes_untouched(self) -> None:
        prompt = 'State: {"available_channels": ["main"]}\nDo something.'
        clar = (
            "<tool_call>\n<function=ask_clarification>\n"
            "<parameter=missing>channel</parameter>\n"
            "<parameter=question>Which channel?</parameter>\n</function>\n</tool_call>"
        )
        res_clar = validate_tool_call_against_state(prompt, clar, auto_rewrite=True)
        self.assertTrue(res_clar["valid"])
        self.assertIsNone(res_clar["rewritten_text"])

        res_prose = validate_tool_call_against_state(prompt, "Here is the explanation in plain text.", auto_rewrite=True)
        self.assertTrue(res_prose["valid"])
        self.assertIsNone(res_prose["function"])
        self.assertIsNone(res_prose["rewritten_text"])


if __name__ == "__main__":
    unittest.main()
