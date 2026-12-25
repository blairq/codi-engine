#!/usr/bin/env python3
"""Unit & integration tests for Corpus Prompt Architect (prompt pack, gen_corpus, Studio, MCP)."""
from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from examples.codi_studio import mcp_server  # noqa: E402
from examples.codi_studio.studio import StudioApp, make_handler  # noqa: E402
from tools.train import corpus_prompt_pack as cpp  # noqa: E402
from tools.train import gen_corpus  # noqa: E402


AUDIO_TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "audio_set_eq",
            "description": "Apply an equalizer preset or band gain adjustment to an audio channel.",
            "parameters": {
                "type": "object",
                "properties": {
                    "channel": {"type": "string", "enum": ["master", "music", "voice"]},
                    "preset": {"type": "string", "enum": ["flat", "voice_clarity", "night_mode"]},
                    "gain_db": {"type": "number", "minimum": -12, "maximum": 12},
                },
                "required": ["channel", "preset"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "audio_set_volume",
            "description": "Set the volume percentage of a specific audio channel.",
            "parameters": {
                "type": "object",
                "properties": {
                    "channel": {"type": "string", "enum": ["master", "music", "voice"]},
                    "level": {"type": "integer", "minimum": 0, "maximum": 100},
                },
                "required": ["channel", "level"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "devops_deploy",
            "description": "Deploy a service branch to an environment.",
            "parameters": {
                "type": "object",
                "properties": {
                    "service": {"type": "string", "description": "Service name"},
                    "branch": {"type": "string", "description": "Git branch to deploy"},
                    "environment": {"type": "string", "enum": ["staging", "production"]},
                },
                "required": ["service", "branch", "environment"],
            },
        },
    },
]

AUDIO_TREE_SPEC: dict[str, Any] = {
    "branches": {
        "audio": {"parent": "workspace", "description": "Audio controls", "tools": ["audio_set_eq", "audio_set_volume"]},
        "devops": {"parent": "workspace", "description": "Deployments", "tools": ["devops_deploy"]},
    }
}


class ValidationAndSanitizationTests(unittest.TestCase):
    def test_sanitizes_leaked_internal_identifiers_and_preserves_valid_values(self):
        dirty_pack = {
            "languages": ["es_ar"],
            "domain_summary": "Asistente de audio y deploys en Argentina",
            "spoken_glossary": {
                "es_ar": {
                    "night_mode": ["night_mode", "modo noche", "`modo nocturno`"],
                    "flat": ["flat", "plano"],
                    "gain_db": ["gain_db", "ganancia", "decibeles"],
                    "voice_clarity": ["voice_clarity"],
                }
            },
            "per_tool_guides": {
                "audio_set_eq": {
                    "natural_verbs": {"es_ar": ["ecualizá", "corré audio_set_eq", "subí gain_db", "poné el ecualizador"]},
                    "disambiguation": {"es_ar": "Usar para ecualizador, NO para `audio_set_volume`."},
                    "realistic_values": {
                        "preset": ["modo noche", "night_mode", "plano"],
                        "unknown_field": ["x"],
                    },
                },
                "devops_deploy": {
                    "realistic_values": {
                        "service": ["api-core", "worker_svc_v2", "devops_deploy"],
                        "branch": ["feat/auth", "fix/timeout_retry"],
                    }
                },
                "stale_tool": {"natural_verbs": {"es_ar": ["algo"]}},
            },
            "prose_guides": {
                "es_ar": {
                    "near_domain_topics": ["cómo funciona un ecualizador", "qué hace audio_set_eq en código"],
                    "not_an_order_counterexamples": ["¿Qué hace el modo noche en un parlante?", "ejecutá night_mode"],
                    "forbidden_topics_rules": [],
                }
            },
        }
        clean, report = cpp.validate_and_sanitize_prompt_pack(
            dirty_pack, tools=AUDIO_TOOLS_SCHEMA, tree_spec=AUDIO_TREE_SPEC
        )
        self.assertTrue(report["valid"])
        self.assertGreater(report["sanitized_count"], 0)
        # String domain_summary normalized to per-language dict
        self.assertEqual(clean["domain_summary"]["es_ar"], "Asistente de audio y deploys en Argentina")
        # Leaked snake_case enum/param/backtick stripped; valid loanword 'flat' preserved
        self.assertEqual(clean["spoken_glossary"]["es_ar"]["night_mode"], ["modo noche"])
        self.assertEqual(clean["spoken_glossary"]["es_ar"]["flat"], ["flat", "plano"])
        self.assertEqual(clean["spoken_glossary"]["es_ar"]["gain_db"], ["ganancia", "decibeles"])
        # All-leaked entry gets safe humanized fallback
        self.assertEqual(clean["spoken_glossary"]["es_ar"]["voice_clarity"], ["voice clarity"])
        # Tool guides sanitized
        eq = clean["per_tool_guides"]["audio_set_eq"]
        self.assertEqual(eq["natural_verbs"]["es_ar"], ["ecualizá", "poné el ecualizador"])
        self.assertEqual(eq["realistic_values"]["preset"], ["modo noche", "plano"])
        self.assertNotIn("unknown_field", eq["realistic_values"])
        self.assertNotIn("`", eq["disambiguation"]["es_ar"])
        # Literal IDs/branches preserve underscores/slashes, but tool names are stripped
        dev = clean["per_tool_guides"]["devops_deploy"]
        self.assertIn("api-core", dev["realistic_values"]["service"])
        self.assertIn("worker_svc_v2", dev["realistic_values"]["service"])
        self.assertNotIn("devops_deploy", dev["realistic_values"]["service"])
        self.assertIn("feat/auth", dev["realistic_values"]["branch"])
        # Missing tools backfilled, stale tools dropped
        self.assertIn("audio_set_volume", clean["per_tool_guides"])
        self.assertNotIn("stale_tool", clean["per_tool_guides"])
        # Mandatory anti-politics & anti-sensory rules always present
        rules = " ".join(clean["prose_guides"]["es_ar"]["forbidden_topics_rules"]).lower()
        self.assertIn("política", rules)
        self.assertIn("primera persona", rules)
        # Leaked near_domain prose items removed
        self.assertEqual(clean["prose_guides"]["es_ar"]["near_domain_topics"], ["cómo funciona un ecualizador"])
        self.assertEqual(clean["prose_guides"]["es_ar"]["not_an_order_counterexamples"], ["¿Qué hace el modo noche en un parlante?"])


class StubArchitectHandler(BaseHTTPRequestHandler):
    recorded_bodies: list[dict[str, Any]] = []
    mode: str = "normal"  # "normal" | "partial_malformed"
    lock = threading.Lock()

    def log_message(self, *_):
        pass

    def do_GET(self):
        self._reply({"data": [{"id": "architect-stub"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        prompt = body["messages"][1]["content"]
        with StubArchitectHandler.lock:
            StubArchitectHandler.recorded_bodies.append(body)
            call_num = len(StubArchitectHandler.recorded_bodies)

        if "Diagnose WHY those issues occurred" in prompt:
            content = json.dumps({
                "diagnosis": "Teacher leaked night_mode and confused volume with EQ.",
                "changes_summary": "Agregadas formas habladas para night_mode y anti-patrón explícito.",
                "patch": {
                    "spoken_glossary": {"es_ar": {"night_mode": ["modo nocturno", "modo noche", "night_mode"]}},
                    "per_tool_guides": {
                        "audio_set_eq": {
                            "natural_verbs": {"es_ar": ["ecualizá", "acomodá los graves"]},
                            "disambiguation": {"es_ar": "Exclusivo de ecualizador y bandas, nunca volumen general."},
                        }
                    },
                    "anti_patterns": ["Jamás escribir night_mode ni confundir ecualizador con subir volumen."],
                },
            })
        elif "Design per-tool generation guides" in prompt:
            if StubArchitectHandler.mode == "partial_malformed" and "devops_deploy" in prompt:
                content = "<<< truncated garbage without closing brace {"
            else:
                tools_payload = {}
                if "audio_set_eq" in prompt:
                    tools_payload["audio_set_eq"] = {
                        "natural_verbs": {"es_ar": ["ecualizá", "poné el perfil", "audio_set_eq"]},
                        "disambiguation": {"es_ar": "Usar para presets/ecualización, no para cambiar volumen porcentual."},
                        "realistic_values": {"channel": ["la música", "las voces"], "preset": ["modo noche", "night_mode", "plano"]},
                        "pitfalls": {"es_ar": ["No usar gain_db ni night_mode literal."]},
                    }
                if "audio_set_volume" in prompt:
                    tools_payload["audio_set_volume"] = {
                        "natural_verbs": {"es_ar": ["subí el volumen", "bajá el audio", "dejá el volumen en"]},
                        "disambiguation": {"es_ar": "Usar solo para porcentaje de volumen 0-100, nunca para presets de ecualizador."},
                        "realistic_values": {"channel": ["el volumen general", "la música"], "level": ["25", "70", "a la mitad"]},
                        "pitfalls": {"es_ar": ["No confundir nivel porcentual con decibeles."]},
                    }
                if "devops_deploy" in prompt:
                    tools_payload["devops_deploy"] = {
                        "natural_verbs": {"es_ar": ["desplegá", "subí a producción", "mandá a staging"]},
                        "disambiguation": {"es_ar": "Solo para deploys de servicios y ramas git."},
                        "realistic_values": {"service": ["pagos-api", "web-app"], "branch": ["feat/login", "release/v3"]},
                        "pitfalls": {"es_ar": ["Incluir el nombre exacto del servicio y rama en el mensaje."]},
                    }
                content = f"<think>planning call {call_num}</think>\n```json\n" + json.dumps({"per_tool_guides": tools_payload}) + "\n```"
        else:
            content = json.dumps({
                "domain_summary": "Control de audio doméstico y despliegues DevOps en español argentino.",
                "persona_notes": "Usuario argentino hablando con voseo natural por voz o Slack.",
                "spoken_glossary": {
                    "master": ["el volumen general", "el canal principal"],
                    "music": ["la música"],
                    "voice": ["las voces", "la voz"],
                    "flat": ["plano", "flat"],
                    "voice_clarity": ["claridad de voz", "resaltar voces"],
                    "night_mode": ["modo noche", "night_mode"],
                    "gain_db": ["decibeles", "ganancia", "gain_db"],
                    "staging": ["staging", "entorno de pruebas"],
                    "production": ["producción", "prod"],
                    "channel": ["canal"],
                    "preset": ["perfil", "ecualización"],
                    "level": ["volumen"],
                    "service": ["servicio"],
                    "branch": ["rama"],
                    "environment": ["entorno"],
                },
                "styles": [
                    "órdenes cortas de voz en living, 3 a 7 palabras",
                    "mensajes rápidos de Slack al equipo ops, 5 a 12 palabras",
                ],
                "missing_param_guides": [
                    "Omitir el dato requerido de forma totalmente natural sin frases cortadas."
                ],
                "prose_guides": {
                    "small_talk_topics": ["saludos porteños", "mate y laburo"],
                    "general_topics": ["asado y cocina", "historia de la música"],
                    "near_domain_topics": ["qué hace un ecualizador paramétrico en general"],
                    "not_an_order_counterexamples": ["Che, ¿cómo funciona el modo noche en un equipo de audio?"],
                    "forbidden_topics_rules": ["Cero política argentina ni noticias de actualidad."],
                },
                "judge_rubric": ["Rechazar si aparece cualquier enum o tool con guion bajo."],
                "proofread_rubric": ["Exigir voseo rioplatense real (poné, subí, bajá)."],
                "anti_patterns": ["Prohibido usar 'tú' o nombres técnicos como night_mode."],
            })
        self._reply({"choices": [{"message": {"content": content}}]})

    def _reply(self, obj: dict[str, Any]):
        data = json.dumps(obj).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class ArchitectGenerationAndRefinementTests(unittest.TestCase):
    def setUp(self):
        StubArchitectHandler.recorded_bodies = []
        StubArchitectHandler.mode = "normal"
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), StubArchitectHandler)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.api_base = f"http://127.0.0.1:{self.srv.server_port}/v1"

    def tearDown(self):
        self.srv.shutdown()
        self.srv.server_close()

    def test_generate_and_refine_with_stub_llm(self):
        gen = cpp.generate_prompt_pack(
            tools_schema=AUDIO_TOOLS_SCHEMA,
            tree_spec=AUDIO_TREE_SPEC,
            languages="es_ar",
            user_notes="Audio en casa y ops de microservicios",
            api_base=self.api_base,
            model="architect-stub",
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        self.assertTrue(gen["ok"])
        self.assertEqual(gen["source"], "teacher:architect-stub")
        pack = gen["prompt_pack"]
        # Extra body forwarded to LLM
        self.assertTrue(StubArchitectHandler.recorded_bodies)
        self.assertEqual(
            StubArchitectHandler.recorded_bodies[0]["chat_template_kwargs"],
            {"enable_thinking": False},
        )
        # Leaked values from stub automatically sanitized
        self.assertEqual(pack["spoken_glossary"]["es_ar"]["night_mode"], ["modo noche"])
        self.assertNotIn("audio_set_eq", pack["per_tool_guides"]["audio_set_eq"]["natural_verbs"]["es_ar"])
        self.assertIn("ecualizá", pack["per_tool_guides"]["audio_set_eq"]["natural_verbs"]["es_ar"])
        self.assertIn("pagos-api", pack["per_tool_guides"]["devops_deploy"]["realistic_values"]["service"])

        # Now refine with feedback & bad examples
        ref = cpp.refine_prompt_pack(
            prompt_pack=pack,
            tools_schema=AUDIO_TOOLS_SCHEMA,
            tree_spec=AUDIO_TREE_SPEC,
            feedback="Sigue filtrando night_mode y confunde volumen con EQ",
            bad_examples=["poné night_mode en music"],
            api_base=self.api_base,
            model="architect-stub",
        )
        self.assertTrue(ref["ok"])
        self.assertEqual(ref["mode"], "refine")
        ref_pack = ref["prompt_pack"]
        # Existing untouched tool guide preserved
        self.assertIn("pagos-api", ref_pack["per_tool_guides"]["devops_deploy"]["realistic_values"]["service"])
        # Refined glossary sanitized (night_mode stripped, modo nocturno kept)
        self.assertEqual(ref_pack["spoken_glossary"]["es_ar"]["night_mode"], ["modo nocturno", "modo noche"])
        self.assertEqual(len(ref_pack["feedback_history"]), 1)
        self.assertTrue(any("ecualizador" in ap.lower() for ap in ref_pack["anti_patterns"]))

    def test_partial_malformed_llm_response_recovers_gracefully(self):
        StubArchitectHandler.mode = "partial_malformed"
        gen = cpp.generate_prompt_pack(
            tools_schema=AUDIO_TOOLS_SCHEMA,
            tree_spec=AUDIO_TREE_SPEC,
            languages="es_ar",
            api_base=self.api_base,
            model="architect-stub",
            retries=0,
        )
        self.assertTrue(gen["ok"])
        # Step A + audio chunk succeeded, devops chunk failed -> backfilled cleanly + warning logged
        self.assertEqual(gen["source"], "teacher:architect-stub")
        self.assertIn("devops_deploy", gen["prompt_pack"]["per_tool_guides"])
        self.assertTrue(any("Step B chunk" in w for w in gen["validation"]["warnings"]))

    def test_cli_offline_generate_validate_refine(self):
        with tempfile.TemporaryDirectory() as td:
            schema_p = Path(td) / "tools_schema.json"
            tree_p = Path(td) / "tree_spec.json"
            pack_p = Path(td) / "corpus_prompts.json"
            schema_p.write_text(json.dumps(AUDIO_TOOLS_SCHEMA), encoding="utf-8")
            tree_p.write_text(json.dumps(AUDIO_TREE_SPEC), encoding="utf-8")

            rc1 = cpp.main([
                "generate", "--tools-schema", str(schema_p), "--tree-spec", str(tree_p),
                "--output", str(pack_p), "--language", "es_ar", "--offline",
            ])
            self.assertEqual(rc1, 0)
            self.assertTrue(pack_p.is_file())

            rc2 = cpp.main([
                "refine", "--prompt-pack", str(pack_p), "--tools-schema", str(schema_p),
                "--feedback", "Evitar frases robóticas", "--bad-example", "poné night_mode ahora", "--offline",
            ])
            self.assertEqual(rc2, 0)
            refined = json.loads(pack_p.read_text(encoding="utf-8"))
            self.assertTrue(any("night_mode" in a for a in refined["anti_patterns"]))

            rc3 = cpp.main(["validate", "--prompt-pack", str(pack_p), "--tools-schema", str(schema_p), "--fix"])
            self.assertEqual(rc3, 0)


class RecordingTeacherHandler(BaseHTTPRequestHandler):
    prompts: list[str] = []
    lock = threading.Lock()

    def log_message(self, *_):
        pass

    def do_GET(self):
        self._reply({"data": [{"id": "stub-teacher"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        prompt = body["messages"][1]["content"]
        with RecordingTeacherHandler.lock:
            RecordingTeacherHandler.prompts.append(prompt)
            n = len(RecordingTeacherHandler.prompts)

        if "Internal values" in prompt:
            text = json.dumps({"master": ["el general"]})
        elif '"bad"' in prompt:
            text = json.dumps({"bad": []})
        elif "Messages:" in prompt:
            lines = prompt.split("Messages:\n")[1].split("\n\n")[0].splitlines()
            verdicts = []
            for ln in lines:
                num_s, raw_msg = ln.split(". ", 1)
                msg = json.loads(raw_msg)
                if msg.startswith("che"):
                    verdicts.append({"n": int(num_s), "action": "none", "natural": True, "clear": True})
                elif "faltante" in msg:
                    verdicts.append({"n": int(num_s), "action": "audio_set_volume", "parameters": {"channel": "music"}, "natural": True, "clear": True})
                else:
                    nums = [int(w) for w in msg.split() if w.isdigit()]
                    lvl = nums[0] if nums else 50
                    verdicts.append({
                        "n": int(num_s),
                        "action": "audio_set_volume",
                        "parameters": {"channel": "music", "level": lvl},
                        "evidence": {"channel": "música", "level": str(lvl)},
                        "natural": True,
                        "clear": True,
                    })
            text = json.dumps(verdicts)
        elif '"known"' in prompt:
            text = json.dumps([
                {"user_message": f"cambiá la música faltante {n}-{i}", "known": {"channel": "music"}, "missing": "level", "question": "¿A qué porcentaje?"}
                for i in range(6)
            ])
        elif '"answer"' in prompt:
            text = json.dumps([
                {"user_message": f"che qué lindo día {n}-{i}", "answer": "Sí, espectacular para escuchar música."}
                for i in range(6)
            ])
        else:
            text = json.dumps([
                {"user_message": f"dejá la música en {(n * 7 + i) % 90 + 5} por favor ({n}-{i})", "parameters": {"channel": "music", "level": (n * 7 + i) % 90 + 5}}
                for i in range(8)
            ])
        self._reply({"choices": [{"message": {"content": text}}]})

    def _reply(self, obj: dict[str, Any]):
        data = json.dumps(obj).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class GenCorpusPromptPackIntegrationTests(unittest.TestCase):
    def test_prompt_pack_injects_guides_glossary_rubrics_and_skips_redundant_glossary_calls(self):
        RecordingTeacherHandler.prompts = []
        srv = ThreadingHTTPServer(("127.0.0.1", 0), RecordingTeacherHandler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            with tempfile.TemporaryDirectory() as td:
                td_p = Path(td)
                schema_p = td_p / "tools.json"
                pack_p = td_p / "corpus_prompts.json"
                out_p = td_p / "train.jsonl"

                vol_schema = [AUDIO_TOOLS_SCHEMA[1]]  # audio_set_volume only
                schema_p.write_text(json.dumps(vol_schema), encoding="utf-8")
                custom_pack = {
                    "version": 1,
                    "source": "teacher:custom-architect",
                    "languages": ["es_ar"],
                    "domain_summary": {"es_ar": "DOMINIO_AUDIO_HOGAR_ARG"},
                    "persona_notes": {"es_ar": "PERSONA_VOSEO_LIVING"},
                    "spoken_glossary": {
                        "es_ar": {
                            "master": ["volumen general"],
                            "music": ["la música"],
                            "voice": ["las voces"],
                            "channel": ["canal de sonido"],
                            "level": ["volumen"],
                        }
                    },
                    "styles": {"es_ar": ["ESTILO_CUSTOM_LIVING_CORTO"]},
                    "per_tool_guides": {
                        "audio_set_volume": {
                            "natural_verbs": {"es_ar": ["subí la música", "bajá el volumen"]},
                            "disambiguation": {"es_ar": "DESAMBIGUACION_UNICA_VOLUMEN"},
                            "realistic_values": {"channel": ["la música"], "level": ["25", "70"]},
                            "pitfalls": {"es_ar": ["PITFALL_NO_CONFUNDOR_EQ"]},
                        }
                    },
                    "missing_param_guides": {"es_ar": ["GUIA_OMISION_NATURAL_ARG"]},
                    "prose_guides": {
                        "es_ar": {
                            "small_talk_topics": ["TOPIC_SMALLTALK_CUSTOM"],
                            "general_topics": ["TOPIC_GENERAL_CUSTOM"],
                            "near_domain_topics": ["TOPIC_NEARDOMAIN_CUSTOM"],
                            "not_an_order_counterexamples": ["CONTRAEJEMPLO-NO-ORDEN-AUDIO"],
                            "forbidden_topics_rules": ["REGLA_CERO_POLITICA_EXACTA"],
                        }
                    },
                    "judge_rubric": {"es_ar": ["RUBRICA_JUEZ_DOMINIO_CUSTOM"]},
                    "proofread_rubric": {"es_ar": ["RUBRICA_PROOFREAD_ARG_CUSTOM"]},
                    "anti_patterns": ["ANTIPATRON_PROHIBIDO_TEST"],
                }
                pack_p.write_text(json.dumps(custom_pack, ensure_ascii=False), encoding="utf-8")

                summary = gen_corpus.generate_corpus(
                    tools_schema_path=schema_p,
                    output_path=out_p,
                    language="es_ar",
                    api_base=f"http://127.0.0.1:{srv.server_port}/v1",
                    model="stub-teacher",
                    per_tool=4,
                    missing_per_tool=2,
                    escalate_count=0,
                    prose_count=6,
                    dedup_threshold=0.0,
                    grounding_missing_ratio=0.0,
                    prompt_pack_path=pack_p,
                )
        finally:
            srv.shutdown()
            srv.server_close()

        self.assertEqual(summary["prompt_pack"], str(pack_p))
        all_prompts = "\n---\n".join(RecordingTeacherHandler.prompts)
        # Because the Prompt Pack already covers all enum/field keys, NO redundant "Internal values" LLM calls were made!
        self.assertFalse(any("Internal values" in p for p in RecordingTeacherHandler.prompts))
        # Verify all prompt pack sections reached the teacher prompts
        for marker in (
            "DOMINIO_AUDIO_HOGAR_ARG",
            "PERSONA_VOSEO_LIVING",
            "ESTILO_CUSTOM_LIVING_CORTO",
            "DESAMBIGUACION_UNICA_VOLUMEN",
            "PITFALL_NO_CONFUNDOR_EQ",
            "ANTIPATRON_PROHIBIDO_TEST",
            "GUIA_OMISION_NATURAL_ARG",
            "TOPIC_NEARDOMAIN_CUSTOM",
            "CONTRAEJEMPLO-NO-ORDEN-AUDIO",
            "REGLA_CERO_POLITICA_EXACTA",
            "RUBRICA_JUEZ_DOMINIO_CUSTOM",
            "RUBRICA_PROOFREAD_ARG_CUSTOM",
        ):
            self.assertIn(marker, all_prompts, f"Missing marker in teacher prompts: {marker}")

    def test_repair_corpus_injects_prompt_pack_rubrics_and_guides(self):
        RecordingTeacherHandler.prompts = []
        srv = ThreadingHTTPServer(("127.0.0.1", 0), RecordingTeacherHandler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            with tempfile.TemporaryDirectory() as td:
                td_p = Path(td)
                schema_p = td_p / "tools.json"
                pack_p = td_p / "corpus_prompts.json"
                corpus_p = td_p / "train.jsonl"
                vol_schema = [AUDIO_TOOLS_SCHEMA[1]]
                schema_p.write_text(json.dumps(vol_schema), encoding="utf-8")
                pack_p.write_text(json.dumps({
                    "version": 1,
                    "languages": ["es_ar"],
                    "spoken_glossary": {"es_ar": {"master": ["general"], "music": ["la música"], "voice": ["voces"], "channel": ["canal"], "level": ["volumen"]}},
                    "judge_rubric": {"es_ar": ["REPAIR_RUBRIC_MARKER"]},
                    "proofread_rubric": {"es_ar": ["REPAIR_PROOFREAD_MARKER"]},
                    "anti_patterns": ["REPAIR_ANTIPATTERN_MARKER"],
                }, ensure_ascii=False), encoding="utf-8")
                row = {
                    "prompt": gen_corpus.format_chatml_prompt("dejá la música en 40", None, "es_ar"),
                    "completion": gen_corpus.format_tool_call("audio_set_volume", {"channel": "music", "level": 40}),
                    "kind": "tool",
                    "tool": "audio_set_volume",
                    "category": "tool",
                    "language": "es_ar",
                    "user_text": "dejá la música en 40",
                }
                corpus_p.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
                summary = gen_corpus.repair_corpus(
                    tools_schema_path=schema_p,
                    corpus_paths=[corpus_p],
                    languages=["es_ar"],
                    missing_param_fn="ask_clarification",
                    api_base=f"http://127.0.0.1:{srv.server_port}/v1",
                    api_key="",
                    model="stub-teacher",
                    prompt_pack_path=pack_p,
                )
        finally:
            srv.shutdown()
            srv.server_close()

        self.assertEqual(summary["prompt_pack"], str(pack_p))
        all_prompts = "\n---\n".join(RecordingTeacherHandler.prompts)
        self.assertIn("REPAIR_RUBRIC_MARKER", all_prompts)
        self.assertIn("REPAIR_PROOFREAD_MARKER", all_prompts)
        self.assertIn("REPAIR_ANTIPATTERN_MARKER", all_prompts)


class StudioAndMcpIntegrationTests(unittest.TestCase):
    def setUp(self):
        StubArchitectHandler.recorded_bodies = []
        StubArchitectHandler.mode = "normal"
        self.llm_srv = ThreadingHTTPServer(("127.0.0.1", 0), StubArchitectHandler)
        threading.Thread(target=self.llm_srv.serve_forever, daemon=True).start()
        self.llm_base = f"http://127.0.0.1:{self.llm_srv.server_port}/v1"

        self.tmp = tempfile.TemporaryDirectory()
        self.app = StudioApp(Path(self.tmp.name), sys.executable)
        (self.app.workdir / "specs" / "tools_schema.json").write_text(
            json.dumps(AUDIO_TOOLS_SCHEMA, indent=2), encoding="utf-8"
        )
        (self.app.workdir / "specs" / "tree_spec.json").write_text(
            json.dumps(AUDIO_TREE_SPEC, indent=2), encoding="utf-8"
        )
        self.studio_srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(self.app))
        threading.Thread(target=self.studio_srv.serve_forever, daemon=True).start()
        self.studio_url = f"http://127.0.0.1:{self.studio_srv.server_port}"

    def tearDown(self):
        self.studio_srv.shutdown()
        self.studio_srv.server_close()
        self.llm_srv.shutdown()
        self.llm_srv.server_close()
        self.tmp.cleanup()

    def _req(self, method: str, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Accept": "application/json"}
        if data is not None:
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(self.studio_url + path, data=data, headers=headers, method=method)
        with urllib.request.urlopen(req, timeout=15) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def test_studio_endpoints_mcp_and_job_prompt_pack_injection(self):
        # 1. Initially no prompt pack
        res0 = self._req("GET", "/api/corpus-prompts")
        self.assertFalse(res0["exists"])
        self.assertFalse(self.app.get_workspace_snapshot()["corpus"]["prompt_pack"]["exists"])

        # 2. Generate via POST /api/corpus-prompts/assist
        res_gen = self._req("POST", "/api/corpus-prompts/assist", {
            "mode": "generate",
            "languages": "es_ar",
            "user_notes": "Asistente de audio y ops",
            "api_base": self.llm_base,
            "model": "architect-stub",
        })
        self.assertTrue(res_gen["ok"])
        self.assertTrue(res_gen["saved"])
        self.assertEqual(res_gen["source"], "teacher:architect-stub")
        self.assertTrue((self.app.workdir / "specs" / "corpus_prompts.json").is_file())

        # 3. GET /api/corpus-prompts now reports exists=True & summary
        res1 = self._req("GET", "/api/corpus-prompts")
        self.assertTrue(res1["exists"])
        self.assertEqual(res1["summary"]["tool_guides_count"], 3)
        self.assertTrue(self.app.get_workspace_snapshot()["corpus"]["prompt_pack"]["exists"])

        # 4. Save manually edited pack with leak -> auto-sanitized
        edited = dict(res1["prompt_pack"])
        edited["spoken_glossary"]["es_ar"]["night_mode"] = ["night_mode", "modo nocturno"]
        res_save = self._req("POST", "/api/corpus-prompts/save", {"prompt_pack": edited})
        self.assertTrue(res_save["ok"])
        self.assertEqual(res_save["prompt_pack"]["spoken_glossary"]["es_ar"]["night_mode"], ["modo nocturno"])

        # 5. Refine via MCP server tool routing
        orig_url = mcp_server.STUDIO_URL
        try:
            mcp_server.STUDIO_URL = self.studio_url
            tool_names = {t["name"] for t in mcp_server.TOOLS}
            self.assertTrue({
                "studio_get_corpus_prompts",
                "studio_assist_corpus_prompts",
                "studio_save_corpus_prompts",
            }.issubset(tool_names))

            mcp_got = mcp_server._call_tool("studio_get_corpus_prompts", {})
            self.assertTrue(mcp_got["exists"])

            mcp_ref = mcp_server._call_tool("studio_assist_corpus_prompts", {
                "mode": "refine",
                "languages": "es_ar",
                "feedback": "Mejorar desambiguación audio",
                "bad_examples": ["poné night_mode"],
                "api_base": self.llm_base,
                "model": "architect-stub",
            })
            self.assertTrue(mcp_ref["ok"])
            self.assertEqual(mcp_ref["mode"], "refine")
        finally:
            mcp_server.STUDIO_URL = orig_url

        # 6. Verify _job_gen_corpus passes --prompt-pack automatically when use_prompt_pack=True (and omits when False)
        captured_cmds: list[list[str]] = []

        def fake_run_subprocess(job, cmd, **kwargs):
            captured_cmds.append(list(cmd))
            return 0

        self.app._run_subprocess = fake_run_subprocess  # type: ignore[method-assign]
        from examples.codi_studio.studio import Job

        # Normal LLM mode (default use_prompt_pack=True)
        j1 = Job("j1", "gen-corpus", "test")
        self.app._job_gen_corpus(j1, {"mode": "llm", "language": "es_ar", "api_base": self.llm_base, "model": "m"})
        self.assertIn("--prompt-pack", captured_cmds[0])
        pp_idx = captured_cmds[0].index("--prompt-pack")
        self.assertEqual(captured_cmds[0][pp_idx + 1], str(self.app.corpus_prompts_path))

        # Repair mode with existing raw/train.jsonl
        (self.app.workdir / "raw" / "train.jsonl").write_text('{"prompt":"a","completion":"b"}\n', encoding="utf-8")
        captured_cmds.clear()
        j2 = Job("j2", "gen-corpus", "test-repair")
        self.app._job_gen_corpus(j2, {"mode": "repair", "language": "es_ar", "api_base": self.llm_base, "model": "m"})
        self.assertIn("--repair", captured_cmds[0])
        self.assertIn("--prompt-pack", captured_cmds[0])

        # Disabled via use_prompt_pack=False
        captured_cmds.clear()
        j3 = Job("j3", "gen-corpus", "test-off")
        self.app._job_gen_corpus(j3, {
            "mode": "llm", "language": "es_ar", "api_base": self.llm_base, "model": "m", "use_prompt_pack": False
        })
        self.assertNotIn("--prompt-pack", captured_cmds[0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
