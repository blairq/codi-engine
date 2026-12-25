"""Continuous Batching Scheduler for codi_runtime (multi-slot + SSE streaming)."""
from __future__ import annotations

import heapq
import itertools
import math
import queue
import re
import threading
import time
import uuid
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Any, Iterator

from .engine import CodiRuntime, RouteDecision
from .epistemic import (
    EpistemicTelemetry,
    ExperienceStore,
    classify_input_modality,
    compute_behavioral_metrics,
    generate_episode_id,
    is_payload_token,
    is_payload_token_for_modality,
)
from .metrics import PrometheusMetrics, StepTelemetryEvent
from .schema_constrainer import is_structural_intervention
from .state_filter import split_state_and_intent
from .state_validator import validate_tool_call_against_state


@dataclass
class GenerationResult:
    request_id: str
    text: str
    token_ids: list[int]
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str
    ttft_ms: float
    total_ms: float
    decode_tps: float
    batch_mode: str
    slot_id: int
    max_batch_seen: int = 1
    telemetry: list[dict[str, Any]] = field(default_factory=list)
    routed_packs: list[dict[str, Any]] = field(default_factory=list)
    router_confidence: float = 0.0
    banach_steps_used: int | None = None
    epistemic: dict[str, Any] | None = None
    episode_id: str = ""
    state_validation: dict[str, Any] | None = None
    used_trie: bool = False
    trie_tokens_accepted: int = 0
    prefix_cache_hit: bool = False
    prefix_cached_tokens: int = 0
    schema_interventions: int = 0
    schema_interventions_structural: int = 0
    schema_intervention_log: list[dict[str, Any]] = field(default_factory=list)
    early_stop_pathology: str = ""

    def metrics_dict(self) -> dict[str, object]:
        d: dict[str, object] = {
            "ttft_ms": round(self.ttft_ms, 2),
            "total_ms": round(self.total_ms, 2),
            "decode_tps": round(self.decode_tps, 2),
            "batch_mode": self.batch_mode,
            "slot_id": self.slot_id,
            "max_batch_seen": self.max_batch_seen,
            "used_trie": bool(self.used_trie),
            "trie_tokens_accepted": int(self.trie_tokens_accepted),
            "prefix_cache_hit": bool(self.prefix_cache_hit),
            "prefix_cached_tokens": int(self.prefix_cached_tokens),
            "schema_interventions": int(self.schema_interventions),
            "schema_interventions_structural": int(self.schema_interventions_structural),
            "routed_packs": [
                {"name": str(p["name"]), "weight": round(float(p["weight"]), 4)}
                for p in self.routed_packs
            ],
            "router_confidence": round(float(self.router_confidence), 4),
        }
        if self.early_stop_pathology:
            d["early_stop_pathology"] = str(self.early_stop_pathology)
        if self.banach_steps_used is not None:
            d["banach_steps_used"] = int(self.banach_steps_used)
        if self.epistemic is not None:
            d["epistemic_telemetry"] = self.epistemic
        if self.state_validation is not None:
            d["state_validation"] = self.state_validation
        if self.schema_intervention_log:
            d["schema_intervention_log"] = list(self.schema_intervention_log)
        return d


@dataclass
class StreamChunk:
    token_id: int | None = None
    text_delta: str = ""
    done: bool = False
    result: GenerationResult | None = None
    error: str | None = None


@dataclass
class GenerationRequest:
    messages: list[dict[str, str]] | None = None
    prompt: str | None = None
    prompt_ids: list[int] | None = None
    max_tokens: int = 128
    priority: int = 1  # 0 = high (critical alert), 1 = normal
    stream: bool = False
    use_prefix_snapshot: bool = True
    include_telemetry: bool = False
    include_epistemic: bool = True
    enable_thinking: bool = False
    episode_id: str | None = None
    request_id: str = field(default_factory=lambda: f"chatcmpl-{uuid.uuid4().hex[:16]}")

    # Runtime state managed by the scheduler
    token_queue: queue.Queue[StreamChunk] = field(default_factory=queue.Queue)
    done_event: threading.Event = field(default_factory=threading.Event)
    result: GenerationResult | None = None
    error: Exception | None = None
    created_at: float = field(default_factory=time.perf_counter)
    telemetry_events: list[StepTelemetryEvent] = field(default_factory=list)


@dataclass
class _ActiveSlot:
    slot_id: int
    request: GenerationRequest
    prompt_tokens: int
    gen_ids: list[int] = field(default_factory=list)
    cur_tok: int = 0
    forced_ids: list[int] = field(default_factory=list)
    emitted_text: str = ""
    started_at: float = 0.0
    first_token_at: float = 0.0
    last_token_at: float = 0.0
    used_trie: bool = False
    used_mtp: bool = False
    is_tool_call: bool = False
    max_batch_seen: int = 1
    routed_packs: list[dict[str, Any]] = field(default_factory=list)
    router_confidence: float = 0.0
    banach_steps_used: int | None = None
    active_trie: Any = None
    z_traj: list[Any] = field(default_factory=list)
    h_tok_0: float = 0.0
    h_payload: float = 0.0
    h_payload_token: str = ""
    h_non_think_max: float = 0.0
    h_non_think_token: str = ""
    h_think_fallback: float = 0.0
    h_think_token: str = ""
    think_tokens_window: int = 0
    js_readout: float | None = None
    payload_tokens_seen: int = 0
    gen_tokens_window: int = 0
    in_think_block: bool = False
    k_steps_executed: int = 0
    input_modality: str = "prose"
    output_modality: str = "prose"
    schema_constrainer: Any = None
    raw_gen_text: str = ""
    h_value: float = 0.0
    h_value_token: str = ""
    last_raw_tok: str = ""
    _clean_prefix_text: str = ""
    _clean_prefix_idx: int = 0
    _think_prefix_resolved: bool = False
    user_prompt_hint: str = ""
    trie_tokens_accepted: int = 0
    prefix_cache_hit: bool = False
    prefix_cached_tokens: int = 0
    schema_interventions: int = 0
    schema_interventions_structural: int = 0
    schema_intervention_log: list[dict[str, Any]] = field(default_factory=list)
    early_stop_pathology: str = ""
    think_tokens_total: int = 0
    _think_active: bool = False
    h_n: int = 0
    h_sum_t: float = 0.0
    h_sum_t2: float = 0.0
    h_sum_y: float = 0.0
    h_sum_ty: float = 0.0


def _push_entropy(slot: _ActiveSlot, t_idx: int, h_val: float) -> None:
    """O(1) online OLS accumulator update for per-token logit entropy."""
    y_f = float(h_val)
    if not math.isfinite(y_f) or y_f < 0.0:
        return
    t_f = float(max(0, int(t_idx)))
    slot.h_n += 1
    slot.h_sum_t += t_f
    slot.h_sum_t2 += t_f * t_f
    slot.h_sum_y += y_f
    slot.h_sum_ty += t_f * y_f


def _entropy_stats(slot: _ActiveSlot) -> tuple[float, float]:
    """Compute `(h_mean, h_slope)` in O(1) from online OLS accumulators."""
    n = int(slot.h_n)
    if n <= 0:
        return 0.0, 0.0
    h_mean = slot.h_sum_y / float(n)
    if n < 2:
        return float(h_mean), 0.0
    denom = float(n) * slot.h_sum_t2 - slot.h_sum_t * slot.h_sum_t
    if abs(denom) <= 1e-9:
        return float(h_mean), 0.0
    h_slope = (float(n) * slot.h_sum_ty - slot.h_sum_t * slot.h_sum_y) / denom
    return float(h_mean), float(h_slope)


def _check_live_pathology_stop(slot: _ActiveSlot) -> str | None:
    """Opt-in live online pathology early-stop check during decoding."""
    max_tok = max(1, int(slot.request.max_tokens))
    if (
        slot.think_tokens_total >= max(24, int(0.65 * max_tok))
        and "</think>" not in slot.raw_gen_text
    ):
        return "overthink"
    if slot.is_tool_call and slot.raw_gen_text.count("<function=") >= 3:
        return "loop"
    if len(slot.gen_ids) >= 24:
        tail = slot.gen_ids[-24:]
        ngrams = [tuple(tail[i : i + 4]) for i in range(len(tail) - 3)]
        if ngrams and (1.0 - float(len(set(ngrams))) / float(len(ngrams))) >= 0.50:
            return "loop"
    return None


_EMPTY_THINK_PREFIX_RE = re.compile(r"^\s*<think>\s*</think>\s*")
_PROSE_BLOCKED_TOOL_CALL = (
    "<tool_call>\n"
    "<function=ask_clarification>\n"
    "<parameter=missing>in_domain_request</parameter>\n"
    "<parameter=question>Prosa desactivada (modo solo herramientas): esta consulta está fuera del alcance de las capas activas.</parameter>\n"
    "</function>\n"
    "</tool_call>"
)


def _clean_visible_text(text: str, *, is_final: bool) -> str | None:
    """Strip leading empty `<think>\\s*</think>\\s*` blocks emitted by thinking base models on prose.

    While streaming (`is_final=False`), returns `None` if `text` is still a prefix of a
    potentially empty leading `<think>` block so empty tags are never flushed prematurely.
    """
    stripped = _EMPTY_THINK_PREFIX_RE.sub("", text, count=1)
    if stripped != text:
        return stripped
    if not is_final:
        ls = text.lstrip()
        if ls and "<think>".startswith(ls):
            return None
        if ls.startswith("<think>"):
            after = ls[len("<think>") :]
            a_strip = after.lstrip()
            if a_strip == "" or "</think>".startswith(a_strip):
                return None
    return text


class ContinuousBatchScheduler:
    """Background continuous-batching scheduler serving concurrent requests over `max_slots`."""

    def __init__(
        self,
        runtime: CodiRuntime,
        metrics: PrometheusMetrics | None = None,
        *,
        trie_max_draft: int = 6,
        banach_tau: float = 0.70,
        idle_hibernate_sec: float = 0.0,
        vram_pressure_mb: int = 0,
        enable_session_cache: bool = True,
        session_cache_min_tokens: int = 24,
        session_cache_max_entries: int = 8,
        enable_live_pathology_stop: bool = False,
    ):
        self.runtime = runtime
        self.metrics = metrics or PrometheusMetrics()
        self.trie_max_draft = int(trie_max_draft)
        self.banach_tau = float(banach_tau)
        self.idle_hibernate_sec = max(0.0, float(idle_hibernate_sec))
        self.vram_pressure_mb = max(0, int(vram_pressure_mb))
        self.enable_session_cache = bool(enable_session_cache)
        self.session_cache_min_tokens = max(4, int(session_cache_min_tokens))
        self.session_cache_max_entries = max(1, min(32, int(session_cache_max_entries)))
        self.enable_live_pathology_stop = bool(enable_live_pathology_stop)

        self.metrics.set_model_memory(
            weights_bytes=int(runtime.info.vram_weights_bytes),
            state_bytes=int(runtime.info.vram_state_bytes),
            slots_max=runtime.max_slots,
        )
        if runtime.has_toolpacks:
            self.metrics.set_tooltree_loaded_packs(len(runtime.list_toolpacks()))

        self._cond = threading.Condition()
        self._waiting: list[tuple[int, int, GenerationRequest]] = []
        self._seq = itertools.count()
        self._stop_flag = False
        self._thread: threading.Thread | None = None
        self._telemetry_lock = threading.Lock()
        self._telemetry_ring: deque[StepTelemetryEvent] = deque(maxlen=200)
        self.experience_store = ExperienceStore()

        # Power / Hibernate management
        self._active_count: int = 0
        self._last_activity_at: float = time.monotonic()
        self._hibernate_count: int = 0
        self._hibernated_since: float = 0.0
        self._last_hibernate_reason: str = ""
        self._last_wake_ms: float = 0.0

        # Session Prefix Snapshot LRU Cache: (restore_prefix, tuple(token_ids)) -> native state_id
        self._prefix_cache: OrderedDict[tuple[bool, tuple[int, ...]], int] = OrderedDict()
        self._prefix_cache_hits: int = 0
        self._prefix_cache_misses: int = 0
        self._prefix_cache_saved_tokens: int = 0

    def power_status(self) -> dict[str, Any]:
        return {
            "hibernated": self.runtime.is_hibernated(),
            "idle_hibernate_sec": round(self.idle_hibernate_sec, 2),
            "vram_pressure_mb": int(self.vram_pressure_mb),
            "hibernate_count": int(self._hibernate_count),
            "hibernated_since": round(self._hibernated_since, 3) if self._hibernated_since else 0.0,
            "last_hibernate_reason": self._last_hibernate_reason,
            "last_wake_ms": round(self._last_wake_ms, 2),
            "active_slots": int(self._active_count),
        }

    def session_cache_stats(self) -> dict[str, Any]:
        return {
            "enabled": bool(self.enable_session_cache),
            "entries": len(self._prefix_cache),
            "max_entries": int(self.session_cache_max_entries),
            "hits": int(self._prefix_cache_hits),
            "misses": int(self._prefix_cache_misses),
            "saved_tokens": int(self._prefix_cache_saved_tokens),
        }

    def clear_session_cache(self) -> None:
        with self._cond:
            self._prefix_cache.clear()
            try:
                self.runtime.clear_slot_states()
            except Exception:
                pass

    def _do_hibernate_locked(self, reason: str) -> bool:
        if self.runtime.is_hibernated():
            return True
        ok = self.runtime.hibernate()
        if ok:
            self._hibernate_count += 1
            self._hibernated_since = time.time()
            self._last_hibernate_reason = str(reason)
        return ok

    def _do_wake_locked(self) -> bool:
        if not self.runtime.is_hibernated():
            return True
        t0 = time.perf_counter()
        ok = self.runtime.wake()
        self._last_wake_ms = (time.perf_counter() - t0) * 1000.0
        if ok:
            self._hibernated_since = 0.0
            self._last_activity_at = time.monotonic()
            self.metrics.set_model_memory(
                weights_bytes=int(self.runtime.info.vram_weights_bytes),
                state_bytes=int(self.runtime.info.vram_state_bytes),
                slots_max=self.runtime.max_slots,
            )
        return ok

    def hibernate_now(self, reason: str = "manual") -> dict[str, Any]:
        with self._cond:
            if self._active_count > 0 or self._waiting:
                return {"busy": True, **self.power_status()}
            self._do_hibernate_locked(reason)
            return {"busy": False, **self.power_status()}

    def wake_now(self) -> dict[str, Any]:
        with self._cond:
            self._do_wake_locked()
            return self.power_status()

    def _save_prefix_snapshot(self, slot_id: int, restore_prefix: bool, token_ids: list[int]) -> None:
        if not self.enable_session_cache or len(token_ids) < self.session_cache_min_tokens:
            return
        key = (bool(restore_prefix), tuple(int(t) for t in token_ids))
        if key in self._prefix_cache:
            self._prefix_cache.move_to_end(key)
            return
        state_id = self.runtime.save_slot_state(slot_id)
        if state_id is None or state_id <= 0:
            return
        while len(self._prefix_cache) >= self.session_cache_max_entries:
            _, old_sid = self._prefix_cache.popitem(last=False)
            try:
                self.runtime.drop_slot_state(old_sid)
            except Exception:
                pass
        self._prefix_cache[key] = int(state_id)

    def _prefill_with_session_cache(
        self,
        sid: int,
        prompt_ids: list[int],
        restore_prefix: bool,
        hint: str,
        prompt_text: str | None = None,
    ) -> tuple[bool, int]:
        """Prefill `slot_id`, restoring the longest matching Host-RAM prefix snapshot when available."""
        if self.enable_session_cache and len(prompt_ids) >= self.session_cache_min_tokens and self._prefix_cache:
            best_key: tuple[bool, tuple[int, ...]] | None = None
            best_len = 0
            for key in list(self._prefix_cache.keys()):
                k_rp, k_toks = key
                if k_rp != bool(restore_prefix):
                    continue
                kl = len(k_toks)
                if kl > len(prompt_ids) or kl <= best_len:
                    continue
                if tuple(prompt_ids[:kl]) == k_toks:
                    best_key = key
                    best_len = kl
            if best_key is not None:
                state_id = self._prefix_cache.get(best_key)
                if state_id is not None and self.runtime.restore_slot_state(sid, state_id):
                    self._prefix_cache.move_to_end(best_key)
                    self._prefix_cache_hits += 1
                    self._prefix_cache_saved_tokens += best_len
                    delta = prompt_ids[best_len:]
                    if delta:
                        self.runtime.prefill_slot(sid, delta)
                        self._save_prefix_snapshot(sid, restore_prefix, prompt_ids)
                    return True, best_len
                else:
                    self._prefix_cache.pop(best_key, None)

        if self.enable_session_cache and len(prompt_ids) >= self.session_cache_min_tokens:
            self._prefix_cache_misses += 1
        self.runtime.reset_slot(sid, restore_prefix=restore_prefix)

        # If prompt includes a leading JSON State/Estado block followed by intent, split & cache the state prefix
        did_split = False
        if self.enable_session_cache and prompt_text and hint:
            st_obj, raw_state_pfx, clean_intent = split_state_and_intent(hint)
            if st_obj is not None and raw_state_pfx and clean_intent:
                pos = prompt_text.find(raw_state_pfx)
                if pos >= 0:
                    cut = pos + len(raw_state_pfx)
                    pfx_ids = self.runtime.encode(prompt_text[:cut])
                    tail_ids = self.runtime.encode(prompt_text[cut:])
                    if (
                        len(pfx_ids) >= self.session_cache_min_tokens
                        and len(tail_ids) > 0
                        and (pfx_ids + tail_ids) == prompt_ids
                    ):
                        self.runtime.prefill_slot(sid, pfx_ids)
                        self._save_prefix_snapshot(sid, restore_prefix, pfx_ids)
                        self.runtime.prefill_slot(sid, tail_ids)
                        did_split = True

        if not did_split:
            self.runtime.prefill_slot(sid, prompt_ids)
        self._save_prefix_snapshot(sid, restore_prefix, prompt_ids)
        return False, 0

    def get_recent_telemetry(self, limit: int = 100) -> list[dict[str, Any]]:
        n = max(1, min(200, int(limit)))
        with self._telemetry_lock:
            items = list(self._telemetry_ring)[-n:]
        return [ev.to_dict() for ev in items]

    def _record_telemetry(self, slot: _ActiveSlot, event: StepTelemetryEvent) -> None:
        with self._telemetry_lock:
            self._telemetry_ring.append(event)
        self.metrics.observe_telemetry(event)
        self.runtime.emit_telemetry(event)
        if slot.request.include_telemetry:
            slot.request.telemetry_events.append(event)

    def start(self) -> None:
        with self._cond:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_flag = False
            self._thread = threading.Thread(target=self._loop, name="codi-scheduler", daemon=True)
            self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        with self._cond:
            self._stop_flag = True
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None

    def submit(self, request: GenerationRequest) -> GenerationRequest:
        if self._thread is None or not self._thread.is_alive():
            self.start()
        with self._cond:
            heapq.heappush(self._waiting, (int(request.priority), next(self._seq), request))
            self._cond.notify()
        return request

    def generate(
        self,
        *,
        messages: list[dict[str, str]] | None = None,
        prompt: str | None = None,
        max_tokens: int = 128,
        priority: int = 1,
        use_prefix_snapshot: bool = True,
        include_telemetry: bool = False,
        include_epistemic: bool = True,
        enable_thinking: bool = False,
        episode_id: str | None = None,
    ) -> GenerationResult:
        req = GenerationRequest(
            messages=messages,
            prompt=prompt,
            max_tokens=max_tokens,
            priority=priority,
            stream=False,
            use_prefix_snapshot=use_prefix_snapshot,
            include_telemetry=include_telemetry,
            include_epistemic=include_epistemic,
            enable_thinking=enable_thinking,
            episode_id=episode_id,
        )
        self.submit(req)
        req.done_event.wait()
        if req.error is not None:
            raise req.error
        assert req.result is not None
        return req.result

    def stream(
        self,
        *,
        messages: list[dict[str, str]] | None = None,
        prompt: str | None = None,
        max_tokens: int = 128,
        priority: int = 1,
        use_prefix_snapshot: bool = True,
        include_telemetry: bool = False,
        include_epistemic: bool = True,
        enable_thinking: bool = False,
        episode_id: str | None = None,
    ) -> Iterator[StreamChunk]:
        req = GenerationRequest(
            messages=messages,
            prompt=prompt,
            max_tokens=max_tokens,
            priority=priority,
            stream=True,
            use_prefix_snapshot=use_prefix_snapshot,
            include_telemetry=include_telemetry,
            include_epistemic=include_epistemic,
            enable_thinking=enable_thinking,
            episode_id=episode_id,
        )
        self.submit(req)
        while True:
            chunk = req.token_queue.get()
            yield chunk
            if chunk.done:
                break

    # ------------------------------------------------------------------
    # Internal scheduler loop
    # ------------------------------------------------------------------
    def _prepare_prompt(self, req: GenerationRequest) -> tuple[list[int], bool, str]:
        if req.prompt_ids is not None:
            return list(req.prompt_ids), req.use_prefix_snapshot, ""
        if req.messages is not None:
            text, restore_prefix = self.runtime.format_chat_prompt(
                req.messages,
                use_prefix_snapshot=req.use_prefix_snapshot,
            )
            hint = " ".join(m.get("content", "") for m in req.messages if m.get("role") == "user")
        else:
            raw = req.prompt or ""
            text, restore_prefix = self.runtime.format_chat_prompt(
                [{"role": "user", "content": raw}],
                use_prefix_snapshot=req.use_prefix_snapshot,
            )
            hint = raw
        ids = self.runtime.encode(text)
        return ids, restore_prefix, hint

    def _empty_think_tail(self, slot: _ActiveSlot, first_txt: str) -> list[int]:
        """Token ids that close a `<think>` block the base model just opened on prose.

        Tool Tree prompts end in a bare `<|im_start|>assistant\n`, so on prose the base model
        opens `<think>` itself and occasionally reasons out loud. Forcing the empty block matches
        what `format_chat_prompt` bakes in when no toolpacks are supported.
        """
        req = slot.request
        if req.enable_thinking or not req.messages or slot.routed_packs or first_txt.strip() != "<think>":
            return []
        return [int(t) for t in self.runtime.encode("\n\n</think>\n\n")]

    def _emit_token(self, slot: _ActiveSlot, tok_id: int) -> None:
        slot.gen_ids.append(tok_id)
        try:
            raw_piece = self.runtime.decode([tok_id], skip_special_tokens=False)
            slot.last_raw_tok = raw_piece
            prev_len = len(slot.raw_gen_text)
            slot.raw_gen_text += raw_piece
            tail_window = slot.raw_gen_text[max(0, prev_len - 16) :]
            has_open_think = "<think>" in raw_piece or (not slot._think_active and "<think>" in tail_window and "</think>" not in tail_window.split("<think>")[-1])
            has_close_think = "</think>" in raw_piece or (slot._think_active and "</think>" in tail_window)
            if has_open_think:
                slot._think_active = True
                slot.in_think_block = True
            if slot._think_active and not has_close_think:
                inner = raw_piece.replace("<think>", "") if "<think>" in raw_piece else raw_piece
                if slot.think_tokens_total > 0 or (inner.strip() and not has_open_think):
                    slot.think_tokens_total += 1
                elif has_open_think and "<think>" in raw_piece and inner.strip():
                    slot.think_tokens_total += 1
            if has_close_think:
                slot._think_active = False
                slot.in_think_block = False
        except Exception:
            slot.last_raw_tok = ""

        # O(1) incremental UTF-8 safe decoding after leading <think> prefix is resolved
        if not slot._think_prefix_resolved:
            full_text = self.runtime.decode(slot.gen_ids, skip_special_tokens=True)
            has_incomplete_utf8 = full_text.endswith("\ufffd")
            safe_raw = full_text[:-1] if has_incomplete_utf8 else full_text
            cleaned = _clean_visible_text(safe_raw, is_final=False)
            if cleaned is None:
                return
            if (not has_incomplete_utf8) and cleaned and not cleaned.lstrip().startswith("<think>"):
                slot._think_prefix_resolved = True
                slot._clean_prefix_text = cleaned
                slot._clean_prefix_idx = len(slot.gen_ids)
        else:
            tail_ids = slot.gen_ids[slot._clean_prefix_idx :]
            tail_txt = self.runtime.decode(tail_ids, skip_special_tokens=True)
            if tail_txt.endswith("\ufffd"):
                cleaned = slot._clean_prefix_text + tail_txt[:-1]
            else:
                slot._clean_prefix_text += tail_txt
                slot._clean_prefix_idx = len(slot.gen_ids)
                cleaned = slot._clean_prefix_text

        if len(cleaned) > len(slot.emitted_text):
            delta = cleaned[len(slot.emitted_text) :]
            slot.emitted_text = cleaned
        else:
            delta = ""
        if delta:
            slot.request.token_queue.put(StreamChunk(token_id=tok_id, text_delta=delta, done=False))

    def _finish_prose_blocked(self, slot: _ActiveSlot, free_slots: list[int]) -> None:
        """Deterministically short-circuit a slot when disable_prose=True blocks free-form prose."""
        now = time.perf_counter()
        slot.first_token_at = now
        slot.last_token_at = now
        slot.is_tool_call = True
        slot.emitted_text = _PROSE_BLOCKED_TOOL_CALL
        self.metrics.observe_ttft(now - slot.request.created_at)
        if slot.request.stream:
            slot.request.token_queue.put(
                StreamChunk(token_id=None, text_delta=_PROSE_BLOCKED_TOOL_CALL, done=False)
            )
        self._finish_slot(slot, "stop")
        free_slots.append(slot.slot_id)
        free_slots.sort()

    def _finish_slot(self, slot: _ActiveSlot, finish_reason: str) -> None:
        now = time.perf_counter()
        raw_final = self.runtime.decode(slot.gen_ids, skip_special_tokens=True) if slot.gen_ids else ""
        final_text = _clean_visible_text(raw_final, is_final=True) or ""
        if not final_text and slot.emitted_text:
            final_text = slot.emitted_text
        if len(final_text) > len(slot.emitted_text):
            tail = final_text[len(slot.emitted_text) :]
            slot.emitted_text = final_text
            slot.request.token_queue.put(StreamChunk(token_id=None, text_delta=tail, done=False))

        ttft_s = max(0.0, slot.first_token_at - slot.request.created_at) if slot.first_token_at else 0.0
        total_s = max(1e-6, now - slot.request.created_at)
        dec_s = max(1e-6, now - slot.first_token_at) if slot.first_token_at else total_s
        n_dec = max(1, len(slot.gen_ids) - 1) if len(slot.gen_ids) > 1 else len(slot.gen_ids)
        decode_tps = n_dec / dec_s if n_dec > 0 else 0.0

        if slot.max_batch_seen > 1:
            batch_mode = "continuous_batch"
        elif slot.used_trie:
            batch_mode = "single_trie"
        elif slot.used_mtp:
            batch_mode = "single_mtp"
        else:
            batch_mode = "single"

        state_val_dict: dict[str, Any] | None = None
        if slot.is_tool_call and slot.user_prompt_hint:
            hint_low = slot.user_prompt_hint.lower()
            if "state:" in hint_low or "estado:" in hint_low:
                try:
                    sv = validate_tool_call_against_state(
                        slot.user_prompt_hint,
                        final_text.strip(),
                        auto_rewrite=False,
                    )
                    if not sv.get("valid", True):
                        state_val_dict = {
                            "valid": False,
                            "violations": sv.get("violations", []),
                        }
                except Exception:
                    pass

        grounding_violations = len(state_val_dict["violations"]) if state_val_dict else 0
        h_mean_val, h_slope_val = _entropy_stats(slot)
        beh_metrics = compute_behavioral_metrics(
            slot.gen_ids,
            slot.raw_gen_text or final_text,
            max_tokens=slot.request.max_tokens,
            finish_reason=finish_reason,
            schema_interventions=slot.schema_interventions,
            schema_interventions_structural=slot.schema_interventions_structural,
            think_tokens_total=slot.think_tokens_total,
            h_mean=h_mean_val,
            h_slope=h_slope_val,
            grounding_violations=grounding_violations,
        )

        epistemic_dict: dict[str, Any] | None = None
        ep_id_out = ""
        if slot.request.include_epistemic:
            det = self.runtime.get_epistemic_detector()
            if det is not None:
                k_used = (
                    int(slot.banach_steps_used)
                    if slot.banach_steps_used is not None
                    else int(slot.k_steps_executed)
                )
                if self.runtime.mock:
                    import numpy as np  # type: ignore

                    d_dim = int(det.calibration.U_r_raw.shape[0])
                    z_mock = np.zeros(d_dim, dtype=np.float32)
                    if slot.routed_packs:
                        z_mock[1 % d_dim] = 0.99
                        z_mock[0] = 0.14
                    else:
                        z_mock[0] = 0.99
                        z_mock[1 % d_dim] = 0.14
                    tel = det.evaluate(
                        [z_mock],
                        router_table=None,
                        routed_packs=slot.routed_packs,
                        k_steps_used=k_used,
                        h_tok_0=0.22 if slot.routed_packs else 0.48,
                        h_payload=0.18 if slot.routed_packs else 0.65,
                        h_payload_token="" if slot.routed_packs else "CODI",
                        js_readout=None,
                        episode_id=slot.request.episode_id or generate_episode_id(),
                        is_tool_call=slot.is_tool_call,
                        **beh_metrics,
                    )
                else:
                    router_table = getattr(self.runtime, "_main_router_table", None) or getattr(
                        self.runtime, "_k0_router", None
                    )
                    router_table_k0 = getattr(self.runtime, "_k0_router", None)
                    if slot.payload_tokens_seen > 0:
                        eff_h_payload = slot.h_payload
                        eff_h_tok = slot.h_payload_token
                    elif slot.h_non_think_max > 0.0:
                        eff_h_payload = slot.h_non_think_max
                        eff_h_tok = slot.h_non_think_token
                    else:
                        eff_h_payload = max(slot.h_think_fallback, slot.h_tok_0)
                        eff_h_tok = slot.h_think_token
                    rcfg_ep = self.runtime.get_router_config()
                    active_cls = {p.branch_name for p in self.runtime.list_toolpacks()}
                    if not rcfg_ep.disable_prose:
                        active_cls.add("prose")
                    tel = det.evaluate(
                        slot.z_traj,
                        router_table=router_table,
                        router_table_k0=router_table_k0,
                        routed_packs=slot.routed_packs,
                        k_steps_used=k_used,
                        h_tok_0=slot.h_tok_0,
                        h_payload=eff_h_payload,
                        h_payload_token=eff_h_tok,
                        js_readout=slot.js_readout,
                        episode_id=slot.request.episode_id or generate_episode_id(),
                        active_classes=active_cls,
                        input_modality=slot.input_modality,
                        output_modality=slot.output_modality,
                        h_value=slot.h_value,
                        h_value_token=slot.h_value_token,
                        is_tool_call=slot.is_tool_call,
                        **beh_metrics,
                    )
                epistemic_dict = tel.to_dict()
                ep_id_out = tel.episode_id
                rec_msgs = (
                    slot.request.messages
                    if slot.request.messages is not None
                    else ([{"role": "user", "content": slot.request.prompt or ""}] if slot.request.prompt else [])
                )
                self.experience_store.record(
                    ep_id_out,
                    messages=rec_msgs,
                    output_text=final_text.strip(),
                    epistemic=tel,
                    routed_packs=list(slot.routed_packs),
                    z_traj=slot.z_traj,
                    schema_interventions=slot.schema_interventions,
                    schema_intervention_log=slot.schema_intervention_log,
                )
        if epistemic_dict is None and slot.schema_interventions > 0:
            ep_id_out = slot.request.episode_id or generate_episode_id()
            rec_msgs = (
                slot.request.messages
                if slot.request.messages is not None
                else ([{"role": "user", "content": slot.request.prompt or ""}] if slot.request.prompt else [])
            )
            rpack_name = str(slot.routed_packs[0]["name"]) if slot.routed_packs else "prose"
            self.experience_store.record(
                ep_id_out,
                messages=rec_msgs,
                output_text=final_text.strip(),
                epistemic={"episode_id": ep_id_out, "regime": "C", "routed_pack": rpack_name},
                routed_packs=list(slot.routed_packs),
                schema_interventions=slot.schema_interventions,
                schema_intervention_log=slot.schema_intervention_log,
            )

        res = GenerationResult(
            request_id=slot.request.request_id,
            text=final_text.strip(),
            token_ids=list(slot.gen_ids),
            prompt_tokens=slot.prompt_tokens,
            completion_tokens=len(slot.gen_ids),
            finish_reason=finish_reason,
            ttft_ms=ttft_s * 1000.0,
            total_ms=total_s * 1000.0,
            decode_tps=decode_tps,
            batch_mode=batch_mode,
            slot_id=slot.slot_id,
            max_batch_seen=slot.max_batch_seen,
            telemetry=[ev.to_dict() for ev in slot.request.telemetry_events] if slot.request.include_telemetry else [],
            routed_packs=list(slot.routed_packs),
            router_confidence=slot.router_confidence,
            banach_steps_used=slot.banach_steps_used,
            epistemic=epistemic_dict,
            episode_id=ep_id_out,
            state_validation=state_val_dict,
            used_trie=bool(slot.used_trie),
            trie_tokens_accepted=int(slot.trie_tokens_accepted),
            prefix_cache_hit=bool(slot.prefix_cache_hit),
            prefix_cached_tokens=int(slot.prefix_cached_tokens),
            schema_interventions=int(slot.schema_interventions),
            schema_interventions_structural=int(slot.schema_interventions_structural),
            schema_intervention_log=list(slot.schema_intervention_log),
            early_stop_pathology=str(slot.early_stop_pathology),
        )
        slot.request.result = res
        self._last_activity_at = time.monotonic()
        self.metrics.observe_e2e(total_s)
        self.metrics.inc_request("ok")
        slot.request.token_queue.put(StreamChunk(done=True, result=res))
        slot.request.done_event.set()

    def _fail_request(self, req: GenerationRequest, exc: Exception) -> None:
        req.error = exc
        self.metrics.inc_request("error")
        req.token_queue.put(StreamChunk(done=True, error=str(exc)))
        req.done_event.set()

    def _loop(self) -> None:
        max_slots = self.runtime.max_slots
        free_slots: list[int] = list(range(max_slots))
        active: dict[int, _ActiveSlot] = {}
        eos_ids = self.runtime.eos_ids

        while True:
            # 1. Wait for work if idle (with auto-hibernate / VRAM pressure watcher)
            with self._cond:
                while not active and not self._waiting and not self._stop_flag:
                    self._active_count = 0
                    self.metrics.set_queue_state(
                        running=0,
                        waiting=0,
                        batch_size=0,
                        slots_used=0,
                        slots_max=max_slots,
                    )
                    if not self.runtime.is_hibernated():
                        idle_for = time.monotonic() - self._last_activity_at
                        if self.idle_hibernate_sec > 0.0 and idle_for >= self.idle_hibernate_sec:
                            try:
                                self._do_hibernate_locked("idle_timeout")
                            except Exception:
                                pass
                        elif self.vram_pressure_mb > 0:
                            try:
                                mem = self.runtime.get_system_memory_info()
                                free_mb = int(mem.get("vram_free_mb") or 0)
                                if 0 < free_mb < self.vram_pressure_mb:
                                    self._do_hibernate_locked("vram_pressure")
                            except Exception:
                                pass
                    wait_to = (
                        min(0.5, max(0.05, self.idle_hibernate_sec / 4.0))
                        if self.idle_hibernate_sec > 0.0
                        else 0.5
                    )
                    self._cond.wait(timeout=wait_to)
                if self._stop_flag and not active and not self._waiting:
                    break

                # Admit as many waiting requests as free slots allow
                to_admit: list[tuple[int, GenerationRequest]] = []
                while free_slots and self._waiting:
                    _, _, req = heapq.heappop(self._waiting)
                    sid = free_slots.pop(0)
                    to_admit.append((sid, req))
                waiting_count = len(self._waiting)
                if to_admit:
                    self._active_count = len(active) + len(to_admit)
                    self._last_activity_at = time.monotonic()
                    if self.runtime.is_hibernated():
                        try:
                            self._do_wake_locked()
                        except Exception as wake_exc:
                            for sid_w, req_w in to_admit:
                                free_slots.append(sid_w)
                                self._fail_request(req_w, wake_exc)
                            free_slots.sort()
                            to_admit = []
                            self._active_count = len(active)

            # 2. Prefill newly admitted slots + batched CODI step
            admitted_slots: list[_ActiveSlot] = []
            ep_detector = self.runtime.get_epistemic_detector()
            for sid, req in to_admit:
                try:
                    prompt_ids, restore_prefix, hint = self._prepare_prompt(req)
                    prompt_text_for_split: str | None = None
                    if req.prompt_ids is None:
                        if req.messages is not None:
                            prompt_text_for_split, _ = self.runtime.format_chat_prompt(
                                req.messages, use_prefix_snapshot=req.use_prefix_snapshot
                            )
                        elif req.prompt is not None:
                            prompt_text_for_split, _ = self.runtime.format_chat_prompt(
                                [{"role": "user", "content": req.prompt}],
                                use_prefix_snapshot=req.use_prefix_snapshot,
                            )
                    self.metrics.add_prompt_tokens(len(prompt_ids))
                    self.runtime.set_mock_prompt_hint(sid, hint)
                    pfx_hit, pfx_cached = self._prefill_with_session_cache(
                        sid, prompt_ids, restore_prefix, hint, prompt_text=prompt_text_for_split
                    )
                    z_init: list[Any] = []
                    if req.include_epistemic and not self.runtime.mock and ep_detector is not None:
                        try:
                            z_init.append(self.runtime.copy_slot_x_res(sid))
                        except Exception:
                            pass
                    admitted_slots.append(
                        _ActiveSlot(
                            slot_id=sid,
                            request=req,
                            prompt_tokens=len(prompt_ids),
                            started_at=time.perf_counter(),
                            max_batch_seen=max(1, len(active) + len(to_admit)),
                            z_traj=z_init,
                            input_modality=classify_input_modality(hint),
                            user_prompt_hint=hint,
                            prefix_cache_hit=pfx_hit,
                            prefix_cached_tokens=pfx_cached,
                        )
                    )
                except Exception as exc:
                    free_slots.append(sid)
                    free_slots.sort()
                    self._fail_request(req, exc)

            if admitted_slots:
                try:
                    slot_ids = [s.slot_id for s in admitted_slots]
                    want_ep_native = (
                        (not self.runtime.mock)
                        and (ep_detector is not None)
                        and any(s.request.include_epistemic for s in admitted_slots)
                    )
                    rcfg_cur = self.runtime.get_router_config()
                    has_packs_now = self.runtime.has_loaded_toolpacks()
                    if (not has_packs_now) and rcfg_cur.disable_prose:
                        # Mode: prose disabled with 0 active toolpacks -> block free-form base prose
                        for slot in admitted_slots:
                            slot.k_steps_executed = 0
                            self._finish_prose_blocked(slot, free_slots)
                        admitted_slots = []
                    elif has_packs_now:
                        rcfg = rcfg_cur
                        if self.runtime.uses_mid_layer_routing():
                            # Upgrade #1: fused mid-network Layer 15/16 routing (eliminates extra commit forward)
                            k_steps = int(
                                self.runtime.codi_k_override
                                if self.runtime.codi_k_override is not None
                                else max(1, int(self.runtime.info.codi_k))
                            )
                            tp_by_id = {tp.pack_id: tp.branch_name for tp in self.runtime.list_toolpacks()}
                            tok_by_slot: dict[int, int] = {}
                            for slot in admitted_slots:
                                sel = self.runtime.step_codi_mid_route(
                                    slot.slot_id,
                                    num_steps=k_steps,
                                    max_k=rcfg.max_active_packs,
                                )
                                slot.k_steps_executed = k_steps
                                if want_ep_native and slot.request.include_epistemic:
                                    try:
                                        slot.z_traj.append(self.runtime.copy_slot_x_res(slot.slot_id))
                                    except Exception:
                                        pass
                                pids = [int(pid) for pid, _ in sel]
                                wts = [float(w) for _, w in sel]
                                slot.routed_packs = [
                                    {"pack_id": pid, "name": tp_by_id.get(pid, f"pack-{pid}"), "weight": w}
                                    for pid, w in sel
                                ]
                                slot.router_confidence = float(sel[0][1]) if sel else 1.0
                                slot.active_trie = self.runtime.get_trie_for_packs(pids, wts)
                                tok_by_slot[slot.slot_id] = self.runtime.run_codi_batch([slot.slot_id], num_steps=0)[0]
                            first_tokens = [tok_by_slot[s.slot_id] for s in admitted_slots]
                        else:
                            prose_slots: list[_ActiveSlot] = []
                            tool_slots: list[_ActiveSlot] = []
                            k_total = int(
                                self.runtime.codi_k_override
                                if self.runtime.codi_k_override is not None
                                else max(0, int(self.runtime.info.codi_k))
                            )
                            use_banach = float(getattr(self, "banach_tau", 0.0)) > 0.0
                            want_k_common = max(2, rcfg.max_active_packs) if float(getattr(self, "route_margin", 0.0)) > 0.0 else rcfg.max_active_packs
                            batched_decisions: dict[int, tuple[RouteDecision, int]] = {}
                            if use_banach and len(admitted_slots) > 1:
                                # Batched Anytime Banach Halting: steps all unresolved slots together!
                                tau_b = float(self.banach_tau)
                                halted_sids: set[int] = set()
                                k0_tbl = getattr(self.runtime, "_k0_router", None)
                                nl_b = int(getattr(self.runtime.info, "num_layers", 32) or 32)
                                for s_b in admitted_slots:
                                    if k0_tbl is not None and not self.runtime.mock:
                                        rl_b = int(k0_tbl.route_layer)
                                        x0_b = (
                                            self.runtime.copy_slot_x_res_layer(s_b.slot_id, rl_b)
                                            if (0 < rl_b < nl_b - 1)
                                            else self.runtime.copy_slot_x_res(s_b.slot_id)
                                        )
                                        d0 = self.runtime._route_with_codirt03_table(k0_tbl, x0_b, max_k=want_k_common)
                                    else:
                                        d0 = self.runtime.route_slot(s_b.slot_id, max_k=want_k_common)
                                    batched_decisions[s_b.slot_id] = (d0, 0)
                                    ok0 = (float(d0.prose_score) >= tau_b) if (not d0.packs) else (float(d0.confidence) >= tau_b)
                                    if ok0 or k_total == 0:
                                        halted_sids.add(s_b.slot_id)
                                for s_step in range(1, k_total + 1):
                                    unresolved = [s_b for s_b in admitted_slots if s_b.slot_id not in halted_sids]
                                    if not unresolved:
                                        break
                                    self.runtime.step_codi_batch([u.slot_id for u in unresolved], num_steps=1)
                                    for u in unresolved:
                                        if want_ep_native and u.request.include_epistemic:
                                            try:
                                                u.z_traj.append(self.runtime.copy_slot_x_res(u.slot_id))
                                            except Exception:
                                                pass
                                        ds = self.runtime.route_slot(u.slot_id, max_k=want_k_common)
                                        batched_decisions[u.slot_id] = (ds, s_step)
                                        oks = (float(ds.prose_score) >= tau_b) if (not ds.packs) else (float(ds.confidence) >= tau_b)
                                        if oks or s_step == k_total:
                                            halted_sids.add(u.slot_id)
                            elif not use_banach:
                                if want_ep_native and k_total > 0:
                                    for _ in range(k_total):
                                        self.runtime.step_codi_batch(slot_ids, num_steps=1)
                                        for s_ep in admitted_slots:
                                            if s_ep.request.include_epistemic:
                                                try:
                                                    s_ep.z_traj.append(self.runtime.copy_slot_x_res(s_ep.slot_id))
                                                except Exception:
                                                    pass
                                else:
                                    self.runtime.step_codi_batch(slot_ids)
                            pending_rem_steps: dict[int, tuple[_ActiveSlot, int]] = {}
                            pending_pack_assign: list[tuple[_ActiveSlot, RouteDecision, list[Any], list[int], list[float], int]] = []
                            for slot in admitted_slots:
                                want_k = want_k_common
                                if slot.slot_id in batched_decisions:
                                    dec, steps_done = batched_decisions[slot.slot_id]
                                    slot.banach_steps_used = steps_done
                                elif use_banach:
                                    dec, steps_done = self.runtime.route_slot_anytime(
                                        slot.slot_id,
                                        max_k=want_k,
                                        max_steps=k_total,
                                        banach_tau=self.banach_tau,
                                        out_z_traj=(slot.z_traj if (want_ep_native and slot.request.include_epistemic) else None),
                                    )
                                    slot.banach_steps_used = steps_done
                                else:
                                    dec = self.runtime.route_slot(slot.slot_id, max_k=want_k)
                                    steps_done = k_total
                                # Modality-aware prose_threshold (Appendix B): prevent pure json/code
                                # prompts from weakly false-triggering a toolpack when prose is enabled.
                                if (not rcfg.disable_prose) and dec.packs and ep_detector is not None:
                                    mod_thr = ep_detector.calibration.get_prose_threshold(
                                        slot.input_modality, default=rcfg.prose_threshold
                                    )
                                    if mod_thr > rcfg.prose_threshold and float(dec.confidence) < mod_thr:
                                        dec = RouteDecision(
                                            packs=[],
                                            confidence=float(dec.prose_score),
                                            prose_score=float(dec.prose_score),
                                        )
                                margin_thr = float(getattr(self, "route_margin", 0.0))
                                chosen = list(dec.packs)
                                if margin_thr > 0.0 and len(chosen) >= 2:
                                    # Upgrade #15: keep top-2 only when top-1 vs top-2 margin < route_margin
                                    if (float(chosen[0].weight) - float(chosen[1].weight)) >= margin_thr:
                                        chosen = chosen[:1]
                                pids = [p.pack_id for p in chosen]
                                wts = [p.weight for p in chosen]
                                if use_banach and dec.packs and steps_done < k_total:
                                    pending_rem_steps[slot.slot_id] = (slot, k_total - steps_done)
                                    pending_pack_assign.append((slot, dec, chosen, pids, wts, k_total))
                                else:
                                    pending_pack_assign.append((slot, dec, chosen, pids, wts, steps_done))

                            # U-shaped attractor invariant: batch remaining CODI steps for tool slots together
                            if pending_rem_steps:
                                if len(pending_rem_steps) == 1 and not want_ep_native:
                                    sid_only, (_, rem_only) = next(iter(pending_rem_steps.items()))
                                    self.runtime.step_codi_batch([sid_only], num_steps=rem_only)
                                else:
                                    while True:
                                        step_sids = [sid for sid, (_, rem) in pending_rem_steps.items() if rem > 0]
                                        if not step_sids:
                                            break
                                        self.runtime.step_codi_batch(step_sids, num_steps=1)
                                        for sid in step_sids:
                                            sl_r, rem_r = pending_rem_steps[sid]
                                            pending_rem_steps[sid] = (sl_r, rem_r - 1)
                                            if want_ep_native and sl_r.request.include_epistemic:
                                                try:
                                                    sl_r.z_traj.append(self.runtime.copy_slot_x_res(sid))
                                                except Exception:
                                                    pass

                            for slot, dec, chosen, pids, wts, k_exec in pending_pack_assign:
                                slot.k_steps_executed = k_exec
                                self.runtime.set_slot_toolpacks(slot.slot_id, pids, wts)
                                slot.routed_packs = [
                                    {"pack_id": p.pack_id, "name": p.name, "weight": p.weight}
                                    for p in chosen
                                ]
                                slot.router_confidence = dec.confidence
                                slot.active_trie = self.runtime.get_trie_for_packs(pids, wts)
                                slot.schema_constrainer = self.runtime.get_schema_constrainer_for_packs(pids)
                                self.metrics.observe_tooltree_route(dec)
                                if dec.packs:
                                    tool_slots.append(slot)
                                else:
                                    prose_slots.append(slot)
                            tok_by_slot = {}
                            if prose_slots:
                                p_ids = [s.slot_id for s in prose_slots]
                                p_toks = self.runtime.run_codi_batch(p_ids, num_steps=0)
                                for sid_p, tok_p in zip(p_ids, p_toks):
                                    tok_by_slot[sid_p] = tok_p
                            if tool_slots:
                                t_ids = [s.slot_id for s in tool_slots]
                                t_toks = self.runtime.run_codi_batch(t_ids, num_steps=rcfg.commit_steps)
                                for sid_t, tok_t in zip(t_ids, t_toks):
                                    tok_by_slot[sid_t] = tok_t
                            first_tokens = [tok_by_slot[s.slot_id] for s in admitted_slots]
                    else:
                        default_k = (
                            self.runtime.codi_k_override
                            if self.runtime.codi_k_override is not None
                            else max(0, int(self.runtime.info.codi_k))
                        )
                        for s_ep in admitted_slots:
                            s_ep.k_steps_executed = int(default_k)
                        first_tokens = self.runtime.run_codi_batch(slot_ids)
                        if want_ep_native and default_k > 0:
                            for s_ep in admitted_slots:
                                if s_ep.request.include_epistemic:
                                    try:
                                        s_ep.z_traj.append(self.runtime.copy_slot_x_res(s_ep.slot_id))
                                    except Exception:
                                        pass
                    if want_ep_native and len(admitted_slots) == 1 and admitted_slots[0].request.include_epistemic:
                        h0_val = self.runtime.compute_last_logit_entropy()
                        if h0_val is not None:
                            s0 = admitted_slots[0]
                            h0 = float(h0_val)
                            s0.h_tok_0 = h0
                            _push_entropy(s0, 0, h0)
                            ft0 = first_tokens[0]
                            if (not s0.routed_packs) and ft0 not in eos_ids:
                                raw_t0 = self.runtime.decode([ft0], skip_special_tokens=False)
                                if "<think>" in raw_t0:
                                    s0.in_think_block = True
                                elif "</think>" in raw_t0:
                                    s0.in_think_block = False
                                else:
                                    s0.gen_tokens_window += 1
                                    if h0 > s0.h_non_think_max:
                                        s0.h_non_think_max = h0
                                        s0.h_non_think_token = raw_t0.strip()
                                    if is_payload_token(raw_t0):
                                        s0.payload_tokens_seen += 1
                                        if h0 > s0.h_payload:
                                            s0.h_payload = h0
                                            s0.h_payload_token = raw_t0.strip()
                    now = time.perf_counter()
                    self.metrics.add_generation_tokens(len(first_tokens))
                    for slot, first_tok in zip(admitted_slots, first_tokens):
                        slot.first_token_at = now
                        slot.last_token_at = now
                        self.metrics.observe_ttft(now - slot.request.created_at)
                        want_tel = slot.request.include_telemetry or self.runtime.has_telemetry_callbacks()
                        if want_tel:
                            tok_txt = "" if first_tok in eos_ids else self.runtime.decode([first_tok], skip_special_tokens=True)
                            for k_step in range(4):
                                ev = self.runtime.sample_step_telemetry(
                                    request_id=slot.request.request_id,
                                    slot_id=slot.slot_id,
                                    stage="codi",
                                    step_index=k_step,
                                    token_id=first_tok if k_step == 3 else None,
                                    token_text=tok_txt if k_step == 3 else "",
                                )
                                self._record_telemetry(slot, ev)
                        if first_tok in eos_ids:
                            self._finish_slot(slot, "stop")
                            free_slots.append(slot.slot_id)
                            free_slots.sort()
                        else:
                            first_txt = self.runtime.decode([first_tok], skip_special_tokens=False)
                            starts_tool = ("<tool_call>" in first_txt) or first_txt.lstrip().startswith("<tool")
                            # Deterministic prose blocking when disable_prose=True:
                            # - Tool packs (active_trie is not None) trained with prosa_neg may emit
                            #   prose on off-topic prompts; block free-form prose cleanly.
                            # - Knowledge packs / empty packs (active_trie is None) with low router
                            #   confidence (< prose_threshold) must not leak general chat either.
                            if rcfg_cur.disable_prose and (
                                (slot.active_trie is not None and not starts_tool)
                                or (slot.active_trie is None and slot.router_confidence < rcfg_cur.prose_threshold)
                            ):
                                self._finish_prose_blocked(slot, free_slots)
                                continue
                            slot.cur_tok = first_tok
                            slot.is_tool_call = starts_tool
                            slot.output_modality = (
                                "tool_xml"
                                if starts_tool
                                else (slot.input_modality if slot.input_modality in ("code", "json") else "prose")
                            )
                            slot.forced_ids = self._empty_think_tail(slot, first_txt)
                            self._emit_token(slot, first_tok)
                            if len(slot.gen_ids) >= max(1, slot.request.max_tokens):
                                self._finish_slot(slot, "length")
                                free_slots.append(slot.slot_id)
                                free_slots.sort()
                            else:
                                active[slot.slot_id] = slot
                except Exception as exc:
                    for slot in admitted_slots:
                        free_slots.append(slot.slot_id)
                        self._fail_request(slot.request, exc)
                    free_slots.sort()

            if not active:
                continue

            # Update max_batch_seen across active slots
            cur_batch = len(active)
            for s in active.values():
                if cur_batch > s.max_batch_seen:
                    s.max_batch_seen = cur_batch

            with self._cond:
                waiting_count = len(self._waiting)

            self.metrics.set_queue_state(
                running=cur_batch,
                waiting=waiting_count,
                batch_size=cur_batch,
                slots_used=cur_batch,
                slots_max=max_slots,
            )

            # 3. Single-slot speculative decode fast path (Trie + Zero-Penalty Schema para <tool_call>, MTP para prosa)
            if cur_batch == 1 and self.runtime.has_verify_tokens and 0 in active and not active[0].forced_ids:
                slot = active[0]
                draft: list[int] = []
                draft_kind = ""
                effective_trie = (
                    slot.active_trie
                    if slot.routed_packs
                    else (None if self.runtime.has_loaded_toolpacks() else self.runtime.trie)
                )
                if slot.is_tool_call and effective_trie is not None:
                    draft = effective_trie.propose(slot.gen_ids, max_draft=self.trie_max_draft)
                    if draft:
                        draft_kind = "trie"
                elif (not slot.is_tool_call) and self.runtime.has_mtp:
                    rem = max(0, slot.request.max_tokens - len(slot.gen_ids))
                    if rem > 1:
                        draft = self.runtime.mtp_draft(slot.cur_tok, n_draft=min(3, rem - 1))
                        if draft:
                            draft_kind = "mtp"
                elif effective_trie is not None:
                    draft = effective_trie.propose(slot.gen_ids, max_draft=self.trie_max_draft)
                    if draft:
                        draft_kind = "trie"

                # Pre-filter draft against ToolSchemaConstrainer + chain deterministic 1-option schema tokens
                if slot.is_tool_call and slot.schema_constrainer is not None:
                    sc = slot.schema_constrainer
                    sim_text = slot.raw_gen_text
                    valid_draft: list[int] = []
                    for dt in draft:
                        allowed = sc.get_allowed_orig_tokens(sim_text)
                        if dt in eos_ids:
                            if allowed is not None and dt not in allowed:
                                break
                            valid_draft.append(dt)
                            break
                        if allowed is not None and dt not in allowed:
                            break
                        valid_draft.append(dt)
                        sim_text += self.runtime.decode([dt], skip_special_tokens=False)
                    while len(valid_draft) < self.trie_max_draft:
                        allowed = sc.get_allowed_orig_tokens(sim_text)
                        if allowed is not None and len(allowed) == 1:
                            only_tok = next(iter(allowed))
                            if only_tok in eos_ids:
                                break
                            valid_draft.append(only_tok)
                            sim_text += self.runtime.decode([only_tok], skip_special_tokens=False)
                            if not draft_kind:
                                draft_kind = "trie"
                        else:
                            break
                    draft = valid_draft

                if draft:
                    try:
                        accepted = self.runtime.verify_tokens([slot.cur_tok] + draft)
                        now = time.perf_counter()
                        if draft_kind == "trie":
                            slot.used_trie = True
                            slot.trie_tokens_accepted += len(accepted)
                        elif draft_kind == "mtp":
                            slot.used_mtp = True
                        self.metrics.add_trie_step(len(accepted))
                        self.metrics.add_generation_tokens(len(accepted))
                        itl = (now - slot.last_token_at) / max(1, len(accepted))
                        self.metrics.observe_itl(itl)
                        slot.last_token_at = now
                        done_reason: str | None = None
                        last_idx = len(accepted) - 1
                        for idx_a, tok in enumerate(accepted):
                            # accepted[:-1] are guaranteed schema-valid (pre-filtered draft).
                            # Only accepted[-1] (bonus or mismatch) may need in-place schema pick
                            # using exact ws.logits_b[n_acc - 1] (zero rollback, zero extra forward!).
                            if (
                                idx_a == last_idx
                                and not self.runtime.mock
                                and slot.is_tool_call
                                and slot.schema_constrainer is not None
                            ):
                                allowed_last, sc_stage = slot.schema_constrainer.get_allowed_with_stage(slot.raw_gen_text)
                                if allowed_last is not None and tok not in allowed_last:
                                    try:
                                        logits_act = self.runtime.copy_last_logits()
                                        fixed_tok = slot.schema_constrainer.pick_constrained_token(logits_act, allowed_last)
                                        if fixed_tok is not None and int(fixed_tok) != int(tok):
                                            orig_t = int(tok)
                                            tok = int(fixed_tok)
                                            orig_txt = self.runtime.decode([orig_t], skip_special_tokens=False)
                                            fixed_txt = self.runtime.decode([tok], skip_special_tokens=False)
                                            is_struct = is_structural_intervention(sc_stage, orig_txt, fixed_txt)
                                            slot.schema_interventions += 1
                                            if is_struct:
                                                slot.schema_interventions_structural += 1
                                            if len(slot.schema_intervention_log) < 16:
                                                slot.schema_intervention_log.append(
                                                    {
                                                        "step": len(slot.gen_ids),
                                                        "stage": sc_stage,
                                                        "structural": bool(is_struct),
                                                        "orig_tok": orig_t,
                                                        "fixed_tok": tok,
                                                        "orig_text": orig_txt,
                                                        "fixed_text": fixed_txt,
                                                    }
                                                )
                                    except Exception:
                                        pass
                            if tok in eos_ids:
                                done_reason = "stop"
                                break
                            prev_raw = slot.raw_gen_text
                            slot.cur_tok = tok
                            self._emit_token(slot, tok)
                            step_idx_a = len(slot.gen_ids) - 1
                            is_val_tok_a = (
                                slot.is_tool_call
                                and len(slot.gen_ids) <= 48
                                and is_payload_token_for_modality(slot.last_raw_tok, "tool_xml", prev_raw)
                            )
                            if (
                                idx_a == last_idx
                                and slot.request.include_epistemic
                                and (not self.runtime.mock)
                                and self.runtime.get_epistemic_detector() is not None
                                and len(slot.gen_ids) <= 96
                                and (is_val_tok_a or (step_idx_a % 4 == 0))
                            ):
                                ht_val = self.runtime.compute_last_logit_entropy()
                                if ht_val is not None:
                                    ht_f = float(ht_val)
                                    _push_entropy(slot, step_idx_a, ht_f)
                                    if is_val_tok_a and ht_f > slot.h_value:
                                        slot.h_value = ht_f
                                        slot.h_value_token = slot.last_raw_tok.strip()
                            if slot.request.include_telemetry or self.runtime.has_telemetry_callbacks():
                                tok_txt = self.runtime.decode([tok], skip_special_tokens=True)
                                ev = self.runtime.sample_step_telemetry(
                                    request_id=slot.request.request_id,
                                    slot_id=slot.slot_id,
                                    stage="decode",
                                    step_index=step_idx_a,
                                    token_id=tok,
                                    token_text=tok_txt,
                                )
                                self._record_telemetry(slot, ev)
                            if self.enable_live_pathology_stop:
                                stop_path = _check_live_pathology_stop(slot)
                                if stop_path is not None:
                                    slot.early_stop_pathology = stop_path
                                    done_reason = f"early_stop_{stop_path}"
                                    break
                            if len(slot.gen_ids) >= max(1, slot.request.max_tokens):
                                done_reason = "length"
                                break
                        if done_reason is not None:
                            del active[0]
                            self._finish_slot(slot, done_reason)
                            free_slots.append(0)
                            free_slots.sort()
                        continue
                    except Exception as exc:
                        del active[0]
                        free_slots.append(0)
                        free_slots.sort()
                        self._fail_request(slot.request, exc)
                        continue

            # 4. General Continuous Batching decode step (1..max_slots in 1 native call)
            ordered_slots = [active[sid] for sid in sorted(active.keys())]
            slot_ids = [s.slot_id for s in ordered_slots]
            in_tokens = [s.cur_tok for s in ordered_slots]
            try:
                next_tokens = self.runtime.decode_batch(slot_ids, in_tokens)
                now = time.perf_counter()
                self.metrics.add_generation_tokens(len(next_tokens))
                for slot, nxt in zip(ordered_slots, next_tokens):
                    self.metrics.observe_itl(now - slot.last_token_at)
                    slot.last_token_at = now
                    if slot.forced_ids:
                        nxt = slot.forced_ids.pop(0)
                    elif (
                        len(ordered_slots) == 1
                        and not self.runtime.mock
                        and slot.is_tool_call
                        and slot.schema_constrainer is not None
                    ):
                        allowed_orig, sc_stage = slot.schema_constrainer.get_allowed_with_stage(slot.raw_gen_text)
                        if allowed_orig is not None and nxt not in allowed_orig:
                            try:
                                logits_act = self.runtime.copy_last_logits()
                                fixed_tok = slot.schema_constrainer.pick_constrained_token(logits_act, allowed_orig)
                                if fixed_tok is not None and int(fixed_tok) != int(nxt):
                                    orig_t = int(nxt)
                                    nxt = int(fixed_tok)
                                    orig_txt = self.runtime.decode([orig_t], skip_special_tokens=False)
                                    fixed_txt = self.runtime.decode([nxt], skip_special_tokens=False)
                                    is_struct = is_structural_intervention(sc_stage, orig_txt, fixed_txt)
                                    slot.schema_interventions += 1
                                    if is_struct:
                                        slot.schema_interventions_structural += 1
                                    if len(slot.schema_intervention_log) < 16:
                                        slot.schema_intervention_log.append(
                                            {
                                                "step": len(slot.gen_ids),
                                                "stage": sc_stage,
                                                "structural": bool(is_struct),
                                                "orig_tok": orig_t,
                                                "fixed_tok": nxt,
                                                "orig_text": orig_txt,
                                                "fixed_text": fixed_txt,
                                            }
                                        )
                            except Exception:
                                pass
                    if nxt in eos_ids:
                        del active[slot.slot_id]
                        self._finish_slot(slot, "stop")
                        free_slots.append(slot.slot_id)
                    else:
                        prev_raw = slot.raw_gen_text
                        slot.cur_tok = nxt
                        self._emit_token(slot, nxt)
                        if not slot.is_tool_call:
                            if "```" in slot.raw_gen_text:
                                slot.output_modality = "code"
                            elif slot.input_modality == "json" and "{" in slot.raw_gen_text:
                                slot.output_modality = "json"
                        step_idx_g = len(slot.gen_ids) - 1
                        if (
                            len(ordered_slots) == 1
                            and slot.request.include_epistemic
                            and (not self.runtime.mock)
                            and self.runtime.get_epistemic_detector() is not None
                        ):
                            raw_tok_txt = slot.last_raw_tok
                            ht_step: float | None = None
                            if (not slot.routed_packs) and slot.gen_tokens_window < 12:
                                if "<think>" in raw_tok_txt:
                                    slot.in_think_block = True
                                if "</think>" in raw_tok_txt:
                                    slot.in_think_block = False
                                elif slot.in_think_block:
                                    if slot.think_tokens_window < 16 and is_payload_token(raw_tok_txt):
                                        slot.think_tokens_window += 1
                                        ht_f = self.runtime.compute_last_logit_entropy()
                                        if ht_f is not None:
                                            ht_step = float(ht_f)
                                            if ht_step > slot.h_think_fallback:
                                                slot.h_think_fallback = ht_step
                                                slot.h_think_token = raw_tok_txt.strip()
                                else:
                                    slot.gen_tokens_window += 1
                                    ht_v = self.runtime.compute_last_logit_entropy()
                                    if ht_v is not None:
                                        ht = float(ht_v)
                                        ht_step = ht
                                        if ht > slot.h_non_think_max:
                                            slot.h_non_think_max = ht
                                            slot.h_non_think_token = raw_tok_txt.strip()
                                        if is_payload_token_for_modality(raw_tok_txt, slot.output_modality, prev_raw):
                                            slot.payload_tokens_seen += 1
                                            if ht > slot.h_payload:
                                                slot.h_payload = ht
                                                slot.h_payload_token = raw_tok_txt.strip()
                            elif (
                                slot.is_tool_call
                                and len(slot.gen_ids) <= 48
                                and is_payload_token_for_modality(raw_tok_txt, "tool_xml", prev_raw)
                            ):
                                ht_val = self.runtime.compute_last_logit_entropy()
                                if ht_val is not None:
                                    ht_step = float(ht_val)
                                    if ht_step > slot.h_value:
                                        slot.h_value = ht_step
                                        slot.h_value_token = raw_tok_txt.strip()
                            if ht_step is None and len(slot.gen_ids) <= 96 and (step_idx_g % 4 == 0):
                                ht_extra = self.runtime.compute_last_logit_entropy()
                                if ht_extra is not None:
                                    ht_step = float(ht_extra)
                            if ht_step is not None:
                                _push_entropy(slot, step_idx_g, ht_step)
                        if slot.request.include_telemetry or self.runtime.has_telemetry_callbacks():
                            tok_txt = self.runtime.decode([nxt], skip_special_tokens=True)
                            ev = self.runtime.sample_step_telemetry(
                                request_id=slot.request.request_id,
                                slot_id=slot.slot_id,
                                stage="decode",
                                step_index=step_idx_g,
                                token_id=nxt,
                                token_text=tok_txt,
                            )
                            self._record_telemetry(slot, ev)
                        if self.enable_live_pathology_stop:
                            stop_path = _check_live_pathology_stop(slot)
                            if stop_path is not None:
                                slot.early_stop_pathology = stop_path
                                del active[slot.slot_id]
                                self._finish_slot(slot, f"early_stop_{stop_path}")
                                free_slots.append(slot.slot_id)
                                continue
                        if len(slot.gen_ids) >= max(1, slot.request.max_tokens):
                            del active[slot.slot_id]
                            self._finish_slot(slot, "length")
                            free_slots.append(slot.slot_id)
                free_slots.sort()
            except Exception as exc:
                for slot in ordered_slots:
                    active.pop(slot.slot_id, None)
                    free_slots.append(slot.slot_id)
                    self._fail_request(slot.request, exc)
                free_slots.sort()

        self.metrics.set_queue_state(
            running=0,
            waiting=0,
            batch_size=0,
            slots_used=0,
            slots_max=max_slots,
        )
