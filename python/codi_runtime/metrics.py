"""Thread-safe Prometheus metrics (vLLM-style text format 0.0.4) for codi_runtime."""
from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import asdict, dataclass
from typing import Any


TTFT_BUCKETS = (0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 2.0, 5.0, 10.0)
ITL_BUCKETS = (0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0)
E2E_BUCKETS = (0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0)
LOGIT_MARGIN_BUCKETS = (0.1, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)
ROUTER_CONFIDENCE_BUCKETS = (0.1, 0.25, 0.4, 0.5, 0.65, 0.8, 0.9, 0.95, 0.99)


@dataclass
class StepTelemetryEvent:
    """Internal hidden-state & logit-health telemetry emitted per CODI/decode step."""

    timestamp: float
    request_id: str
    slot_id: int
    stage: str  # "prefill" | "codi" | "decode"
    step_index: int
    token_id: int | None = None
    token_text: str = ""
    hidden_l2_norm: float = 0.0
    hidden_rms: float = 0.0
    hidden_max_abs: float = 0.0
    hidden_cos_prev: float | None = None
    logit_max: float = 0.0
    logit_margin: float = 0.0
    logit_entropy: float = 0.0
    has_nan_inf: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class _Histogram:
    """Minimal thread-unsafe (caller holds lock) Prometheus histogram."""

    __slots__ = ("buckets", "counts", "sum", "count", "_recent")

    def __init__(self, buckets: tuple[float, ...], recent_cap: int = 256):
        self.buckets = buckets
        self.counts = [0] * (len(buckets) + 1)  # last is +Inf
        self.sum = 0.0
        self.count = 0
        self._recent: deque[float] = deque(maxlen=recent_cap)

    def observe(self, value: float) -> None:
        v = max(0.0, float(value))
        self.sum += v
        self.count += 1
        self._recent.append(v)
        for idx, bound in enumerate(self.buckets):
            if v <= bound:
                self.counts[idx] += 1
        self.counts[-1] += 1

    def percentile(self, q: float) -> float:
        if not self._recent:
            return 0.0
        s = sorted(self._recent)
        pos = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
        return s[pos]

    def render(self, name: str, help_text: str) -> list[str]:
        lines = [
            f"# HELP {name} {help_text}",
            f"# TYPE {name} histogram",
        ]
        for bound, c in zip(self.buckets, self.counts[:-1]):
            lines.append(f'{name}_bucket{{le="{bound:g}"}} {c}')
        lines.append(f'{name}_bucket{{le="+Inf"}} {self.counts[-1]}')
        lines.append(f"{name}_sum {self.sum:.6f}")
        lines.append(f"{name}_count {self.count}")
        return lines


class PrometheusMetrics:
    """Thread-safe metrics registry exporting Prometheus 0.0.4 text & JSON snapshots."""

    def __init__(self, tps_window_seconds: float = 5.0):
        self._lock = threading.Lock()
        self._start_time = time.monotonic()
        self._tps_window = float(tps_window_seconds)

        # Gauges
        self._num_requests_running = 0
        self._num_requests_waiting = 0
        self._batch_size_current = 0
        self._state_slots_used = 0
        self._state_slots_max = 1
        self._model_weights_bytes = 0
        self._state_memory_bytes = 0

        # Counters
        self._requests_total = {"ok": 0, "error": 0, "auth_failed": 0}
        self._prompt_tokens_total = 0
        self._generation_tokens_total = 0
        self._trie_accepted_tokens_total = 0
        self._trie_steps_total = 0

        # Sliding window of (timestamp, token_count) for current tokens/s
        self._token_events: deque[tuple[float, int]] = deque()

        # Histograms
        self._ttft = _Histogram(TTFT_BUCKETS)
        self._itl = _Histogram(ITL_BUCKETS)
        self._e2e = _Histogram(E2E_BUCKETS)
        self._logit_margin = _Histogram(LOGIT_MARGIN_BUCKETS)

        # Hidden-state & numerical health telemetry
        self._hidden_l2_norm = {"codi": 0.0, "decode": 0.0}
        self._hidden_max_abs = {"codi": 0.0, "decode": 0.0}
        self._latent_cos = {"1": 0.0, "2": 0.0, "3": 0.0}
        self._logit_margin_last = 0.0
        self._logit_entropy_last = 0.0
        self._numerical_anomalies = {"nan": 0, "inf": 0, "overflow": 0}

        # Tool Tree routing & hot-plug metrics
        self._tooltree_loaded_packs = 0
        self._tooltree_routes_total: dict[str, int] = {"prose": 0}
        self._tooltree_multi_branch_total = 0
        self._tooltree_router_confidence = _Histogram(ROUTER_CONFIDENCE_BUCKETS)
        self._tooltree_router_confidence_last = 0.0

    def set_model_memory(self, weights_bytes: int, state_bytes: int, slots_max: int) -> None:
        with self._lock:
            self._model_weights_bytes = max(0, int(weights_bytes))
            self._state_memory_bytes = max(0, int(state_bytes))
            self._state_slots_max = max(1, int(slots_max))

    def set_queue_state(
        self,
        *,
        running: int,
        waiting: int,
        batch_size: int,
        slots_used: int,
        slots_max: int | None = None,
    ) -> None:
        with self._lock:
            self._num_requests_running = max(0, int(running))
            self._num_requests_waiting = max(0, int(waiting))
            self._batch_size_current = max(0, int(batch_size))
            self._state_slots_used = max(0, int(slots_used))
            if slots_max is not None:
                self._state_slots_max = max(1, int(slots_max))

    def inc_request(self, status: str) -> None:
        key = status if status in self._requests_total else "error"
        with self._lock:
            self._requests_total[key] += 1

    def add_prompt_tokens(self, n: int) -> None:
        if n <= 0:
            return
        with self._lock:
            self._prompt_tokens_total += int(n)

    def add_generation_tokens(self, n: int) -> None:
        if n <= 0:
            return
        now = time.monotonic()
        with self._lock:
            self._generation_tokens_total += int(n)
            self._token_events.append((now, int(n)))
            self._prune_token_events_locked(now)

    def add_trie_step(self, accepted_tokens: int) -> None:
        with self._lock:
            self._trie_steps_total += 1
            if accepted_tokens > 0:
                self._trie_accepted_tokens_total += int(accepted_tokens)

    def observe_ttft(self, seconds: float) -> None:
        with self._lock:
            self._ttft.observe(seconds)

    def observe_itl(self, seconds: float) -> None:
        with self._lock:
            self._itl.observe(seconds)

    def observe_e2e(self, seconds: float) -> None:
        with self._lock:
            self._e2e.observe(seconds)

    def set_tooltree_loaded_packs(self, count: int) -> None:
        with self._lock:
            self._tooltree_loaded_packs = max(0, int(count))

    def observe_tooltree_route(self, decision: Any) -> None:
        packs = getattr(decision, "packs", None)
        if packs is None and isinstance(decision, dict):
            packs = decision.get("packs") or []
        packs = list(packs or [])
        conf = float(
            getattr(decision, "confidence", decision.get("confidence", 0.0) if isinstance(decision, dict) else 0.0)
        )
        with self._lock:
            self._tooltree_router_confidence.observe(conf)
            self._tooltree_router_confidence_last = conf
            if not packs:
                self._tooltree_routes_total["prose"] = self._tooltree_routes_total.get("prose", 0) + 1
            else:
                for p in packs:
                    branch = str(getattr(p, "name", p["name"] if isinstance(p, dict) else str(p)))
                    self._tooltree_routes_total[branch] = self._tooltree_routes_total.get(branch, 0) + 1
                if len(packs) >= 2:
                    self._tooltree_multi_branch_total += 1

    def observe_telemetry(self, event: StepTelemetryEvent, *, anomaly_kind: str | None = None) -> None:
        with self._lock:
            if event.stage in self._hidden_l2_norm:
                self._hidden_l2_norm[event.stage] = float(event.hidden_l2_norm)
                self._hidden_max_abs[event.stage] = float(event.hidden_max_abs)
            if event.stage == "codi" and event.hidden_cos_prev is not None:
                key = str(event.step_index)
                if key in self._latent_cos:
                    self._latent_cos[key] = float(event.hidden_cos_prev)
            if event.stage == "decode" or event.logit_margin > 0.0 or event.logit_entropy > 0.0:
                self._logit_margin.observe(event.logit_margin)
                self._logit_margin_last = float(event.logit_margin)
                self._logit_entropy_last = float(event.logit_entropy)
            if event.has_nan_inf:
                kind = anomaly_kind if anomaly_kind in self._numerical_anomalies else "nan"
                self._numerical_anomalies[kind] += 1
            elif event.hidden_max_abs > 1e4:
                self._numerical_anomalies["overflow"] += 1

    def _prune_token_events_locked(self, now: float) -> None:
        cutoff = now - self._tps_window
        while self._token_events and self._token_events[0][0] < cutoff:
            self._token_events.popleft()

    def _current_tps_locked(self, now: float) -> float:
        self._prune_token_events_locked(now)
        if not self._token_events:
            return 0.0
        total_toks = sum(n for _, n in self._token_events)
        elapsed = max(0.25, min(self._tps_window, now - self._token_events[0][0]))
        return total_toks / elapsed

    def render_prometheus(self) -> str:
        """Render all metrics in Prometheus text exposition format 0.0.4."""
        now = time.monotonic()
        with self._lock:
            tps = self._current_tps_locked(now)
            lines: list[str] = []

            lines.extend([
                "# HELP codi_num_requests_running Number of requests currently running in the scheduler.",
                "# TYPE codi_num_requests_running gauge",
                f"codi_num_requests_running {self._num_requests_running}",
                "# HELP codi_num_requests_waiting Number of requests waiting in the scheduler queue.",
                "# TYPE codi_num_requests_waiting gauge",
                f"codi_num_requests_waiting {self._num_requests_waiting}",
                "# HELP codi_requests_total Total number of requests processed by status.",
                "# TYPE codi_requests_total counter",
                f'codi_requests_total{{status="ok"}} {self._requests_total["ok"]}',
                f'codi_requests_total{{status="error"}} {self._requests_total["error"]}',
                f'codi_requests_total{{status="auth_failed"}} {self._requests_total["auth_failed"]}',
                "# HELP codi_prompt_tokens_total Total number of prompt tokens processed.",
                "# TYPE codi_prompt_tokens_total counter",
                f"codi_prompt_tokens_total {self._prompt_tokens_total}",
                "# HELP codi_generation_tokens_total Total number of generated tokens emitted.",
                "# TYPE codi_generation_tokens_total counter",
                f"codi_generation_tokens_total {self._generation_tokens_total}",
                "# HELP codi_batch_size_current Current active decode batch size.",
                "# TYPE codi_batch_size_current gauge",
                f"codi_batch_size_current {self._batch_size_current}",
                "# HELP codi_state_slots_used Number of state slots currently in use.",
                "# TYPE codi_state_slots_used gauge",
                f"codi_state_slots_used {self._state_slots_used}",
                "# HELP codi_state_slots_max Maximum number of concurrent state slots.",
                "# TYPE codi_state_slots_max gauge",
                f"codi_state_slots_max {self._state_slots_max}",
                "# HELP codi_tokens_per_second_current Aggregate generation throughput (tokens/s, 5s window).",
                "# TYPE codi_tokens_per_second_current gauge",
                f"codi_tokens_per_second_current {tps:.3f}",
            ])

            lines.extend(self._ttft.render(
                "codi_time_to_first_token_seconds",
                "Histogram of time to first token in seconds.",
            ))
            lines.extend(self._itl.render(
                "codi_inter_token_latency_seconds",
                "Histogram of inter-token latency in seconds.",
            ))
            lines.extend(self._e2e.render(
                "codi_e2e_request_latency_seconds",
                "Histogram of end-to-end request latency in seconds.",
            ))

            lines.extend([
                "# HELP codi_model_weights_bytes Memory used by model weights in bytes.",
                "# TYPE codi_model_weights_bytes gauge",
                f"codi_model_weights_bytes {self._model_weights_bytes}",
                "# HELP codi_state_memory_bytes Memory used by recurrent/KV state slots in bytes.",
                "# TYPE codi_state_memory_bytes gauge",
                f"codi_state_memory_bytes {self._state_memory_bytes}",
                "# HELP codi_trie_accepted_tokens_total Total tokens accepted by lossless Trie speculation.",
                "# TYPE codi_trie_accepted_tokens_total counter",
                f"codi_trie_accepted_tokens_total {self._trie_accepted_tokens_total}",
                "# HELP codi_trie_steps_total Total speculative verification steps attempted.",
                "# TYPE codi_trie_steps_total counter",
                f"codi_trie_steps_total {self._trie_steps_total}",
                "# HELP codi_hidden_l2_norm Latest hidden state L2 norm by stage.",
                "# TYPE codi_hidden_l2_norm gauge",
                f'codi_hidden_l2_norm{{stage="codi"}} {self._hidden_l2_norm["codi"]:.6f}',
                f'codi_hidden_l2_norm{{stage="decode"}} {self._hidden_l2_norm["decode"]:.6f}',
                "# HELP codi_hidden_max_abs Latest hidden state max absolute value by stage.",
                "# TYPE codi_hidden_max_abs gauge",
                f'codi_hidden_max_abs{{stage="codi"}} {self._hidden_max_abs["codi"]:.6f}',
                f'codi_hidden_max_abs{{stage="decode"}} {self._hidden_max_abs["decode"]:.6f}',
                "# HELP codi_latent_cosine_similarity Cosine similarity cos(h_k, h_{k-1}) across CODI latent steps.",
                "# TYPE codi_latent_cosine_similarity gauge",
                f'codi_latent_cosine_similarity{{codi_step="1"}} {self._latent_cos["1"]:.6f}',
                f'codi_latent_cosine_similarity{{codi_step="2"}} {self._latent_cos["2"]:.6f}',
                f'codi_latent_cosine_similarity{{codi_step="3"}} {self._latent_cos["3"]:.6f}',
            ])

            lines.extend(self._logit_margin.render(
                "codi_logit_margin",
                "Histogram of top1 - top2 logit margin.",
            ))

            lines.extend([
                "# HELP codi_logit_margin_last Latest top1 - top2 logit margin.",
                "# TYPE codi_logit_margin_last gauge",
                f"codi_logit_margin_last {self._logit_margin_last:.6f}",
                "# HELP codi_logit_entropy Latest top-64 logit softmax entropy.",
                "# TYPE codi_logit_entropy gauge",
                f"codi_logit_entropy {self._logit_entropy_last:.6f}",
                "# HELP codi_numerical_anomalies_total Total detected numerical anomalies (NaN, Inf, overflow).",
                "# TYPE codi_numerical_anomalies_total counter",
                f'codi_numerical_anomalies_total{{kind="nan"}} {self._numerical_anomalies["nan"]}',
                f'codi_numerical_anomalies_total{{kind="inf"}} {self._numerical_anomalies["inf"]}',
                f'codi_numerical_anomalies_total{{kind="overflow"}} {self._numerical_anomalies["overflow"]}',
                "# HELP codi_tooltree_loaded_packs Current number of loaded Tool Tree .toolpack adapters.",
                "# TYPE codi_tooltree_loaded_packs gauge",
                f"codi_tooltree_loaded_packs {self._tooltree_loaded_packs}",
                "# HELP codi_tooltree_routes_total Total Tool Tree routing decisions by branch name or prose.",
                "# TYPE codi_tooltree_routes_total counter",
            ])
            for branch in sorted(self._tooltree_routes_total.keys()):
                safe_branch = branch.replace("\\", "\\\\").replace('"', '\\"')
                lines.append(
                    f'codi_tooltree_routes_total{{branch="{safe_branch}"}} {self._tooltree_routes_total[branch]}'
                )
            lines.extend([
                "# HELP codi_tooltree_multi_branch_total Total Tool Tree top-2 multi-branch compositions.",
                "# TYPE codi_tooltree_multi_branch_total counter",
                f"codi_tooltree_multi_branch_total {self._tooltree_multi_branch_total}",
            ])
            lines.extend(self._tooltree_router_confidence.render(
                "codi_tooltree_router_confidence",
                "Histogram of Tool Tree router confidence scores.",
            ))
            lines.extend([
                "# HELP codi_tooltree_router_confidence_last Latest Tool Tree router confidence score.",
                "# TYPE codi_tooltree_router_confidence_last gauge",
                f"codi_tooltree_router_confidence_last {self._tooltree_router_confidence_last:.6f}",
            ])

        return "\n".join(lines) + "\n"

    def snapshot_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable snapshot for /api/stats."""
        now = time.monotonic()
        with self._lock:
            tps = self._current_tps_locked(now)
            return {
                "uptime_seconds": round(now - self._start_time, 1),
                "num_requests_running": self._num_requests_running,
                "num_requests_waiting": self._num_requests_waiting,
                "requests_total": dict(self._requests_total),
                "prompt_tokens_total": self._prompt_tokens_total,
                "generation_tokens_total": self._generation_tokens_total,
                "batch_size_current": self._batch_size_current,
                "state_slots_used": self._state_slots_used,
                "state_slots_max": self._state_slots_max,
                "tokens_per_second_current": round(tps, 2),
                "ttft_p50_ms": round(self._ttft.percentile(0.50) * 1000.0, 2),
                "ttft_p95_ms": round(self._ttft.percentile(0.95) * 1000.0, 2),
                "itl_p50_ms": round(self._itl.percentile(0.50) * 1000.0, 2),
                "e2e_p50_ms": round(self._e2e.percentile(0.50) * 1000.0, 2),
                "e2e_p95_ms": round(self._e2e.percentile(0.95) * 1000.0, 2),
                "model_weights_bytes": self._model_weights_bytes,
                "state_memory_bytes": self._state_memory_bytes,
                "trie_accepted_tokens_total": self._trie_accepted_tokens_total,
                "trie_steps_total": self._trie_steps_total,
                "telemetry": {
                    "hidden_l2_norm": {k: round(v, 3) for k, v in self._hidden_l2_norm.items()},
                    "hidden_max_abs": {k: round(v, 3) for k, v in self._hidden_max_abs.items()},
                    "latent_cosine_similarity": {k: round(v, 4) for k, v in self._latent_cos.items()},
                    "logit_margin_last": round(self._logit_margin_last, 3),
                    "logit_entropy": round(self._logit_entropy_last, 3),
                    "numerical_anomalies_total": dict(self._numerical_anomalies),
                },
                "tooltree": {
                    "loaded_packs": self._tooltree_loaded_packs,
                    "routes_total": dict(self._tooltree_routes_total),
                    "multi_branch_total": self._tooltree_multi_branch_total,
                    "router_confidence_p50": round(self._tooltree_router_confidence.percentile(0.50), 4),
                    "router_confidence_last": round(self._tooltree_router_confidence_last, 4),
                },
            }
