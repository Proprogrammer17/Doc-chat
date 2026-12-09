import threading


class MetricsCollector:
    """Thread-safe in-memory telemetry for query latency, refusals, and guardrails."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.total_queries = 0
        self.refusal_count = 0
        self.guardrail_triggers = 0
        self._sum_retrieval_ms = 0.0
        self._sum_llm_ms = 0.0
        self._sum_total_ms = 0.0

    def record_query(
        self,
        retrieval_ms: float,
        llm_ms: float,
        total_ms: float,
        grounded: bool,
        guardrail_flags: list[str],
    ) -> None:
        with self._lock:
            self.total_queries += 1
            if not grounded:
                self.refusal_count += 1
            if guardrail_flags:
                self.guardrail_triggers += 1
            self._sum_retrieval_ms += retrieval_ms
            self._sum_llm_ms += llm_ms
            self._sum_total_ms += total_ms

    def snapshot(self) -> dict[str, float | int]:
        with self._lock:
            n = self.total_queries or 1
            return {
                "total_queries": self.total_queries,
                "refusal_count": self.refusal_count,
                "guardrail_triggers": self.guardrail_triggers,
                "avg_retrieval_ms": round(self._sum_retrieval_ms / n, 2) if self.total_queries else 0.0,
                "avg_llm_ms": round(self._sum_llm_ms / n, 2) if self.total_queries else 0.0,
                "avg_total_ms": round(self._sum_total_ms / n, 2) if self.total_queries else 0.0,
            }
