from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


class MetricsCollector:
    def __init__(self, enabled: bool = True, prometheus_port: int = 9090) -> None:
        self._enabled = enabled
        self._prometheus_port = prometheus_port
        self._counters: dict[str, int] = {}
        self._gauges: dict[str, float] = {}
        self._histograms: dict[str, list[float]] = {}
        self._latencies: dict[str, list[float]] = {}

    @property
    def enabled(self) -> bool:
        return self._enabled

    def increment(self, name: str, labels: dict[str, str] | None = None, value: int = 1) -> None:
        if not self._enabled:
            return
        key = self._label_key(name, labels)
        self._counters[key] = self._counters.get(key, 0) + value

    def gauge(self, name: str, value: float, labels: dict[str, str] | None = None) -> None:
        if not self._enabled:
            return
        key = self._label_key(name, labels)
        self._gauges[key] = value

    def observe(self, name: str, value: float, labels: dict[str, str] | None = None) -> None:
        if not self._enabled:
            return
        key = self._label_key(name, labels)
        if key not in self._histograms:
            self._histograms[key] = []
        self._histograms[key].append(value)

    def record_latency(self, name: str, duration_ms: float, labels: dict[str, str] | None = None) -> None:
        if not self._enabled:
            return
        key = self._label_key(name, labels)
        if key not in self._latencies:
            self._latencies[key] = []
        self._latencies[key].append(duration_ms)

    def _label_key(self, name: str, labels: dict[str, str] | None) -> str:
        if not labels:
            return name
        label_str = ",".join(f"{k}={v}" for k, v in sorted(labels.items()))
        return f"{name}[{label_str}]"

    def get_counter(self, name: str, labels: dict[str, str] | None = None) -> int:
        return self._counters.get(self._label_key(name, labels), 0)

    def get_gauge(self, name: str, labels: dict[str, str] | None = None) -> float:
        return self._gauges.get(self._label_key(name, labels), 0.0)

    def get_latency_stats(self, name: str, labels: dict[str, str] | None = None) -> dict[str, float]:
        key = self._label_key(name, labels)
        values = self._latencies.get(key, [])
        if not values:
            return {"count": 0, "avg_ms": 0.0, "p50_ms": 0.0, "p99_ms": 0.0}
        sorted_vals = sorted(values)
        n = len(sorted_vals)
        return {
            "count": n,
            "avg_ms": sum(sorted_vals) / n,
            "p50_ms": sorted_vals[int(n * 0.5)],
            "p99_ms": sorted_vals[int(n * 0.99)],
            "max_ms": sorted_vals[-1],
            "min_ms": sorted_vals[0],
        }

    def get_snapshot(self) -> dict[str, Any]:
        if not self._enabled:
            return {"enabled": False}

        hist_snapshot = {}
        for key, values in self._histograms.items():
            if values:
                hist_snapshot[key] = {
                    "count": len(values),
                    "sum": sum(values),
                }

        return {
            "enabled": True,
            "counters": dict(self._counters),
            "gauges": dict(self._gauges),
            "histograms": hist_snapshot,
            "latencies": {
                key: self.get_latency_stats(key.split("[")[0] if "[" in key else key)
                for key in self._latencies
            },
        }

    def start_server(self) -> None:
        if not self._enabled:
            logger.info("Metrics disabled, not starting Prometheus server")
            return
        logger.info(
            "Prometheus metrics endpoint would be on port %d",
            self._prometheus_port,
        )

    def stop_server(self) -> None:
        pass


metrics = MetricsCollector()
