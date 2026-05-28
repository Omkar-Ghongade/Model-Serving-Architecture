from __future__ import annotations

import logging
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from enum import Enum, auto
from threading import RLock
from typing import Any, Generic, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")


class EvictionPolicy(Enum):
    LRU = auto()
    LFU = auto()
    FIFO = auto()


@dataclass
class CacheEntry(Generic[T]):
    key: str
    value: T
    size_bytes: int
    access_count: int = 0
    created_at: float = field(default_factory=time.time)
    last_accessed: float = field(default_factory=time.time)

    def access(self) -> None:
        self.access_count += 1
        self.last_accessed = time.time()


CacheStats = dict[str, Any]


class ModelCache(Generic[T]):
    def __init__(
        self,
        max_memory_mb: int = 7168,
        eviction_margin_mb: int = 512,
        policy: EvictionPolicy = EvictionPolicy.LRU,
        warmup_fn: callable | None = None,
    ) -> None:
        self._max_memory = max_memory_mb * 1024 * 1024
        self._eviction_margin = eviction_margin_mb * 1024 * 1024
        self._policy = policy
        self._warmup_fn = warmup_fn
        self._lock = RLock()
        self._entries: dict[str, CacheEntry[T]] = {}
        self._lru_order: OrderedDict[str, None] = OrderedDict()
        self._current_memory: int = 0
        self._hits: int = 0
        self._misses: int = 0
        self._evictions: int = 0
        self._loads_in_progress: int = 0
        self._max_concurrent_loads: int = 2

    @property
    def stats(self) -> CacheStats:
        with self._lock:
            total_accesses = self._hits + self._misses
            hit_rate = (self._hits / total_accesses * 100) if total_accesses > 0 else 0.0
            return {
                "size": len(self._entries),
                "current_memory_mb": round(self._current_memory / (1024 * 1024), 2),
                "max_memory_mb": round(self._max_memory / (1024 * 1024), 2),
                "memory_utilization_pct": round(
                    (self._current_memory / self._max_memory * 100), 1
                )
                if self._max_memory > 0
                else 0.0,
                "hits": self._hits,
                "misses": self._misses,
                "evictions": self._evictions,
                "hit_rate_pct": round(hit_rate, 2),
                "policy": self._policy.name,
                "loads_in_progress": self._loads_in_progress,
            }

    def _select_eviction_candidates(self, needed_bytes: int) -> list[str]:
        if self._policy == EvictionPolicy.LRU:
            candidates = list(self._lru_order.keys())
        elif self._policy == EvictionPolicy.LFU:
            candidates = sorted(
                self._entries.keys(),
                key=lambda k: self._entries[k].access_count,
            )
        elif self._policy == EvictionPolicy.FIFO:
            candidates = sorted(
                self._entries.keys(),
                key=lambda k: self._entries[k].created_at,
            )
        else:
            candidates = list(self._lru_order.keys())

        result: list[str] = []
        freed = 0
        for key in candidates:
            if freed >= needed_bytes + self._eviction_margin:
                break
            freed += self._entries[key].size_bytes
            result.append(key)
        return result

    def _evict(self, needed_bytes: int) -> int:
        freed = 0
        candidates = self._select_eviction_candidates(needed_bytes)
        for key in candidates:
            if key not in self._entries:
                continue
            entry = self._entries.pop(key)
            self._lru_order.pop(key, None)
            self._current_memory -= entry.size_bytes
            freed += entry.size_bytes
            self._evictions += 1
            logger.debug(
                "Evicted %s (size=%s) to free memory",
                key,
                entry.size_bytes / (1024 * 1024),
            )
        return freed

    def get(self, key: str) -> T | None:
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None:
                entry.access()
                self._lru_order.move_to_end(key)
                self._hits += 1
                return entry.value
            self._misses += 1
            return None

    def put(
        self,
        key: str,
        value: T,
        size_bytes: int,
        loader: callable | None = None,
    ) -> bool:
        with self._lock:
            if key in self._entries:
                old_entry = self._entries[key]
                self._current_memory -= old_entry.size_bytes
                self._lru_order.pop(key, None)
                del self._entries[key]

            if size_bytes > self._max_memory:
                logger.error(
                    "Model %s size (%s) exceeds max cache size (%s)",
                    key,
                    size_bytes / (1024 * 1024),
                    self._max_memory / (1024 * 1024),
                )
                return False

            needed = self._current_memory + size_bytes - self._max_memory
            if needed > 0:
                freed = self._evict(needed)
                if freed < needed:
                    logger.warning(
                        "Cache full: need %s MB more, only freed %s MB",
                        needed / (1024 * 1024),
                        freed / (1024 * 1024),
                    )
                    return False

            entry = CacheEntry(
                key=key,
                value=value,
                size_bytes=size_bytes,
            )
            self._entries[key] = entry
            self._lru_order[key] = None
            self._current_memory += size_bytes

            if self._warmup_fn and loader:
                try:
                    self._loads_in_progress += 1
                    loader()
                finally:
                    self._loads_in_progress -= 1

            logger.debug(
                "Cached model %s (size=%s MB, cache_usage=%s%%)",
                key,
                round(size_bytes / (1024 * 1024), 2),
                round(self._current_memory / self._max_memory * 100, 1),
            )
            return True

    def remove(self, key: str) -> bool:
        with self._lock:
            entry = self._entries.pop(key, None)
            if entry is None:
                return False
            self._lru_order.pop(key, None)
            self._current_memory -= entry.size_bytes
            logger.debug("Removed %s from cache (freed %s MB)", key, entry.size_bytes / (1024 * 1024))
            return True

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._lru_order.clear()
            self._current_memory = 0
            self._hits = 0
            self._misses = 0
            self._evictions = 0
            logger.info("Cache cleared")

    def contains(self, key: str) -> bool:
        with self._lock:
            return key in self._entries

    def get_memory_usage(self) -> int:
        with self._lock:
            return self._current_memory
