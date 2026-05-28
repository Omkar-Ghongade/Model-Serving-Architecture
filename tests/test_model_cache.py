from __future__ import annotations

import pytest

from core.model_cache import EvictionPolicy, ModelCache


class TestModelCache:
    def test_put_and_get(self) -> None:
        cache = ModelCache(max_memory_mb=100)
        assert cache.put("model-a", {"weights": "a"}, size_bytes=10 * 10**6)
        assert cache.get("model-a") == {"weights": "a"}
        assert cache.contains("model-a")

    def test_get_miss(self) -> None:
        cache = ModelCache(max_memory_mb=100)
        assert cache.get("nonexistent") is None
        assert cache.stats["misses"] == 1

    def test_cache_exceeded(self) -> None:
        cache = ModelCache(max_memory_mb=1)
        result = cache.put("big-model", {"data": "x" * 10**6}, size_bytes=2 * 10**6)
        assert not result

    def test_lru_eviction(self) -> None:
        cache = ModelCache(max_memory_mb=10, eviction_margin_mb=1)
        # Fill cache with 3MB models (total 9MB, max 10MB)
        cache.put("a", {"data": "a"}, size_bytes=3 * 10**6)
        cache.put("b", {"data": "b"}, size_bytes=3 * 10**6)
        cache.put("c", {"data": "c"}, size_bytes=3 * 10**6)
        # Access 'a' and 'b' to make them recently used
        cache.get("a")
        cache.get("b")
        # Adding 'd' (3MB) should evict 'c' (LRU)
        cache.put("d", {"data": "d"}, size_bytes=3 * 10**6)

        assert not cache.contains("c")
        assert cache.contains("a")
        assert cache.contains("b")
        assert cache.contains("d")
        assert cache.stats["evictions"] >= 1

    def test_lfu_eviction(self) -> None:
        cache = ModelCache(
            max_memory_mb=10,
            eviction_margin_mb=1,
            policy=EvictionPolicy.LFU,
        )
        cache.put("a", {"data": "a"}, size_bytes=3 * 10**6)
        cache.put("b", {"data": "b"}, size_bytes=3 * 10**6)
        cache.put("c", {"data": "c"}, size_bytes=3 * 10**6)
        # Access 'a' and 'b' multiple times
        cache.get("a")
        cache.get("a")
        cache.get("b")
        # Adding 'd' should evict 'c' (least frequently used)
        cache.put("d", {"data": "d"}, size_bytes=3 * 10**6)

        assert not cache.contains("c")

    def test_fifo_eviction(self) -> None:
        cache = ModelCache(
            max_memory_mb=10,
            eviction_margin_mb=1,
            policy=EvictionPolicy.FIFO,
        )
        cache.put("a", {"data": "a"}, size_bytes=4 * 10**6)
        cache.put("b", {"data": "b"}, size_bytes=4 * 10**6)
        cache.put("c", {"data": "c"}, size_bytes=4 * 10**6)

        assert not cache.contains("a")
        # 'b' and 'c' remain as 'a' was evicted first (FIFO)
        assert cache.contains("b")
        assert cache.contains("c")

    def test_remove(self) -> None:
        cache = ModelCache(max_memory_mb=100)
        cache.put("model-a", {"weights": "a"}, size_bytes=10 * 10**6)
        assert cache.remove("model-a")
        assert not cache.contains("model-a")
        assert not cache.remove("nonexistent")

    def test_clear(self) -> None:
        cache = ModelCache(max_memory_mb=100)
        cache.put("a", {}, 10 * 10**6)
        cache.put("b", {}, 10 * 10**6)
        cache.clear()
        assert cache.stats["size"] == 0
        assert cache.get_memory_usage() == 0

    def test_replace_existing(self) -> None:
        cache = ModelCache(max_memory_mb=100)
        cache.put("model-a", v1 := {"version": 1}, size_bytes=10 * 10**6)
        cache.put("model-a", v2 := {"version": 2}, size_bytes=20 * 10**6)
        assert cache.get("model-a") == v2
        # Memory should reflect new size, not old + new
        assert cache.get_memory_usage() == 20 * 10**6

    def test_stats(self) -> None:
        cache = ModelCache(max_memory_mb=100)
        cache.put("a", {}, 10 * 10**6)
        cache.get("a")
        cache.get("a")
        cache.get("b")

        stats = cache.stats
        assert stats["hits"] == 2
        assert stats["misses"] == 1
        assert stats["size"] == 1
        assert stats["hit_rate_pct"] == pytest.approx(66.67, abs=0.1)
