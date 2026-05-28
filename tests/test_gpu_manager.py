from __future__ import annotations

import pytest

from core.gpu_manager import GPUManager, GPUNotAvailableError, MemoryUnit


class TestMemoryUnit:
    def test_parse_bytes(self) -> None:
        assert MemoryUnit.parse("1B") == 1
        assert MemoryUnit.parse("1024B") == 1024

    def test_parse_kb(self) -> None:
        assert MemoryUnit.parse("1KB") == 1000
        assert MemoryUnit.parse("2.5KB") == 2500

    def test_parse_mb(self) -> None:
        assert MemoryUnit.parse("1MB") == 10**6
        assert MemoryUnit.parse("500MB") == 500 * 10**6

    def test_parse_gb(self) -> None:
        assert MemoryUnit.parse("1GB") == 10**9
        assert MemoryUnit.parse("8GB") == 8 * 10**9

    def test_parse_invalid(self) -> None:
        with pytest.raises(ValueError):
            MemoryUnit.parse("invalid")
        with pytest.raises(ValueError):
            MemoryUnit.parse("10XB")

    def test_format(self) -> None:
        assert MemoryUnit.format(1) == "1.00B"
        assert MemoryUnit.format(1500) == "1.50KB"
        assert MemoryUnit.format(2 * 10**6) == "2.00MB"
        assert MemoryUnit.format(4 * 10**9) == "4.00GB"


class TestGPUManager:
    def test_init(self) -> None:
        mgr = GPUManager([0, 1], memory_fraction=0.8, memory_pool_size="8GB")
        assert 0 in mgr.devices
        assert 1 in mgr.devices
        assert mgr.devices[0].total_memory == 8 * 10**9
        assert mgr.devices[0].free_memory == int(8 * 10**9 * 0.8)

    def test_allocate_and_free(self) -> None:
        mgr = GPUManager([0], memory_pool_size="1GB")
        alloc = mgr.allocate(100 * 10**6, "test-model", device_id=0)
        assert alloc.handle == 0
        assert alloc.size_bytes == 100 * 10**6
        assert alloc.model_name == "test-model"

        device = mgr.get_device(0)
        assert device.used_memory == 100 * 10**6
        assert device.free_memory == int(1 * 10**9 * 0.9) - 100 * 10**6

        mgr.free(alloc.handle)
        device = mgr.get_device(0)
        assert device.used_memory == 0
        assert device.free_memory == int(1 * 10**9 * 0.9)

    def test_double_free(self) -> None:
        mgr = GPUManager([0], memory_pool_size="1GB")
        alloc = mgr.allocate(10 * 10**6, "test-model")
        mgr.free(alloc.handle)
        mgr.free(alloc.handle)

    def test_allocate_insufficient_memory(self) -> None:
        mgr = GPUManager([0], memory_pool_size="100MB", memory_fraction=1.0)
        mgr.allocate(60 * 10**6, "model-a")
        with pytest.raises(MemoryError):
            mgr.allocate(60 * 10**6, "model-b")

    def test_allocate_invalid_device(self) -> None:
        mgr = GPUManager([0], memory_pool_size="1GB")
        with pytest.raises(GPUNotAvailableError):
            mgr.allocate(10 * 10**6, "test-model", device_id=99)

    def test_allocate_scope(self) -> None:
        mgr = GPUManager([0], memory_pool_size="1GB")
        with mgr.allocate_scope(50 * 10**6, "test-model", device_id=0) as alloc:
            assert alloc.size_bytes == 50 * 10**6
            device = mgr.get_device(0)
            assert device.used_memory == 50 * 10**6

        device = mgr.get_device(0)
        assert device.used_memory == 0

    def test_get_device_stats(self) -> None:
        mgr = GPUManager([0], memory_pool_size="1GB", memory_fraction=1.0)
        stats = mgr.get_device_stats(0)
        assert stats["device_id"] == 0
        assert stats["state"] == "AVAILABLE"
        assert stats["memory_utilization"] == 0.0

    def test_multiple_allocations(self) -> None:
        mgr = GPUManager([0], memory_pool_size="1GB", memory_fraction=1.0)
        a1 = mgr.allocate(100 * 10**6, "model-a")
        a2 = mgr.allocate(200 * 10**6, "model-b")
        assert mgr.total_allocated == 300 * 10**6

        mgr.free(a1.handle)
        assert mgr.total_allocated == 200 * 10**6

        mgr.free(a2.handle)
        assert mgr.total_allocated == 0
