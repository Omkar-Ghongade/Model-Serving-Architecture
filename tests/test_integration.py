from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

import pytest

from core.config import AppConfig
from core.gpu_manager import GPUManager
from core.model_cache import ModelCache
from core.scheduler import InferenceScheduler


@pytest.fixture
def event_loop():
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


@pytest.fixture
async def scheduler() -> AsyncIterator[InferenceScheduler]:
    config = AppConfig()
    gpu = GPUManager(
        device_ids=config.gpu.device_ids,
        memory_fraction=1.0,
        memory_pool_size="1GB",
    )
    cache = ModelCache(max_memory_mb=100)

    sched = InferenceScheduler(model_cache=cache, gpu_manager=gpu)
    await sched.register_model(
        model_name="test-model",
        max_batch_size=8,
        max_batch_timeout_ms=50,
        queue_size=100,
        model_size_mb=10,
    )
    await sched.load_model("test-model", lambda: {"weights": "mock"})
    await sched.start()
    yield sched
    await sched.stop()


class TestIntegration:
    async def test_register_and_predict(self, scheduler: InferenceScheduler) -> None:
        result = await scheduler.predict(
            model_name="test-model",
            payload={"text": "hello"},
            request_id="test-1",
        )
        assert result is not None

    async def test_multiple_requests(self, scheduler: InferenceScheduler) -> None:
        tasks = []
        for i in range(5):
            tasks.append(
                scheduler.predict(
                    model_name="test-model",
                    payload={"text": f"req-{i}"},
                    request_id=f"multi-{i}",
                )
            )
        results = await asyncio.gather(*tasks)
        assert all(r is not None for r in results)

    async def test_unregistered_model(self, scheduler: InferenceScheduler) -> None:
        with pytest.raises(ValueError, match="not registered"):
            await scheduler.predict(
                model_name="nonexistent",
                payload={"text": "x"},
            )

    async def test_scheduler_stats(self, scheduler: InferenceScheduler) -> None:
        stats = scheduler.stats
        assert "test-model" in stats["endpoints"]
        assert "batchers" in stats
