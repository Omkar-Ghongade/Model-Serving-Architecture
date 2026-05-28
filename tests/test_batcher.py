from __future__ import annotations

import asyncio

import pytest

from core.batcher import BatchRequest, DynamicBatcher


@pytest.fixture
def event_loop():
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


class TestDynamicBatcher:
    async def test_single_request(self) -> None:
        async def processor(batch: list[BatchRequest]) -> list[str]:
            await asyncio.sleep(0.01)
            return [f"result-{r.payload}" for r in batch]

        batcher = DynamicBatcher("test-model", processor, max_batch_size=32, max_batch_timeout_ms=50)
        async with batcher:
            future = await batcher.enqueue(BatchRequest(
                request_id="1", payload="hello", priority=0
            ))
            assert future is not None
            result = await asyncio.wait_for(future, timeout=1.0)
            assert result == "result-hello"

    async def test_batching_multiple_requests(self) -> None:
        results: list[int] = []

        async def processor(batch: list[BatchRequest]) -> list[str]:
            results.append(len(batch))
            return [f"result-{r.payload}" for r in batch]

        batcher = DynamicBatcher("test-model", processor, max_batch_size=10, max_batch_timeout_ms=100)
        async with batcher:
            futures = []
            for i in range(5):
                future = await batcher.enqueue(BatchRequest(
                    request_id=str(i), payload=i, priority=0
                ))
                if future:
                    futures.append(future)

            await asyncio.sleep(0.2)
            for f in futures:
                await asyncio.wait_for(f, timeout=1.0)

            assert len(results) >= 1

    async def test_queue_full_drop(self) -> None:
        async def processor(batch: list[BatchRequest]) -> list[str]:
            await asyncio.sleep(2.0)
            return [f"result-{r.payload}" for r in batch]

        batcher = DynamicBatcher(
            "test-model", processor,
            max_batch_size=32, max_batch_timeout_ms=1000, queue_maxsize=2,
        )
        async with batcher:
            futures = []
            for i in range(5):
                future = await batcher.enqueue(BatchRequest(
                    request_id=str(i), payload=i, priority=0, timeout_ms=200,
                ))
                if future:
                    futures.append(future)

            await asyncio.sleep(0.5)
            assert batcher.stats["dropped_requests"] > 0

    async def test_priority_ordering(self) -> None:
        processed_order: list[int] = []

        async def processor(batch: list[BatchRequest]) -> list[str]:
            for r in batch:
                processed_order.append(r.priority)
            await asyncio.sleep(0.02)
            return ["ok" for _ in batch]

        batcher = DynamicBatcher(
            "test-model", processor,
            max_batch_size=10, max_batch_timeout_ms=50, priority_levels=3,
        )
        async with batcher:
            futures = []
            for priority in [0, 2, 1, 2, 0]:
                future = await batcher.enqueue(BatchRequest(
                    request_id=str(id({})), payload="x", priority=priority,
                ))
                if future:
                    futures.append(future)

            await asyncio.sleep(0.2)
            for f in futures:
                try:
                    await asyncio.wait_for(f, timeout=1.0)
                except Exception:
                    pass

    async def test_stop_cancels_pending(self) -> None:
        async def slow_processor(batch: list[BatchRequest]) -> list[str]:
            await asyncio.sleep(10)
            return ["ok" for _ in batch]

        batcher = DynamicBatcher("test-model", slow_processor, max_batch_size=1, max_batch_timeout_ms=100)
        await batcher.start()
        future = await batcher.enqueue(BatchRequest(
            request_id="1", payload="x", priority=0,
        ))
        assert future is not None
        await batcher.stop()
        assert future.done() or future.cancelled()
