from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Generic, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")
R = TypeVar("R")


class BatchStrategy(Enum):
    DYNAMIC = auto()
    FIXED = auto()
    CONTINUOUS = auto()


@dataclass
class BatchRequest(Generic[T]):
    request_id: str
    payload: T
    priority: int = 0
    arrival_time: float = field(default_factory=time.time)
    model_name: str = ""
    timeout_ms: float = 5000.0

    @property
    def timed_out(self) -> bool:
        elapsed = (time.time() - self.arrival_time) * 1000
        return elapsed >= self.timeout_ms


@dataclass
class Batch(Generic[T]):
    requests: list[BatchRequest[T]]
    model_name: str
    batch_id: str
    created_at: float = field(default_factory=time.time)
    size: int = 0

    def __post_init__(self) -> None:
        self.size = len(self.requests)


BatchProcessor = Callable[[list[BatchRequest[T]]], Awaitable[list[R]]]


class DynamicBatcher(Generic[T, R]):
    def __init__(
        self,
        model_name: str,
        processor: BatchProcessor[T, R],
        max_batch_size: int = 32,
        max_batch_timeout_ms: float = 20.0,
        queue_maxsize: int = 1000,
        priority_levels: int = 3,
    ) -> None:
        self.model_name = model_name
        self._processor = processor
        self._max_batch_size = max_batch_size
        self._max_batch_timeout = max_batch_timeout_ms / 1000.0
        self._queue_maxsize = queue_maxsize
        self._priority_levels = priority_levels

        self._queues: list[asyncio.Queue[BatchRequest[T]]] = [
            asyncio.Queue(maxsize=queue_maxsize) for _ in range(priority_levels)
        ]
        self._pending_batches: dict[str, asyncio.Future] = {}
        self._results: dict[str, R] = {}
        self._lock = asyncio.Lock()
        self._running = False
        self._task: asyncio.Task | None = None
        self._total_batches = 0
        self._total_requests = 0
        self._dropped_requests = 0
        self._avg_batch_size = 0.0

    @property
    def stats(self) -> dict[str, Any]:
        queue_sizes = [q.qsize() for q in self._queues]
        return {
            "model": self.model_name,
            "total_batches": self._total_batches,
            "total_requests": self._total_requests,
            "avg_batch_size": round(self._avg_batch_size, 2),
            "dropped_requests": self._dropped_requests,
            "queue_sizes": queue_sizes,
            "max_batch_size": self._max_batch_size,
            "max_batch_timeout_ms": self._max_batch_timeout * 1000,
        }

    async def enqueue(self, request: BatchRequest[T]) -> asyncio.Future | None:
        priority = max(0, min(request.priority, self._priority_levels - 1))
        try:
            await asyncio.wait_for(
                self._queues[priority].put(request),
                timeout=request.timeout_ms / 1000,
            )
            self._total_requests += 1
        except TimeoutError:
            self._dropped_requests += 1
            logger.warning(
                "Request %s dropped: queue full (priority=%d)", request.request_id, priority
            )
            return None

        future: asyncio.Future = asyncio.get_event_loop().create_future()
        async with self._lock:
            self._pending_batches[request.request_id] = future
        return future

    def _drain_queue(
        self,
        queue: asyncio.Queue[BatchRequest[T]],
        max_items: int,
    ) -> list[BatchRequest[T]]:
        items: list[BatchRequest[T]] = []
        while not queue.empty() and len(items) < max_items:
            try:
                items.append(queue.get_nowait())
            except asyncio.QueueEmpty:
                break
        return items

    async def _process_batch(self) -> None:
        batch: list[BatchRequest[T]] = []
        batch_size = 0

        for priority in reversed(range(self._priority_levels)):
            queue = self._queues[priority]
            remaining = self._max_batch_size - batch_size
            if remaining <= 0:
                break
            items = self._drain_queue(queue, remaining)
            batch.extend(items)
            batch_size += len(items)

        if not batch:
            await asyncio.sleep(self._max_batch_timeout / 10)
            return

        batch_id = f"{self.model_name}-batch-{self._total_batches}"
        self._total_batches += 1

        batch_start = time.time()
        try:
            results = await self._processor(batch)
        except Exception as e:
            logger.error("Batch %s processing failed: %s", batch_id, e)
            results = [None] * len(batch)

        elapsed_ms = (time.time() - batch_start) * 1000

        self._avg_batch_size = (
            self._avg_batch_size * (self._total_batches - 1) + len(batch)
        ) / self._total_batches

        async with self._lock:
            for req, result in zip(batch, results):
                future = self._pending_batches.pop(req.request_id, None)
                if future is not None and not future.done():
                    future.set_result(result)

        logger.debug(
            "Processed batch %s: %d requests in %.2fms",
            batch_id,
            len(batch),
            elapsed_ms,
        )

    async def _batch_loop(self) -> None:
        while self._running:
            try:
                await self._process_batch()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("Batch loop error: %s", e, exc_info=True)

    async def start(self) -> None:
        self._running = True
        self._task = asyncio.create_task(self._batch_loop())
        logger.info("Batcher started for model %s", self.model_name)

    async def stop(self) -> None:
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass

        async with self._lock:
            cancelled = 0
            for future in self._pending_batches.values():
                if not future.done():
                    future.cancel()
                    cancelled += 1
            self._pending_batches.clear()

        logger.info(
            "Batcher stopped for model %s, cancelled %d pending requests",
            self.model_name,
            cancelled,
        )

    async def __aenter__(self) -> DynamicBatcher[T, R]:
        await self.start()
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self.stop()
