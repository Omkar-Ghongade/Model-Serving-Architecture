from __future__ import annotations

import asyncio
import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Generic, TypeVar

from core.batcher import BatchRequest
from core.gpu_manager import GPUManager
from core.model_cache import ModelCache

logger = logging.getLogger(__name__)

T = TypeVar("T")
R = TypeVar("R")


class InferenceEngine(ABC, Generic[T, R]):
    @abstractmethod
    async def load(self, model_name: str) -> Any:
        ...

    @abstractmethod
    async def infer(self, model: Any, inputs: list[T]) -> list[R]:
        ...

    @abstractmethod
    def estimate_model_size(self, model_name: str) -> int:
        ...

    @abstractmethod
    async def unload(self, model: Any) -> None:
        ...


@dataclass
class WorkerStats:
    total_inferences: int = 0
    total_batches: int = 0
    total_errors: int = 0
    avg_inference_time_ms: float = 0.0
    avg_batch_size: float = 0.0
    uptime_seconds: float = 0.0
    start_time: float = field(default_factory=time.time)


class InferenceWorker(Generic[T, R]):
    def __init__(
        self,
        model_name: str,
        engine: InferenceEngine[T, R],
        model_cache: ModelCache,
        gpu_manager: GPUManager,
        device_id: int = 0,
        use_fp16: bool = True,
        max_concurrent: int = 4,
    ) -> None:
        self.model_name = model_name
        self._engine = engine
        self._model_cache = model_cache
        self._gpu_manager = gpu_manager
        self._device_id = device_id
        self._use_fp16 = use_fp16
        self._max_concurrent = max_concurrent
        self._semaphore = asyncio.Semaphore(max_concurrent)
        self._model: Any = None
        self._stats = WorkerStats()

    @property
    def stats(self) -> WorkerStats:
        self._stats.uptime_seconds = time.time() - self._stats.start_time
        return self._stats

    async def ensure_model_loaded(self) -> bool:
        cached = self._model_cache.get(self.model_name)
        if cached is not None:
            self._model = cached
            return True

        try:
            alloc_size = self._engine.estimate_model_size(self.model_name)
            with self._gpu_manager.allocate_scope(
                size_bytes=alloc_size,
                model_name=self.model_name,
                device_id=self._device_id,
            ):
                model = await self._engine.load(self.model_name)
                success = self._model_cache.put(
                    key=self.model_name,
                    value=model,
                    size_bytes=alloc_size,
                )
                if success:
                    self._model = model
                    logger.info(
                        "Model %s loaded on device %d", self.model_name, self._device_id
                    )
                    return True
                return False
        except Exception as e:
            logger.error(
                "Failed to load model %s: %s", self.model_name, e, exc_info=True
            )
            return False

    async def process_batch(
        self, requests: list[BatchRequest[T]]
    ) -> list[R | None]:
        if not await self.ensure_model_loaded():
            return [None] * len(requests)

        async with self._semaphore:
            batch_start = time.time()
            self._stats.total_batches += 1

            try:
                inputs = [r.payload for r in requests]
                results = await self._engine.infer(self._model, inputs)
                elapsed_ms = (time.time() - batch_start) * 1000
                n = len(requests)

                self._stats.total_inferences += n
                self._stats.avg_inference_time_ms = (
                    self._stats.avg_inference_time_ms * (self._stats.total_batches - 1) + elapsed_ms
                ) / self._stats.total_batches
                self._stats.avg_batch_size = (
                    self._stats.avg_batch_size * (self._stats.total_batches - 1) + n
                ) / self._stats.total_batches

                logger.debug(
                    "Batch of %d: %.2fms (avg %.2fms/req)",
                    n,
                    elapsed_ms,
                    elapsed_ms / n if n else 0,
                )
                return results
            except Exception as e:
                self._stats.total_errors += 1
                logger.error(
                    "Batch processing failed for %s: %s",
                    self.model_name,
                    e,
                    exc_info=True,
                )
                return [None] * len(requests)

    async def warmup(self) -> bool:
        if not await self.ensure_model_loaded():
            return False

        dummy_inputs = [{"text": "warmup"}] * 2
        try:
            await self._engine.infer(self._model, dummy_inputs)
            logger.info("Model %s warmed up successfully", self.model_name)
            return True
        except Exception as e:
            logger.warning("Model %s warmup failed: %s", self.model_name, e)
            return False

    async def unload(self) -> None:
        if self._model is not None:
            try:
                await self._engine.unload(self._model)
            except Exception as e:
                logger.warning("Error unloading model %s: %s", self.model_name, e)
            self._model_cache.remove(self.model_name)
            self._model = None
            logger.info("Model %s unloaded", self.model_name)
