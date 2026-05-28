from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Any

from core.batcher import DynamicBatcher
from core.gpu_manager import GPUManager
from core.model_cache import ModelCache

logger = logging.getLogger(__name__)


@dataclass
class ModelEndpoint:
    model_name: str
    version: str = "1"
    max_batch_size: int = 32
    max_batch_timeout_ms: float = 20.0
    queue_size: int = 1000
    priority_levels: int = 3
    use_fp16: bool = True
    loaded: bool = False
    model_size_mb: float = 0.0


InferenceResult = Any


class InferenceScheduler:
    def __init__(
        self,
        model_cache: ModelCache,
        gpu_manager: GPUManager,
        max_concurrent_batches: int = 4,
    ) -> None:
        self._model_cache = model_cache
        self._gpu_manager = gpu_manager
        self._max_concurrent_batches = max_concurrent_batches
        self._batchers: dict[str, DynamicBatcher] = {}
        self._endpoints: dict[str, ModelEndpoint] = {}
        self._semaphore: asyncio.Semaphore | None = None
        self._running = False

    @property
    def endpoints(self) -> dict[str, ModelEndpoint]:
        return dict(self._endpoints)

    @property
    def stats(self) -> dict[str, Any]:
        return {
            "endpoints": list(self._endpoints.keys()),
            "active_batchers": len(self._batchers),
            "batchers": {
                name: batcher.stats for name, batcher in self._batchers.items()
            },
        }

    async def register_model(
        self,
        model_name: str,
        max_batch_size: int = 32,
        max_batch_timeout_ms: float = 20.0,
        queue_size: int = 1000,
        priority_levels: int = 3,
        model_size_mb: float = 0.0,
    ) -> None:
        if model_name in self._endpoints:
            logger.warning("Model %s already registered, skipping", model_name)
            return

        endpoint = ModelEndpoint(
            model_name=model_name,
            max_batch_size=max_batch_size,
            max_batch_timeout_ms=max_batch_timeout_ms,
            queue_size=queue_size,
            priority_levels=priority_levels,
            model_size_mb=model_size_mb,
        )
        self._endpoints[model_name] = endpoint
        logger.info("Registered model endpoint: %s", model_name)

    async def load_model(
        self, model_name: str, loader: callable
    ) -> bool:
        endpoint = self._endpoints.get(model_name)
        if not endpoint:
            logger.error("Model %s not registered", model_name)
            return False

        try:
            model = loader()
            size_bytes = int(endpoint.model_size_mb * 1024 * 1024)

            success = self._model_cache.put(
                key=model_name,
                value=model,
                size_bytes=size_bytes,
            )
            if success:
                endpoint.loaded = True
                logger.info("Model %s loaded into cache", model_name)
            return success
        except Exception as e:
            logger.error("Failed to load model %s: %s", model_name, e)
            return False

    async def unload_model(self, model_name: str) -> bool:
        if model_name in self._batchers:
            await self._batchers[model_name].stop()
            del self._batchers[model_name]

        removed = self._model_cache.remove(model_name)
        if model_name in self._endpoints:
            self._endpoints[model_name].loaded = False
        return removed

    async def _inference_handler(
        self, model_name: str, batch: list
    ) -> list[InferenceResult]:
        endpoint = self._endpoints.get(model_name)
        if not endpoint or not endpoint.loaded:
            return [None] * len(batch)

        model = self._model_cache.get(model_name)
        if model is None:
            logger.error("Model %s not in cache", model_name)
            return [None] * len(batch)

        async with self._semaphore if self._semaphore else _nullcontext():
            results = []
            for request in batch:
                try:
                    result = await self._infer_one(model, request, endpoint)
                    results.append(result)
                except Exception as e:
                    logger.error(
                        "Inference error for %s (req=%s): %s",
                        model_name,
                        request.request_id,
                        e,
                    )
                    results.append(None)
            return results

    async def _infer_one(
        self, model: Any, request: Any, endpoint: ModelEndpoint
    ) -> InferenceResult:
        return {"prediction": "mock", "model": endpoint.model_name}

    async def predict(
        self,
        model_name: str,
        payload: Any,
        request_id: str = "",
        priority: int = 0,
        timeout_ms: float = 5000.0,
    ) -> InferenceResult | None:
        endpoint = self._endpoints.get(model_name)
        if not endpoint:
            raise ValueError(f"Model {model_name} not registered")

        if model_name not in self._batchers:
            logger.error("Batcher not started for model %s", model_name)
            raise RuntimeError(f"Batcher not started for model {model_name}")

        batcher = self._batchers[model_name]
        from core.batcher import BatchRequest

        request = BatchRequest(
            request_id=request_id or f"{model_name}-{time.time_ns()}",
            payload=payload,
            priority=priority,
            model_name=model_name,
            timeout_ms=timeout_ms,
        )

        future = await batcher.enqueue(request)
        if future is None:
            return None

        try:
            result = await asyncio.wait_for(future, timeout=timeout_ms / 1000)
            return result
        except TimeoutError:
            logger.warning("Request %s timed out after %.0fms", request.request_id, timeout_ms)
            return None

    async def start(self) -> None:
        self._semaphore = asyncio.Semaphore(self._max_concurrent_batches)
        self._running = True

        for model_name, endpoint in self._endpoints.items():
            batcher = DynamicBatcher(
                model_name=model_name,
                processor=lambda batch, mn=model_name: self._inference_handler(mn, batch),
                max_batch_size=endpoint.max_batch_size,
                max_batch_timeout_ms=endpoint.max_batch_timeout_ms,
                queue_maxsize=endpoint.queue_size,
                priority_levels=endpoint.priority_levels,
            )
            self._batchers[model_name] = batcher
            await batcher.start()

        logger.info(
            "InferenceScheduler started with %d models", len(self._endpoints)
        )

    async def stop(self) -> None:
        for name, batcher in self._batchers.items():
            await batcher.stop()
        self._batchers.clear()
        self._running = False
        logger.info("InferenceScheduler stopped")

    async def __aenter__(self) -> InferenceScheduler:
        await self.start()
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self.stop()


class _nullcontext:
    async def __aenter__(self) -> None:
        pass

    async def __aexit__(self, *args: Any) -> None:
        pass
