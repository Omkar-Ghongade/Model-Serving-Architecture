from __future__ import annotations

import logging
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from core.config import AppConfig
from core.gpu_manager import GPUManager
from core.model_cache import EvictionPolicy, ModelCache
from core.scheduler import InferenceScheduler
from metrics.prometheus import metrics
from serving.middleware import MetricsMiddleware, RequestLoggingMiddleware
from serving.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    ModelInfo,
    PredictRequest,
    PredictResponse,
    SystemStats,
)

logger = logging.getLogger(__name__)


class ServingApp:
    def __init__(self, config: AppConfig) -> None:
        self._config = config
        self._start_time = time.time()
        self._request_counter = 0
        self._app: FastAPI | None = None

        self._gpu_manager = GPUManager(
            device_ids=config.gpu.device_ids,
            memory_fraction=config.gpu.memory_fraction,
            streams_per_device=config.gpu.cuda_streams_per_device,
            memory_pool_size=config.gpu.memory_pool_size,
        )

        policy_map = {
            "lru": EvictionPolicy.LRU,
            "lfu": EvictionPolicy.LFU,
            "fifo": EvictionPolicy.FIFO,
        }
        self._model_cache = ModelCache(
            max_memory_mb=config.model_cache.max_memory_mb,
            eviction_margin_mb=config.model_cache.eviction_margin_mb,
            policy=policy_map.get(config.model_cache.strategy, EvictionPolicy.LRU),
        )

        self._scheduler = InferenceScheduler(
            model_cache=self._model_cache,
            gpu_manager=self._gpu_manager,
        )

        if config.metrics.enabled:
            self._metrics = metrics
            self._metrics.start_server()

    def _build_app(self) -> FastAPI:
        @asynccontextmanager
        async def lifespan(app: FastAPI) -> AsyncIterator[None]:
            await self._scheduler.start()
            logger.info(
                "Server started on %s:%d",
                self._config.server.host,
                self._config.server.port,
            )
            yield
            await self._scheduler.stop()
            self._metrics.stop_server()

        app = FastAPI(
            title="Model Serving Architecture",
            version="1.0.0",
            description="High-performance model serving with dynamic batching, GPU management, and LRU caching",
            lifespan=lifespan,
        )

        app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_methods=["*"],
            allow_headers=["*"],
        )
        app.add_middleware(MetricsMiddleware)
        app.add_middleware(RequestLoggingMiddleware)

        self._register_routes(app)
        return app

    def _register_routes(self, app: FastAPI) -> None:
        @app.get("/health", tags=["System"])
        async def health_check():
            return {"status": "healthy", "timestamp": time.time()}

        @app.get("/stats", response_model=SystemStats, tags=["System"])
        async def system_stats():
            uptime = time.time() - self._start_time
            cache_stats = self._model_cache.stats
            gpu_stats = self._gpu_manager.get_summary()

            return SystemStats(
                uptime_seconds=round(uptime, 2),
                total_requests=self._request_counter,
                active_models=len([
                    ep for ep in self._scheduler.endpoints.values() if ep.loaded
                ]),
                cache_stats=cache_stats,
                gpu_stats=gpu_stats,
                metrics=(
                    self._metrics.get_snapshot() if self._config.metrics.enabled else {}
                ),
                batcher_stats=self._scheduler.stats.get("batchers", {}),
            )

        @app.get("/models", response_model=list[ModelInfo], tags=["Models"])
        async def list_models():
            return [
                ModelInfo(
                    model_name=name,
                    version=ep.version,
                    loaded=ep.loaded,
                    model_size_mb=ep.model_size_mb,
                )
                for name, ep in self._scheduler.endpoints.items()
            ]

        @app.post(
            "/predict",
            response_model=PredictResponse,
            tags=["Inference"],
        )
        async def predict(request: PredictRequest):
            self._request_counter += 1
            request_id = request.request_id or str(uuid.uuid4())
            start = time.time()

            try:
                result = await self._scheduler.predict(
                    model_name=request.model_name,
                    payload=request.inputs,
                    request_id=request_id,
                    priority=request.priority,
                    timeout_ms=request.timeout_ms,
                )
            except ValueError as e:
                raise HTTPException(status_code=400, detail=str(e))
            except RuntimeError as e:
                raise HTTPException(status_code=503, detail=str(e))

            if result is None:
                raise HTTPException(
                    status_code=503,
                    detail="Request dropped or timed out",
                )

            elapsed_ms = (time.time() - start) * 1000

            if self._config.metrics.enabled:
                self._metrics.record_latency(
                    "prediction_latency_ms",
                    elapsed_ms,
                    labels={"model": request.model_name},
                )
                self._metrics.increment(
                    "predictions_total",
                    labels={"model": request.model_name},
                )

            logger.info(
                "Prediction %s for model %s: %.2fms",
                request_id,
                request.model_name,
                elapsed_ms,
            )

            return PredictResponse(
                request_id=request_id,
                model_name=request.model_name,
                outputs=result,
                latency_ms=round(elapsed_ms, 2),
            )

        @app.post(
            "/predict/batch",
            response_model=BatchPredictResponse,
            tags=["Inference"],
        )
        async def predict_batch(request: BatchPredictRequest):
            self._request_counter += 1
            request_id = str(uuid.uuid4())
            start = time.time()

            outputs = []
            latencies = []

            for i, inputs in enumerate(request.inputs):
                req_start = time.time()
                try:
                    result = await self._scheduler.predict(
                        model_name=request.model_name,
                        payload=inputs,
                        request_id=f"{request_id}-{i}",
                        priority=request.priority,
                        timeout_ms=request.timeout_ms,
                    )
                except ValueError as e:
                    raise HTTPException(status_code=400, detail=str(e))
                except RuntimeError as e:
                    raise HTTPException(status_code=503, detail=str(e))

                elapsed = (time.time() - req_start) * 1000
                outputs.append(result)
                latencies.append(round(elapsed, 2))

            total_ms = (time.time() - start) * 1000
            logger.info(
                "Batch predict %s for model %s: %d inputs in %.2fms",
                request_id,
                request.model_name,
                len(request.inputs),
                total_ms,
            )

            return BatchPredictResponse(
                request_id=request_id,
                model_name=request.model_name,
                outputs=outputs,
                latencies_ms=latencies,
                batch_size=len(request.inputs),
            )

    @property
    def app(self) -> FastAPI:
        if self._app is None:
            self._app = self._build_app()
        return self._app

    async def serve(self) -> None:
        import uvicorn

        config = self._config.server
        uvicorn.run(
            self.app,
            host=config.host,
            port=config.port,
            workers=config.workers,
            timeout_keep_alive=config.request_timeout,
        )
