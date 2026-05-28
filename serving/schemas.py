from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    model_name: str = Field(..., description="Name of the model to use")
    inputs: Any = Field(..., description="Input data for inference")
    priority: int = Field(default=0, ge=0, le=2, description="Request priority (0=low, 2=high)")
    timeout_ms: float = Field(default=5000.0, ge=100, le=60000, description="Request timeout in ms")
    request_id: str | None = Field(default=None, description="Optional request ID")


class PredictResponse(BaseModel):
    request_id: str
    model_name: str
    outputs: Any
    latency_ms: float
    batch_size: int = 1


class BatchPredictRequest(BaseModel):
    model_name: str = Field(..., description="Name of the model to use")
    inputs: list[Any] = Field(..., description="List of input data for batched inference")
    priority: int = Field(default=0, ge=0, le=2)
    timeout_ms: float = Field(default=10000.0, ge=100, le=120000)


class BatchPredictResponse(BaseModel):
    request_id: str
    model_name: str
    outputs: list[Any]
    latencies_ms: list[float]
    batch_size: int


class ModelInfo(BaseModel):
    model_name: str
    version: str = "1"
    loaded: bool = False
    model_size_mb: float = 0.0


class SystemStats(BaseModel):
    uptime_seconds: float
    total_requests: int = 0
    active_models: int = 0
    cache_stats: dict[str, Any] = {}
    gpu_stats: dict[str, Any] = {}
    metrics: dict[str, Any] = {}
    batcher_stats: dict[str, Any] = {}


class ErrorResponse(BaseModel):
    error: str
    detail: str | None = None
    request_id: str | None = None
