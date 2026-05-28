from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass(frozen=True)
class ServerConfig:
    host: str = "0.0.0.0"
    port: int = 8000
    workers: int = 4
    max_connections: int = 100
    request_timeout: int = 30
    shutdown_timeout: int = 10


@dataclass(frozen=True)
class ModelDefaultsConfig:
    max_batch_size: int = 32
    max_batch_timeout_ms: int = 20
    queue_size: int = 1000
    priority_levels: int = 3


@dataclass(frozen=True)
class ModelsConfig:
    preload: list[str] = field(default_factory=list)
    default: ModelDefaultsConfig = field(default_factory=ModelDefaultsConfig)


@dataclass(frozen=True)
class GPUConfig:
    device_ids: list[int] = field(default_factory=lambda: [0])
    memory_fraction: float = 0.9
    memory_pool_size: str = "10GB"
    allow_growth: bool = True
    use_fp16: bool = True
    cuda_streams_per_device: int = 4


@dataclass(frozen=True)
class ModelCacheConfig:
    strategy: str = "lru"
    max_memory_mb: int = 7168
    eviction_margin_mb: int = 512
    warmup_on_load: bool = True
    max_concurrent_loads: int = 2


@dataclass(frozen=True)
class BatchingConfig:
    strategy: str = "dynamic"
    max_batch_size: int = 64
    max_batch_timeout_ms: int = 20
    queue_wait_timeout_ms: int = 5000
    padding: str = "max"
    pad_token_id: int = 0


@dataclass(frozen=True)
class LoggingConfig:
    level: str = "INFO"
    format: str = "json"
    output: str = "stdout"


@dataclass(frozen=True)
class MetricsConfig:
    enabled: bool = True
    prometheus_port: int = 9090
    collect_memory_stats: bool = True
    collect_gpu_stats: bool = True


@dataclass(frozen=True)
class AppConfig:
    server: ServerConfig = field(default_factory=ServerConfig)
    models: ModelsConfig = field(default_factory=ModelsConfig)
    gpu: GPUConfig = field(default_factory=GPUConfig)
    model_cache: ModelCacheConfig = field(default_factory=ModelCacheConfig)
    batching: BatchingConfig = field(default_factory=BatchingConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    metrics: MetricsConfig = field(default_factory=MetricsConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> AppConfig:
        path = Path(path)
        if not path.exists():
            return cls()

        with open(path) as f:
            raw = yaml.safe_load(f) or {}

        server = ServerConfig(**raw.get("server", {}))
        models_raw = raw.get("models", {})
        models = ModelsConfig(
            preload=models_raw.get("preload", []),
            default=ModelDefaultsConfig(**models_raw.get("default", {})),
        )
        gpu = GPUConfig(**raw.get("gpu", {}))
        cache = ModelCacheConfig(**raw.get("model_cache", {}))
        batching = BatchingConfig(**raw.get("batching", {}))
        logging = LoggingConfig(**raw.get("logging", {}))
        metrics = MetricsConfig(**raw.get("metrics", {}))

        return cls(
            server=server,
            models=models,
            gpu=gpu,
            model_cache=cache,
            batching=batching,
            logging=logging,
            metrics=metrics,
        )

    @classmethod
    def from_env(cls) -> AppConfig:
        env_path = os.environ.get("SERVE_CONFIG_PATH", "config.yaml")
        return cls.from_yaml(env_path)
