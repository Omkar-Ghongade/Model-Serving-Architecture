from __future__ import annotations

import tempfile
from pathlib import Path

import yaml

from core.config import AppConfig


class TestAppConfig:
    def test_default_config(self) -> None:
        config = AppConfig()
        assert config.server.host == "0.0.0.0"
        assert config.server.port == 8000
        assert config.gpu.device_ids == [0]
        assert config.model_cache.strategy == "lru"
        assert config.batching.strategy == "dynamic"

    def test_from_yaml(self) -> None:
        raw = {
            "server": {"port": 9000, "workers": 8},
            "gpu": {"device_ids": [0, 1], "use_fp16": False},
            "model_cache": {"max_memory_mb": 4096},
        }
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            yaml.dump(raw, f)
            path = f.name

        try:
            config = AppConfig.from_yaml(path)
            assert config.server.port == 9000
            assert config.server.workers == 8
            assert config.gpu.device_ids == [0, 1]
            assert config.gpu.use_fp16 is False
            assert config.model_cache.max_memory_mb == 4096
            assert config.batching.max_batch_size == 64
        finally:
            Path(path).unlink()

    def test_from_yaml_missing_file(self) -> None:
        config = AppConfig.from_yaml("/nonexistent/config.yaml")
        assert config.server.port == 8000

    def test_from_yaml_empty(self) -> None:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write("")
            path = f.name

        try:
            config = AppConfig.from_yaml(path)
            assert config.server.port == 8000
        finally:
            Path(path).unlink()
