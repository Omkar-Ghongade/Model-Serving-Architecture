from __future__ import annotations

import logging

from core.worker import InferenceEngine

logger = logging.getLogger(__name__)

ModelFactory = callable


class ModelRegistry:
    def __init__(self) -> None:
        self._engines: dict[str, InferenceEngine] = {}
        self._factories: dict[str, ModelFactory] = {}
        self._metadata: dict[str, dict] = {}

    def register(
        self,
        model_name: str,
        engine: InferenceEngine,
        factory: ModelFactory | None = None,
        metadata: dict | None = None,
    ) -> None:
        self._engines[model_name] = engine
        if factory:
            self._factories[model_name] = factory
        self._metadata[model_name] = metadata or {}
        logger.info("Registered model: %s", model_name)

    def get_engine(self, model_name: str) -> InferenceEngine | None:
        return self._engines.get(model_name)

    def get_factory(self, model_name: str) -> ModelFactory | None:
        return self._factories.get(model_name)

    def get_metadata(self, model_name: str) -> dict:
        return self._metadata.get(model_name, {})

    def list_models(self) -> list[str]:
        return list(self._engines.keys())

    def unregister(self, model_name: str) -> None:
        self._engines.pop(model_name, None)
        self._factories.pop(model_name, None)
        self._metadata.pop(model_name, None)
        logger.info("Unregistered model: %s", model_name)

    def contains(self, model_name: str) -> bool:
        return model_name in self._engines


registry = ModelRegistry()
