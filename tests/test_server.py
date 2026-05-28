from __future__ import annotations

import pytest
from httpx import ASGITransport, AsyncClient

from core.config import AppConfig
from serving.server import ServingApp


@pytest.fixture
def config() -> AppConfig:
    return AppConfig()


@pytest.fixture
async def client(config: AppConfig):
    server = ServingApp(config)
    transport = ASGITransport(app=server.app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac


class TestServer:
    async def test_health_check(self, client: AsyncClient) -> None:
        resp = await client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "healthy"

    async def test_list_models(self, client: AsyncClient) -> None:
        resp = await client.get("/models")
        assert resp.status_code == 200
        assert isinstance(resp.json(), list)

    async def test_predict_unregistered_model(self, client: AsyncClient) -> None:
        resp = await client.post(
            "/predict",
            json={
                "model_name": "nonexistent",
                "inputs": {"text": "hello"},
            },
        )
        assert resp.status_code == 400
        data = resp.json()
        assert "detail" in data

    async def test_system_stats(self, client: AsyncClient) -> None:
        resp = await client.get("/stats")
        assert resp.status_code == 200
        data = resp.json()
        assert "uptime_seconds" in data
        assert "cache_stats" in data
        assert "gpu_stats" in data
