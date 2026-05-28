from __future__ import annotations

import asyncio
import logging
import sys

from core.config import AppConfig
from serving.server import ServingApp


def setup_logging(config: AppConfig) -> None:
    logging.basicConfig(
        level=getattr(logging, config.logging.level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stdout,
    )


async def main() -> None:
    config = AppConfig.from_env()
    setup_logging(config)
    logger = logging.getLogger(__name__)

    logger.info(
        "Starting Model Serving Architecture (config=%s)",
        "config.yaml",
    )

    server = ServingApp(config)
    await server.serve()


if __name__ == "__main__":
    asyncio.run(main())
