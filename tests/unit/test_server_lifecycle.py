"""Unit tests for server lifecycle cleanup behavior."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from pg_mcp import server


@pytest.mark.asyncio
async def test_lifespan_closes_orchestrator() -> None:
    """Test that server lifespan closes the orchestrator on shutdown."""
    db_config = MagicMock()
    db_config.name = "test_db"
    db_config.min_pool_size = 1
    db_config.max_pool_size = 1

    settings = MagicMock()
    settings.environment = "test"
    settings.observability.log_level = "INFO"
    settings.observability.log_format = "text"
    settings.observability.metrics_enabled = False
    settings.observability.metrics_port = 9100
    settings.databases = [db_config]
    settings.cache.enabled = False
    settings.llm = MagicMock()
    settings.security = MagicMock()
    settings.validation = MagicMock()
    settings.resilience.query_concurrency_limit = 1
    settings.resilience.llm_concurrency_limit = 1

    schema_cache = MagicMock()
    schema_cache.load = AsyncMock(return_value=MagicMock(tables={"t": MagicMock()}))
    schema_cache.stop_auto_refresh = AsyncMock()

    orchestrator = MagicMock()
    orchestrator.close = AsyncMock()

    with (
        patch("pg_mcp.server.Settings", return_value=settings),
        patch("pg_mcp.server.create_pools", new=AsyncMock(return_value={"test_db": MagicMock()})),
        patch("pg_mcp.server.close_pools", new=AsyncMock()),
        patch("pg_mcp.server.SchemaCache", return_value=schema_cache),
        patch("pg_mcp.server.MetricsCollector", return_value=MagicMock()),
        patch("pg_mcp.server.SQLGenerator", return_value=MagicMock()),
        patch("pg_mcp.server.SQLValidator", return_value=MagicMock()),
        patch("pg_mcp.server.SQLExecutor", return_value=MagicMock()),
        patch("pg_mcp.server.ResultValidator", return_value=MagicMock()),
        patch("pg_mcp.server.QueryOrchestrator", return_value=orchestrator),
    ):
        async with server.lifespan(MagicMock()):
            pass

    orchestrator.close.assert_awaited_once()
