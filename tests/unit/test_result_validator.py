"""Unit tests for ResultValidator lifecycle behavior."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import SecretStr

from pg_mcp.config.settings import LLMConfig, ValidationConfig
from pg_mcp.services.result_validator import ResultValidator


class TestResultValidatorLifecycle:
    """Test ResultValidator lifecycle behavior."""

    @pytest.mark.asyncio
    async def test_close_calls_client(self) -> None:
        """Test that close calls the underlying client close method."""
        llm_config = LLMConfig(api_key=SecretStr("test-key-12345"))
        validation_config = ValidationConfig()
        client = MagicMock()
        client.is_closed = MagicMock(return_value=False)
        client.close = AsyncMock()
        with patch("pg_mcp.services.result_validator.AsyncOpenAI", return_value=client):
            validator = ResultValidator(llm_config, validation_config)
            await validator.close()

        client.close.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_close_skips_when_client_closed(self) -> None:
        """Test that close is skipped when client is already closed."""
        llm_config = LLMConfig(api_key=SecretStr("test-key-12345"))
        validation_config = ValidationConfig()
        client = MagicMock()
        client.is_closed = MagicMock(return_value=True)
        client.close = AsyncMock()
        with patch("pg_mcp.services.result_validator.AsyncOpenAI", return_value=client):
            validator = ResultValidator(llm_config, validation_config)
            await validator.close()

        client.close.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_close_ignores_errors(self) -> None:
        """Test that close does not raise if client close fails."""
        llm_config = LLMConfig(api_key=SecretStr("test-key-12345"))
        validation_config = ValidationConfig()
        client = MagicMock()
        client.is_closed = MagicMock(return_value=False)
        client.close = AsyncMock(side_effect=RuntimeError("close failed"))
        with patch("pg_mcp.services.result_validator.AsyncOpenAI", return_value=client):
            validator = ResultValidator(llm_config, validation_config)
            await validator.close()

        client.close.assert_awaited_once()
