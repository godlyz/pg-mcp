"""真实外部服务的端到端样例测试。

需要配置真实数据库与 LLM 兼容接口，默认不会在缺少环境变量时运行。
"""

from __future__ import annotations

import os

import pytest

from pg_mcp.server import lifespan, mcp, query

pytestmark = [pytest.mark.e2e]

REQUIRED_ENV = [
    "DATABASE_HOST",
    "DATABASE_NAME",
    "DATABASE_USER",
    "DATABASE_PASSWORD",
    "LLM_API_KEY",
]
OPTIONAL_ENV = [
    "DATABASE_PORT",
    "LLM_MODEL",
    "LLM_BASE_URL",
]


@pytest.fixture(autouse=True)
def e2e_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """准备真实服务所需的环境变量。"""
    missing: list[str] = []
    for name in REQUIRED_ENV:
        if os.getenv(name) is None and os.getenv(f"E2E_{name}") is None:
            missing.append(name)

    if missing:
        pytest.skip(f"缺少真实服务环境变量：{', '.join(missing)}")

    for name in REQUIRED_ENV + OPTIONAL_ENV:
        if os.getenv(name) is not None:
            continue
        fallback = os.getenv(f"E2E_{name}")
        if fallback is not None:
            monkeypatch.setenv(name, fallback)

    monkeypatch.setenv("OBSERVABILITY_METRICS_ENABLED", "false")


@pytest.mark.asyncio
async def test_real_sql_generation() -> None:
    """验证真实 LLM 的 SQL 生成链路。"""
    async with lifespan(mcp):
        result = await query(
            question="SELECT 1 AS value",
            return_type="sql",
        )

        assert result.get("success") is True
        assert "generated_sql" in result
        assert isinstance(result["generated_sql"], str)
        assert result["generated_sql"].strip()


@pytest.mark.asyncio
async def test_real_query_execution() -> None:
    """验证真实数据库执行链路。"""
    async with lifespan(mcp):
        result = await query(
            question="SELECT 1 AS value",
            return_type="result",
        )

        assert result.get("success") is True
        assert "data" in result
        if result["data"] is not None:
            assert "rows" in result["data"]
