#!/usr/bin/env bash
set -euo pipefail

# 统一测试入口：解决 uv 访问 PyPI 的 TLS 兼容问题
export UV_NATIVE_TLS=1

# 先跑非 E2E，用于保证单元与集成测试不受 .env 影响
uv run --extra dev pytest -m "not e2e" "$@"

# 如果存在 .env，加载后再跑 E2E
if [ -f .env ]; then
  set -a
  source .env
  set +a
  uv run --extra dev pytest -m "e2e" "$@"
fi
