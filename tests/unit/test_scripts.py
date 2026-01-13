"""测试工具脚本的存在与基本内容。"""

from pathlib import Path


def test_run_tests_script_exists() -> None:
    """确保测试脚本已固化并包含关键命令。"""
    script_path = Path("scripts/run_tests.sh")
    assert script_path.exists()
    content = script_path.read_text(encoding="utf-8")
    assert "UV_NATIVE_TLS=1" in content
    assert "source .env" in content
    assert "uv run --extra dev pytest -m \"not e2e\"" in content
    assert "uv run --extra dev pytest -m \"e2e\"" in content
