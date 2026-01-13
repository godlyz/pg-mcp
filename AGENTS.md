# Repository Guidelines

## 项目结构与模块组织
代码位于 `src/pg_mcp/`，入口为 `main.py`。核心模块包括 `services/`（SQL 生成与编排）、`db/`（连接池与元数据）、`cache/`（Schema 缓存）、`resilience/`（熔断与限流）、`observability/`（日志与指标）、`prompts/`（LLM 提示词）、`models/` 与 `config/`。测试在 `tests/`，按 `unit/`、`integration/`、`e2e/` 分类；测试数据在 `fixtures/`。

## 构建、测试与本地开发
依赖管理使用 uv（推荐）：
`uv sync` 安装基础依赖，`uv sync --all-extras` 安装开发工具。运行服务：`uv run python main.py`（需先配置 `.env`）。常用质量检查：`uv run ruff check .`、`uv run ruff format .`、`uv run mypy src`。测试：`uv run pytest`；覆盖率：`uv run pytest --cov=src --cov-fail-under=80`。

## 编码风格与命名规范
遵循 Python 3.14 语法与类型注解，静态检查使用 `mypy`（严格模式）。格式化与 lint 使用 `ruff`，行宽 100。命名约定：模块/函数/变量 `snake_case`，类 `PascalCase`，常量 `UPPER_CASE`。新增注释保持简洁、中文说明。

## 测试指南
测试框架为 `pytest` + `pytest-asyncio`。测试文件命名 `test_*.py`，按 `tests/unit/`、`tests/integration/`、`tests/e2e/` 放置；集成测试带 `integration` 标记，需数据库与 API Key。

## 提交与 Pull Request 规范
当前目录不包含 `.git`，无法总结历史提交风格。建议使用 Conventional Commits（如 `feat(db): add schema cache`），保持动词开头与范围清晰。PR 需包含：变更说明、关键命令的测试结果、相关 Issue 链接；若涉及配置或环境变量，请同步更新 `.env.example` 与文档说明。

## 配置与安全提示
敏感信息仅放在 `.env`，不要提交密钥。生产环境建议只读数据库用户，并按需收敛 `SECURITY_*` 与 `RESILIENCE_*` 配置。
