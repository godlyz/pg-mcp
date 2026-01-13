"""PostgreSQL MCP 服务器入口。

该脚本调用包内 CLI 入口，和 `python -m pg_mcp` 保持一致。
"""

from pg_mcp.__main__ import main


if __name__ == "__main__":
    main()
