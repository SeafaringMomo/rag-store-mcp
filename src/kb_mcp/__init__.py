"""kb-mcp：只读知识库检索 MCP 服务。

对外的唯一契约是 `外部知识库检索MCP接口规范.md`（schema_version 1.4）里的
13 个工具；本包不写任何后端，也不做 embedding（查询向量由调用方生成）。
"""

__version__ = "0.1.0"
