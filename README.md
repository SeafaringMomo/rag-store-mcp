# kb-mcp — 外部知识库检索 MCP 服务

把已有的 Milvus（向量）、Neo4j（图）与 OpenGauss（LightRAG KV）三份只读数据，
按 `外部知识库检索MCP接口规范.md`（schema_version 1.4）暴露成 13 个 MCP 工具。

- 查询向量由**调用方**生成（`bge-m3` / 1024 维 / COSINE）；本服务不做 embedding。
- 设计、数据源映射、转换规则、风险见 [`docs/MCP服务搭建方案.md`](docs/MCP服务搭建方案.md)。

## 环境

```bash
uv venv --python 3.12                          # CPython 3.12.3
uv pip install -e '.[test]' --python .venv/bin/python
cp .env.example .env                           # 填后端地址与凭据
```

## 使用

```bash
.venv/bin/kb-mcp check                     # 预检：集合、维度、度量、标签、relation_type 覆盖率
.venv/bin/kb-mcp serve                     # Streamable HTTP，默认 127.0.0.1:8770/mcp
.venv/bin/kb-mcp serve --transport stdio   # 本地 MCP 客户端
.venv/bin/kb-mcp serve --port 9000 --skip-preflight
```

客户端连 `http://<host>:8770/mcp`。非回环地址需把 Host 加进 `KB_ALLOWED_HOSTS`，
否则 SDK 的 DNS-rebinding 防护会回 421。

## 测试

```bash
.venv/bin/python -m pytest tests -q              # 113 passed, 1 skipped（约 1.5 s）
KB_IT=1 .venv/bin/python -m pytest tests/test_integration_live.py -q   # 连真实后端
```

## 两项交付前置

1. **Neo4j 标签走配置**：`KB_NEO4J_LABEL` 显式指定；留空则自动发现节点数最多的标签
   并在日志打印全部候选。当前数据在 `lightrag` 下，不是默认的 `base`。
2. **`relation_type` 靠重跑 loader 修复**：当前 Milvus 关系集合没有该列、Neo4j
   292 条边 `relation_type` 全为空。服务已能降级运行（`UNKNOWN` 哨兵 +
   `kb_get_edges` 对唯一对解析），但两个接口的规范化返回要等重跑后验收：

```bash
.venv/bin/python scripts/verify_relation_type.py
# 退出码 0=可交付  1=数据项未通过  2=连不上后端
```
