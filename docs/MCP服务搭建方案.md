# 外部知识库检索 MCP 服务搭建方案

- 版本：v0.1（设计稿）
- 依据：`外部知识库检索MCP接口规范.md`（schema_version 1.4）、`数据库表结构说明.md`
- 语言/运行时：Python 3.12（`.venv` 已按 `uv venv --python 3.12` 建好，实测 CPython 3.12.3）

---

## 1. 目标与范围

实现接口规范中的 **13 个只读 MCP 工具**，把已有的 Milvus（向量）、Neo4j（图）、
OpenGauss（LightRAG KV 表）三份数据拼成规范要求的对外视图：调用方自己生成
`bge-m3` / 1024 维查询向量，本服务只做检索、按 ID 回取、图扩展和健康检查。

**做**：13 个工具的 MCP 服务端（Streamable HTTP 为主，stdio 可选）、统一响应信封、
错误码、超时与并发、配置、契约测试。

**不做**：embedding（向量由调用方生成）、写接口、重排、鉴权体系（以内网/网关隔离
为前提，见 §9）、OpenGauss 写入。

**实现状态**：M1–M3 已完成并在真实环境跑通，M4 的代码已完成、合规性等 §8.1 重跑
loader。代码在 `src/kb_mcp/`，测试 113 个（其中 11 个集成用例默认跳过），
`kb-mcp check` 与 `kb-mcp serve` 均可用。

---

## 2. 现状核实（已联网验证，非推测）

> 以下为对当前部署的 Milvus / Neo4j 实测结果，直接决定实现细节。验证脚本均为只读。

### 2.1 Milvus

| 项 | 实测 |
|---|---|
| 地址 | `10.63.59.6:19530` |
| 数据库 | 配置名 `apptest-database` 会被 Milvus 拒绝；实际库为 `apptest_database`（连字符必须归一为下划线） |
| 集合 | `lightrag_chunks_bge_m3_1024d`（19 行）、`lightrag_entities_bge_m3_1024d`（268）、`lightrag_relationships_bge_m3_1024d`（292），均 `Loaded` |
| 向量 | FLOAT_VECTOR(1024)，索引 AUTOINDEX / COSINE；chunks 另有 `full_doc_id` 标量索引，实体/关系集合只有向量索引 |
| chunks 字段 | `id, vector, created_at(int64 秒), full_doc_id, content, file_path, title, url, page, metadata`；`title/url/page/metadata` 当前**全为 null** |
| entities 字段 | `id(ent-<hash>), vector, created_at, entity_name, content, source_id(<SEP> 分隔), file_path` |
| relationships 字段 | `id(rel-<hash>), vector, created_at, src_id, tgt_id, content, source_id, file_path` —— **没有 relation_type/keywords/description/weight 列**（`enable_dynamic_field=true`，但这些动态字段在 292 行里全为空） |
| 关系 `content` 结构 | `"{keywords}\t{src}\n{tgt}\n{description}"`，头部只有 2 段（292/292），**relation_type 不在 content 里**；`keywords` 与 Neo4j 边 `keywords` 292/292 完全一致 |
| 检索延迟 | search(top_k=20) p50 ≈ 2 ms；1000 个 ID 的 `id in [...]` ≈ 3.5 ms（表达式 45 KB 可接受） |
| 过滤 | `full_doc_id == "..."`、`file_path == "..."`、`file_path like "e2e%"`、`created_at > ...` 均可用；**未知字段的过滤条件不报错，静默返回 0 条**（校验必须自己做） |
| 一致性 | 新建连接默认 `Bounded`；写后读会不可见，检索需显式 `consistency_level="Strong"`（本服务只读，仍建议保持 Strong 以免与“刚入库”联调时出现假阴性） |

### 2.2 Neo4j

| 项 | 实测 |
|---|---|
| 地址/库 | `bolt://10.63.59.6:7687`，database `neo4j` |
| 节点标签 | 当前数据在 `lightrag` 标签下（268 节点，`entity_id` 唯一，RANGE 索引 + fulltext 索引均 ONLINE）；另有一个残留 `base` 标签（2 节点 / 1 边），**标签必须可配置，不能硬编码 `base`** |
| 节点属性 | `entity_id, entity_type, description, source_id(<SEP>), file_path, created_at, truncate`；`entity_type`/`source_id` 无空值 |
| 边 | 293 条 `:DIRECTED`；属性 `keywords, description, weight, source_id, file_path, created_at, truncate`；**`relation_type` 属性存在数为 0** |
| 引用完整性 | 实体的 344 个 `source_id` 引用、关系的 313 个，全部能在 Milvus chunks 中找到，0 悬空 |
| 实体一致性 | Milvus `entity_name`（268 个，无重名）与 Neo4j `entity_id` 完全一致（268/268） |
| 延迟 | 1000 个 ID 批量取节点 ≈ 24 ms；1000 节点关联边（584 条）≈ 33 ms；单点邻接 ≈ 30 ms |
| 超时 | 驱动支持 `Query(query, timeout=秒)`，可做单查询硬超时 |

### 2.3 OpenGauss（LightRAG KV）
- 5432 端口可连通，但凭据未确认，**可用性待现场确认**；本机 PostgreSQL 中不存在
  `lightrag_*` 表。
- 表名在 SQL 中必须用小写（DDL 未加引号，PG/OpenGauss 会折叠为
  `lightrag_doc_full` / `lightrag_doc_chunks`），规范里的大写名只是逻辑名。
- 主键是 `(workspace, id)`，一次查询必须带 `workspace`，否则跨工作区串数据。

### 2.4 关键数据缺口（影响合规性，P0）

规范 4.7 要求 `kb_search_relationships` 的 `hits[].metadata` 必含
`src_id / tgt_id / relation_type`，4.11 要求 `kb_get_edges` 以
`(src_id, tgt_id, relation_type)` 为键；而当前数据：

1. Milvus `relationships` 集合没有 `relation_type`；
2. Neo4j 边也没有 `relation_type` 属性（0 条）。

即 **`relation_type` 在当前三份存储中不存在**（导入链路落库时丢了这一字段）。
因此须先修复数据，否则这两个接口无法按规范返回。方案见 §8。

---

## 3. 总体架构

### 3.1 组件

```
调用方（生成 bge-m3 向量）
        │  MCP JSON-RPC（Streamable HTTP /mcp，可选 stdio）
        ▼
┌──────────────────────────────────────────────┐
│ kb-mcp 服务                                  │
│  tools.py        13 个工具（参数校验→service）│
│  envelope.py     Envelope[T] / 错误码 / 超时   │
│  services/       chunks entities relations …  │
│  adapters/       milvus.py  neo4j.py  pg.py   │
└───────┬────────────────┬────────────────┬────┘
        ▼                ▼                ▼
     Milvus           Neo4j          OpenGauss(可选)
  三个向量集合       :DIRECTED 图      LIGHTRAG_DOC_*
```

分层规则：

- **tools 只做参数校验与信封包装**，不出现驱动 API；
- **services 负责业务组合与转换**（ID 映射、`<SEP>` 拆分、合并语义、去重）；
- **adapters 只封装一种后端**（连接池、语句、超时、异常归一），返回纯 dataclass/dict；
- 错误只有一种出口：`KbError(code, message, retryable, details)`，由工具装饰器转成错误信封。

### 3.2 并发模型

规范 2.5 要求“片段、实体、关系检索以及回取会被并行发起”，且单工具硬超时 10 s。

- `tools` 全部写成**同步函数**：MCP SDK 会用 `anyio.to_thread` 执行（已在 2.4.1 源码确认），
  互不阻塞；
- **无共享可变状态**：Streamable HTTP 用 `stateless_http=True`，不保存会话；
- Milvus：`MilvusClient` 不是文档化的线程安全对象，按线程用 `threading.local`
  缓存客户端，或每次调用新建（实测新建开销很小）；连接并发上限默认 16；
- Neo4j：单例 `Driver`（内部连接池，本身线程安全），每个查询独立 session；
- OpenGauss：`psycopg_pool.ConnectionPool(min_size=1, max_size=8)`；
- HTTP 层：`json_response=True`（纯请求/响应，不引入 SSE 会话），
  `max_request_body_size` 设为 2 MiB（向量请求约 20 KB，留足余量）。

---

## 4. 工具契约与数据源映射

### 4.1 总表

| # | 工具 | 数据源 | 关键转换 | 备注 |
|---|---|---|---|---|
| 1 | `kb_search_chunks` | Milvus chunks | `hits[].id = id`；`metadata.content/file_path` | `top_k` 1–100，默认 20；过滤键白名单 |
| 2 | `kb_get_chunks` | Milvus chunks（主）；OpenGauss 补 `chunk_order_index` | `full_doc_id→document_id`；`id` 末段解析顺序号 | 缺失 ID 省略 |
| 3 | `kb_get_documents` | OpenGauss `lightrag_doc_full`；无 PG 时由 Milvus chunks 反推 | `id→document_id`，`doc_name→file_path` | bool `source="opengauss"\|"milvus"` 放日志，不放响应 |
| 4 | `kb_health` | Milvus + Neo4j（+PG） | `latency_ms` 为自测耗时 | 核心不可用→`UNAVAILABLE`；PG 缺→`degraded` |
| 5 | `kb_search_entities` | Milvus entities | `entity_name→entity_id`（**不用 `ent-` 哈希**） | 同名去重保留最高分 |
| 6 | `kb_search_relationships` | Milvus relationships（+Neo4j 取 relation_type） | `id→relation_id`；`src_id/tgt_id/relation_type` 进 metadata | 依赖 §8 数据修复 |
| 7 | `kb_get_nodes` | Neo4j 节点 | `source_id→source_chunk_ids` | 缺失省略 |
| 8 | `kb_get_node_degrees` | Neo4j | `count(r)`（入+出，多重边计次） | 缺失返回 0 |
| 9 | `kb_get_node_edges` | Neo4j | 入+出边身份，按三元组去重，方向保持 | 缺失返回 `[]` |
| 10 | `kb_get_edges` | Neo4j 边 | 同键多边合并（§6.5） | 键名必须 `src_id/tgt_id` |
| 11 | `kb_get_edge_degrees` | Neo4j | `deg(src)+deg(tgt)` | 按请求顺序返回数组 |
| 12 | `kb_describe` | 配置 + 启动预检结果 | — | 报告 workspace/集合名 |
| 13 | `kb_get_chunk_vectors` | Milvus chunks.vector | 按 ID 返回已存向量 | 存在的 ID 必须全返回（4.14） |

所有工具声明 `annotations={"readOnlyHint": true, "idempotentHint": true}`。

### 4.2 数据流（典型一次问答）

```
                 ┌─ kb_search_chunks ─┐
调用方 ─并行─────┼─ kb_search_entities ┼→ kb_get_nodes / kb_get_node_edges
                 └─ kb_search_relationships ┘        │
                                                     ▼
                                  候选 chunk_ids（source_chunk_ids 并集）
                                                     │
                        kb_get_chunk_vectors（按查询向量算相似度挑前 N）
                                                     ▼
                                              kb_get_chunks（取完整正文）
```

本服务不实现“挑前 N”，只保证 4.14 的语义：**存在的 ID 全部返回向量**，缺一个调用方
就会退回按频次挑选。

### 4.3 各工具实现要点

**`kb_search_chunks`**

- 入参校验：`len(vector)==1024` 且全为有限浮点；`top_k` 1–100；`filters` 只接受
  `document_ids`、`file_path`、`file_path_prefix`、`created_after`、`created_before`，
  未知键 → `INVALID_ARGUMENT`（Milvus 对未知字段静默返回空，不能依赖后端报错）。
- 过滤编译：`document_ids` → `full_doc_id in [...]`；`file_path` 精确 →
  `file_path == "..."`（转义双引号）；前缀 → `file_path like "p%"`；时间 → `created_at > <epoch>`。
- 返回 `metric="COSINE"`、`dimension=1024`、`hits` 按 score 降序，`hits[].metadata`
  只放 `content`、`file_path`、可选 `created_at`（规范 4.2 要求，其余字段交 `kb_get_chunks`）。
- `query` 仅记审计日志，不参与 embedding。

**`kb_get_chunks`**

- 单次 ≤1000 ID；`id in [...]` 查询，返回
  `chunk_id/content/document_id/full_doc_id/file_path/created_at(ISO)`。
- `chunk_order_index`：优先 OpenGauss `lightrag_doc_chunks.chunk_order_index`；
  否则从 `id` 末尾 `-chunk-(\d+)` 解析（当前 19/19 全部可解析，`full_doc_id` 与
  `id` 去掉 `-chunk-NNN` 完全一致）。**不为取顺序号而额外连一次 PG 的阻塞路径**：
  PG 不可用时直接走解析。

**`kb_search_entities`**

- 返回 `hits[].id = entity_name`；`metadata` 只带可选 `created_at`。
- Milvus 中若出现同名多行（重导入导致），按 `entity_name` 去重保留最高分。

**`kb_search_relationships`**

- `hits[].id = relationships.id`（`rel-<hash>`，建库后稳定，可作 `relation_id`）。
- `metadata` 必须有 `src_id/tgt_id/relation_type`：
  - `src_id/tgt_id` 直接来自列；
  - `relation_type` 读取顺序：Neo4j 边属性 → 启动时构建的 `(src,tgt)→relation_type`
    缓存 → 缺失时按 §8 的降级策略（`UNKNOWN` + 健康状态 `degraded`）。
- 不在检索响应里重复 `description/weight/source_chunk_ids`（规范要求走 `kb_get_edges`）。

**`kb_get_nodes`**

- `UNWIND $ids` 一条查询批量取（实测 1000 ID 24 ms）；`source_id.split("<SEP>")` 去空值；
  `created_at` 秒 → ISO 8601（`+08:00`）。
- `description` 原样返回（其中可能含 `<SEP>` 拼接的多段描述，规范未禁止，保留原样）。

**`kb_get_node_degrees`**

- 一条 `UNWIND ... OPTIONAL MATCH (n)-[r]-() RETURN id, count(r)`；请求里不存在的
  节点返回 `0`（键必须与请求 `entity_id` 一致）。

**`kb_get_node_edges`**

- `MATCH (n:label {entity_id:$id})-[r:DIRECTED]-(m)`，用 `startNode(r)/endNode(r)`
  还原写入方向；按 `(src,tgt,relation_type)` 去重；缺失节点 → `[]`。

**`kb_get_edges`**

- 入参 `relations: [{src_id,tgt_id,relation_type}]`；三元组精确匹配。
- **同键多边合并**（规范 4.11）：`description` 用 `\n` 连接、`weight` 取最大、
  `source_chunk_ids` 去重、`file_path` 取第一条非空。
- 当前边无 `relation_type` 属性时，按 (src,tgt) 匹配后核对该键的唯一性；
  只匹配到一条且调用方给的 `relation_type` 与解析值一致则返回，否则省略（不猜）。

**`kb_get_edge_degrees`**

- 不是“两点之间的边数”，而是 `node_degree(src)+node_degree(tgt)`；返回数组与
  `pairs` 一一对应，按位置对齐，不用字符串拼键。

**`kb_get_chunk_vectors`**

- ≤1000 ID，分批（每批 256）`id in [...]` 取 `vector`；存在的 ID 全返回，
  键为 `chunk_id`。
- **响应体积控制**：1024 个 ID × 1024 维 ≈ 100 万个数，JSON 约 10 MB。向量
  按 6 位有效数字输出（相似度排序不受影响），并在 `kb_describe` 中标注版本；
  仍建议调用方把单次 ID 数控制在 ≤256（规范是“建议 ≤1000”，不是硬约束）。
- 若某向量长度 ≠1024（数据异常）→ 整体 `DIMENSION_MISMATCH`，不静默丢。

**`kb_health` / `kb_describe`**

- `health`：Milvus `describe_collection` + Neo4j `RETURN 1`（各带 2 s 超时），
  `latency_ms` 为两者之和；核心挂 → `UNAVAILABLE`；PG 挂或 `relation_type` 覆盖率
  不足 → `degraded`（`data` 保持返回，`details` 里给原因）。
- `describe`：`embedding_model=bge-m3`、`dimension=1024`、`metric=COSINE`、
  `index_updated_at=max(created_at)`、`supported_filters`，并追加
  `collections/neo4j_label/workspace`（规范允许附加字段，调用方忽略）。

---

## 5. 响应信封、错误码、超时

### 5.1 信封

每个工具返回 `Envelope[T]`（已用 mcp 2.4.1 实测：泛型模型能正确生成
`outputSchema`，并且 `structuredContent` 与 text 内容一致）：

```python
class ErrorBody(BaseModel):
    code: str; message: str; retryable: bool = False; details: dict = {}

class Envelope(BaseModel, Generic[T]):
    schema_version: str = "1.4"
    request_id: str = ""
    ok: bool = True
    data: T | None = None
    error: ErrorBody | None = None
```

**业务失败一律返回 `ok=false` 的信封，不抛异常**。MCP 的 JSON-RPC error 只用于协议层
（方法不存在、参数无法解析），因为规范把业务错误码定义在信封里；抛异常会让 SDK 回
`isError: true` 的文本结果，调用方拿到的是字符串而不是 `code`。

### 5.1.1 未声明参数必须显式拒绝（实现时发现）

SDK 生成的参数模型用 pydantic 默认的 `extra="ignore"`，所以
`{"top_k": 5, "topk": 50}` 会**静默丢弃 `topk` 并按默认值执行、返回成功**。这与过滤键
拼错返回 0 条是同一类失败：调用方的笔误得到看起来正常的答案。因此加了一层
`StrictArgumentsMiddleware`：`tools/call` 到达校验前比对参数名，出现未声明字段即回
JSON-RPC `-32602`，报文里列出该工具接受的参数。参数名清单 `TOOL_ARGUMENTS` 与
`inputSchema` 由一个测试断言保持一致。

### 5.2 错误码映射

| 场景 | code | retryable |
|---|---|---|
| 缺参数/类型错/`top_k` 越界/未知过滤键/向量含 NaN/Inf | `INVALID_ARGUMENT` | false |
| 向量长度 ≠ 1024 / 返回向量维度异常 | `DIMENSION_MISMATCH` | false |
| 集合不存在（配置错误）、按 ID 取文档的整表不可用 | `NOT_FOUND` | false |
| 单后端调用超过预算（Milvus 3 s / Neo4j 3 s / PG 3 s） | `TIMEOUT` | true |
| 连接失败、服务未启动 | `UNAVAILABLE` | true |
| 其他未分类 | `INTERNAL` | false |

（`kb_get_chunks/nodes/documents` 里“部分 ID 找不到”是**正常省略**，不算 `NOT_FOUND`。）

### 5.3 超时预算

调用方对单工具硬超时 10 s。本服务内部：单后端单查询 ≤3 s，整次工具 ≤6 s，
预留 4 s 给网络与序列化；`kb_get_chunk_vectors` 分批串行时按批累加，超过 6 s 即中止并
返回 `TIMEOUT`。

---

## 6. 转换规则（逐条对应规范）

1. **ID**：`chunk_id = Milvus id`；`document_id = full_doc_id`；`entity_id = entity_name`；
   `relation_id = relationships.id`；`document_id = lightrag_doc_full.id`。
2. **时间**：`created_at(int64 秒)` → ISO 8601 带 `+08:00`（可配时区，默认 `Asia/Shanghai`）；
   缺值省略字段，不返回空串。
3. **多值**：`source_id` 按字面量 `<SEP>` 拆分，去空、去重，保序。
4. **分数**：COSINE 的 `score` 直接用 Milvus `distance`（越大越近）；不返回 `distance`
   或返回 `1-score` 均可，规范只要求 `score` 降序（L2 才需要 `score=-distance`，本部署不用）。
5. **合并（`kb_get_edges`）**：见 §4.3。
6. **去重**：请求内重复 ID 服务端自行去重；返回顺序不保证与请求一致。
7. **`filters` 支持键**：`document_ids`、`file_path`、`file_path_prefix`、
   `created_after`、`created_before`，其余键直接 `INVALID_ARGUMENT`。
8. **`query` 字段**：只写日志（不落正文，只记长度与 tool/request_id/latency）。

---

## 7. 工程结构、依赖与配置

### 7.1 目录

```
rag-store-mcp/
  pyproject.toml                 # uv 管理，requires-python >=3.12，src 布局；发行名 kb-mcp
  .env.example                   # 全部 KB_* 配置项
  README.md                      # 上手三步 + 两项前置
  docs/MCP服务搭建方案.md          # 本文
  外部知识库检索MCP接口规范.md
  数据库表结构说明.md
  scripts/
    verify_relation_type.py      # 只读验收（§8.2），退出码 0/1/2
  src/kb_mcp/
    __init__.py
    config.py                    # pydantic-settings，全部 KB_* 环境变量
    envelope.py                  # Envelope / ErrorBody / KbError / kb_tool 装饰器
    models.py                    # Chunk/Document/Entity/Relation/SearchHit（规范 3.x）
    logging.py                   # JSON 行日志，request_id 贯穿
    adapters/
      milvus.py                  # 连接池、search/query、表达式编译、异常归一
      neo4j.py                   # 节点/边/度数/unwind 批查、relation_type 解析
      pg.py                      # OpenGauss（可选），lower/超时/workspace 过滤
    services/
      chunks.py entities.py relations.py documents.py health.py
    tools.py                     # 13 个工具（唯一注册处）
    server.py                    # MCPServer 组装、预检、transport 选择
    cli.py                       # kb-mcp serve --transport http|stdio
  tests/
    conftest.py
    fakes/                       # MilvusClient / Driver / Connection 测试替身
    test_envelope.py
    test_validation.py
    test_tools_contract.py       # 13 个工具的名字/入参 schema/信封
    test_transform.py            # <SEP>、时间、顺序号、合并、去重
    test_integration_live.py     # 标记 integration，默认 skip
```

### 7.2 依赖（已装入 `.venv`，版本为实测可用组合）

```
mcp 2.4.1          pymilvus 2.6.19     neo4j 6.4.1
psycopg 3.3.11     psycopg-pool        pydantic 2.14.4
pydantic-settings 2.16.4               python-dotenv 1.2.4
uvicorn 0.58.0     starlette 1.11.2
pytest 9.2.0       pytest-asyncio 1.5.0
```

`pyproject.toml` 用区间约束（`mcp>=2.4,<3` 等），`uv sync` 可复现。

### 7.3 配置项（`.env.example`）

| 变量 | 默认 | 说明 |
|---|---|---|
| `KB_MILVUS_URI` | — | `http://10.63.59.6:19530` |
| `KB_MILVUS_TOKEN` | 空 | `user:password` |
| `KB_MILVUS_DATABASE` | `apptest_database` | **自动把非字母数字转 `_`**，并在预检时校验库存在 |
| `KB_MILVUS_COLLECTION_PREFIX` | `lightrag` | 集合名 = `{prefix}_{chunks,entities,relationships}_{safe_model}_{dim}d` |
| `KB_MILVUS_MODEL_TAG` | `bge_m3` | 用于拼集合名 |
| `KB_NEO4J_URI/USER/PASSWORD/DATABASE` | — | |
| `KB_NEO4J_LABEL` | 空 | 显式标签，**优先于发现**；非空时不做标签发现 |
| `KB_NEO4J_LABEL_AUTO` | `true` | `KB_NEO4J_LABEL` 为空时自动发现：按节点数取最多的标签，日志打印全部候选及计数 |
| `KB_PG_DSN` | 空 | 留空则 `kb_get_documents` 走 Milvus 反推 |
| `KB_PG_WORKSPACE` | `default` | 查询 `lightrag_doc_*` 必带 |
| `KB_DIMENSION` | `1024` | |
| `KB_METRIC` | `COSINE` | |
| `KB_TIMEZONE` | `Asia/Shanghai` | |
| `KB_TOP_K_MAX` | `100` | 规范上限 |
| `KB_QUERY_TIMEOUT_S` | `3` | 单后端 |
| `KB_TOOL_TIMEOUT_S` | `6` | 单工具 |
| `KB_MAX_IDS` | `1000` | 单次 ID 数上限 |
| `KB_VECTOR_BATCH` | `256` | `kb_get_chunk_vectors` 分批 |
| `KB_STRICT_STARTUP` | `true` | 核心后端/集合缺失时拒绝启动 |
| `KB_HTTP_HOST/PORT` | `127.0.0.1:8770` | |
| `KB_ALLOWED_HOSTS` | 回环三项 | SDK 的 DNS-rebinding 白名单；绑定 LAN 或走反向代理时必须加上，否则一律 421 |
| `KB_TRANSPORT` | `streamable-http` | 可选 `stdio` |
| `KB_RELATION_TYPE_REQUIRED` | `false` | true 时缺 `relation_type` 直接 `UNAVAILABLE` |

---

## 8. 数据修复方案（`relation_type`，P0）

规范需要 `relation_type`，现库中没有。**已决定：重跑 loader 修复**，本服务不内置
回填、不改写数据。

### 8.1 重跑 loader

`relation_type` 属于边的 identity（`edge_identity = (source.entity_id,
target.entity_id, relation_type)`，见 bundle 的 `schema/neo4j_graph.json`），
写入端本应落库。重跑前需确认以下几点，否则重跑后仍是 0 覆盖率：

1. **目标 `relation_type` 列**：Milvus relationships 集合当前没有该列。重跑时若集合
   已存在，`add_collection_field` 加列时**旧行补 NULL，新行才有值**。建议
   `KB_LOAD_MODE=replace`（先删集合再建），或重跑到同一集合后再核覆盖率。
2. **Neo4j 边属性**：`MERGE (s)-[r:DIRECTED {relation_type: $t}]->(t)` —— 若旧边
   已存在且无该属性，MERGE 会**再建一条新边**而不是补属性，导致同三元组出现重复边
   （多重边）。重跑前删掉目标标签下的旧数据，或确认 loader 用的是先删后写。
3. **标签**：写入端标签取 `workspace`，当前数据在 `lightrag` 下。重跑保持同一
   workspace，避免新写入落到别的标签，查询侧还要再改配置。

### 8.2 重跑后的只读验收（写进 `kb_health` 预检，同时可独立运行）

| 检查 | 期望 |
|---|---|
| `describe_collection(relationships)` 含 `relation_type` 列 | 存在 |
| `query(relationships, filter='relation_type != ""')` 计数 = 总行数 | 100% |
| Neo4j `MATCH ()-[r:DIRECTED]->() WHERE r.relation_type IS NULL RETURN count(r)` | 0 |
| Milvus 关系 ↔ Neo4j 边三元组集合比对 | 双向差集为空 |
| 同一 `(src,tgt)` 在 Neo4j 的多边数 | 与 bundle 中该对的 relation_type 种类数一致 |
| `ENTITY_CHUNKS` / `source_id` 引用 chunk 存在性 | 0 悬空 |

任一不满足：`kb_health` 报 `degraded` 并在 `details` 给出具体计数；
`KB_RELATION_TYPE_REQUIRED=true` 时直接 `UNAVAILABLE`（部署验收阶段建议开启）。

### 8.3 万一重跑不可行（备案，不作为默认）

`KB_RELATION_TYPE_REQUIRED=false` 时，`kb_search_relationships` 对无法解析的命中返回
`relation_type="UNKNOWN"`，`kb_health` 报 `degraded` 并给出覆盖率；`kb_get_edges` 对
歧义三元组按「省略」处理（宁可缺，不猜）。此路径仅用于联调期，不作为交付状态。

> 注意：Milvus relationships 集合 `enable_dynamic_field=true`，但列不存在时读取不会
> 报错而是返回空，所以**必须用 `describe_collection` 判断列是否存在**，不能靠
> “有没有值”判断。

---

## 9. 部署与运行

- 单进程容器（Python 3.12-slim），只读凭据；非 root；`/healthz` 存活探针。
- 默认只监听回环；对外由内网网关/反向代理做 TLS 与鉴权（规范未定义鉴权，本服务不做
  OAuth；若必须公网暴露，在代理层加 bearer）。
- 启动预检（`KB_STRICT_STARTUP=true` 时失败即退出）：
  1. Milvus 库/三个集合存在、`Loaded`、维度 1024、索引 metric=COSINE；
  2. Neo4j 标签存在（按 `KB_NEO4J_LABEL`），统计节点/边数；
  3. `relation_type` 覆盖率（写入 health 详情）；
  4. PG（若配置）`select 1` 与 `lightrag_doc_full` 存在性。
- 日志：JSON 行，字段 `ts/tool/request_id/ok/code/latency_ms/n_ids`，**不记录正文与向量**。

---

## 10. 测试方案

| 层 | 内容 | 依赖 |
|---|---|---|
| 单元 | 信封/错误码映射、`<SEP>` 拆分、epoch→ISO、顺序号解析、过滤表达式编译、同键合并、同名去重 | 无 |
| 契约 | 用 `InMemoryTransport`（mcp 2.4.1 自带，已实测可用）跑 13 个工具：工具名、`inputSchema` 必填项、`outputSchema` 含信封字段、错误场景返回 `ok=false` 与预期 `code` | 无（替身适配器） |
| 集成 | 标记 `@pytest.mark.integration`，仅在 `KB_IT=1` 时连真实 Milvus/Neo4j：种子向量检索、1000 ID 回取、图度数、向量回取完整性 | 真实后端 |

必测的“能失败”断言：`top_k=0/101` → `INVALID_ARGUMENT`；1023 维 → `DIMENSION_MISMATCH`；
未知 filter 键 → `INVALID_ARGUMENT`；不存在的 chunk 被省略而非报错；`kb_get_edge_degrees`
的 `degree=deg(src)+deg(tgt)`；`kb_get_chunk_vectors` 缺一个 ID 即视为失败（规范 4.14）。

---

## 11. 实施里程碑

| 阶段 | 内容 | 验收 |
|---|---|---|
| M1 | 骨架：config/envelope/logging/预检/CLI + 3 个后端适配器（只读） | **已完成**：`kb_health`/`kb_describe` 在真实环境返回正确维度/集合/标签；`kb-mcp check` 通过 |
| M2 | 检索与回取：`kb_search_chunks`、`kb_get_chunks`、`kb_search_entities`、`kb_get_chunk_vectors` | **已完成**：契约测试 + 真实向量 top_k 检索冒烟；20 路并发 4 ms/次 |
| M3 | 图：`kb_get_nodes`、度数、邻边、`kb_get_edges`、`kb_get_edge_degrees` | **已完成**：1000 ID 批量 <200 ms；`kb_get_node_edges` → `kb_get_edges` 链路实测连通 |
| M4 | 关系检索 + 文档：`kb_search_relationships`、`kb_get_documents` | 代码完成；**合规性待 §8.1 重跑 loader**（当前 `relation_type` 走 UNKNOWN 降级） |
| M5 | 加固：超时/重试/降级、并发压测、文档与 `.env.example` | 部分完成：超时/降级/严格参数已实现；压测仅做了 20 路冒烟 |

---

## 12. 风险与待确认

| 风险 | 影响 | 处理 |
|---|---|---|
| `relation_type` 全库缺失 | 2 个接口不合规 | §8，P0，先于 M4 |
| Neo4j 标签当前为 `lightrag` 而约定默认 `base` | 图工具全空 | 标签可配 + 自动发现（取节点数最多的标签并打印候选）+ 预检报告 |
| 残留 `base` 标签（2 节点/1 边） | 若误配标签会返回无关数据 | 自动发现默认选中节点数最多的 `lightrag`；显式配置时预检打印各标签节点数 |
| 重跑 loader 时 `MERGE {... relation_type}` 给旧边再建一条 | 同三元组多重边，`kb_get_edges` 需合并 | §8.1：replace 模式或先清目标标签；验收表含多边数比对 |
| OpenGauss 凭据/可用性未确认 | `chunk_order_index`、文档元数据退化 | 顺序号走 ID 解析；文档走 Milvus 反推；health 标 `degraded` |
| `kb_get_chunk_vectors` 响应可达 ~10 MB | 超时/内存 | 6 位有效数字、分批 256、单工具 6 s 超时 |
| Milvus 库名连字符 | 连接直接报 `database not found` | 配置归一为 `_` 并预检 |
| 过滤键拼写错误静默返回空 | 调用方误判“无结果” | 白名单校验，未知键报错 |
| 实体/关系重导入产生同名多行 | ID 语义混乱 | 检索按名称去重；`kb_health` 报重复计数 |
