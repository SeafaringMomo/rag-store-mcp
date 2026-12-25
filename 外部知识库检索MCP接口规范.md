# 外部知识库检索 MCP 接口规范

---

## 1. 总体概述

### 1.1 目标

外部知识库通过 MCP 工具向我方提供只读检索能力。我方生成查询向量，调用这些工具，将外部检索结果与本地结果合并后用于问答和证据引用。

### 2.1 MCP 协议与传输

协议：Model Context Protocol（MCP），实现 `tools` 能力。

### 2.4 响应信封与错误码

每个工具的业务返回都使用下面的统一信封。第 4 节各接口的响应示例都是完整信封，接口自己的字段都放在 `data` 里，调用方直接取 `data` 下的字段即可。

**成功：**

```json
{
  "schema_version": "1.4",
  "request_id": "req-20261216-0001",
  "ok": true,
  "data": {}
}
```

**失败：**

```json
{
  "schema_version": "1.4",
  "request_id": "req-20261216-0002",
  "ok": false,
  "error": {
    "code": "INVALID_ARGUMENT",
    "message": "vector 维度应为 1024，实际为 2048",
    "retryable": false,
    "details": {}
  }
}
```

- `schema_version`、`request_id` 建议返回；`request_id` 用于双方排障，需写入服务端日志。

| code | 含义 |
|---|---|
| `INVALID_ARGUMENT` | 参数缺失、类型错误、未知过滤键、`top_k` 越界 |
| `DIMENSION_MISMATCH` | 查询向量维度与集合不一致 |
| `NOT_FOUND` | 集合、资源或文档不存在 |
| `TIMEOUT` | 服务端处理超时 |
| `UNAVAILABLE` | 依赖库或索引暂不可用 |
| `INTERNAL` | 未分类内部错误 |

### 2.5 超时、重试、一致性

- 调用方对单个 MCP 工具的硬超时一般设置为 10 秒。整个问答请求可能由多次并发工具调用组成，单个工具不应占用过长预算。
- 必须支持并发调用：片段、实体、关系检索以及正文/图数据回取会被并行发起。

---

## 3. 数据模型

### 3.1 通用约定

#### 3.1.1 标识符

- ID 是 UTF-8 不透明字符串，建库后不可变；调用方不解析其内部结构。
- ID 只需在本知识源内唯一；跨来源重名由我方加来源前缀处理。
- 建议 ID 不包含换行符和控制字符。

#### 3.1.2 时间

- 使用 ISO 8601 并带时区，例如 `2026-12-15T10:00:00+08:00` 或 UTC `2026-12-15T02:00:00Z`。
- 缺失时省略字段或返回 `null`，不要返回空字符串。

#### 3.1.3 多值字段

- 多值字段统一使用 JSON 数组（如 `string[]`），不使用分隔符拼接的字符串。

#### 3.1.4 缺失、排序、重复

- 找不到的 ID：省略该项或返回 `null`。
- `hits` 按 `score` 降序；同分顺序不要求稳定。
- `chunks`、`nodes`、`edges` 等按 ID 取回的数组，顺序不要求与请求一致，调用方按 ID 匹配。
- 请求中的重复 ID 由调用方负责去重；服务端可自行去重。

#### 3.1.5 分数

- 检索结果统一用 `score` 表示相关性，**越大越相关**。
- `COSINE`：`score` 为余弦相似度；`IP`：`score` 为内积；`L2`：返回原始 `distance`（越小越相关），同时约定 `score = -distance`。
- 按 `score` 降序返回。

#### 3.1.6 向量

- 查询向量由我方生成：`bge-m3`，维度 `1024`，度量 `COSINE`。

#### 3.1.7 过滤条件 `filters`

- `filters` 为可选对象，用于文档类型等过滤；默认 `{}`。

### 3.2 Chunk（片段）

接口中以下列字段描述一个文本片段：

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `chunk_id` | string | 是 | 片段唯一 ID |
| `content` | string | 是 | 完整正文，不得截断或只给摘要 |
| `document_id` | string | 是 | 所属文档 ID |
| `file_path` | string | 是 | 文档路径或 URI |
| `chunk_order_index` | integer | 否 | 片段在文档中的顺序 |
| `created_at` | string | 否 | ISO 8601 时间 |

### 3.3 Document（文档）

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `document_id` | string | 是 | 文档唯一 ID |
| `file_path` | string | 是 | 文档路径或 URI（建议 `external://...` 或 `https://...`） |

> 当前检索链路只使用 `document_id` 和 `file_path`。可附加标题、链接等其他字段，调用方忽略。

### 3.4 Entity（实体节点）

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `entity_id` | string | 是 | 实体唯一 ID；实体检索的 `hits[].id` 与之一致 |
| `entity_type` | string | 是 | 实体类型，见附录 A |
| `description` | string | 是 | 实体描述 |
| `source_chunk_ids` | string[] | 是 | 来源片段 ID 列表，每个 ID 可通过 `kb_get_chunks` 查到 |
| `file_path` | string | 是 | 来源文档路径或 URI |
| `created_at` | string | 否 | ISO 8601 时间 |

### 3.5 Relation（关系边）

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `src_id` | string | 是 | 源实体 ID |
| `tgt_id` | string | 是 | 目标实体 ID |
| `relation_type` | string | 是 | 受控关系类型，见附录 A |
| `description` | string | 是 | 关系描述 |
| `weight` | number | 否 | 关系权重/支持度，默认 `1.0`；通常为支持该关系的片段数或抽取强度，用于图扩展排序，不是向量相似度 |
| `source_chunk_ids` | string[] | 是 | 来源片段 ID 列表 |
| `file_path` | string | 是 | 来源文档路径或 URI |
| `created_at` | string | 否 | ISO 8601 时间 |

### 3.6 SearchHit（检索命中）

向量检索接口的 `hits` 数组元素格式：

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `id` | string | 是 | 命中对象 ID：片段为 `chunk_id`，实体为 `entity_id`，关系为服务内稳定的 `relation_id` |
| `score` | number | 是 | 相关性分数，越大越相关 |
| `distance` | number | 否 | 原始距离 |
| `metadata` | object | 否 | 命中对象附加字段，按各检索接口；未提供视为空对象 |

### 3.7 Vector（向量）

- 向量是 `number[]`，长度必须等于集合维度（当前为 1024）。
- 向量元素为有限浮点数，不得出现 `NaN`、`Infinity`。

---

## 4. 接口文档

### 4.1 接口列表

| 序号 | 接口 | 必要性 | 用途 |
|---|---|---|---|
| 1 | `kb_search_chunks` | **必须** | 按查询向量检索文本片段 |
| 2 | `kb_get_chunks` | **必须** | 按 `chunk_id` 批量取片段正文 |
| 3 | `kb_get_documents` | **必须** | 按 `document_id` 批量取文档元数据 |
| 4 | `kb_health` | **必须** | 健康检查 |
| 5 | `kb_search_entities` | **必须** | 按查询向量检索实体 |
| 6 | `kb_search_relationships` | **必须** | 按查询向量检索关系 |
| 7 | `kb_get_nodes` | **必须** | 按实体 ID 批量取节点属性 |
| 8 | `kb_get_node_degrees` | **必须** | 批量取节点度数 |
| 9 | `kb_get_node_edges` | **必须** | 批量取节点入/出边 |
| 10 | `kb_get_edges` | **必须** | 按 `(src_id, tgt_id, relation_type)` 批量取边 |
| 11 | `kb_get_edge_degrees` | **必须** | 批量取边度数 |
| 12 | `kb_describe` | 可选 | 返回模型、维度、能力等信息 |
| 13 | `kb_get_chunk_vectors` | **必须** | 按 `chunk_id` 取回片段向量（见 4.14） |

---

### 4.2 `kb_search_chunks`（必须）

#### 4.2.1 接口描述

按查询向量检索最相关的文本片段，返回片段 ID、分数和片段元数据。调用方随后可用 `kb_get_chunks` 按 ID 取完整正文。

#### 4.2.2 请求字段与响应字段

**请求字段：**

| 字段 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `vector` | number[] | 是 | — | 查询向量，长度必须为 1024 |
| `query` | string | 否 | — | 原始查询文本，仅用于审计或可选重排，不得用于重新 embedding |
| `top_k` | integer | 否 | 20 | 1～100 |
| `filters` | object | 否 | `{}` | 过滤条件，见 3.1.7 |

**响应字段（`data`）：**

| 字段 | 类型 | 说明 |
|---|---|---|
| `metric` | string | `COSINE` / `IP` / `L2` |
| `dimension` | integer | 集合向量维度，应为 1024 |
| `hits` | SearchHit[] | 按 `score` 降序，数量不超过 `top_k` |

`hits[].id` 为 `chunk_id`；`hits[].metadata` 只需包含 `content`、`file_path`（`created_at` 可选）。片段其余字段（`document_id`、`chunk_order_index`）由 `kb_get_chunks` 返回，检索结果不必重复携带。

#### 4.2.3 请求示例与响应示例

**请求示例：**

```json
{
  "vector": [0.0123, -0.0456, 0.0789],
  "query": "油膜涡动 特征",
  "top_k": 5,
  "filters": {}
}
```

> 示例只展示向量的前 3 个分量，实际请求必须传 1024 个浮点数。

**响应示例：**

```json
{
  "ok": true,
  "data": {
    "metric": "COSINE",
    "dimension": 1024,
    "hits": [
      {
        "id": "chunk-000123",
        "score": 0.873,
        "metadata": {
          "content": "油膜涡动是滑动轴承油膜失稳产生的自激振动……",
          "file_path": "external://kb/doc-0001",
          "created_at": "2026-12-01T09:00:00+08:00"
        }
      }
    ]
  }
}
```

**说明：**

- `id` 必须是能被 `kb_get_chunks` 查到的 `chunk_id`。
- `metadata.content` 必须是完整片段正文，不能截断；`metadata.file_path` 用于后续引用展示。
- `document_id`、`chunk_order_index` 由 `kb_get_chunks` 返回，这里不要求重复提供。
- `hits` 数量不得超过 `top_k`；`score` 越大越相关。

---

### 4.3 `kb_get_chunks`（必须）

#### 4.3.1 接口描述

按 `chunk_id` 批量取片段正文和元数据。

#### 4.3.2 请求字段与响应字段

**请求字段：**

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `chunk_ids` | string[] | 是 | 片段 ID 列表；单次建议 ≤ 1000 个 |

**响应字段（`data`）：**

| 字段 | 类型 | 说明 |
|---|---|---|
| `chunks` | Chunk[] | 找到的片段对象数组 |

`Chunk` 字段见 3.2。找不到的 `chunk_id` 省略，不报错；返回顺序不要求与请求一致。

#### 4.3.3 请求示例与响应示例

**请求示例：**

```json
{"chunk_ids": ["chunk-000123", "chunk-000999"]}
```

**响应示例：**

```json
{
  "ok": true,
  "data": {
    "chunks": [
      {
        "chunk_id": "chunk-000123",
        "content": "油膜涡动是滑动轴承油膜失稳产生的自激振动……",
        "document_id": "doc-0001",
        "file_path": "external://kb/doc-0001",
        "chunk_order_index": 12,
        "created_at": "2026-12-01T09:00:00+08:00"
      }
    ]
  }
}
```

**说明：**

- 请求了两个 ID，只有 `chunk-000123` 存在，因此返回 1 条；`chunk-000999` 被省略。
- `content` 必须是完整正文，不能截断。

---

### 4.4 `kb_get_documents`（必须）

#### 4.4.1 接口描述

按 `document_id` 批量取文档元数据，用于引用和原文定位展示。

#### 4.4.2 请求字段与响应字段

**请求字段：**

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `document_ids` | string[] | 是 | 文档 ID 列表；单次建议 ≤ 1000 个 |

**响应字段（`data`）：**

| 字段 | 类型 | 说明 |
|---|---|---|
| `documents` | Document[] | 找到的文档对象数组 |

`Document` 字段见 3.3。找不到的 `document_id` 省略，不报错。

#### 4.4.3 请求示例与响应示例

**请求示例：**

```json
{"document_ids": ["doc-0001", "doc-0002"]}
```

**响应示例：**

```json
{
  "ok": true,
  "data": {
    "documents": [
      {
        "document_id": "doc-0001",
        "file_path": "external://kb/doc-0001"
      }
    ]
  }
}
```

**说明：** `document_id` 与 Chunk 中的 `document_id` 必须一致；`file_path` 供引用展示和原文定位，不做本地文件路径解析。

---

### 4.5 `kb_health`（必须）

#### 4.5.1 接口描述

健康检查。用于我方启动、巡检和联调时确认服务可用。

#### 4.5.2 请求字段与响应字段

**请求字段：** 无参数。

**响应字段（`data`）：**

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `status` | string | 是 | `ok` / `degraded` |
| `latency_ms` | integer | 否 | 服务端自测延迟（毫秒） |
| `version` | string | 否 | 服务版本 |
| `timestamp` | string | 否 | 当前时间，ISO 8601 |

服务不可用时返回错误信封 `UNAVAILABLE`（`retryable: true`）。

#### 4.5.3 请求示例与响应示例

**请求示例：**

```json
{}
```

**响应示例：**

```json
{
  "ok": true,
  "data": {
    "status": "ok",
    "latency_ms": 12,
    "version": "1.4",
    "timestamp": "2026-12-15T10:00:00+08:00"
  }
}
```

**说明：** `status` 为 `degraded` 时，调用方可继续查询，但应记录告警；若依赖库不可用，直接返回 `UNAVAILABLE`。

---

### 4.6 `kb_search_entities`（必须）

#### 4.6.1 接口描述

按查询向量检索实体，返回实体 ID 和分数。调用方随后用 `kb_get_nodes` 等接口按实体 ID 展开实体详情和图信息。

#### 4.6.2 请求字段与响应字段

**请求字段：** 同 4.2.2（`vector`、可选 `query`、`top_k`、`filters`）。

**响应字段（`data`）：**

| 字段 | 类型 | 说明 |
|---|---|---|
| `metric` | string | 同 4.2.2 |
| `dimension` | integer | 同 4.2.2 |
| `hits` | SearchHit[] | 按 `score` 降序 |

`hits[].id` 为 `entity_id`；`hits[].metadata` 可为空对象 `{}`（或只带可选的 `created_at`）。实体的类型、描述、来源片段由 `kb_get_nodes` 按 ID 返回，检索结果不必重复携带。

#### 4.6.3 请求示例与响应示例

**请求示例：**

```json
{
  "vector": [0.0123, -0.0456, 0.0789],
  "query": "油膜涡动",
  "top_k": 5
}
```

**响应示例：**

```json
{
  "ok": true,
  "data": {
    "metric": "COSINE",
    "dimension": 1024,
    "hits": [
      {
        "id": "油膜涡动",
        "score": 0.91,
        "metadata": {
          "created_at": "2026-12-01T09:00:00+08:00"
        }
      }
    ]
  }
}
```

**说明：**

- `hits[].id` 就是 `entity_id`，必须能被 `kb_get_nodes`、`kb_get_node_degrees`、`kb_get_node_edges` 查到。
- 实体类型、描述、来源片段由 `kb_get_nodes` 返回；检索命中不需要重复返回这些字段。

---

### 4.7 `kb_search_relationships`（必须）

#### 4.7.1 接口描述

按查询向量检索关系，返回关系 ID、分数和关系端点信息。调用方随后用 `kb_get_edges`、`kb_get_nodes` 展开关系和端点详情。

#### 4.7.2 请求字段与响应字段

**请求字段：** 同 4.2.2。

**响应字段（`data`）：**

| 字段 | 类型 | 说明 |
|---|---|---|
| `metric` | string | 同 4.2.2 |
| `dimension` | integer | 同 4.2.2 |
| `hits` | SearchHit[] | 按 `score` 降序 |

`hits[].id` 为服务内稳定的关系 ID；`hits[].metadata` 必须包含 `src_id`、`tgt_id`、`relation_type`（`created_at` 可选）。关系的描述、权重、来源片段等由 `kb_get_edges` 按三元组返回，检索结果不必重复携带。

#### 4.7.3 请求示例与响应示例

**请求示例：**

```json
{
  "vector": [0.0123, -0.0456, 0.0789],
  "query": "不平衡导致油膜涡动",
  "top_k": 5
}
```

**响应示例：**

```json
{
  "ok": true,
  "data": {
    "metric": "COSINE",
    "dimension": 1024,
    "hits": [
      {
        "id": "rel-0001",
        "score": 0.86,
        "metadata": {
          "src_id": "不平衡",
          "tgt_id": "油膜涡动",
          "relation_type": "导致",
          "created_at": "2026-12-01T09:00:00+08:00"
        }
      }
    ]
  }
}
```

**说明：** `src_id`、`tgt_id`、`relation_type` 必须能作为 `kb_get_edges` 的查询键；关系描述、权重、来源片段由 `kb_get_edges` 返回，检索命中不需要重复携带。

---

### 4.8 `kb_get_nodes`（必须）

#### 4.8.1 接口描述

按 `entity_id` 批量取实体节点属性。

#### 4.8.2 请求字段与响应字段

**请求字段：**

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `entity_ids` | string[] | 是 | 实体 ID 列表；单次建议 ≤ 1000 个 |

**响应字段（`data`）：**

| 字段 | 类型 | 说明 |
|---|---|---|
| `nodes` | Entity[] | 找到的实体对象数组，字段见 3.4 |

找不到的实体省略，不报错。

#### 4.8.3 请求示例与响应示例

**请求示例：**

```json
{"entity_ids": ["油膜涡动", "不平衡"]}
```

**响应示例：**

```json
{
  "ok": true,
  "data": {
    "nodes": [
      {
        "entity_id": "油膜涡动",
        "entity_type": "机理",
        "description": "油膜涡动是滑动轴承油膜失稳产生的自激振动……",
        "source_chunk_ids": [
          "chunk-000123"
        ],
        "file_path": "external://kb/doc-0001"
      }
    ]
  }
}
```

**说明：** 请求两个实体，只返回存在的；`source_chunk_ids` 中每个 ID 应能被 `kb_get_chunks` 查到。

---

### 4.9 `kb_get_node_degrees`（必须）

#### 4.9.1 接口描述

批量取节点度数，用于图扩展时的排序和截断。

#### 4.9.2 请求字段与响应字段

**请求字段：**

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `entity_ids` | string[] | 是 | 实体 ID 列表 |

**响应字段（`data`）：**

| 字段 | 类型 | 说明 |
|---|---|---|
| `degrees` | object | 键为 `entity_id`，值为整数度数 |

度数 = 该节点关联的关系数（入边 + 出边）；同一对实体的多重边按边数计。找不到的节点返回 `0` 或省略，建议返回 `0`。

#### 4.9.3 请求示例与响应示例

**请求示例：**

```json
{"entity_ids": ["油膜涡动", "不平衡", "不存在的实体"]}
```

**响应示例：**

```json
{
  "ok": true,
  "data": {
    "degrees": {
      "油膜涡动": 12,
      "不平衡": 3,
      "不存在的实体": 0
    }
  }
}
```

**说明：** 键必须与请求的 `entity_id` 一致。

---

### 4.10 `kb_get_node_edges`（必须）

#### 4.10.1 接口描述

批量取每个节点的入边和出边身份，用于图遍历。

#### 4.10.2 请求字段与响应字段

**请求字段：**

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `entity_ids` | string[] | 是 | 实体 ID 列表 |

**响应字段（`data`）：**

| 字段 | 类型 | 说明 |
|---|---|---|
| `edges` | object | 键为 `entity_id`，值为该节点关联的边身份数组 |

每条边身份包含 `src_id`、`tgt_id`、`relation_type`。同时返回入边和出边，方向保持原始方向；同一 `(src_id, tgt_id, relation_type)` 去重；找不到的节点返回空数组。

#### 4.10.3 请求示例与响应示例

**请求示例：**

```json
{"entity_ids": ["油膜涡动"]}
```

**响应示例：**

```json
{
  "ok": true,
  "data": {
    "edges": {
      "油膜涡动": [
        {
          "src_id": "不平衡",
          "tgt_id": "油膜涡动",
          "relation_type": "导致"
        },
        {
          "src_id": "油膜涡动",
          "tgt_id": "滑动轴承",
          "relation_type": "发生于"
        }
      ]
    }
  }
}
```

**说明：** 第一条是入边，第二条是出边；调用方用 `src_id`/`tgt_id`/`relation_type` 调 `kb_get_edges` 取边详情。

---

### 4.11 `kb_get_edges`（必须）

#### 4.11.1 接口描述

按 `(src_id, tgt_id, relation_type)` 批量取关系边属性。

#### 4.11.2 请求字段与响应字段

**请求字段：**

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `relations` | array | 是 | 元素为 `{"src_id": "...", "tgt_id": "...", "relation_type": "..."}`；建议 ≤ 1000 条 |

**响应字段（`data`）：**

| 字段 | 类型 | 说明 |
|---|---|---|
| `edges` | Relation[] | 找到的关系对象数组，字段见 3.5 |

语义：

- 按 `(src_id, tgt_id, relation_type)` 精确匹配；找不到的 key 省略。
- 同一 key 只返回一条关系。如底层存在多条，服务端需合并：
  - `description` 用换行符（`\n`）连接；
  - `weight` 取最大值；
  - `source_chunk_ids` 去重合并；
  - `file_path` 取第一条非空值。

#### 4.11.3 请求示例与响应示例

**请求示例：**

```json
{
  "relations": [
    {"src_id": "不平衡", "tgt_id": "油膜涡动", "relation_type": "导致"}
  ]
}
```

**响应示例：**

```json
{
  "ok": true,
  "data": {
    "edges": [
      {
        "src_id": "不平衡",
        "tgt_id": "油膜涡动",
        "relation_type": "导致",
        "description": "不平衡可能诱发油膜涡动……",
        "weight": 0.8,
        "source_chunk_ids": [
          "chunk-0011"
        ],
        "file_path": "external://kb/doc-0002"
      }
    ]
  }
}
```

**说明：** 请求中的字段名必须使用 `src_id`、`tgt_id`，不要写成 `src`、`tgt`。

---

### 4.12 `kb_get_edge_degrees`（必须）

#### 4.12.1 接口描述

批量取边度数，用于图边排序。

#### 4.12.2 请求字段与响应字段

**请求字段：**

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `pairs` | array | 是 | 元素为 `{"src_id": "...", "tgt_id": "..."}` |

**响应字段（`data`）：**

| 字段 | 类型 | 说明 |
|---|---|---|
| `degrees` | array | 元素为 `{"src_id": "...", "tgt_id": "...", "degree": integer}` |

`degree = node_degree(src_id) + node_degree(tgt_id)`；找不到的节点度数按 `0` 计算。

注意：它统计的是两个端点各自关联边数之和，**不是** `src_id` 与 `tgt_id` 之间直接相连的边数。`node_degree(x)` 是节点 x 的入边数 + 出边数，多重边按边数计。

#### 4.12.3 请求示例与响应示例

**请求示例：**

```json
{
  "pairs": [
    {"src_id": "不平衡", "tgt_id": "油膜涡动"}
  ]
}
```

**响应示例：**

```json
{
  "ok": true,
  "data": {
    "degrees": [
      {
        "src_id": "不平衡",
        "tgt_id": "油膜涡动",
        "degree": 15
      }
    ]
  }
}
```

**说明：** 返回数组与请求的 `pairs` 对应，不依赖字符串拼接键，避免实体 ID 中含特殊字符时冲突。

---

### 4.13 `kb_describe`（可选）

#### 4.13.1 接口描述

返回知识库的模型、维度、集合规模、支持的过滤键和工具列表，用于我方联调、启动和巡检时核对。

#### 4.13.2 请求字段与响应字段

**请求字段：** 无参数。

**响应字段（`data`）：**

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `embedding_model` | string | 是 | 实际使用的嵌入模型，应为 `bge-m3` |
| `dimension` | integer | 是 | 实际向量维度，应为 `1024` |
| `metric` | string | 是 | 距离度量，应为 `COSINE` |
| `index_updated_at` | string | 否 | 索引最近更新时间，ISO 8601 |
| `supported_filters` | string[] | 否 | 支持的过滤键列表；不支持过滤时返回空数组 |

#### 4.13.3 请求示例与响应示例

**请求示例：**

```json
{}
```

**响应示例：**

```json
{
  "ok": true,
  "data": {
    "embedding_model": "bge-m3",
    "dimension": 1024,
    "metric": "COSINE",
    "index_updated_at": "2026-12-15T10:00:00+08:00",
    "supported_filters": [
      "doc_type"
    ]
  }
}
```

**说明：** 我方在联调时会核对 `embedding_model`、`dimension`、`metric` 与 3.1.6 一致；不一致时无法保证向量检索结果可比。

---

### 4.14 `kb_get_chunk_vectors`（必须）

#### 4.14.1 接口描述

按 `chunk_id` 批量取回片段向量。

用途：检索到实体或关系后，调用方会拿到它们关联的候选片段 ID（`source_chunk_ids`）；这些片段不会全部送给大模型，而是先按与查询向量的相似度挑选一部分。调用方用查询向量和本接口返回的片段向量计算相似度、排序后取前若干条。

本接口不做检索，也不重新 embedding，只按 ID 返回建库时已经存好的向量；向量必须与 `kb_search_chunks` 使用的集合一致（bge-m3，1024 维）。找不到的 ID 省略；如果返回数量少于请求数量，调用方会认为向量不完整，退回按片段出现频次挑选，结果可能与本地不一致。因此建议对存在的 ID 全部返回向量。

#### 4.14.2 请求字段与响应字段

**请求字段：**

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `chunk_ids` | string[] | 是 | `chunk_id` 列表；单次建议 ≤ 1000 个 |

**响应字段（`data`）：**

| 字段 | 类型 | 说明 |
|---|---|---|
| `vectors` | object | 键为 `chunk_id`，值为 `number[]` 向量 |

找不到的 ID 省略，不报错；向量长度必须等于集合维度 1024，否则返回 `DIMENSION_MISMATCH`。

#### 4.14.3 请求示例与响应示例

**请求示例：**

```json
{"chunk_ids": ["chunk-000123", "chunk-000999"]}
```

**响应示例：**

```json
{
  "ok": true,
  "data": {
    "vectors": {
      "chunk-000123": [
        0.0123,
        -0.0456,
        0.0789
      ]
    }
  }
}
```

**说明：** 示例只展示前 3 个分量；实际向量长度必须为 1024。请求了两个 ID，只有 `chunk-000123` 存在，因此只返回它。
