"""只读验收：重跑 loader 后检查 relation_type 是否真正落库。

这个脚本只做 SELECT / describe / search，不写 Milvus、不写 Neo4j、不写 PG。
它对应 docs/MCP服务搭建方案.md §8.2 的验收表，退出码用于 CI 或部署卡点：

    0  全部通过（可以开始 M4）
    1  有检查不通过（输出里列出了具体计数）
    2  连不上后端或配置缺失

用法：

    .venv/bin/python scripts/verify_relation_type.py
    .venv/bin/python scripts/verify_relation_type.py --json      # 给 CI 用

配置来自环境变量，也可以放 .env（用 python-dotenv 读取，和其他脚本体例一致）：

    KB_MILVUS_URI / KB_MILVUS_TOKEN / KB_MILVUS_DATABASE
    KB_NEO4J_URI / KB_NEO4J_USER / KB_NEO4J_PASSWORD / KB_NEO4J_DATABASE
    KB_NEO4J_LABEL（留空则自动发现节点数最多的标签）

为什么不用后端的“报错”来判断列是否存在：Milvus 的 relationships 集合开着
enable_dynamic_field，读一个不存在的列不会报错，只会拿到空值。所以这里必须
describe_collection 看字段列表，而不是查一行看看有没有值。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass, field
from typing import Any

from dotenv import load_dotenv

load_dotenv()

# 集合名里带维度，所以维度必须可配：换模型（例如 1024d → 1536d）时集合名跟着变，
# 写死 1024 会让脚本去找一个不存在的集合。
DIMENSION = int(os.getenv("KB_DIMENSION") or 1024)


# --------------------------------------------------------------------- result
@dataclass
class Report:
    """一次后端检查的结果：检查项 + 供跨库比对用的三元组集合。

    `triples` 单独带出来，是因为“Milvus 与 Neo4j 对得上”不能靠计数推断 ——
    两边各 292 条也可能是完全不同的 292 条。
    """

    checks: list["Check"] = field(default_factory=list)
    triples: set[tuple[str, str, str]] = field(default_factory=set)


@dataclass
class Check:
    name: str
    ok: bool
    detail: str
    data: dict[str, Any] = field(default_factory=dict)


def _fail(name: str, detail: str, **data: Any) -> Check:
    return Check(name=name, ok=False, detail=detail, data=data)


def _pass(name: str, detail: str, **data: Any) -> Check:
    return Check(name=name, ok=True, detail=detail, data=data)


# --------------------------------------------------------------------- config
def _milvus_database() -> str:
    """Milvus 只接受字母、数字和下划线，连字符必须归一。

    配置里写 `apptest-database` 时 Milvus 会答 `database not found`；实际库名是
    `apptest_database`。这里和正式服务保持同一条归一规则。
    """
    raw = os.getenv("KB_MILVUS_DATABASE") or os.getenv("MILVUS_DATABASE") or "default"
    return "".join(c if c.isalnum() or c == "_" else "_" for c in raw.strip())


def _collection_prefix() -> str:
    return (os.getenv("KB_MILVUS_COLLECTION_PREFIX") or "lightrag").strip("_ ")


def _collection_names() -> dict[str, str]:
    prefix = _collection_prefix()
    model = (os.getenv("KB_MILVUS_MODEL_TAG") or "bge_m3").strip("_ ")
    return {
        kind: f"{prefix}_{kind}_{model}_{DIMENSION}d"
        for kind in ("chunks", "entities", "relationships")
    }


# ---------------------------------------------------------------------- milvus
def check_milvus() -> Report:
    from pymilvus import MilvusClient

    uri = os.getenv("KB_MILVUS_URI") or os.getenv("MILVUS_URI")
    if not uri:
        return Report([_fail("milvus.config", "KB_MILVUS_URI 未设置")])

    database = _milvus_database()
    names = _collection_names()
    client = MilvusClient(
        uri=uri,
        token=os.getenv("KB_MILVUS_TOKEN") or os.getenv("MILVUS_TOKEN") or None,
        db_name=database,
        timeout=10,
    )

    report = Report()
    checks = report.checks
    try:
        present = set(client.list_collections())
    except Exception as exc:  # noqa: BLE001 - 连不上要把原因原样报出来
        return Report([_fail("milvus.connect", f"{uri}/{database}: {exc}")])
    checks.append(_pass("milvus.connect", f"{uri}/{database}", collections=sorted(present)))

    missing = [name for name in names.values() if name not in present]
    if missing:
        checks.append(_fail("milvus.collections", f"缺少集合: {', '.join(missing)}"))
        return report
    checks.append(_pass("milvus.collections", "三个集合都在", names=names))

    rel = names["relationships"]
    fields = {f["name"] for f in client.describe_collection(rel).get("fields", [])}
    # 列不存在 vs 列存在但全为空，是两种不同的故障，分开报。
    if "relation_type" not in fields:
        checks.append(_fail(
            "milvus.relation_type_column",
            f"{rel} 没有 relation_type 列（重跑 loader 需要用 replace 模式或加列）",
            fields=sorted(fields)))
        return report
    checks.append(_pass("milvus.relation_type_column", "列存在", fields=sorted(fields)))

    total = _count(client, rel, "")
    filled = _count(client, rel, 'relation_type != ""')
    if total == 0:
        checks.append(_fail("milvus.relation_type_coverage", "集合为空"))
    elif filled == total:
        checks.append(_pass("milvus.relation_type_coverage", f"{filled}/{total}"))
    else:
        checks.append(_fail(
            "milvus.relation_type_coverage", f"{filled}/{total} 行有值，{total - filled} 行为空",
            total=total, filled=filled, missing=total - filled))

    # 关系行的 src_id/tgt_id 必须和 Neo4j 对得上，否则 kb_get_edges 会大面积省略。
    rows = client.query(rel, filter="", output_fields=["src_id", "tgt_id", "relation_type"],
                        limit=16384, consistency_level="Strong")
    dupes: dict[tuple[str, str], set[str]] = {}
    for row in rows:
        key = (row.get("src_id") or "", row.get("tgt_id") or "")
        relation_type = row.get("relation_type") or ""
        dupes.setdefault(key, set()).add(relation_type)
        if relation_type:
            report.triples.add((key[0], key[1], relation_type))
    multi = sorted(key for key, types in dupes.items() if len(types) > 1)
    checks.append(_pass("milvus.relation_type_counts", f"{len(rows)} 行 / {len(dupes)} 个 (src,tgt) 对",
                        rows=len(rows), pairs=len(dupes), multi_typed=len(multi)))
    if multi:
        # 多重边不是错误（bundle 里本来就有 23 个这样的对），只是 kb_get_edges
        # 必须走合并语义；记下来，不进失败判定。
        checks.append(Check(
            name="milvus.multi_typed_pairs", ok=True,
            detail=f"{len(multi)} 个 (src,tgt) 对有多种 relation_type，kb_get_edges 需合并",
            data={"sample": multi[:5]}))
    return report


def _count(client, collection: str, expr: str) -> int:
    rows = client.query(collection, filter=expr, output_fields=["count(*)"],
                        consistency_level="Strong")
    if not rows:
        return 0
    return int(rows[0].get("count(*)", rows[0].get("count", 0)) or 0)


# ----------------------------------------------------------------------- neo4j
def discover_label(session) -> tuple[str, list[dict[str, Any]]]:
    """标签自动发现：取节点数最多的标签，并把所有候选带回去打日志。

    当前部署在 `lightrag` 下，但默认约定是 `base`；写死任何一个都会在换库后
    静默返回空图，所以发现要打印候选，让人一眼看出选错了。
    """
    rows = list(session.run(
        "MATCH (n) UNWIND labels(n) AS label "
        "RETURN label, count(*) AS nodes ORDER BY nodes DESC"))
    candidates = [{"label": r["label"], "nodes": r["nodes"]} for r in rows]
    return (candidates[0]["label"] if candidates else ""), candidates


def check_neo4j() -> Report:
    from neo4j import GraphDatabase

    uri = os.getenv("KB_NEO4J_URI")
    if not uri:
        return Report([_fail("neo4j.config", "KB_NEO4J_URI 未设置")])
    driver = GraphDatabase.driver(
        uri,
        auth=(os.getenv("KB_NEO4J_USER", ""), os.getenv("KB_NEO4J_PASSWORD", "")),
        connection_timeout=5)
    database = os.getenv("KB_NEO4J_DATABASE") or None
    report = Report()
    checks = report.checks
    try:
        with driver.session(database=database) as session:
            try:
                session.run("RETURN 1").consume()
            except Exception as exc:  # noqa: BLE001
                return Report([_fail("neo4j.connect", f"{uri}: {exc}")])

            configured = (os.getenv("KB_NEO4J_LABEL") or "").strip()
            if configured:
                label, candidates = configured, []
            else:
                label, candidates = discover_label(session)
            if not label:
                return Report([_fail("neo4j.label", "库里没有任何标签")])
            checks.append(_pass(
                "neo4j.label", f"label={label}",
                source="config" if configured else "auto", candidates=candidates))

            label_q = "`" + label.replace("`", "``") + "`"
            nodes = session.run(
                f"MATCH (n:{label_q}) RETURN count(n) AS c").single()["c"]
            checks.append(_pass("neo4j.nodes", f"{nodes} 节点", nodes=nodes))

            edges = session.run(
                f"MATCH (:{label_q})-[r:DIRECTED]->(:{label_q}) RETURN count(r) AS c"
            ).single()["c"]
            without = session.run(
                f"MATCH (:{label_q})-[r:DIRECTED]->(:{label_q}) "
                "WHERE r.relation_type IS NULL OR trim(toString(r.relation_type)) = '' "
                "RETURN count(r) AS c").single()["c"]
            if edges == 0:
                checks.append(_fail("neo4j.relation_type", "没有 DIRECTED 边"))
            elif without == 0:
                checks.append(_pass("neo4j.relation_type", f"{edges}/{edges} 条边有 relation_type"))
            else:
                checks.append(_fail(
                    "neo4j.relation_type", f"{edges - without}/{edges} 条边有值，{without} 条为空",
                    edges=edges, missing=without))

            # 同三元组的重复边：MERGE {relation_type} 在旧边上再 MERGE 时会多建一条，
            # 重跑 loader 最常见的副作用，必须在这里看出来。
            dup = list(session.run(
                f"MATCH (a:{label_q})-[r:DIRECTED]->(b:{label_q}) "
                "WITH a.entity_id AS s, b.entity_id AS t, r.relation_type AS rt "
                "WITH s, t, rt, count(*) AS c WHERE c > 1 "
                "RETURN count(*) AS groups, sum(c) AS rows"))
            groups = dup[0]["groups"] if dup else 0
            checks.append(Check(
                name="neo4j.duplicate_triples",
                ok=groups == 0,
                detail=("无重复三元组" if groups == 0
                        else f"{groups} 个三元组有多条边（MERGE 副作用），共 {dup[0]['rows']} 条"),
                data={"groups": groups}))

            graph = {(r["s"], r["t"], r["rt"]) for r in session.run(
                f"MATCH (a:{label_q})-[r:DIRECTED]->(b:{label_q}) "
                "RETURN a.entity_id AS s, b.entity_id AS t, r.relation_type AS rt")}
            graph.discard((None, None, None))
            report.triples = {(s or "", t or "", rt or "") for s, t, rt in graph}
            checks.append(_pass("neo4j.triples", f"{len(report.triples)} 个三元组",
                                triples=len(report.triples)))
    finally:
        driver.close()
    return report


def cross_check(milvus: Report, neo: Report) -> Check:
    """Milvus 关系行与 Neo4j 边三元组必须双向对得上。

    对不上时 kb_search_relationships 会返回 kb_get_edges 查不到的 key —— 调用方
    拿到一个 ID 却用不了，这是最难排查的一类问题，所以在验收阶段就卡住。
    两边条数相等不算通过：各 292 条也可能是完全不同的 292 条。
    """
    if not milvus.triples or not neo.triples:
        return _fail(
            "cross.check", "有一侧没有可比较的三元组（先修上面的失败项）",
            milvus=len(milvus.triples), neo4j=len(neo.triples))

    only_milvus = milvus.triples - neo.triples
    only_neo = neo.triples - milvus.triples
    if not only_milvus and not only_neo:
        return _pass("cross.check", f"{len(milvus.triples)} 个三元组双向一致",
                     triples=len(milvus.triples))
    return _fail(
        "cross.check",
        f"Milvus 独有 {len(only_milvus)} 个、Neo4j 独有 {len(only_neo)} 个三元组",
        # 只给样例：真有大规模不一致时，全量清单会把终端刷满。
        only_milvus=[list(t) for t in sorted(only_milvus)[:5]],
        only_neo4j=[list(t) for t in sorted(only_neo)[:5]],
        only_milvus_count=len(only_milvus), only_neo4j_count=len(only_neo))


# ------------------------------------------------------------------------ main
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="输出 JSON（给 CI 用）")
    args = parser.parse_args(argv)

    milvus = Report()
    neo = Report()
    try:
        milvus = check_milvus()
    except Exception as exc:  # noqa: BLE001
        milvus = Report([_fail("milvus.unexpected", f"{type(exc).__name__}: {exc}")])
    try:
        neo = check_neo4j()
    except Exception as exc:  # noqa: BLE001
        neo = Report([_fail("neo4j.unexpected", f"{type(exc).__name__}: {exc}")])

    checks = milvus.checks + neo.checks
    # 只有在两侧都读到了数据时才比对；否则这条会变成前置失败的回声，误导排查方向。
    if milvus.triples and neo.triples:
        checks.append(cross_check(milvus, neo))

    failed = [c for c in checks if not c.ok]
    if args.json:
        print(json.dumps(
            {"ok": not failed,
             "checks": [{"name": c.name, "ok": c.ok, "detail": c.detail, "data": c.data}
                        for c in checks]},
            ensure_ascii=False, indent=2))
    else:
        for c in checks:
            print(f"[{'PASS' if c.ok else 'FAIL'}] {c.name}: {c.detail}")
        print()
        print("结论：" + ("可以开始 M4" if not failed else f"{len(failed)} 项未通过"))

    if failed:
        # 连不上是环境问题（2），检查不通过是数据问题（1），CI 要能区分。
        unreachable = any(c.name.endswith((".connect", ".config", ".unexpected")) for c in failed)
        return 2 if unreachable else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
