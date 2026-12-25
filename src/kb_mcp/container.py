"""Adapter container.

One object holding the three adapters, built once per process. Passing it
(rather than a settings bag) means a service cannot accidentally create a
second connection pool, and a test can substitute a fake by constructing a
container from fakes.
"""
from __future__ import annotations

from dataclasses import dataclass

from kb_mcp.adapters.milvus import MilvusAdapter
from kb_mcp.adapters.neo4j import Neo4jAdapter
from kb_mcp.adapters.pg import PgAdapter
from kb_mcp.config import Settings


@dataclass
class Container:
    settings: Settings
    milvus: MilvusAdapter
    neo4j: Neo4jAdapter
    pg: PgAdapter

    def close(self) -> None:
        self.milvus.close()
        self.neo4j.close()
        self.pg.close()


def build_container(settings: Settings) -> Container:
    return Container(
        settings=settings,
        milvus=MilvusAdapter(settings),
        neo4j=Neo4jAdapter(settings),
        pg=PgAdapter(settings),
    )
