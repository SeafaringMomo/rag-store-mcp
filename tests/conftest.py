"""Shared fixtures.

A `Settings` built from explicit constructor arguments, never from the
environment: a test that reads `.env` passes on the developer's machine and
fails in CI for reasons unrelated to the code.
"""
from __future__ import annotations

import pytest

from kb_mcp.config import Settings


@pytest.fixture
def settings() -> Settings:
    return Settings(
        milvus_uri="http://localhost:19530",
        milvus_database="test_database",
        milvus_collection_prefix="lightrag",
        milvus_model_tag="bge_m3",
        neo4j_uri="bolt://localhost:7687",
        neo4j_label="lightrag",
        dimension=1024,
        top_k_max=100,
        max_ids=1000,
        vector_batch=256,
        timezone="Asia/Shanghai",
    )
