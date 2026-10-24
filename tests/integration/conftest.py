"""Integration fixtures: a throw-away PostgreSQL database per test session."""

from __future__ import annotations

import os
import uuid

import psycopg
import pytest

from olist.settings import Settings


@pytest.fixture(scope="session")
def pg_settings() -> Settings:
    base = Settings()
    name = f"olist_test_{uuid.uuid4().hex[:8]}"
    try:
        admin = psycopg.connect(base.pg_dsn, autocommit=True, connect_timeout=3)
    except psycopg.OperationalError as exc:
        if os.environ.get("CI"):
            raise
        pytest.skip(f"PostgreSQL not reachable: {exc}")
    admin.execute(f'create database "{name}"')
    try:
        yield base.model_copy(update={"pg_database": name})
    finally:
        admin.execute(f'drop database "{name}" with (force)')
        admin.close()


@pytest.fixture
def conn(pg_settings: Settings):
    with psycopg.connect(pg_settings.pg_dsn, autocommit=True) as c:
        yield c
