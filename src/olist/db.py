"""Thin database helpers shared by ingestion, training and serving."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import pandas as pd
import psycopg
from sqlalchemy import Engine, create_engine

from olist.settings import Settings, get_settings


@contextmanager
def connect(
    settings: Settings | None = None, *, autocommit: bool = False
) -> Iterator[psycopg.Connection]:
    settings = settings or get_settings()
    with psycopg.connect(settings.pg_dsn, autocommit=autocommit) as conn:
        yield conn


def engine(settings: Settings | None = None) -> Engine:
    settings = settings or get_settings()
    return create_engine(settings.sqlalchemy_url, pool_pre_ping=True)


def read_sql(
    query: str, params: dict | None = None, settings: Settings | None = None
) -> pd.DataFrame:
    with engine(settings).connect() as conn:
        return pd.read_sql_query(query, conn, params=params)
