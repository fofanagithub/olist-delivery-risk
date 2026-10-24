"""Load source CSV files into the `raw` schema of PostgreSQL.

Design principles
-----------------
* **Raw is a faithful copy.** Every source column lands as TEXT, exactly as delivered.
  Typing, cleaning and de-duplication happen downstream in dbt, where they are versioned,
  tested and documented. A malformed date can therefore never break ingestion.
* **Contract-checked.** The file header must match the contract column-for-column;
  any drift aborts the load before a single row is written.
* **Atomic and idempotent.** Each table is replaced inside one transaction
  (`TRUNCATE` + `INSERT`), so readers see either the previous snapshot or the new one,
  never a partial state. Re-running with an unchanged file is a no-op (checksum match).
* **Reconciled.** Rows read from the file (parsed with a real CSV parser, so quoted
  multi-line review comments are counted correctly) must equal rows inserted, otherwise
  the transaction is rolled back.
* **Auditable.** Every attempt - success, skip or failure - is written to
  `audit.load_log` with its batch id, checksum and row counts. Each raw row carries its
  `_batch_id`, `_source_file` and `_loaded_at` for lineage.
"""

from __future__ import annotations

import csv
import logging
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import psycopg
from psycopg import sql

from olist.ingestion.contracts import CONTRACTS, RAW_SCHEMA, SourceContract
from olist.ingestion.download import sha256_of

log = logging.getLogger(__name__)

_COPY_CHUNK = 1 << 20
LINEAGE_COLUMNS = ("_batch_id", "_source_file", "_source_sha256", "_loaded_at")


class SchemaDriftError(RuntimeError):
    """The file header or the target table no longer matches the contract."""


class ReconciliationError(RuntimeError):
    """Rows inserted differ from rows read in the source file."""


@dataclass(frozen=True, slots=True)
class LoadResult:
    table: str
    status: str  # success | skipped | failed
    source_rows: int | None
    loaded_rows: int | None
    batch_id: uuid.UUID


AUDIT_DDL = """
create schema if not exists audit;
create table if not exists audit.load_log (
    batch_id       uuid        primary key,
    table_name     text        not null,
    source_file    text        not null,
    source_sha256  text        not null,
    source_rows    bigint,
    loaded_rows    bigint,
    status         text        not null check (status in ('success', 'skipped', 'failed')),
    error          text,
    started_at     timestamptz not null,
    finished_at    timestamptz not null default now()
);
create index if not exists load_log_table_finished_idx
    on audit.load_log (table_name, finished_at desc);
"""


def ensure_schemas(conn: psycopg.Connection) -> None:
    conn.execute(sql.SQL("create schema if not exists {}").format(sql.Identifier(RAW_SCHEMA)))
    conn.execute(AUDIT_DDL)


def read_header(path: Path) -> tuple[str, ...]:
    # utf-8-sig strips the BOM present in product_category_name_translation.csv
    with path.open(newline="", encoding="utf-8-sig") as fh:
        return tuple(next(csv.reader(fh)))


def count_records(path: Path) -> int:
    """Number of CSV records excluding the header (multi-line quoted fields count once)."""
    with path.open(newline="", encoding="utf-8-sig") as fh:
        return sum(1 for _ in csv.reader(fh)) - 1


def _ensure_raw_table(conn: psycopg.Connection, contract: SourceContract) -> None:
    columns = [sql.SQL("{} text").format(sql.Identifier(c)) for c in contract.columns]
    columns += [
        sql.SQL("_batch_id uuid not null"),
        sql.SQL("_source_file text not null"),
        sql.SQL("_source_sha256 text not null"),
        sql.SQL("_loaded_at timestamptz not null"),
    ]
    conn.execute(
        sql.SQL("create table if not exists {}.{} ({})").format(
            sql.Identifier(RAW_SCHEMA), sql.Identifier(contract.table), sql.SQL(", ").join(columns)
        )
    )
    existing = tuple(
        r[0]
        for r in conn.execute(
            """
            select column_name from information_schema.columns
            where table_schema = %s and table_name = %s order by ordinal_position
            """,
            (RAW_SCHEMA, contract.table),
        )
    )
    expected = (*contract.columns, *LINEAGE_COLUMNS)
    if existing != expected:
        raise SchemaDriftError(
            f"{contract.qualified_table} columns {existing} differ from contract {expected}; "
            "migrate or drop the raw table explicitly."
        )


def _already_loaded(conn: psycopg.Connection, contract: SourceContract, checksum: str) -> bool:
    row = conn.execute(
        """
        select source_sha256 from audit.load_log
        where table_name = %s and status = 'success'
        order by finished_at desc limit 1
        """,
        (contract.table,),
    ).fetchone()
    return row is not None and row[0] == checksum


def _audit(conn: psycopg.Connection, **fields: object) -> None:
    conn.execute(
        """
        insert into audit.load_log
            (batch_id, table_name, source_file, source_sha256, source_rows, loaded_rows,
             status, error, started_at)
        values (%(batch_id)s, %(table_name)s, %(source_file)s, %(source_sha256)s,
                %(source_rows)s, %(loaded_rows)s, %(status)s, %(error)s, %(started_at)s)
        """,
        fields,
    )


def load_file(
    conn: psycopg.Connection, contract: SourceContract, path: Path, *, force: bool = False
) -> LoadResult:
    """Load one file. `conn` must be in autocommit mode so each block is its own transaction."""
    if not conn.autocommit:
        raise ValueError("load_file requires an autocommit connection")
    batch_id = uuid.uuid4()
    started_at = datetime.now(UTC)
    checksum = sha256_of(path)
    audit = {
        "batch_id": batch_id,
        "table_name": contract.table,
        "source_file": path.name,
        "source_sha256": checksum,
        "started_at": started_at,
    }

    with conn.transaction():
        ensure_schemas(conn)
        _ensure_raw_table(conn, contract)
        if not force and _already_loaded(conn, contract, checksum):
            _audit(conn, **audit, source_rows=None, loaded_rows=None, status="skipped", error=None)
            log.info("%-34s unchanged (sha256 match) - skipped", contract.qualified_table)
            return LoadResult(contract.table, "skipped", None, None, batch_id)

    cols = sql.SQL(", ").join(map(sql.Identifier, contract.columns))
    stage = sql.Identifier(f"_stage_{contract.table}")
    source_rows: int | None = None
    try:
        header = read_header(path)
        if header != contract.columns:
            raise SchemaDriftError(f"{path.name}: header {header} != contract {contract.columns}")
        source_rows = count_records(path)

        with conn.transaction():
            conn.execute(
                sql.SQL("create temp table {} ({}) on commit drop").format(
                    stage,
                    sql.SQL(", ").join(
                        sql.SQL("{} text").format(sql.Identifier(c)) for c in contract.columns
                    ),
                )
            )
            copy_stmt = sql.SQL("copy {} ({}) from stdin with (format csv, header true)").format(
                stage, cols
            )
            with conn.cursor() as cur:
                with cur.copy(copy_stmt) as copy, path.open("rb") as fh:
                    while chunk := fh.read(_COPY_CHUNK):
                        copy.write(chunk)

                cur.execute(
                    sql.SQL("truncate table {}.{}").format(
                        sql.Identifier(RAW_SCHEMA), sql.Identifier(contract.table)
                    )
                )
                cur.execute(
                    sql.SQL(
                        "insert into {}.{} ({}, _batch_id, _source_file, _source_sha256,"
                        " _loaded_at) select {}, %s, %s, %s, now() from {}"
                    ).format(
                        sql.Identifier(RAW_SCHEMA),
                        sql.Identifier(contract.table),
                        cols,
                        cols,
                        stage,
                    ),
                    (batch_id, path.name, checksum),
                )
                loaded_rows = cur.rowcount

            if loaded_rows != source_rows:
                raise ReconciliationError(
                    f"{contract.qualified_table}: {source_rows} records in file, "
                    f"{loaded_rows} inserted"
                )
            _audit(
                conn,
                **audit,
                source_rows=source_rows,
                loaded_rows=loaded_rows,
                status="success",
                error=None,
            )
    except Exception as exc:
        with conn.transaction():
            _audit(
                conn,
                **audit,
                source_rows=source_rows,
                loaded_rows=None,
                status="failed",
                error=f"{type(exc).__name__}: {exc}",
            )
        raise

    # Fresh planner statistics: downstream dbt models join on these tables immediately.
    conn.execute(
        sql.SQL("analyze {}.{}").format(sql.Identifier(RAW_SCHEMA), sql.Identifier(contract.table))
    )
    log.info("%-34s loaded %9d rows (batch %s)", contract.qualified_table, loaded_rows, batch_id)
    return LoadResult(contract.table, "success", source_rows, loaded_rows, batch_id)


def load_all(conn: psycopg.Connection, data_dir: Path, *, force: bool = False) -> list[LoadResult]:
    missing = [c.filename for c in CONTRACTS if not (data_dir / c.filename).exists()]
    if missing:
        raise FileNotFoundError(f"missing source files in {data_dir}: {missing}")
    return [load_file(conn, c, data_dir / c.filename, force=force) for c in CONTRACTS]
