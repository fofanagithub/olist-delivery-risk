from pathlib import Path

import pytest

from olist.ingestion.contracts import CONTRACTS_BY_TABLE
from olist.ingestion.load import SchemaDriftError, load_all, load_file

pytestmark = pytest.mark.integration
FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "olist_sample"


def test_full_load_reconciles_and_is_idempotent(conn):
    first = load_all(conn, FIXTURES)
    assert all(r.status == "success" and r.loaded_rows == r.source_rows for r in first)
    n_orders = conn.execute("select count(*) from raw.orders").fetchone()[0]
    assert n_orders == next(r.loaded_rows for r in first if r.table == "orders")

    second = load_all(conn, FIXTURES)
    assert {r.status for r in second} == {"skipped"}
    assert conn.execute("select count(*) from raw.orders").fetchone()[0] == n_orders

    statuses = dict(
        conn.execute("select status, count(*) from audit.load_log group by 1").fetchall()
    )
    assert statuses == {"success": len(first), "skipped": len(second)}


def test_lineage_columns_are_populated(conn):
    load_all(conn, FIXTURES)
    row = conn.execute(
        "select count(distinct _batch_id), bool_and(_source_sha256 ~ '^[0-9a-f]{64}$') "
        "from raw.sellers"
    ).fetchone()
    assert row == (1, True)


def test_header_drift_is_rejected_and_audited(conn, tmp_path):
    contract = CONTRACTS_BY_TABLE["sellers"]
    bad = tmp_path / contract.filename
    bad.write_text("seller_id,zip,seller_city,seller_state\nx,1,a,SP\n", encoding="utf-8")
    before = (
        conn.execute("select count(*) from raw.sellers").fetchone()[0] if _exists(conn) else None
    )
    with pytest.raises(SchemaDriftError):
        load_file(conn, contract, bad, force=True)
    failed = conn.execute(
        "select count(*) from audit.load_log where table_name = 'sellers' and status = 'failed'"
    ).fetchone()[0]
    assert failed >= 1
    if before is not None:  # the previous snapshot is untouched
        assert conn.execute("select count(*) from raw.sellers").fetchone()[0] == before


def test_quoted_multiline_reviews_survive_the_round_trip(conn):
    load_all(conn, FIXTURES)
    n_multiline = conn.execute(
        "select count(*) from raw.order_reviews "
        "where review_comment_message like '%' || chr(10) || '%'"
    ).fetchone()[0]
    assert n_multiline > 0


def _exists(conn) -> bool:
    return conn.execute("select to_regclass('raw.sellers') is not null").fetchone()[0]
