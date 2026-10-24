import re

from olist.ingestion.contracts import CONTRACTS, UPSTREAM_COMMIT


def test_one_contract_per_table_and_file():
    assert len({c.table for c in CONTRACTS}) == len(CONTRACTS)
    assert len({c.filename for c in CONTRACTS}) == len(CONTRACTS)


def test_checksums_are_sha256_hex():
    for c in CONTRACTS:
        assert re.fullmatch(r"[0-9a-f]{64}", c.sha256), c.filename


def test_urls_are_pinned_to_an_immutable_commit():
    assert re.fullmatch(r"[0-9a-f]{40}", UPSTREAM_COMMIT)
    for c in CONTRACTS:
        assert f"/{UPSTREAM_COMMIT}/" in c.url
        assert c.url.endswith(c.filename)


def test_columns_are_unique_identifiers():
    for c in CONTRACTS:
        assert len(set(c.columns)) == len(c.columns)
        assert all(re.fullmatch(r"[a-z_]+", col) for col in c.columns)
