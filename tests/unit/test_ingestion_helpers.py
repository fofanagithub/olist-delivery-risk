from pathlib import Path

from olist.ingestion.download import sha256_of
from olist.ingestion.load import count_records, read_header


def test_header_strips_utf8_bom(tmp_path: Path):
    f = tmp_path / "t.csv"
    f.write_bytes("﻿a,b\n1,2\n".encode())
    assert read_header(f) == ("a", "b")


def test_quoted_multiline_fields_count_as_one_record(tmp_path: Path):
    # Olist review comments contain line breaks inside quotes: `wc -l` over-counts them.
    f = tmp_path / "t.csv"
    f.write_text('id,comment\n1,"first line\nsecond line"\n2,plain\n', encoding="utf-8")
    assert count_records(f) == 2
    assert len(f.read_text().splitlines()) == 4


def test_sha256_matches_known_digest(tmp_path: Path):
    f = tmp_path / "t.txt"
    f.write_bytes(b"abc")
    assert sha256_of(f) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
