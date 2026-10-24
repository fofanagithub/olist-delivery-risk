# ADR 0001 — Land raw data as TEXT, behind explicit contracts

**Status:** accepted

## Context
Source files are CSV exports with known defects: leading zeros lost in zip codes, a UTF-8 BOM in
one file, quoted multi-line review comments, typos in column names (`product_name_lenght`).
Typed loads (`COPY` into `timestamp`/`numeric` columns) fail on the first bad value and lose the
original representation.

## Decision
* `raw.*` tables have one `text` column per source column, in file order, plus lineage columns
  (`_batch_id`, `_source_file`, `_source_sha256`, `_loaded_at`).
* Every file has a **contract** (`src/olist/ingestion/contracts.py`): table, exact header, pinned
  SHA-256 and a URL pinned to an immutable upstream commit.
* A load is one transaction (`COPY` into a temp table → `TRUNCATE` + `INSERT`), reconciled
  (records parsed by a real CSV parser == rows inserted) and audited in `audit.load_log`.
  Unchanged files (same checksum) are skipped.
* All typing, cleaning and de-duplication happen in dbt staging models, where they are tested.

## Consequences
* Ingestion never fails on a value; it fails only on *structural* drift (header, row count), which
  is exactly when a human should look.
* Re-runs are free and safe (idempotent); every warehouse row is traceable to a file and a load.
* Cost: one extra copy through a temp table (1.2 M rows load in ~8 s, acceptable).
