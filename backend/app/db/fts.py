"""SQLite FTS5 schema helpers for lexical chunk retrieval."""

from __future__ import annotations

FTS_TABLE_NAME = "document_chunks_fts"

CREATE_FTS_TABLE_SQL = """
CREATE VIRTUAL TABLE IF NOT EXISTS document_chunks_fts USING fts5(
    chunk_id UNINDEXED,
    document_id UNINDEXED,
    text,
    tokenize='porter unicode61'
)
"""

CREATE_FTS_INSERT_TRIGGER_SQL = """
CREATE TRIGGER IF NOT EXISTS trg_document_chunks_fts_ai
AFTER INSERT ON document_chunks
BEGIN
    INSERT INTO document_chunks_fts(chunk_id, document_id, text)
    VALUES (new.id, new.document_id, new.text);
END
"""

CREATE_FTS_DELETE_TRIGGER_SQL = """
CREATE TRIGGER IF NOT EXISTS trg_document_chunks_fts_ad
AFTER DELETE ON document_chunks
BEGIN
    DELETE FROM document_chunks_fts WHERE chunk_id = old.id;
END
"""

CREATE_FTS_UPDATE_TRIGGER_SQL = """
CREATE TRIGGER IF NOT EXISTS trg_document_chunks_fts_au
AFTER UPDATE OF document_id, text ON document_chunks
BEGIN
    DELETE FROM document_chunks_fts WHERE chunk_id = old.id;
    INSERT INTO document_chunks_fts(chunk_id, document_id, text)
    VALUES (new.id, new.document_id, new.text);
END
"""

REBUILD_FTS_FROM_CHUNKS_SQL = """
DELETE FROM document_chunks_fts;
"""

BACKFILL_FTS_FROM_CHUNKS_SQL = """
INSERT INTO document_chunks_fts(chunk_id, document_id, text)
SELECT id, document_id, text FROM document_chunks
"""

DROP_FTS_OBJECTS_SQL = (
    "DROP TRIGGER IF EXISTS trg_document_chunks_fts_au",
    "DROP TRIGGER IF EXISTS trg_document_chunks_fts_ad",
    "DROP TRIGGER IF EXISTS trg_document_chunks_fts_ai",
    "DROP TABLE IF EXISTS document_chunks_fts",
)

CREATE_FTS_DDL_STATEMENTS = (
    CREATE_FTS_TABLE_SQL,
    CREATE_FTS_INSERT_TRIGGER_SQL,
    CREATE_FTS_DELETE_TRIGGER_SQL,
    CREATE_FTS_UPDATE_TRIGGER_SQL,
)
