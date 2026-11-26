"""Database engine, SQLite transaction modes, and session factories.

Two session factories with explicit responsibilities:

- ``SessionLocal`` (write): any work that may modify data, including all
  document ingestion and processing. On SQLite each transaction starts with
  ``BEGIN IMMEDIATE``, taking the single write lock up front so conditional
  claim/replace updates are serialized.
- ``ReadSessionLocal`` (read-only): retrieval and inspection. On SQLite each
  transaction starts with ``BEGIN DEFERRED`` under ``PRAGMA query_only``, so it
  never reserves the write lock and cannot persist changes.

Busy-timeout limitation: writers (including the processing-lease heartbeat,
which renews through a normal write transaction) wait up to
``settings.sqlite_busy_timeout_seconds`` for the write lock. A wait that
exceeds it fails the renewal, and the processing attempt then treats its lease
as lost even if the lease row is still valid. See the setting in
``app.core.config`` for the recommended bound; it is documented, not enforced.
"""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Generator
from typing import Any

from sqlalchemy import create_engine, event
from sqlalchemy.engine import URL, Engine, make_url
from sqlalchemy.orm import ORMExecuteState, Session, sessionmaker

from app.core.config import settings
from app.db.url import (
    DEFAULT_DATABASE_PATH,
    default_database_url,
    get_database_url,
    is_sqlite_memory_url,
)

logger = logging.getLogger(__name__)

SQLITE_TRANSACTION_MODE_OPTION = "evidencedesk_sqlite_transaction_mode"
SQLITE_WRITE_TRANSACTION = "write"
SQLITE_READ_TRANSACTION = "read"

_SQLITE_CONFIGURED_ATTR = "_evidencedesk_sqlite_configured"


class ReadOnlySessionError(RuntimeError):
    """Raised when code tries to persist changes through a read-only session."""


def _switch_to_wal(cursor: sqlite3.Cursor) -> str:
    return str(cursor.execute("PRAGMA journal_mode=WAL").fetchone()[0]).lower()


def _is_lock_contention(exc: sqlite3.Error) -> bool:
    """True when ``exc`` means another connection holds a conflicting lock."""
    code = getattr(exc, "sqlite_errorcode", None)
    if code is not None:
        return (code & 0xFF) in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)
    message = str(exc).lower()
    return "locked" in message or "busy" in message


def _enable_sqlite_wal(cursor: sqlite3.Cursor) -> str:
    """Switch a file-backed database to WAL and return the active journal mode.

    WAL is persistent in the database file, so this is a no-op once enabled.
    Failure (read-only file, locked database, unsupported filesystem) leaves
    the previous journal mode in place: correctness is unchanged, only
    reader/writer concurrency is reduced.

    When several connections open a new database at once, the losers of the
    race fail instantly with "database is locked" (SQLite refuses to wait on a
    lock upgrade that could deadlock) while the winner is still switching, and
    the database is usually in WAL a moment later. A busy/locked failure is
    therefore retried exactly once, immediately and without sleeping; the
    actual mode is then re-read before anything is logged. A warning is emitted
    only if the database is genuinely not in WAL. Other failures (for example a
    read-only file) are not retried. At most four pragmas run in total.
    """
    journal_mode = str(cursor.execute("PRAGMA journal_mode").fetchone()[0]).lower()
    if journal_mode == "wal":
        return journal_mode
    try:
        try:
            journal_mode = _switch_to_wal(cursor)
        except sqlite3.OperationalError as exc:
            if not _is_lock_contention(exc):
                raise
            journal_mode = _switch_to_wal(cursor)
    except sqlite3.Error as exc:
        try:
            actual_mode = str(
                cursor.execute("PRAGMA journal_mode").fetchone()[0]
            ).lower()
        except sqlite3.Error:
            actual_mode = journal_mode
        if actual_mode == "wal":
            return actual_mode
        logger.warning(
            "Could not enable SQLite WAL journal mode (%s); continuing with '%s'.",
            type(exc).__name__,
            actual_mode,
        )
        return actual_mode
    if journal_mode != "wal":
        logger.warning(
            "SQLite did not enable WAL journal mode; active mode is '%s'.",
            journal_mode,
        )
    return journal_mode


def configure_sqlite_engine(engine: Engine) -> Engine:
    """Apply EvidenceDesk SQLite connection and transaction behaviour.

    Per connection: pysqlite autobegin disabled, ``PRAGMA foreign_keys=ON``,
    and WAL for file-backed databases. Per transaction: ``BEGIN IMMEDIATE``
    by default, or ``BEGIN DEFERRED`` with ``PRAGMA query_only=ON`` when the
    connection carries the read execution option (see ``read_only_engine``).
    ``query_only`` is set explicitly at every begin, so a pooled connection
    last used for reading is always writable again in the next write
    transaction.

    Safe to call repeatedly on the same engine; non-SQLite engines are
    returned unchanged. Call it on base engines, not on engines derived via
    ``execution_options`` (those inherit the listeners).
    """
    if engine.dialect.name != "sqlite":
        return engine

    if getattr(engine, _SQLITE_CONFIGURED_ATTR, False):
        return engine
    setattr(engine, _SQLITE_CONFIGURED_ATTR, True)

    file_backed = not is_sqlite_memory_url(engine.url)

    @event.listens_for(engine, "connect")
    def _on_connect(dbapi_connection, _connection_record) -> None:  # noqa: ANN001
        dbapi_connection.isolation_level = None
        cursor = dbapi_connection.cursor()
        try:
            cursor.execute("PRAGMA foreign_keys=ON")
            if file_backed:
                _enable_sqlite_wal(cursor)
        finally:
            cursor.close()

    @event.listens_for(engine, "begin")
    def _on_begin(conn) -> None:  # noqa: ANN001
        mode = conn.get_execution_options().get(
            SQLITE_TRANSACTION_MODE_OPTION,
            SQLITE_WRITE_TRANSACTION,
        )
        if mode == SQLITE_READ_TRANSACTION:
            conn.exec_driver_sql("PRAGMA query_only = ON")
            conn.exec_driver_sql("BEGIN DEFERRED")
        elif mode == SQLITE_WRITE_TRANSACTION:
            conn.exec_driver_sql("PRAGMA query_only = OFF")
            conn.exec_driver_sql("BEGIN IMMEDIATE")
        else:
            raise ValueError(f"Unknown SQLite transaction mode: {mode!r}")

    return engine


def create_database_engine(url: URL | str, **engine_kwargs: Any) -> Engine:
    """Create an engine with EvidenceDesk defaults for the URL's dialect."""
    resolved_url = make_url(url)
    if resolved_url.get_backend_name() == "sqlite":
        connect_args = {
            "check_same_thread": False,
            "timeout": settings.sqlite_busy_timeout_seconds,
        }
        connect_args.update(engine_kwargs.pop("connect_args", {}))
        engine_kwargs["connect_args"] = connect_args
    return configure_sqlite_engine(create_engine(resolved_url, **engine_kwargs))


def read_only_engine(engine: Engine) -> Engine:
    """Return a view of ``engine`` whose transactions run in read mode.

    Shares the pool and listeners of ``engine``; the option is ignored by
    non-SQLite dialects.
    """
    return engine.execution_options(
        **{SQLITE_TRANSACTION_MODE_OPTION: SQLITE_READ_TRANSACTION}
    )


def _reject_flush(session: Session, _flush_context: object, _instances: object) -> None:
    raise ReadOnlySessionError("Read-only sessions cannot persist changes.")


def _reject_orm_dml(orm_execute_state: ORMExecuteState) -> None:
    if (
        orm_execute_state.is_insert
        or orm_execute_state.is_update
        or orm_execute_state.is_delete
    ):
        raise ReadOnlySessionError("Read-only sessions cannot execute DML.")


def create_write_session_factory(bind: Engine) -> sessionmaker[Session]:
    """Sessions for work that may write (SQLite: ``BEGIN IMMEDIATE``)."""
    return sessionmaker(bind=bind, autoflush=False, autocommit=False)


def create_read_session_factory(bind: Engine) -> sessionmaker[Session]:
    """Sessions for reads only (SQLite: ``BEGIN DEFERRED`` + ``query_only``).

    ORM flushes and ORM DML are rejected in Python on every dialect; on SQLite
    ``query_only`` additionally rejects raw SQL writes at the connection.
    """
    factory = sessionmaker(bind=read_only_engine(bind), autoflush=False, autocommit=False)
    event.listen(factory, "before_flush", _reject_flush)
    event.listen(factory, "do_orm_execute", _reject_orm_dml)
    return factory


DATABASE_URL: URL = get_database_url(settings)
if DATABASE_URL == default_database_url():
    DEFAULT_DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)

engine = create_database_engine(DATABASE_URL)
SessionLocal = create_write_session_factory(engine)
ReadSessionLocal = create_read_session_factory(engine)


def get_db() -> Generator[Session, None, None]:
    """Yield a request-scoped write session."""
    database = SessionLocal()
    try:
        yield database
    finally:
        database.close()


def get_read_db() -> Generator[Session, None, None]:
    """Yield a request-scoped read-only session."""
    database = ReadSessionLocal()
    try:
        yield database
    finally:
        database.close()
