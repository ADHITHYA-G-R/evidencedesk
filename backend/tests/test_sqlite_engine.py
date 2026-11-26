"""Regression tests for SQLite engine configuration and transaction modes."""

from __future__ import annotations

import sqlite3
import threading
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest
from sqlalchemy import create_engine, event, func, select, text, update
from sqlalchemy.engine import URL, Engine
from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy.orm import Session, sessionmaker

from app.db import session as db_session
from app.db.base import Base
from app.db.models.chunk import DocumentChunk
from app.db.models.document import Document, DocumentStatus
from app.db.session import (
    SQLITE_READ_TRANSACTION,
    SQLITE_TRANSACTION_MODE_OPTION,
    ReadOnlySessionError,
    configure_sqlite_engine,
    create_database_engine,
    create_read_session_factory,
    create_write_session_factory,
)

THREAD_TIMEOUT_SECONDS = 10


def _file_url(path: Path) -> URL:
    return URL.create("sqlite", database=str(path))


def _record_begin_statements(engine: Engine) -> list[str]:
    statements: list[str] = []

    @event.listens_for(engine, "before_cursor_execute")
    def _trace(conn, cursor, statement, parameters, context, executemany):  # noqa: ANN001
        if statement.strip().upper().startswith("BEGIN"):
            statements.append(statement.strip().upper())

    return statements


def _new_document(document_id: str | None = None) -> Document:
    document_id = document_id or str(uuid.uuid4())
    return Document(
        id=document_id,
        filename="probe.pdf",
        storage_path=f"data/uploads/{document_id}.pdf",
        sha256="0" * 64,
        file_size_bytes=1,
        status=DocumentStatus.UPLOADED,
    )


@pytest.fixture
def schema_engine(tmp_path: Path) -> Iterator[Engine]:
    """File-backed engine with the application schema and a short busy timeout.

    The 1-second timeout bounds every lock wait: if a read transaction ever
    reserved the write lock again, writers would fail fast instead of hanging.
    """
    engine = create_database_engine(
        _file_url(tmp_path / "schema.db"),
        connect_args={"timeout": 1.0},
    )
    Base.metadata.create_all(bind=engine)
    try:
        yield engine
    finally:
        engine.dispose()


def _count_documents(session: Session) -> int:
    return session.execute(select(func.count()).select_from(Document)).scalar_one()


def test_configure_sqlite_engine_is_idempotent(tmp_path: Path) -> None:
    """Calling configure twice must not emit duplicate BEGIN IMMEDIATE."""
    database_path = tmp_path / "idempotent.db"
    engine = create_engine(
        f"sqlite:///{database_path}",
        connect_args={"check_same_thread": False, "timeout": 30},
    )
    configure_sqlite_engine(engine)
    configure_sqlite_engine(engine)
    begins = _record_begin_statements(engine)

    SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    database: Session = SessionLocal()
    try:
        database.execute(text("CREATE TABLE ping (id INTEGER PRIMARY KEY)"))
        database.execute(text("INSERT INTO ping (id) VALUES (1)"))
        database.commit()
        value = database.execute(text("SELECT id FROM ping")).scalar()
        assert value == 1
        assert database.execute(text("PRAGMA foreign_keys")).scalar() == 1
        assert database.execute(text("PRAGMA journal_mode")).scalar() == "wal"
    finally:
        database.close()
        engine.dispose()
    assert begins == ["BEGIN IMMEDIATE", "BEGIN IMMEDIATE"]


def test_configure_sqlite_engine_skips_non_sqlite_dialects() -> None:
    """PostgreSQL (and other) engines must not receive SQLite listeners."""

    class _Dialect:
        name = "postgresql"

    class _Engine:
        dialect = _Dialect()

    engine = _Engine()
    configured = configure_sqlite_engine(engine)  # type: ignore[arg-type]
    assert configured is engine
    assert not getattr(engine, "_evidencedesk_sqlite_configured", False)


def test_create_database_engine_applies_no_sqlite_options_to_postgresql(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded: dict[str, object] = {}

    class _Dialect:
        name = "postgresql"

    class _FakeEngine:
        dialect = _Dialect()

    def _fake_create_engine(url, **kwargs):  # noqa: ANN001, ANN003, ANN202
        recorded["url"] = url
        recorded["kwargs"] = kwargs
        return _FakeEngine()

    monkeypatch.setattr(db_session, "create_engine", _fake_create_engine)

    engine = create_database_engine("postgresql+psycopg://user:pw@db.internal/evidencedesk")

    assert "connect_args" not in recorded["kwargs"]
    assert recorded["url"].get_backend_name() == "postgresql"
    assert not getattr(engine, "_evidencedesk_sqlite_configured", False)


def test_foreign_keys_enforced_on_every_connection(schema_engine: Engine) -> None:
    write_factory = create_write_session_factory(schema_engine)
    read_factory = create_read_session_factory(schema_engine)

    # Hold three sessions open at once so they use distinct pooled connections.
    # Only one may be a writer: a second BEGIN IMMEDIATE would wait for the lock.
    with write_factory() as writer, read_factory() as first, read_factory() as second:
        sessions = (writer, first, second)
        connection_ids = {
            id(session.connection().connection.dbapi_connection)
            for session in sessions
        }
        assert len(connection_ids) == 3
        for session in sessions:
            assert session.execute(text("PRAGMA foreign_keys")).scalar() == 1
        second.rollback()
        first.rollback()
        writer.rollback()

    with write_factory() as database:
        database.add(
            DocumentChunk(
                id=str(uuid.uuid4()),
                document_id=str(uuid.uuid4()),
                chunk_index=0,
                page_number=1,
                text="orphan chunk",
                token_count=2,
            )
        )
        with pytest.raises(IntegrityError, match="FOREIGN KEY"):
            database.commit()


def test_wal_enabled_for_file_backed_database(tmp_path: Path) -> None:
    database_path = tmp_path / "wal.db"
    engine = create_database_engine(_file_url(database_path))
    try:
        with create_write_session_factory(engine)() as writer:
            assert writer.execute(text("PRAGMA journal_mode")).scalar() == "wal"
        with create_read_session_factory(engine)() as reader:
            assert reader.execute(text("PRAGMA journal_mode")).scalar() == "wal"
    finally:
        engine.dispose()

    # WAL persists in the file; a fresh engine re-applies configuration as a no-op.
    second = configure_sqlite_engine(create_database_engine(_file_url(database_path)))
    try:
        with second.connect() as connection:
            assert connection.exec_driver_sql("PRAGMA journal_mode").scalar() == "wal"
    finally:
        second.dispose()

    with sqlite3.connect(database_path) as raw:
        assert raw.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    raw.close()


def test_in_memory_database_skips_wal_and_keeps_foreign_keys() -> None:
    engine = create_database_engine("sqlite://")
    try:
        write_factory = create_write_session_factory(engine)
        read_factory = create_read_session_factory(engine)
        with write_factory() as writer:
            assert writer.execute(text("PRAGMA journal_mode")).scalar() == "memory"
            assert writer.execute(text("PRAGMA foreign_keys")).scalar() == 1
            writer.execute(text("CREATE TABLE ping (id INTEGER PRIMARY KEY)"))
            writer.execute(text("INSERT INTO ping (id) VALUES (1)"))
            writer.commit()
        with read_factory() as reader:
            assert reader.execute(text("SELECT id FROM ping")).scalar() == 1
            with pytest.raises(OperationalError, match="readonly"):
                reader.execute(text("INSERT INTO ping (id) VALUES (2)"))
    finally:
        engine.dispose()


class _FakeCursor:
    """Scripted cursor for ``_enable_sqlite_wal``.

    ``mode_after_failure`` is what a re-read of ``PRAGMA journal_mode`` returns
    once ``journal_mode=WAL`` has raised (another connection may have switched
    the database meanwhile); ``recheck_error`` makes that re-read raise.
    """

    def __init__(
        self,
        current_mode: str,
        *,
        set_result: str | None,
        set_error: bool,
        mode_after_failure: str | None = None,
        recheck_error: bool = False,
        switch_failures: int | None = None,
        error_message: str = "database is locked",
    ) -> None:
        self.current_mode = current_mode
        self.set_result = set_result
        # ``switch_failures`` bounds how often the switch raises; ``set_error``
        # alone means it always raises.
        self.switch_failures = (
            switch_failures if switch_failures is not None else (10**6 if set_error else 0)
        )
        self.mode_after_failure = mode_after_failure
        self.recheck_error = recheck_error
        self.error_message = error_message
        self.statements: list[str] = []
        self._failed = False

    def execute(self, statement: str) -> _FakeCursor:
        self._last = statement
        self.statements.append(statement)
        if statement == "PRAGMA journal_mode=WAL" and self.switch_failures > 0:
            self.switch_failures -= 1
            self._failed = True
            raise sqlite3.OperationalError(self.error_message)
        if statement == "PRAGMA journal_mode" and self._failed and self.recheck_error:
            raise sqlite3.OperationalError("database is locked")
        return self

    def fetchone(self) -> tuple[str]:
        if self._last == "PRAGMA journal_mode=WAL":
            return (self.set_result or self.current_mode,)
        if self._failed and self.mode_after_failure is not None:
            return (self.mode_after_failure,)
        return (self.current_mode,)


@pytest.mark.parametrize(
    ("set_result", "set_error"),
    [("delete", False), (None, True)],
    ids=["sqlite-declines-wal", "sqlite-raises"],
)
def test_wal_unavailability_is_reported_not_fatal(
    monkeypatch: pytest.MonkeyPatch,
    set_result: str | None,
    set_error: bool,
) -> None:
    warnings: list[str] = []
    monkeypatch.setattr(
        db_session.logger,
        "warning",
        lambda message, *args: warnings.append(message % args),
    )

    cursor = _FakeCursor("delete", set_result=set_result, set_error=set_error)
    assert db_session._enable_sqlite_wal(cursor) == "delete"  # type: ignore[arg-type]
    assert len(warnings) == 1
    assert "WAL" in warnings[0]


def _capture_wal_warnings(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    warnings: list[str] = []
    monkeypatch.setattr(
        db_session.logger,
        "warning",
        lambda message, *args: warnings.append(message % args),
    )
    return warnings


def test_busy_wal_switch_is_retried_once_and_not_reported_when_it_then_succeeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Losing the race while the winner is mid-switch is not a WAL failure."""
    warnings = _capture_wal_warnings(monkeypatch)
    cursor = _FakeCursor(
        "delete", set_result="wal", set_error=False, switch_failures=1
    )

    assert db_session._enable_sqlite_wal(cursor) == "wal"  # type: ignore[arg-type]
    assert warnings == []
    assert cursor.statements == [
        "PRAGMA journal_mode",
        "PRAGMA journal_mode=WAL",
        "PRAGMA journal_mode=WAL",
    ]


def test_wal_failure_is_not_reported_when_the_recheck_shows_wal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    warnings = _capture_wal_warnings(monkeypatch)
    cursor = _FakeCursor(
        "delete", set_result=None, set_error=True, mode_after_failure="wal"
    )

    assert db_session._enable_sqlite_wal(cursor) == "wal"  # type: ignore[arg-type]
    assert warnings == []
    # Bounded: initial read, switch, one retry, one re-read. No loop, no sleep.
    assert cursor.statements == [
        "PRAGMA journal_mode",
        "PRAGMA journal_mode=WAL",
        "PRAGMA journal_mode=WAL",
        "PRAGMA journal_mode",
    ]


def test_wal_failure_is_reported_with_the_rechecked_mode_when_wal_is_really_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    warnings = _capture_wal_warnings(monkeypatch)
    cursor = _FakeCursor(
        "delete", set_result=None, set_error=True, mode_after_failure="truncate"
    )

    assert db_session._enable_sqlite_wal(cursor) == "truncate"  # type: ignore[arg-type]
    assert len(warnings) == 1
    assert "WAL" in warnings[0]
    assert "truncate" in warnings[0]
    assert len(cursor.statements) == 4


def test_wal_failure_is_reported_when_the_recheck_also_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    warnings = _capture_wal_warnings(monkeypatch)
    cursor = _FakeCursor("delete", set_result=None, set_error=True, recheck_error=True)

    assert db_session._enable_sqlite_wal(cursor) == "delete"  # type: ignore[arg-type]
    assert len(warnings) == 1
    assert len(cursor.statements) == 4


def test_non_contention_wal_failure_is_not_retried_and_is_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    warnings = _capture_wal_warnings(monkeypatch)
    cursor = _FakeCursor(
        "delete",
        set_result=None,
        set_error=True,
        error_message="attempt to write a readonly database",
    )

    assert db_session._enable_sqlite_wal(cursor) == "delete"  # type: ignore[arg-type]
    assert len(warnings) == 1
    assert cursor.statements == [
        "PRAGMA journal_mode",
        "PRAGMA journal_mode=WAL",
        "PRAGMA journal_mode",
    ]


def test_wal_already_enabled_skips_the_switch_entirely(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    warnings = _capture_wal_warnings(monkeypatch)
    cursor = _FakeCursor("wal", set_result=None, set_error=False)

    assert db_session._enable_sqlite_wal(cursor) == "wal"  # type: ignore[arg-type]
    assert cursor.statements == ["PRAGMA journal_mode"]
    assert warnings == []


def test_many_engines_initializing_a_new_database_concurrently_all_end_in_wal(
    tmp_path: Path,
) -> None:
    """Real SQLite: simultaneous first connections to a database not yet in WAL.

    Asserts only outcomes that are deterministic: no connection errors, every
    connection that finished initialization sees WAL, and the database file ends
    in WAL. Whether a loser of the race logs the fallback warning depends on
    timing, so the warning decision itself is covered by the scripted-cursor
    tests above.
    """
    database_path = tmp_path / "race.db"
    with sqlite3.connect(database_path) as raw:
        raw.execute("CREATE TABLE seed (id INTEGER)")
    raw.close()

    worker_count = 12
    barrier = threading.Barrier(worker_count)
    errors: list[BaseException] = []
    modes: list[str] = []

    def _worker() -> None:
        engine = create_database_engine(
            _file_url(database_path), connect_args={"timeout": 10.0}
        )
        try:
            barrier.wait(THREAD_TIMEOUT_SECONDS)
            with engine.connect() as connection:
                modes.append(connection.exec_driver_sql("PRAGMA journal_mode").scalar())
        except BaseException as exc:  # noqa: BLE001 - surfaced by assertion below
            errors.append(exc)
        finally:
            engine.dispose()

    threads = [threading.Thread(target=_worker) for _ in range(worker_count)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(THREAD_TIMEOUT_SECONDS * 3)

    assert not any(thread.is_alive() for thread in threads)
    assert not errors
    assert len(modes) == worker_count
    with sqlite3.connect(database_path) as raw:
        assert raw.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    raw.close()


def test_read_transaction_does_not_reserve_write_lock(schema_engine: Engine) -> None:
    """An open read transaction must not block a writer from committing.

    Two properties are asserted. Read transactions begin with ``BEGIN DEFERRED``
    and so take no write reservation: under the previous behaviour (BEGIN
    IMMEDIATE for every transaction) the writer's own ``BEGIN IMMEDIATE`` would
    fail with "database is locked" after the 1-second busy timeout. And the
    writer's *commit* succeeds while the older read snapshot is still open,
    which relies on WAL (in the rollback-journal mode that commit is blocked by
    the open reader), so the journal mode is asserted as well.
    """
    begins = _record_begin_statements(schema_engine)
    reader = create_read_session_factory(schema_engine)()
    writer = create_write_session_factory(schema_engine)()
    try:
        assert reader.execute(text("PRAGMA journal_mode")).scalar() == "wal"
        reader.rollback()
        begins.clear()
        assert _count_documents(reader) == 0
        assert reader.in_transaction()

        writer.add(_new_document())
        writer.commit()

        # WAL snapshot isolation: the open read transaction still sees its snapshot.
        assert _count_documents(reader) == 0
        reader.rollback()
        assert _count_documents(reader) == 1
    finally:
        reader.close()
        writer.close()

    assert begins[:2] == ["BEGIN DEFERRED", "BEGIN IMMEDIATE"]


def test_reads_proceed_while_writer_holds_open_transaction(schema_engine: Engine) -> None:
    """A read session is neither blocked by an open writer nor shown its changes.

    While another thread holds an uncommitted write transaction, a read session
    returns promptly with the last committed state, and sees the new row only
    after the writer commits. This is an isolation check that also holds in the
    rollback-journal mode, so it does not by itself demonstrate WAL; the
    WAL-dependent behaviour (a writer committing while an older reader is open)
    is asserted by test_read_transaction_does_not_reserve_write_lock.
    """
    writer_factory = create_write_session_factory(schema_engine)
    read_factory = create_read_session_factory(schema_engine)
    writer_holding = threading.Event()
    release_writer = threading.Event()
    writer_errors: list[BaseException] = []

    def _writer() -> None:
        try:
            with writer_factory() as writer:
                writer.add(_new_document())
                writer.flush()
                writer_holding.set()
                if not release_writer.wait(THREAD_TIMEOUT_SECONDS):
                    raise TimeoutError("writer was never released")
                writer.commit()
        except BaseException as exc:  # noqa: BLE001 - surfaced by assertion below
            writer_errors.append(exc)
            writer_holding.set()

    thread = threading.Thread(target=_writer)
    thread.start()
    try:
        assert writer_holding.wait(THREAD_TIMEOUT_SECONDS)
        assert not writer_errors
        assert thread.is_alive()

        with read_factory() as reader:
            assert _count_documents(reader) == 0
    finally:
        release_writer.set()
        thread.join(THREAD_TIMEOUT_SECONDS)

    assert not thread.is_alive()
    assert not writer_errors
    with read_factory() as reader:
        assert _count_documents(reader) == 1


def test_write_transactions_remain_serialized(tmp_path: Path) -> None:
    engine = create_database_engine(
        _file_url(tmp_path / "serialized.db"),
        connect_args={"timeout": 0.2},
    )
    Base.metadata.create_all(bind=engine)
    write_factory = create_write_session_factory(engine)
    first = write_factory()
    second = write_factory()
    try:
        first.add(_new_document())
        first.flush()

        second.add(_new_document())
        with pytest.raises(OperationalError, match="database is locked") as excinfo:
            second.flush()
        assert excinfo.value.statement == "BEGIN IMMEDIATE"
        second.rollback()

        first.commit()
        assert _count_documents(second) == 1
    finally:
        first.close()
        second.close()
        engine.dispose()


def test_read_session_rejects_orm_writes(schema_engine: Engine) -> None:
    read_factory = create_read_session_factory(schema_engine)
    write_factory = create_write_session_factory(schema_engine)
    document = _new_document()

    with read_factory() as reader:
        reader.add(document)
        with pytest.raises(ReadOnlySessionError):
            reader.commit()
        reader.rollback()

        with pytest.raises(ReadOnlySessionError):
            reader.execute(update(Document).values(filename="changed.pdf"))
        reader.rollback()

    with write_factory() as database:
        assert database.get(Document, document.id) is None


def test_read_session_query_only_blocks_raw_sql_writes(schema_engine: Engine) -> None:
    read_factory = create_read_session_factory(schema_engine)
    document_id = str(uuid.uuid4())

    with read_factory() as reader:
        assert reader.execute(text("PRAGMA query_only")).scalar() == 1
        with pytest.raises(OperationalError, match="readonly"):
            reader.execute(
                text(
                    "INSERT INTO documents "
                    "(id, filename, storage_path, sha256, file_size_bytes, status) "
                    "VALUES (:id, 'raw.pdf', 'data/uploads/raw.pdf', 'x', 1, 'uploaded')"
                ),
                {"id": document_id},
            )
        reader.rollback()

    with create_write_session_factory(schema_engine)() as database:
        assert database.get(Document, document_id) is None


def test_query_only_does_not_leak_into_later_write_transactions(tmp_path: Path) -> None:
    engine = create_database_engine(
        _file_url(tmp_path / "single-connection.db"),
        pool_size=1,
        max_overflow=0,
    )
    Base.metadata.create_all(bind=engine)
    try:
        with create_read_session_factory(engine)() as reader:
            assert reader.execute(text("PRAGMA query_only")).scalar() == 1
            read_connection_id = id(reader.connection().connection.dbapi_connection)

        with create_write_session_factory(engine)() as writer:
            write_connection_id = id(writer.connection().connection.dbapi_connection)
            assert writer.execute(text("PRAGMA query_only")).scalar() == 0
            writer.add(_new_document())
            writer.commit()
            assert _count_documents(writer) == 1

        assert read_connection_id == write_connection_id
    finally:
        engine.dispose()


def test_module_session_factories_have_explicit_modes() -> None:
    write_bind = db_session.SessionLocal.kw["bind"]
    read_bind = db_session.ReadSessionLocal.kw["bind"]

    assert SQLITE_TRANSACTION_MODE_OPTION not in write_bind.get_execution_options()
    assert (
        read_bind.get_execution_options()[SQLITE_TRANSACTION_MODE_OPTION]
        == SQLITE_READ_TRANSACTION
    )
