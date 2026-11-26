"""SQLite URI URL validation and in-memory classification.

Classification and rejection are checked against actual SQLite behaviour in
temporary directories (which files get created, which journal mode applies),
not only against string comparisons.
"""

from __future__ import annotations

import os
import warnings
from collections.abc import Iterator
from pathlib import Path

import pytest
from sqlalchemy import text
from sqlalchemy.engine import make_url

from app.db.session import create_database_engine
from app.db.url import (
    DatabaseUrlError,
    describe_database_url,
    is_sqlite_memory_url,
    normalize_database_url,
)

WINDOWS_ONLY = pytest.mark.skipif(os.name != "nt", reason="Windows path semantics")
POSIX_ONLY = pytest.mark.skipif(os.name == "nt", reason="POSIX path semantics")


@pytest.fixture
def working_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An empty, isolated current working directory."""
    directory = tmp_path / "cwd"
    directory.mkdir()
    monkeypatch.chdir(directory)
    return directory


@pytest.fixture
def database_directory(tmp_path: Path) -> Path:
    directory = tmp_path / "dir with space"
    directory.mkdir()
    return directory


def _fs_uri(path: Path, prefix: str = "file:///") -> str:
    """``file:`` URI text for an absolute path (raw characters, unescaped)."""
    return prefix + path.as_posix().lstrip("/")


def _touch_database(url) -> str:
    """Open a real connection, create a table and return the journal mode."""
    engine = create_database_engine(url)
    try:
        with engine.begin() as connection:
            connection.execute(text("CREATE TABLE IF NOT EXISTS probe (id INTEGER)"))
            return connection.exec_driver_sql("PRAGMA journal_mode").scalar()
    finally:
        engine.dispose()


def _quietly(callable_):
    """SQLAlchemy warns when a URL carries arguments the driver ignores."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return callable_()


def _listing(directory: Path) -> list[str]:
    return sorted(path.name for path in directory.iterdir())


# --------------------------------------------------------------------------
# Relative / working-directory-dependent forms are rejected
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw_url",
    [
        "sqlite:///file:rel_uri.db?uri=true",
        "sqlite:///file:sub/rel_uri.db?uri=true&mode=rwc",
        "sqlite:///file:./rel_uri.db?uri=true",
        "sqlite:///rel_plain.db?uri=true",
        "sqlite:///rel_mode.db?mode=memory",
        "sqlite:///file::memory:",
    ],
)
def test_relative_destinations_are_rejected(
    raw_url: str,
    working_directory: Path,
) -> None:
    with pytest.raises(DatabaseUrlError):
        normalize_database_url(raw_url)
    assert _listing(working_directory) == []


def test_rejected_relative_uri_would_have_created_a_file_in_the_cwd(
    working_directory: Path,
) -> None:
    """Why the rule exists: SQLite really does open this against the cwd."""
    _touch_database(make_url("sqlite:///file:rel_uri.db?uri=true"))
    assert _listing(working_directory) == ["rel_uri.db"]


@WINDOWS_ONLY
@pytest.mark.parametrize(
    "raw_url",
    [
        "sqlite:///file:/rooted.db?uri=true",
        "sqlite:///file:///rooted.db?uri=true",
        "sqlite:///file:D:drive_relative.db?uri=true",
    ],
)
def test_windows_rooted_or_drive_relative_uri_paths_are_rejected(raw_url: str) -> None:
    with pytest.raises(DatabaseUrlError):
        normalize_database_url(raw_url)


@POSIX_ONLY
def test_posix_relative_uri_path_is_rejected() -> None:
    with pytest.raises(DatabaseUrlError):
        normalize_database_url("sqlite:///file:relative/x.db?uri=true")


# --------------------------------------------------------------------------
# Valid absolute file URIs
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "form",
    ["triple_slash", "single_slash", "localhost", "percent_encoded_space"],
)
def test_absolute_file_uri_forms_are_accepted_and_open_the_intended_file(
    form: str,
    database_directory: Path,
    working_directory: Path,
) -> None:
    target = database_directory / "evidence desk.db"
    posix = target.as_posix()
    # Windows drive paths need the extra slash in URIs: file:///D:/x.
    rooted = posix if posix.startswith("/") else "/" + posix
    raw_path = {
        "triple_slash": f"file://{rooted}",
        "single_slash": f"file:{rooted}",
        "localhost": f"file://localhost{rooted}",
        "percent_encoded_space": f"file://{rooted}".replace(" ", "%20"),
    }[form]

    url = normalize_database_url(f"sqlite:///{raw_path}?uri=true")

    assert url.query["uri"] == "true"
    assert _touch_database(url) == "wal"
    assert target.is_file()
    assert _listing(working_directory) == []


def test_equivalent_spellings_normalize_identically(database_directory: Path) -> None:
    target = database_directory / "x y.db"
    posix = target.as_posix()
    rooted = posix if posix.startswith("/") else "/" + posix
    spellings = [
        f"sqlite:///file://{rooted}?uri=true",
        f"sqlite:///file:{rooted}?uri=true",
        f"sqlite:///file://localhost{rooted}?uri=true",
        f"sqlite:///file://{rooted.replace(' ', '%20')}?uri=true",
        f"sqlite:///file://{rooted.replace('/', '/./', 1) if os.name != 'nt' else rooted.replace(':/', ':/./', 1)}?uri=true",
    ]

    normalized = {normalize_database_url(spelling).database for spelling in spellings}

    assert len(normalized) == 1
    assert " " not in next(iter(normalized))


def test_normalization_is_idempotent_and_keeps_uri_arguments(
    database_directory: Path,
) -> None:
    posix = (database_directory / "keep.db").as_posix()
    rooted = posix if posix.startswith("/") else "/" + posix
    once = normalize_database_url(f"sqlite:///file://{rooted}?uri=true&mode=rwc")
    twice = normalize_database_url(once.render_as_string(hide_password=False))

    assert once == twice
    assert once.query["mode"] == "rwc"
    assert once.database.startswith("file://")


def test_percent_encoded_special_characters_round_trip(
    database_directory: Path,
) -> None:
    target = database_directory / "100% [ok] #1.db"
    posix = target.as_posix()
    rooted = posix if posix.startswith("/") else "/" + posix
    # make_url decodes once and SQLite decodes again: '%' and '#' need double
    # encoding, spaces a single level.
    encoded = rooted.replace("%", "%2525").replace(" ", "%20").replace("#", "%2523")

    url = normalize_database_url(f"sqlite:///file://{encoded}?uri=true")

    assert _touch_database(url) == "wal"
    assert target.is_file()


@pytest.mark.parametrize("single_encoded", ["100%25.db", "a%23b.db"])
def test_single_encoded_percent_and_hash_are_rejected_as_ambiguous(
    single_encoded: str,
    database_directory: Path,
) -> None:
    posix = database_directory.as_posix()
    rooted = posix if posix.startswith("/") else "/" + posix
    with pytest.raises(DatabaseUrlError):
        normalize_database_url(f"sqlite:///file://{rooted}/{single_encoded}?uri=true")


@WINDOWS_ONLY
def test_windows_drive_letter_uri_without_authority_is_accepted(
    database_directory: Path,
) -> None:
    target = database_directory / "drive.db"
    url = normalize_database_url(f"sqlite:///file:{target.as_posix()}?uri=true")

    assert _touch_database(url) == "wal"
    assert target.is_file()


def test_plain_absolute_path_with_uri_enabled_and_no_extra_arguments(
    database_directory: Path,
    working_directory: Path,
) -> None:
    target = database_directory / "plain.db"
    url = normalize_database_url(f"sqlite:///{target}?uri=true")

    assert _touch_database(url) == "wal"
    assert target.is_file()
    assert _listing(working_directory) == []


# --------------------------------------------------------------------------
# Ambiguous or malformed forms are rejected without echoing the URL
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "suffix",
    [
        "other_host/x.db?uri=true",  # unsupported authority (host)
        "x.db%?uri=true",  # lone percent
        "x%zz.db?uri=true",  # invalid hex escape
        "x%00.db?uri=true",  # NUL byte
        "x%ff.db?uri=true",  # invalid UTF-8
        "x.db#fragment?uri=true",  # SQLite would silently drop the fragment
    ],
)
def test_ambiguous_or_malformed_file_uris_are_rejected(
    suffix: str,
    database_directory: Path,
) -> None:
    posix = database_directory.as_posix()
    rooted = posix if posix.startswith("/") else "/" + posix
    if suffix.startswith("other_host"):
        raw_url = f"sqlite:///file://{suffix.split('/', 1)[0]}{rooted}/x.db?uri=true"
    else:
        raw_url = f"sqlite:///file://{rooted}/{suffix}"

    with pytest.raises(DatabaseUrlError) as excinfo:
        normalize_database_url(raw_url)

    assert excinfo.value.__cause__ is None
    assert excinfo.value.__context__ is None or excinfo.value.__suppress_context__


@pytest.mark.parametrize(
    "extra",
    ["uri=maybe", "uri=true&uri=false", "uri=true&mode=ro&mode=memory"],
)
def test_ambiguous_uri_flags_and_repeated_arguments_are_rejected(
    extra: str,
    database_directory: Path,
) -> None:
    posix = database_directory.as_posix()
    rooted = posix if posix.startswith("/") else "/" + posix
    with pytest.raises(DatabaseUrlError):
        normalize_database_url(f"sqlite:///file://{rooted}/x.db?{extra}")


def test_uri_arguments_on_a_plain_file_name_are_rejected(
    database_directory: Path,
) -> None:
    """SQLAlchemy would glue '?mode=rwc' onto the file name itself."""
    with pytest.raises(DatabaseUrlError):
        normalize_database_url(f"sqlite:///{database_directory / 'x.db'}?uri=true&mode=rwc")


def test_uri_arguments_without_uri_true_are_rejected(database_directory: Path) -> None:
    with pytest.raises(DatabaseUrlError):
        normalize_database_url(f"sqlite:///{database_directory / 'x.db'}?mode=ro")


def test_uri_enabled_without_a_database_name_is_rejected() -> None:
    with pytest.raises(DatabaseUrlError):
        normalize_database_url("sqlite://?uri=true")


def test_error_messages_never_echo_the_url(working_directory: Path) -> None:
    secrets = [
        "sqlite:///file:secret-dir/rel.db?uri=true&vfs=topsecret",
        "sqlite:///file:///C:/secret-dir/%zz.db?uri=true",
        "sqlite:///file://secret-host/secret-dir/x.db?uri=true",
        "sqlite:///secret-dir/rel.db?mode=memory",
    ]
    for raw_url in secrets:
        with pytest.raises(DatabaseUrlError) as excinfo:
            normalize_database_url(raw_url)
        message = str(excinfo.value)
        assert "secret" not in message, raw_url
        assert "topsecret" not in message
        assert excinfo.value.__cause__ is None


# --------------------------------------------------------------------------
# In-memory classification
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw_url",
    [
        "sqlite://",
        "sqlite:///:memory:",
        "sqlite:///file::memory:?uri=true",
        "sqlite:///file::memory:?uri=true&cache=shared",
        "sqlite:///file:named_memory?mode=memory&uri=true",
        "sqlite:///file:named_memory?mode=memory&cache=shared&uri=true",
        "sqlite:///file:/ignored/dir/name?mode=memory&uri=true",
    ],
)
@pytest.mark.filterwarnings("ignore:Selection of the SingletonThreadPool:DeprecationWarning")
def test_genuine_memory_urls_are_classified_and_never_touch_disk(
    raw_url: str,
    working_directory: Path,
) -> None:
    url = normalize_database_url(raw_url)

    assert is_sqlite_memory_url(url)
    assert describe_database_url(url) == "sqlite (in-memory)"
    assert _touch_database(url) == "memory"  # no WAL for in-memory databases
    assert _listing(working_directory) == []


@pytest.mark.parametrize(
    "raw_url",
    [
        "sqlite:///rel_mode.db?mode=memory",
        "sqlite:///file::memory:",
        "sqlite:///file:named?mode=memory",
        "sqlite:///file:named?mode=memory&uri=false",
        "sqlite:///file:rel.db?uri=true",
        "sqlite:///file:rel.db?mode=ro&uri=true",
        "sqlite:///file:named?mode=memories&uri=true",
        "sqlite:///file:other_memory:?uri=true",
    ],
)
def test_file_backed_urls_are_not_classified_as_memory(raw_url: str) -> None:
    assert not is_sqlite_memory_url(make_url(raw_url))


def test_mode_memory_without_uri_true_really_creates_a_file_with_wal(
    working_directory: Path,
) -> None:
    """The misclassification this guards against, shown on a real database."""
    url = make_url("sqlite:///rel_mode.db?mode=memory")

    assert not is_sqlite_memory_url(url)
    journal_mode = _quietly(lambda: _touch_database(url))

    assert (working_directory / "rel_mode.db").is_file()
    assert journal_mode == "wal"


def test_absolute_mode_memory_without_uri_true_is_rejected_not_treated_as_memory(
    database_directory: Path,
) -> None:
    raw_url = f"sqlite:///{database_directory / 'looks_in_memory.db'}?mode=memory"

    assert not is_sqlite_memory_url(make_url(raw_url))
    with pytest.raises(DatabaseUrlError):
        normalize_database_url(raw_url)


def test_file_uri_memory_path_must_be_exactly_memory_without_host(
    database_directory: Path,
) -> None:
    posix = database_directory.as_posix()
    rooted = posix if posix.startswith("/") else "/" + posix
    # A file literally named ':memory:' inside a directory is not in-memory.
    url = make_url(f"sqlite:///file://{rooted}/:memory:?uri=true")
    assert not is_sqlite_memory_url(url)


def test_non_sqlite_backends_are_never_memory() -> None:
    assert not is_sqlite_memory_url(
        make_url("postgresql+psycopg://u:p@db.internal/x?mode=memory&uri=true")
    )


def test_file_backed_uri_database_gets_wal_on_the_normalized_path(
    database_directory: Path,
) -> None:
    posix = (database_directory / "walcheck.db").as_posix()
    rooted = posix if posix.startswith("/") else "/" + posix
    url = normalize_database_url(f"sqlite:///file://{rooted}?uri=true")

    assert not is_sqlite_memory_url(url)
    assert _touch_database(url) == "wal"
    assert (database_directory / "walcheck.db").is_file()
