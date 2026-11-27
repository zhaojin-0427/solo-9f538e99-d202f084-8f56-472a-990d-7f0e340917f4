"""SQLite persistence with serialised writers.

Every mutation runs inside ``BEGIN IMMEDIATE`` so that a whole read-validate-
write cycle is atomic.  Concurrent writers (for example "start next end" racing
a measurement correction) are therefore serialised by SQLite and the observable
result always corresponds to one of the two possible orders.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS matches (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    first_hammer  TEXT NOT NULL CHECK (first_hammer IN ('red', 'yellow')),
    time_limit_seconds INTEGER,
    created_at    TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE TABLE IF NOT EXISTS ends (
    id       INTEGER PRIMARY KEY AUTOINCREMENT,
    match_id INTEGER NOT NULL REFERENCES matches(id) ON DELETE CASCADE,
    end_no   INTEGER NOT NULL,
    hammer   TEXT NOT NULL CHECK (hammer IN ('red', 'yellow')),
    UNIQUE (match_id, end_no)
);

CREATE TABLE IF NOT EXISTS stones (
    id       INTEGER PRIMARY KEY AUTOINCREMENT,
    end_id   INTEGER NOT NULL REFERENCES ends(id) ON DELETE CASCADE,
    color    TEXT NOT NULL CHECK (color IN ('red', 'yellow')),
    slot     INTEGER NOT NULL,
    UNIQUE (end_id, slot)
);

CREATE TABLE IF NOT EXISTS comparisons (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    end_id     INTEGER NOT NULL REFERENCES ends(id) ON DELETE CASCADE,
    closer_id  INTEGER NOT NULL REFERENCES stones(id) ON DELETE CASCADE,
    farther_id INTEGER NOT NULL REFERENCES stones(id) ON DELETE CASCADE,
    UNIQUE (end_id, closer_id, farther_id),
    CHECK (closer_id <> farther_id)
);

CREATE TABLE IF NOT EXISTS end_clocks (
    end_id     INTEGER PRIMARY KEY REFERENCES ends(id) ON DELETE CASCADE,
    started_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS throw_confirmations (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    end_id       INTEGER NOT NULL REFERENCES ends(id) ON DELETE CASCADE,
    throw_no     INTEGER NOT NULL CHECK (throw_no BETWEEN 1 AND 16),
    team         TEXT NOT NULL CHECK (team IN ('red', 'yellow')),
    confirmed_at REAL NOT NULL,
    UNIQUE (end_id, throw_no)
);

CREATE INDEX IF NOT EXISTS idx_ends_match ON ends(match_id, end_no);
CREATE INDEX IF NOT EXISTS idx_stones_end ON stones(end_id, id);
CREATE INDEX IF NOT EXISTS idx_comparisons_end ON comparisons(end_id, id);
CREATE INDEX IF NOT EXISTS idx_throws_end ON throw_confirmations(end_id, throw_no);
"""

# Columns added after the first release, applied to pre-existing databases.
MIGRATIONS = (
    "ALTER TABLE matches ADD COLUMN time_limit_seconds INTEGER",
)


class Conflict(Exception):
    """The request conflicts with the committed match state (HTTP 409)."""


def initialise(db_path: str) -> None:
    if db_path != ":memory:":
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=30.0, isolation_level=None)
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.executescript(SCHEMA)
        _migrate(conn)
    finally:
        conn.close()


def _migrate(conn: sqlite3.Connection) -> None:
    """Apply additive column migrations to databases from older releases."""
    for statement in MIGRATIONS:
        column = statement.split("ADD COLUMN", 1)[1].split()[0]
        table = statement.split("ALTER TABLE", 1)[1].split("ADD COLUMN")[0].strip()
        columns = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
        if column not in columns:
            conn.execute(statement)


def _connect(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path, timeout=30.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA busy_timeout=30000")
    return conn


def _open(db_path: str, begin: str | None) -> sqlite3.Connection:
    conn = _connect(db_path)
    if begin:
        conn.execute(begin)
    return conn


@contextmanager
def write_tx(db_path: str):
    """Serialised read-validate-write transaction."""
    conn = _open(db_path, "BEGIN IMMEDIATE")
    try:
        yield conn
        conn.execute("COMMIT")
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()


@contextmanager
def read_tx(db_path: str):
    """Consistent snapshot for multi-statement reads."""
    conn = _open(db_path, "BEGIN")
    try:
        yield conn
    finally:
        conn.execute("COMMIT")
        conn.close()
