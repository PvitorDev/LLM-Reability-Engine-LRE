import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from threading import local
from typing import Protocol

from lre.core.exceptions import ContextPersistenceError


class ContextStore(Protocol):
    def load_session(self, tenant_id: str, session_id: str) -> str | None: ...

    def save_session(
        self,
        tenant_id: str,
        session_id: str,
        serialized_state: str,
    ) -> None: ...

    def delete_session(self, tenant_id: str, session_id: str) -> None: ...


class SQLiteContextStore:
    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        current = getattr(self._local, "connection", None)
        if current is not None:
            yield current
        else:
            with closing(sqlite3.connect(self._path)) as connection, connection:
                yield connection

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """Serialize a synchronous session mutation across processes."""
        try:
            with self._connection() as connection:
                connection.execute("BEGIN IMMEDIATE")
                self._local.connection = connection
                try:
                    yield
                finally:
                    del self._local.connection
        except sqlite3.Error as exc:
            raise ContextPersistenceError("Context transaction failed") from exc

    def __init__(self, path: str | Path) -> None:
        self._local = local()
        self._path = str(path)
        if not self._path or self._path == ":memory:":
            raise ValueError("path must identify a persistent SQLite database file")
        try:
            with self._connection() as connection:
                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS context_sessions (
                        tenant_id TEXT NOT NULL,
                        session_id TEXT NOT NULL,
                        state TEXT NOT NULL,
                        PRIMARY KEY (tenant_id, session_id)
                    )
                    """
                )
        except sqlite3.Error as exc:
            raise ContextPersistenceError("Unable to initialize context storage") from exc

    def load_session(self, tenant_id: str, session_id: str) -> str | None:
        try:
            with self._connection() as connection:
                row = connection.execute(
                    """
                    SELECT state FROM context_sessions
                    WHERE tenant_id = ? AND session_id = ?
                    """,
                    (tenant_id, session_id),
                ).fetchone()
        except sqlite3.Error as exc:
            raise ContextPersistenceError("Unable to load persisted context") from exc
        if row is None:
            return None
        return str(row[0])

    def save_session(
        self,
        tenant_id: str,
        session_id: str,
        serialized_state: str,
    ) -> None:
        try:
            with self._connection() as connection:
                connection.execute(
                    """
                    INSERT INTO context_sessions (tenant_id, session_id, state)
                    VALUES (?, ?, ?)
                    ON CONFLICT (tenant_id, session_id)
                    DO UPDATE SET state = excluded.state
                    """,
                    (tenant_id, session_id, serialized_state),
                )
        except sqlite3.Error as exc:
            raise ContextPersistenceError("Unable to persist context") from exc

    def delete_session(self, tenant_id: str, session_id: str) -> None:
        try:
            with self._connection() as connection:
                connection.execute(
                    """
                    DELETE FROM context_sessions
                    WHERE tenant_id = ? AND session_id = ?
                    """,
                    (tenant_id, session_id),
                )
        except sqlite3.Error as exc:
            raise ContextPersistenceError("Unable to delete persisted context") from exc

    def initialize_activity(self, now: float) -> None:
        with self.transaction(), self._connection() as db:
            columns = {r[1] for r in db.execute("PRAGMA table_info(context_sessions)")}
            if "last_activity" not in columns:
                db.execute("ALTER TABLE context_sessions ADD COLUMN last_activity REAL")
            db.execute(
                "UPDATE context_sessions SET last_activity=? WHERE last_activity IS NULL", (now,)
            )
            db.execute(
                "CREATE INDEX IF NOT EXISTS context_activity ON context_sessions(last_activity)"
            )
            db.execute("""CREATE TABLE IF NOT EXISTS context_leases (
                id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL, session_id TEXT NOT NULL,
                deadline REAL NOT NULL)""")
            db.execute("""CREATE INDEX IF NOT EXISTS lease_session
                ON context_leases(tenant_id, session_id, deadline)""")

    def count_sessions(self, tenant: str | None = None) -> int:
        with self._connection() as db:
            if tenant is None:
                return int(db.execute("SELECT count(*) FROM context_sessions").fetchone()[0])
            return int(
                db.execute(
                    "SELECT count(*) FROM context_sessions WHERE tenant_id=?", (tenant,)
                ).fetchone()[0]
            )

    def touch(self, key: tuple[str, str], now: float, cutoff: float | None = None) -> bool:
        with self._connection() as db:
            result = db.execute(
                """UPDATE context_sessions SET last_activity=?
                WHERE tenant_id=? AND session_id=? AND
                (? IS NULL OR last_activity IS NULL OR last_activity > ? OR EXISTS (
                    SELECT 1 FROM context_leases WHERE tenant_id=? AND session_id=? AND deadline>?
                ))""",
                (now, *key, cutoff, cutoff, *key, now),
            )
            return result.rowcount == 1

    def acquire_lease(self, key: tuple[str, str], lease: str, deadline: float) -> None:
        with self._connection() as db:
            db.execute("INSERT INTO context_leases VALUES(?,?,?,?)", (lease, *key, deadline))

    def release_lease(self, key: tuple[str, str], lease: str, now: float) -> None:
        with self._connection() as db:
            if db.execute("DELETE FROM context_leases WHERE id=?", (lease,)).rowcount:
                self.touch(key, now)

    def expire_sessions(self, cutoff: float, now: float) -> list[tuple[str, str]]:
        with self._connection() as db:
            db.execute("DELETE FROM context_leases WHERE deadline<=?", (now,))
            return list(
                db.execute(
                    """DELETE FROM context_sessions AS s
                WHERE last_activity <= ? AND NOT EXISTS (
                    SELECT 1 FROM context_leases AS l
                    WHERE l.tenant_id=s.tenant_id AND l.session_id=s.session_id
                ) RETURNING tenant_id,session_id""",
                    (cutoff,),
                )
            )
