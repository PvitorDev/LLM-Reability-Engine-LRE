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
