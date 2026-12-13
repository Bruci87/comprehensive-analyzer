"""Metadados das imagens e estado dos índices, em SQLite.

Volume da ordem de 10^4 registros, acesso local, sem concorrência de escrita
significativa: SQLite é suficiente, não exige processo servidor e cabe num único
arquivo que acompanha a entrega.
"""
from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS images (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    sha256      TEXT    NOT NULL UNIQUE,
    filename    TEXT    NOT NULL,
    path        TEXT    NOT NULL,
    label       TEXT,
    width       INTEGER NOT NULL,
    height      INTEGER NOT NULL,
    created_at  TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS index_state (
    approach            TEXT PRIMARY KEY,
    descriptor_version  TEXT    NOT NULL,
    dim                 INTEGER NOT NULL,
    index_type          TEXT    NOT NULL,
    n_vectors           INTEGER NOT NULL,
    built_at            TEXT    NOT NULL
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Repository:
    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(SCHEMA)

    def add_image(
        self,
        sha256: str,
        filename: str,
        path: str,
        label: str | None,
        width: int,
        height: int,
    ) -> tuple[int, bool]:
        """Insere e devolve `(id, criado)`. Em sha256 repetido devolve o id existente."""
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO images (sha256, filename, path, label, width, height, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT(sha256) DO NOTHING",
                (sha256, filename, path, label, width, height, _now()),
            )
            created = cur.rowcount == 1
            row = conn.execute("SELECT id FROM images WHERE sha256 = ?", (sha256,)).fetchone()
        return int(row["id"]), created

    def get_by_ids(self, ids: list[int]) -> list[dict]:
        """Devolve os metadados **na ordem de `ids`**, omitindo ids desconhecidos.

        A ordem é o resultado do ranking de similaridade (RF05); a ordem que o SQLite
        devolve para um `IN (...)` não é garantida, portanto é reimposta aqui.
        """
        if not ids:
            return []
        placeholders = ",".join("?" * len(ids))
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM images WHERE id IN ({placeholders})", tuple(ids)
            ).fetchall()
        by_id = {int(r["id"]): dict(r) for r in rows}
        return [by_id[i] for i in ids if i in by_id]

    def clear_images(self) -> None:
        """Esvazia a tabela de imagens e o estado dos indices.

        Usado na reconstrucao completa: sem isto, a deduplicacao por sha256
        impediria a reindexacao das mesmas imagens e o sistema ficaria com
        banco cheio e indices vazios.
        """
        with self._connect() as conn:
            conn.execute("DELETE FROM images")
            conn.execute("DELETE FROM sqlite_sequence WHERE name = 'images'")
            conn.execute("DELETE FROM index_state")

    def count(self) -> int:
        with self._connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM images").fetchone()[0])

    def all_ids(self) -> list[int]:
        with self._connect() as conn:
            return [int(r[0]) for r in conn.execute("SELECT id FROM images ORDER BY id")]

    def set_index_state(
        self,
        approach: str,
        descriptor_version: str,
        dim: int,
        index_type: str,
        n_vectors: int,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO index_state"
                " (approach, descriptor_version, dim, index_type, n_vectors, built_at)"
                " VALUES (?, ?, ?, ?, ?, ?)"
                " ON CONFLICT(approach) DO UPDATE SET"
                " descriptor_version=excluded.descriptor_version, dim=excluded.dim,"
                " index_type=excluded.index_type, n_vectors=excluded.n_vectors,"
                " built_at=excluded.built_at",
                (approach, descriptor_version, dim, index_type, n_vectors, _now()),
            )

    def get_index_state(self, approach: str) -> dict | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM index_state WHERE approach = ?", (approach,)
            ).fetchone()
        return dict(row) if row else None
