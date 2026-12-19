"""Workspace statistics. Publish tabular results on the GUI thread, without UI dependencies in tools."""

from __future__ import annotations

import json
import logging
import sqlite3
from datetime import datetime
from pathlib import Path

import pandas as pd
from PyQt6.QtCore import QObject, pyqtSignal


class StatisticsStore(QObject):
    changed = pyqtSignal()
    error = pyqtSignal(str)

    def __init__(self, path: Path | None = None):
        super().__init__()
        self.warning = ""
        try:
            if path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
            self._db = self._open(path or ":memory:")
        except (OSError, sqlite3.Error) as exc:
            self.warning = str(exc)
            self._db = self._open(":memory:")

    @staticmethod
    def _open(path):
        db = sqlite3.connect(path)
        db.row_factory = sqlite3.Row
        db.execute("""CREATE TABLE IF NOT EXISTS results (
            id INTEGER PRIMARY KEY, source TEXT, sample TEXT, kind TEXT, alias TEXT,
            updated TEXT, nrows INTEGER, ncols INTEGER, payload TEXT,
            UNIQUE(source, sample, kind))""")
        return db

    def publish(self, source: str, sample: str, tables: dict, *, replace_group=False):
        """Upsert named DataFrames or lists of records. Revisions retain custom names."""
        try:
            batch = []
            updated = datetime.now().isoformat(sep=" ", timespec="microseconds")
            for kind, data in tables.items():
                if data is None:
                    continue
                frame = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
                if frame.empty:
                    continue
                payload = frame.to_json(
                    orient="split",
                    index=False,
                    force_ascii=False,
                    double_precision=15,
                    date_format="iso",
                    default_handler=str,
                )
                batch.append((source, str(sample), kind, *frame.shape, payload, updated))
            with self._db:
                if replace_group:
                    keep = {row[2] for row in batch}
                    old = self._db.execute(
                        "SELECT id,kind FROM results WHERE source=? AND sample=?",
                        (source, str(sample)),
                    ).fetchall()
                    self._db.executemany(
                        "DELETE FROM results WHERE id=?",
                        [(r["id"],) for r in old if r["kind"] not in keep],
                    )
                self._db.executemany(
                    """INSERT INTO results
                    (source,sample,kind,nrows,ncols,payload,updated)
                    VALUES(?,?,?,?,?,?,?)
                    ON CONFLICT(source,sample,kind) DO UPDATE SET
                    nrows=excluded.nrows,ncols=excluded.ncols,payload=excluded.payload,updated=excluded.updated""",
                    batch,
                )
        except (sqlite3.Error, ValueError, TypeError, OverflowError) as exc:
            logging.exception("Could not publish statistics")
            self.error.emit(str(exc))
            return
        self.changed.emit()

    def entries(self):
        return self._db.execute("""SELECT id,source,sample,kind,alias,updated,nrows,ncols
            FROM results ORDER BY updated DESC,id""").fetchall()

    def read(self, table_id):
        row = self._db.execute("SELECT payload FROM results WHERE id=?", (table_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def rename(self, table_id, title):
        with self._db:
            self._db.execute(
                "UPDATE results SET alias=? WHERE id=?", (title.strip() or None, table_id)
            )
        self.changed.emit()

    def remove(self, table_id):
        with self._db:
            self._db.execute("DELETE FROM results WHERE id=?", (table_id,))
        self.changed.emit()

    def remove_group(self, source, sample):
        with self._db:
            self._db.execute("DELETE FROM results WHERE source=? AND sample=?", (source, sample))
        self.changed.emit()

    def clear(self):
        with self._db:
            self._db.execute("DELETE FROM results")
        self.changed.emit()

    def close(self):
        self._db.close()
