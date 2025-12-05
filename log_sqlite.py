import json
import sqlite3
from pathlib import Path
from typing import Optional


def open_db(db_file: str) -> sqlite3.Connection:
    Path(db_file).parent.mkdir(parents=True, exist_ok=True)  # ensure folder exists
    conn = sqlite3.connect(db_file)  # open or create sqlite file
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts_utc TEXT NOT NULL,
            source_tag TEXT NOT NULL,
            decided_label TEXT NOT NULL,
            decided_confidence REAL NOT NULL,
            latency_ms REAL NOT NULL,
            extra_json TEXT
        )
        """
    )  # simple durable schema
    conn.commit()  # commit schema
    return conn


def write_row(
    conn: sqlite3.Connection,
    ts_utc: str,
    source_tag: str,
    decided_label: str,
    decided_confidence: float,
    latency_ms: float,
    extra: Optional[dict] = None,
) -> None:
    extra_blob = json.dumps(extra, ensure_ascii=False) if extra is not None else None  # optional payload
    conn.execute(
        """
        INSERT INTO predictions (ts_utc, source_tag, decided_label, decided_confidence, latency_ms, extra_json)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (ts_utc, source_tag, decided_label, float(decided_confidence), float(latency_ms), extra_blob),
    )  # insert one row
    conn.commit()  # keep it straightforward
