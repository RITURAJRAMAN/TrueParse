"""SQLite schema initialization and compatibility migration."""

import json

from .job_states import TERMINAL


def initialize(db):
    db.execute("PRAGMA journal_mode=WAL")
    db.executescript("""
        CREATE TABLE IF NOT EXISTS batches (id TEXT PRIMARY KEY, created REAL NOT NULL);
        CREATE TABLE IF NOT EXISTS submissions (
            key TEXT PRIMARY KEY, fingerprint TEXT NOT NULL,
            result_id TEXT NOT NULL, batch INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS jobs (
            id TEXT PRIMARY KEY, batch_id TEXT, name TEXT NOT NULL,
            state TEXT NOT NULL, options TEXT NOT NULL, created REAL NOT NULL,
            attempt INTEGER NOT NULL DEFAULT 0, error TEXT, result TEXT
        );
        CREATE INDEX IF NOT EXISTS jobs_state_created ON jobs(state,created,id);
        CREATE INDEX IF NOT EXISTS jobs_batch_created ON jobs(batch_id,created,id);
    """)
    columns = {row[1] for row in db.execute("PRAGMA table_info(jobs)")}
    for name, declaration in (
        ("finished", "REAL"),
        ("purged", "REAL"),
        ("artifacts_removed", "INTEGER NOT NULL DEFAULT 0"),
    ):
        if name not in columns:
            db.execute(f"ALTER TABLE jobs ADD COLUMN {name} {declaration}")
    if "mode" not in {row[1] for row in db.execute("PRAGMA table_info(jobs)")}:
        db.execute("ALTER TABLE jobs ADD COLUMN mode TEXT NOT NULL DEFAULT 'native'")
        modes = {
            "native": "native",
            "glm-ocr": "glmocr",
            "paddleocr-vl-1.6": "paddleocr",
            "doclayout-yolo": "zeroocr",
        }
        for row in db.execute("SELECT id,options,state FROM jobs").fetchall():
            options = json.loads(row["options"])
            backend = options.pop("backend", "native")
            options.pop("model_policy", None)
            db.execute(
                "UPDATE jobs SET mode=?,options=? WHERE id=?",
                (modes.get(backend, "native"), json.dumps(options), row["id"]),
            )
            if backend not in modes and row["state"] not in TERMINAL:
                db.execute(
                    "UPDATE jobs SET state='failed',error='UNSUPPORTED_LEGACY_BACKEND' WHERE id=?",
                    (row["id"],),
                )
