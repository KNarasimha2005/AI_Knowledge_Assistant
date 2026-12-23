import sqlite3
import json
import os
import logging
from pathlib import Path
from datetime import datetime, timezone

logger = logging.getLogger(__name__)
# Database configuration
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = Path(os.getenv("DATA_DIR") or PROJECT_ROOT)
DATA_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = DATA_DIR / "activity_logs.db"


def get_activity_connection():

    connection = sqlite3.connect(DB_PATH)

    connection.row_factory = sqlite3.Row

    return connection


def initialize_activity_log():

    with get_activity_connection() as connection:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS document_activity_logs (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                filename TEXT NOT NULL,

                user_id TEXT NOT NULL,

                action TEXT NOT NULL,

                details TEXT,

                created_at TEXT NOT NULL

            )
            """)

        connection.commit()


def log_document_activity(
    filename,
    user_id,
    action,
    details=None,
):

    try:

        with get_activity_connection() as connection:

            connection.execute(
                """
                INSERT INTO document_activity_logs (
                    filename,
                    user_id,
                    action,
                    details,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    filename,
                    str(user_id),
                    action,
                    json.dumps(details or {}),
                    datetime.now(timezone.utc).isoformat(),
                ),
            )

            connection.commit()

        return True

    except sqlite3.Error as error:

        logger.exception("Failed to record document activity.")

        return False


def get_document_activity(filename, user_id):

    with get_activity_connection() as connection:

        rows = connection.execute(
            """
            SELECT *
            FROM document_activity_logs
            WHERE filename = ?
            AND user_id = ?
            ORDER BY created_at DESC
            """,
            (
                filename,
                str(user_id),
            ),
        ).fetchall()

    activities = []

    for row in rows:

        activity = dict(row)

        activity["details"] = json.loads(activity["details"] or "{}")

        activities.append(activity)

    return activities
