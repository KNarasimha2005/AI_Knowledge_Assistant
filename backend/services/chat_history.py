
import sqlite3
import os
import uuid
from pathlib import Path
from datetime import datetime, timezone
from contextlib import contextmanager

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.getenv("DATA_DIR") or PROJECT_ROOT)
DATA_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = DATA_DIR / "chat_history.db"


@contextmanager
def get_connection():
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")

    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()



def initialize_database():
    with get_connection() as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS chat_sessions (
                session_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL,
                user_id INTEGER,
                summary TEXT DEFAULT ''
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS chat_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (session_id)
                    REFERENCES chat_sessions(session_id)
                    ON DELETE CASCADE
            )
        """)

        # Safely add summary column to existing databases
        columns = [
            row["name"]
            for row in conn.execute(
                "PRAGMA table_info(chat_sessions)"
            ).fetchall()
        ]

        if "summary" not in columns:
            conn.execute("""
                ALTER TABLE chat_sessions
                ADD COLUMN summary TEXT DEFAULT ''
            """)
            if "summary_last_message_id" not in columns:
                conn.execute("""
                    ALTER TABLE chat_sessions
                    ADD COLUMN summary_last_message_id INTEGER DEFAULT 0
                """)


def migrate_chat_sessions():
    with get_connection() as conn:

        columns = conn.execute(
            "PRAGMA table_info(chat_sessions)"
        ).fetchall()

        column_names = [column["name"] for column in columns]

        if "user_id" not in column_names:
            conn.execute("""
                ALTER TABLE chat_sessions
                ADD COLUMN user_id INTEGER
            """)


def create_session(user_id):

    session_id = str(uuid.uuid4())

    with get_connection() as conn:
        conn.execute("""
            INSERT INTO chat_sessions
            (session_id, title, created_at, user_id, summary)
            VALUES (?, ?, ?, ?, ?)
        """, (
            session_id,
            "New conversation",
            datetime.now(timezone.utc).isoformat(),
            user_id,
            ""
        ))

    return session_id


def save_message(session_id, role, content):

    if role not in ("user", "assistant"):
        raise ValueError("Invalid message role.")

    created_at = datetime.now(timezone.utc).isoformat()

    with get_connection() as conn:

        session = conn.execute("""
            SELECT session_id
            FROM chat_sessions
            WHERE session_id = ?
        """, (session_id,)).fetchone()

        if session is None:
            raise ValueError("Chat session does not exist.")

        conn.execute("""
            INSERT INTO chat_messages
            (session_id, role, content, created_at)
            VALUES (?, ?, ?, ?)
        """, (
            session_id,
            role,
            content,
            created_at
        ))

        if role == "user":
            conn.execute("""
                UPDATE chat_sessions
                SET title = ?
                WHERE session_id = ?
                AND title = 'New conversation'
            """, (
                content[:60],
                session_id
            ))


def get_chat_history(session_id, user_id):

    with get_connection() as conn:

        rows = conn.execute("""
            SELECT role, content, created_at
            FROM chat_messages
            WHERE session_id = ?
            AND EXISTS (
                SELECT 1
                FROM chat_sessions
                WHERE chat_sessions.session_id =
                      chat_messages.session_id
                AND chat_sessions.user_id = ?
            )
            ORDER BY id ASC
        """, (
            session_id,
            user_id
        )).fetchall()

    return [dict(row) for row in rows]



def get_conversation_summary(session_id, user_id):

    with get_connection() as conn:

        row = conn.execute("""
            SELECT summary
            FROM chat_sessions
            WHERE session_id = ?
            AND user_id = ?
        """, (
            session_id,
            user_id
        )).fetchone()

    if row:
        return row["summary"] or ""

    return ""

def get_summary_checkpoint(session_id, user_id):

    with get_connection() as conn:

        row = conn.execute("""
            SELECT summary_last_message_id
            FROM chat_sessions
            WHERE session_id = ?
            AND user_id = ?
        """, (
            session_id,
            user_id
        )).fetchone()

    if row:
        return row["summary_last_message_id"] or 0

    return 0

def update_conversation_summary(
    session_id,
    user_id,
    summary,
    last_message_id=None
):

    with get_connection() as conn:

        conn.execute("""
            UPDATE chat_sessions
            SET summary = ?,
                summary_last_message_id = ?
            WHERE session_id = ?
            AND user_id = ?
        """, (
            summary,
            last_message_id,
            session_id,
            user_id
        ))
def get_all_sessions(user_id):

    with get_connection() as conn:

        rows = conn.execute("""
            SELECT session_id, title, created_at
            FROM chat_sessions
            WHERE user_id = ?
            ORDER BY created_at DESC
        """, (user_id,)).fetchall()

    return [dict(row) for row in rows]


def session_exists(session_id, user_id):

    with get_connection() as conn:

        row = conn.execute("""
            SELECT 1
            FROM chat_sessions
            WHERE session_id = ?
            AND user_id = ?
        """, (
            session_id,
            user_id
        )).fetchone()

    return row is not None


def delete_session(session_id, user_id):

    with get_connection() as conn:

        cursor = conn.execute("""
            DELETE FROM chat_sessions
            WHERE session_id = ?
            AND user_id = ?
        """, (
            session_id,
            user_id
        ))

    return cursor.rowcount > 0


def get_messages_to_summarize(
    session_id,
    user_id,
    last_message_id,
    keep_recent=10
):

    with get_connection() as conn:

        rows = conn.execute("""
            SELECT id, role, content
            FROM chat_messages
            WHERE session_id = ?
            AND id > ?
            AND EXISTS (
                SELECT 1
                FROM chat_sessions
                WHERE chat_sessions.session_id =
                      chat_messages.session_id
                AND chat_sessions.user_id = ?
            )
            ORDER BY id ASC
        """, (
            session_id,
            last_message_id,
            user_id
        )).fetchall()

    messages = [dict(row) for row in rows]

    if len(messages) <= keep_recent:
        return []

    return messages[:-keep_recent]

# Initialize and migrate database
initialize_database()
migrate_chat_sessions()
