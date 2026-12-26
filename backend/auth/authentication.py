import os
import sqlite3

from pathlib import Path
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from dotenv import load_dotenv
import jwt
from pwdlib import PasswordHash

from fastapi import HTTPException, Depends
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials

# Load environment variables
PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

# Database configuration
DATA_DIR = Path(os.getenv("DATA_DIR") or PROJECT_ROOT)
DATA_DIR.mkdir(parents=True, exist_ok=True)

DB_PATH = DATA_DIR / "users.db"

# Security configuration
SECRET_KEY = os.getenv("JWT_SECRET_KEY")

if not SECRET_KEY:
    raise RuntimeError("JWT_SECRET_KEY is missing from your .env file")

ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "60"))

password_hash = PasswordHash.recommended()

security = HTTPBearer()


@contextmanager
def get_connection():

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row

    try:
        yield conn
        conn.commit()

    except Exception:
        conn.rollback()
        raise

    finally:
        conn.close()


def initialize_auth_db():

    with get_connection() as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)


initialize_auth_db()


# Register user
def register_user(username, email, password):

    if len(password) < 8:
        raise ValueError("Password must contain at least 8 characters")

    hashed_password = password_hash.hash(password)

    try:
        with get_connection() as conn:

            conn.execute(
                """
                INSERT INTO users
                (username, email, password_hash, created_at)
                VALUES (?, ?, ?, ?)
            """,
                (
                    username,
                    email,
                    hashed_password,
                    datetime.now(timezone.utc).isoformat(),
                ),
            )

        return True

    except sqlite3.IntegrityError:
        raise ValueError("Username or email already exists")


# Authenticate user
def authenticate_user(username, password):

    with get_connection() as conn:

        user = conn.execute(
            """
            SELECT * FROM users
            WHERE username = ?
        """,
            (username,),
        ).fetchone()

    if not user:
        return None

    if not password_hash.verify(password, user["password_hash"]):
        return None

    return dict(user)


# Generate JWT token
def create_access_token(user_id):

    expires = datetime.now(timezone.utc) + timedelta(
        minutes=ACCESS_TOKEN_EXPIRE_MINUTES
    )

    payload = {"sub": str(user_id), "exp": expires}

    return jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)


# Verify JWT and retrieve current user
def get_current_user(credentials: HTTPAuthorizationCredentials = Depends(security)):

    token = credentials.credentials

    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        user_id = int(payload["sub"])

    except (jwt.InvalidTokenError, KeyError, ValueError):
        raise HTTPException(status_code=401, detail="Invalid or expired access token")

    with get_connection() as conn:

        user = conn.execute(
            """
            SELECT id, username, email
            FROM users
            WHERE id = ?
            """,
            (user_id,),
        ).fetchone()

    if not user:
        raise HTTPException(status_code=401, detail="User not found")

    return dict(user)


# ------------------------------------------
# GET USER BY EMAIL
# ------------------------------------------


def get_user_by_email(email):

    email = email.strip()

    with get_connection() as conn:

        user = conn.execute(
            """
            SELECT id, username, email
            FROM users
            WHERE email = ? COLLATE NOCASE
        """,
            (email,),
        ).fetchone()

    if not user:
        return None

    return dict(user)


def get_user_by_id(user_id):

    with get_connection() as conn:

        user = conn.execute(
            """
            SELECT id, username, email
            FROM users
            WHERE id = ?
            """,
            (user_id,),
        ).fetchone()

    if not user:
        return None

    return dict(user)
