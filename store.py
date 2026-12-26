"""Multi-user game sessions, user accounts, and persistence.

Game sessions are in-memory (keyed by an opaque token in a cookie or the
`session` query param), so any number of browsers can play at once.

User accounts (username + password) live in the database when one is
available; passwords are PBKDF2-HMAC-SHA256 hashed with a per-user salt.
Without a database, accounts fall back to an in-memory store (lost on
restart).

Persistence is pluggable:
  * Postgres (Neon)  — used when DATABASE_URL is set (production / Render)
  * SQLite file     — local development, zero dependencies

A broken or unreachable database never takes the app down: Postgres
falls back to SQLite at boot, and pg connections are retried lazily when
Neon's pooler drops idle connections after a free-tier sleep.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
import threading
import time
import uuid

from connect4.game import Board, GameError, P1, P2
from connect4.mcts import run_mcts
from model import get_net

ROOT = os.path.dirname(os.path.abspath(__file__))

DEPTHS = {"easy": 40, "medium": 160, "hard": 600}


# ---------------------------------------------------------------- session

class GameSession:
    """One player's active game against the AI."""

    def __init__(self, first: str = "player", difficulty: str = "medium", name: str = ""):
        self.board = Board()
        self.ai_first = (first == "ai")
        self.difficulty = difficulty if difficulty in DEPTHS else "hard"
        self.name = (name or "").strip()[:32] or "anonymous"
        self.started = time.time()
        self.undo_stack: list[int] = []
        self.recorded = False
        self.user: str | None = None      # signed-in account (None = guest)
        self.ai_last_ms = 0.0
        self.last_active = time.time()
        self.ai_pending = False           # player moved, AI reply not yet played
        if self.ai_first:
            self._ai_plays()

    # -- convenience ------------------------------------------------------
    def you(self) -> int:
        return P2 if self.ai_first else P1

    def ai(self) -> int:
        return P1 if self.ai_first else P2

    def outcome(self) -> str | None:
        """'you' | 'ai' | 'draw' once the game is over, else None."""
        w = self.board.winner
        if w is not None:
            return "you" if w == self.you() else "ai"
        if not self.board.legal_moves():
            return "draw"
        return None

    # -- play -------------------------------------------------------------
    def player_move(self, col: int) -> None:
        """Drop the player's piece. The AI does not move until ai_move()."""
        if self.board.done or self.outcome() is not None:
            raise GameError("game is over")
        if self.board.to_move != self.you():
            raise GameError("not your turn")
        self.board.make_move(col)
        self.undo_stack.append(col)
        self.ai_pending = self.outcome() is None

    def ai_move(self) -> None:
        """Play the AI's reply to the player's last move (if any)."""
        if self.board.done or self.outcome() is not None:
            return
        if not self.ai_pending:
            raise GameError("AI is not waiting")
        self._ai_plays()
        self.ai_pending = False

    def undo(self) -> None:
        """Undo the player's last move and the AI's reply (2 plies)."""
        if len(self.board.history) < 2:
            raise GameError("nothing to undo")
        for _ in range(2):
            self.board.undo()
            if self.undo_stack:
                self.undo_stack.pop()
        self.recorded = False  # outcome may change again if they keep playing
        self.ai_pending = False

    # -- ai ----------------------------------------------------------------
    def _ai_plays(self):
        if self.board.done or self.outcome() is not None:
            return
        t0 = time.perf_counter()
        col, _, _ = run_mcts(get_net(), self.board,
                            num_simulations=DEPTHS[self.difficulty])
        self.board.make_move(col)
        self.ai_last_ms = (time.perf_counter() - t0) * 1000

    def state(self) -> dict:
        b = self.board
        return {
            "board": b.to_json(),
            "you": self.you(),
            "ai": self.ai(),
            "your_turn": (b.to_move == self.you()) and self.outcome() is None,
            "ai_turn": self.outcome() is None and b.to_move != self.you(),
            "outcome": self.outcome(),
            "winning_line": b.winning_line(),
            "history": list(b.history),
            "difficulty": self.difficulty,
            "ai_last_ms": self.ai_last_ms,
            "name": self.name,
            "user": self.user,
        }


# ---------------------------------------------------------------- sessions

class SessionPool:
    """In-memory session store with LRU-ish eviction (bounded)."""

    def __init__(self, max_sessions: int = 400):
        self._sessions: dict[str, GameSession] = {}
        self._order: list[str] = []
        self.max = max_sessions
        self.lock = threading.Lock()

    def get_or_create(self, token: str | None,
                      defaults: dict | None = None) -> tuple[GameSession, str, bool]:
        """Returns (session, token, created_new)."""
        with self.lock:
            if token and token in self._sessions:
                s = self._sessions[token]
                self._touch(token)
                return s, token, False
            token = uuid.uuid4().hex
            s = GameSession(**(defaults or {}))
            self._sessions[token] = s
            self._order.append(token)
            self._touch(token)
            while len(self._sessions) > self.max:
                old = self._order.pop(0)
                self._sessions.pop(old, None)
            return s, token, True

    def touch(self, token: str):
        with self.lock:
            self._touch(token)

    def _touch(self, token: str):
        self._order.remove(token)
        self._order.append(token)


# ----------------------------------------------------------------- database

class Database:
    """SQLite (local) or Postgres/Neon (DATABASE_URL) persistence.

    If the database is unreachable the game still works; persistence just
    silently no-ops (and logs once) so a DB outage can't break playability.
    """

    def __init__(self, url: str | None = None):
        self.kind = "none"
        self.conn = None
        self._lock = threading.Lock()
        self._broken = False
        self._mem_users: dict[str, str] = {}   # user_id -> "salt:hash" (no-DB fallback)
        self._mem_user_failures = 0
        if url:
            # Try Postgres first, then fall back to SQLite.
            pg_ok = self._connect_pg_retry(url)
            if not pg_ok:
                print(f"[db] falling back to SQLite after PG connect failed")
                url = None  # force sqlite path below
        if not url:
            self.kind = "sqlite"
            self._connect_sqlite()
        else:
            # pg succeeded
            self.kind = "postgres"

    # -- setup ------------------------------------------------------------
    def _connect_pg_retry(self, url: str, retries: int = 3, delay: float = 1.0):
        """Attempt to connect to Postgres with a simple retry loop.

        The free-tier Neon pooler can drop idle connections after a
        period of inactivity.  If the first attempt fails we retry
        ``retries`` times, backing off ``delay`` seconds each time, and
        fall back to SQLite if we still have no connection.
        """
        import psycopg

        for i in range(retries):
            try:
                self._connect_pg(url)
                return True
            except Exception as e:
                if i == retries - 1:
                    print(f"[db:postgres] connection failed after {retries} attempts: {e}")
                    return False
                print(f"[db:postgres] attempt {i + 1} failed, retrying: {e}")
                time.sleep(delay)
        return False

    def _connect_pg(self, url: str):
        import psycopg

        kwargs = {"prepare_threshold": None} if "neon.tech" in url else {}
        self.conn = psycopg.connect(url, **kwargs, autocommit=True)
        self._init_schema_pg()

    def _connect_sqlite(self):
        path = os.path.join(ROOT, "c4.db")
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self._init_schema_sqlite()

    # -- (re)connect / keep alive ---------------------------------------
    def _reconnect_pg(self) -> bool:
        """Re-establish a Postgres connection (Neon pooler drops idle
        connections on the free tier). Called from _safe on error.
        Returns True if a fresh connection was obtained."""
        import psycopg

        try:
            if self.conn is not None:
                try:
                    self.conn.close()
                except Exception:
                    pass
        except Exception:
            pass

        try:
            url = os.environ.get("DATABASE_URL", "")
            if url.startswith("postgresql://"):
                url = url.replace("postgresql://", "postgres://", 1)
            if not url:
                return False
            self._connect_pg(url)
            print("[db:postgres] reconnected")
            return True
        except Exception as e:
            print(f"[db:postgres] reconnect failed: {e}")
            return False

    def _reconnect_sqlite(self) -> bool:
        try:
            if self.conn is not None:
                try:
                    self.conn.close()
                except Exception:
                    pass
            self._connect_sqlite()
            print("[db:sqlite] reconnected")
            return True
        except Exception as e:
            print(f"[db:sqlite] reconnect failed: {e}")
            return False

    # -- (re)init schema ---------------------------------------------------
    def _init_schema_sqlite(self):
        with self._lock:
            c = self.conn
            c.executescript("""
            CREATE TABLE IF NOT EXISTS games (
              id INTEGER PRIMARY KEY AUTOINCREMENT,
              user_id TEXT NOT NULL,
              result TEXT NOT NULL,
              difficulty TEXT NOT NULL,
              moves TEXT NOT NULL,
              duration_ms INTEGER NOT NULL,
              created_at TEXT NOT NULL DEFAULT (datetime('now'))
            );
            CREATE INDEX IF NOT EXISTS idx_games_user ON games(user_id, id DESC);
            CREATE TABLE IF NOT EXISTS scores (
              user_id TEXT PRIMARY KEY,
              wins INTEGER NOT NULL DEFAULT 0,
              losses INTEGER NOT NULL DEFAULT 0,
              draws INTEGER NOT NULL DEFAULT 0,
              updated_at TEXT NOT NULL DEFAULT (datetime('now'))
            );
            CREATE TABLE IF NOT EXISTS users (
              user_id TEXT PRIMARY KEY,
              password_hash TEXT NOT NULL,
              created_at TEXT NOT NULL DEFAULT (datetime('now'))
            );
            """)
            c.commit()

    def _init_schema_pg(self):
        with self._lock:
            c = self.conn
            c.execute("""
            CREATE TABLE IF NOT EXISTS games (
              id BIGINT GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY,
              user_id TEXT NOT NULL,
              result TEXT NOT NULL,
              difficulty TEXT NOT NULL,
              moves TEXT NOT NULL,
              duration_ms INTEGER NOT NULL,
              created_at TIMESTAMPTZ NOT NULL DEFAULT now()
            );
            CREATE TABLE IF NOT EXISTS scores (
              user_id TEXT PRIMARY KEY,
              wins INTEGER NOT NULL DEFAULT 0,
              losses INTEGER NOT NULL DEFAULT 0,
              draws INTEGER NOT NULL DEFAULT 0,
              updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
            );
            CREATE TABLE IF NOT EXISTS users (
              user_id TEXT PRIMARY KEY,
              password_hash TEXT NOT NULL,
              created_at TIMESTAMPTZ NOT NULL DEFAULT now()
            );
            """)
            try:
                c.execute("CREATE INDEX IF NOT EXISTS idx_games_user ON games(user_id, id DESC)")
            except Exception:
                pass

    # -- safe wrapper -----------------------------------------------------
    def _safe(self, fn):
        """Run a DB operation, auto-reconnecting once on failure.

        On the first error we try to reconnect (Neon's free-tier pooler
        drops idle connections after a sleep; SQLite is rarely an issue).
        If the reconnect fails we mark the DB broken and let the game
        keep running — persistence just no-ops.
        """
        if self.conn is None or self._broken:
            return
        with self._lock:
            try:
                fn()
            except Exception as e:
                if self._broken:
                    return
                print(f"[db:{self.kind}] error, attempting reconnect: {e}")
                ok = self._reconnect_pg() if self.kind == "postgres" else self._reconnect_sqlite()
                if not ok:
                    print(f"[db:{self.kind}] disabled after error: {e}")
                    self._broken = True
                    return
                try:
                    fn()
                except Exception as e2:
                    print(f"[db:{self.kind}] disabled after error: {e2}")
                    self._broken = True

    # -- user accounts ----------------------------------------------------
    @staticmethod
    def _sanitize_username(name: str) -> str:
        """Lowercase, strip, and restrict to [a-z0-9._-] up to 32 chars."""
        s = re.sub(r"[^a-z0-9._-]", "", (name or "").lower()).strip(".")
        return s[:32]

    def _hash_password(self, password: str, salt: bytes) -> str:
        """Return a PBKDF2-hashed password string (base64-encoded)."""
        dk = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), salt, 10_000, dklen=32
        )
        # Store as: salt_hex:hash_hex
        return f"{salt.hex()}:{dk.hex()}"

    def _verify_password(self, password: str, stored: str) -> bool:
        """Check a password against a previously stored hash."""
        try:
            salt_hex, hash_hex = stored.split(":", 1)
            salt = bytes.fromhex(salt_hex)
            dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 10_000, dklen=32)
            expected = dk.hex()
            return hmac.compare_digest(expected, hash_hex)
        except Exception:
            return False

    def create_user(self, user_id: str, password: str) -> bool:
        """Create a new user. Returns True if created, False if user exists
        or the input is invalid. Falls back to an in-memory store when the
        database is unavailable, so login still works (lost on restart)."""
        user_id = self._sanitize_username(user_id)
        if not user_id or not password or len(password) < 4 or len(user_id) > 32:
            return False

        # If the DB is broken, use the in-memory fallback.
        if self.conn is None or self._broken:
            with self._lock:
                if user_id in self._mem_users:
                    return False
                self._mem_users[user_id] = self._hash_password(password, secrets.token_bytes(16))
            print("[db] create_user in-memory fallback (no live DB)")
            return True

        inserted = False

        def fn():
            nonlocal inserted
            if self.kind == "postgres":
                cur = self.conn.execute(
                    "INSERT INTO users (user_id, password_hash) VALUES (%s, %s) "
                    "ON CONFLICT (user_id) DO NOTHING",
                    (user_id, self._hash_password(password, secrets.token_bytes(16))),
                )
            else:
                cur = self.conn.execute(
                    "INSERT OR IGNORE INTO users (user_id, password_hash) VALUES (?, ?)",
                    (user_id, self._hash_password(password, secrets.token_bytes(16))),
                )
            inserted = getattr(cur, "rowcount", -1) == 1

        self._safe(fn)
        return inserted

    def verify_user(self, user_id: str, password: str) -> bool:
        """Verify a user's password. Returns True if correct."""
        user_id = self._sanitize_username(user_id)
        if not user_id:
            return False

        # In-memory fallback if the DB is down.
        if self.conn is None or self._broken:
            with self._lock:
                stored = self._mem_users.get(user_id)
            if stored is None:
                return False
            return self._verify_password(password, stored)

        stored = self._fetch_stored_hash(user_id)
        if stored is None:
            return False
        return self._verify_password(password, stored)

    def _fetch_stored_hash(self, user_id: str) -> str | None:
        """Fetch the stored password hash for user_id, or None."""
        out: dict[str, str | None] = {"val": None}

        def fetch():
            if self.kind == "postgres":
                cur = self.conn.execute(
                    "SELECT password_hash FROM users WHERE user_id = %s", (user_id,)
                )
            else:
                cur = self.conn.execute(
                    "SELECT password_hash FROM users WHERE user_id = ?", (user_id,)
                )
            row = cur.fetchone()
            out["val"] = row[0] if row else None

        self._safe(fetch)
        return out["val"]

    def user_score(self, user_id: str) -> dict | None:
        """Return {wins, losses, draws} for a user, or None if unknown."""
        if not user_id:
            return None
        out: dict[str, dict | None] = {"val": None}

        def fetch():
            if self.kind == "postgres":
                cur = self.conn.execute(
                    "SELECT wins, losses, draws FROM scores WHERE user_id = %s", (user_id,)
                )
            else:
                cur = self.conn.execute(
                    "SELECT wins, losses, draws FROM scores WHERE user_id = ?", (user_id,)
                )
            r = cur.fetchone()
            out["val"] = {"wins": r[0], "losses": r[1], "draws": r[2]} if r else None

        self._safe(fetch)
        return out["val"]

    def record_game(self, user: str, result: str, difficulty: str,
                    moves: list[int], duration_ms: int) -> None:
        col = "wins" if result == "you" else "losses" if result == "ai" else "draws"

        def fn():
            if self.kind == "postgres":
                self.conn.execute(
                    "INSERT INTO games (user_id, result, difficulty, moves, duration_ms) "
                    "VALUES (%s, %s, %s, %s, %s)",
                    (user, result, difficulty, json.dumps(moves), duration_ms))
                self.conn.execute(
                    f"""
                    INSERT INTO scores (user_id, {col}) VALUES (%s, 1)
                    ON CONFLICT (user_id) DO UPDATE SET
                      {col} = scores.{col} + 1, updated_at = now()
                    """, (user,))
            else:
                self.conn.execute(
                    "INSERT INTO games (user_id, result, difficulty, moves, duration_ms) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (user, result, difficulty, json.dumps(moves), duration_ms))
                self.conn.execute(
                    f"""
                    INSERT INTO scores (user_id, {col}) VALUES (?, 1)
                    ON CONFLICT (user_id) DO UPDATE SET
                      {col} = scores.{col} + 1, updated_at = datetime('now')
                    """, (user,))
                self.conn.commit()
        self._safe(fn)

    def leaderboard(self, limit: int = 15) -> list[dict]:
        rows = []

        def fn():
            nonlocal rows
            q = ("SELECT user_id, wins, losses, draws, "
                 "(wins+losses+draws) AS total FROM scores "
                 "ORDER BY wins DESC, total DESC LIMIT ?"
                 if self.kind == "sqlite" else
                 "SELECT user_id, wins, losses, draws, "
                 "(wins+losses+draws) AS total FROM scores "
                 "ORDER BY wins DESC, total DESC LIMIT %s")
            cur = self.conn.execute(q, (limit,) if self.kind == "sqlite" else (limit,))
            rows = [dict(zip(["user_id", "wins", "losses", "draws", "total"], r))
                    for r in cur.fetchall()]
        self._safe(fn)
        return rows

    def recent_games(self, user: str, limit: int = 10) -> list[dict]:
        rows = []

        def fn():
            nonlocal rows
            q = ("SELECT id, result, difficulty, moves, duration_ms, created_at "
                 "FROM games WHERE user_id = ? ORDER BY id DESC LIMIT ?"
                 if self.kind == "sqlite" else
                 "SELECT id, result, difficulty, moves, duration_ms, created_at "
                 "FROM games WHERE user_id = %s ORDER BY id DESC LIMIT %s")
            cur = self.conn.execute(q, (user, limit))
            for r in cur.fetchall():
                row = dict(zip(["id", "result", "difficulty", "moves",
                                "duration_ms", "created_at"], r))
                row["moves"] = json.loads(row["moves"]) if isinstance(row["moves"], str) else row["moves"]
                rows.append(row)
        self._safe(fn)
        return rows


def open_database() -> Database:
    url = os.environ.get("DATABASE_URL", "").strip()
    if url.startswith("postgresql://"):
        url = url.replace("postgresql://", "postgres://", 1)
    return Database(url or None)
