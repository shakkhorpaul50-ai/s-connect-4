"""Multi-user game sessions + persistence.

Sessions are in-memory (keyed by an opaque token carried in a cookie or the
`session` query param), so any number of browsers can play at once.

Persistence is pluggable:
  * Postgres (Neon)  — used when DATABASE_URL is set (production / Render)
  * SQLite file     — local development, zero dependencies

If the database is unreachable the game still works; persistence just
silently no-ops (and logs once) so a DB outage can't break playability.
"""
from __future__ import annotations

import json
import os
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

    def __init__(self, first: str = "player", difficulty: str = "hard", name: str = ""):
        self.board = Board()
        self.ai_first = (first == "ai")
        self.difficulty = difficulty if difficulty in DEPTHS else "hard"
        self.name = (name or "").strip()[:32] or "anonymous"
        self.started = time.time()
        self.undo_stack: list[int] = []
        self.recorded = False
        self.ai_last_ms = 0.0
        self.last_active = time.time()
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
        if self.board.done or self.outcome() is not None:
            raise GameError("game is over")
        self.board.make_move(col)
        self.undo_stack.append(col)
        if self.outcome() is None:
            self._ai_plays()

    def undo(self) -> None:
        """Undo the player's last move and the AI's reply (2 plies)."""
        if len(self.board.history) < 2:
            raise GameError("nothing to undo")
        for _ in range(2):
            self.board.undo()
            if self.undo_stack:
                self.undo_stack.pop()
        self.recorded = False  # outcome may change again if they keep playing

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

    All methods are no-ops that log a warning when the connection is dead,
    so the game stays playable without a database.
    """

    def __init__(self, url: str | None = None):
        self.kind = "none"
        self.conn = None
        self._lock = threading.Lock()
        self._broken = False
        if url:
            self.kind = "postgres"
            self._connect_pg(url)
        else:
            self.kind = "sqlite"
            self._connect_sqlite()

    # -- setup ------------------------------------------------------------
    def _connect_pg(self, url: str):
        import psycopg  # lazy: only needed when DATABASE_URL is set
        # Neon's pooler is PgBouncer: disable server-side prepared statements
        kwargs = {"prepare_threshold": None} if "neon.tech" in url else {}
        self.conn = psycopg.connect(url, **kwargs, autocommit=True)
        self._init_schema_pg()

    def _connect_sqlite(self):
        path = os.path.join(ROOT, "c4.db")
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self._init_schema_sqlite()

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
            """)
            try:
                c.execute("CREATE INDEX IF NOT EXISTS idx_games_user ON games(user_id, id DESC)")
            except Exception:
                pass

    # -- safe wrapper -----------------------------------------------------
    def _safe(self, fn):
        if self.conn is None or self._broken:
            return
        with self._lock:
            try:
                fn()
            except Exception as e:  # keep the game alive
                if not self._broken:
                    print(f"[db:{self.kind}] disabled after error: {e}")
                    self._broken = True

    # -- API --------------------------------------------------------------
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
