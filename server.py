#!/usr/bin/env python
"""Connect Four web server — multi-user, with optional Neon/Postgres persistence.

Serves the static frontend from ./web and a small JSON API backed by the
neural-network + MCTS engine:

    GET  /api/about             -> model + DB + learner info
    GET  /api/state            -> your active game (cookie-based session)
    GET  /api/leaderboard      -> top players by wins
    GET  /api/history          -> your most recent saved games
    GET  /api/me               -> who is signed in (if anyone)
    POST /api/register         -> {"username","password"} create account
    POST /api/login           -> {"username","password"} sign in
    POST /api/logout          -> sign out
    POST /api/reset           -> {"first","difficulty","name"} new game
    POST /api/move            -> {"col"} player move only (returns at once)
    POST /api/ai_move         -> the AI's reply to your last move
    POST /api/undo            -> undo player move + AI reply
    POST /api/difficulty      -> {"level"} thinking depth for the current game
    POST /api/name            -> {"name"} set display name (leaderboard)

Sessions are per-browser via a `c4` cookie (or `?session=` param / JSON
"session" field for server-to-server calls). Signing in binds the username
to that session; finished games are then recorded under the account name.
Accounts are PBKDF2-hashed in the database (`users` table) — without a DB
they fall back to in-memory, lost on restart. Games are persisted when a
database is available (`DATABASE_URL` for Neon/Postgres; otherwise local
SQLite). Without any database the game still works — persistence no-ops.

The model checkpoint (connect4/model.pt) hot-reloads whenever it changes,
which is how the online learner's fine-tunes take effect without a restart.
"""
from __future__ import annotations

import json
import os
import secrets
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from connect4.game import Board, GameError
from model import get_net, model_trained
from store import (DEPTHS, Database, GameSession, SessionPool,
                   open_database)
from learner import get_learner

ROOT = os.path.dirname(os.path.abspath(__file__))
WEB_DIR = os.path.join(ROOT, "web")

sessions = SessionPool()
db: Database
learner = get_learner()
_UNSET = object()


# --------------------------------------------------------------------- http

class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # quiet
        pass

    # -------------------------------------------------------------- helpers
    def _write_json(self, code: int, obj: dict, set_cookie: str | None = None):
        body = json.dumps(obj).encode()
        self.send_response(code)
        if set_cookie:
            self.send_header("Set-Cookie",
                             f"c4={set_cookie}; Path=/; Max-Age=31536000; SameSite=Lax")
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _write_file(self, path: str):
        path = path.lstrip("/") or "index.html"
        full = os.path.normpath(os.path.join(WEB_DIR, path))
        if not full.startswith(WEB_DIR) or not os.path.isfile(full):
            self._write_json(404, {"error": "not found"})
            return
        ctype = "text/html; charset=utf-8" if full.endswith(".html") else \
                "text/css" if full.endswith(".css") else \
                "application/javascript; charset=utf-8" if full.endswith(".js") else "text/plain"
        with open(full, "rb") as f:
            data = f.read()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length) if length else b"{}"
        return json.loads(raw or b"{}")

    def _token_from_request(self, payload: dict | None) -> str | None:
        """Resolve the session token: JSON body -> query param -> cookie."""
        if payload and payload.get("session"):
            return str(payload["session"])
        q = parse_qs(urlparse(self.path).query).get("session", [None])[0]
        if q:
            return q
        raw = self.headers.get("Cookie", "")
        for part in raw.split(";"):
            if part.strip().startswith("c4="):
                return part.strip()[3:] or None
        return None

    def _get_session(self, payload: dict | None = None,
                     defaults: dict | None = None) -> tuple[GameSession, str, bool]:
        token = self._token_from_request(payload)
        d = dict(defaults or {})
        if payload:
            d.setdefault("name", payload.get("name", ""))
        return sessions.get_or_create(token, d)

    # ---------------------------------------------------------------- GET
    def do_GET(self):
        p = urlparse(self.path).path
        if p == "/api/about":
            self._write_json(200, self._about())
        elif p == "/api/state":
            s, token, created = self._get_session()
            self._write_json(200, s.state(), set_cookie=token if created else None)
        elif p == "/api/leaderboard":
            self._write_json(200, {"leaderboard": db.leaderboard(15)})
        elif p == "/api/history":
            s, _, _ = self._get_session()
            self._write_json(200, {"games": db.recent_games(s.name, 10)})
        elif p == "/api/me":
            s, _, _ = self._get_session()
            self._write_json(200, {"signed_in": bool(getattr(s, "user", None)),
                                   "user": getattr(s, "user", None)})
        else:
            self._write_file(p)

    # --------------------------------------------------------------- POST
    def do_POST(self):
        p = urlparse(self.path).path
        try:
            payload = self._read_json()
        except json.JSONDecodeError:
            self._write_json(400, {"error": "invalid json"})
            return

        if p == "/api/reset":
            # Force a new session so the game truly resets — old cookie
            # token is ignored and a fresh token is issued.
            token = secrets.token_hex(16)
            defaults = {
                "first": payload.get("first", "player"),
                "difficulty": payload.get("difficulty", "medium"),
                "name": payload.get("name", ""),
            }
            s = GameSession(first=defaults["first"], difficulty=defaults["difficulty"], name=defaults["name"])
            # Associate the new session with the sanitized user/name from payload
            if payload.get("name"):
                s.name = payload["name"][:32]
            self._write_json(200, s.state(), set_cookie=token)

        elif p == "/api/move":
            s, token, created = self._get_session(payload)
            if created:
                self._write_json(400, {"error": "call /api/reset first"})
                return
            try:
                s.player_move(int(payload.get("col", -1)))
            except (GameError, ValueError) as e:
                self._write_json(400, {"error": str(e)})
                return
            self._maybe_record(s)          # your move may have ended the game
            self._write_json(200, s.state())

        elif p == "/api/ai_move":
            s, token, created = self._get_session(payload)
            if created:
                self._write_json(400, {"error": "call /api/reset first"})
                return
            try:
                s.ai_move()
            except GameError as e:
                self._write_json(409, {"error": str(e)})
                return
            self._maybe_record(s)          # the AI's move may have ended the game
            self._write_json(200, s.state())

        elif p == "/api/undo":
            s, token, created = self._get_session(payload)
            if created:
                self._write_json(400, {"error": "call /api/reset first"})
                return
            try:
                s.undo()
            except GameError as e:
                self._write_json(409, {"error": str(e), "conflict": True})
                return
            self._write_json(200, s.state())

        elif p == "/api/difficulty":
            s, token, created = self._get_session(payload)
            d = payload.get("level", s.difficulty)
            s.difficulty = d if d in DEPTHS else s.difficulty
            self._write_json(200, {"difficulty": s.difficulty},
                             set_cookie=token if created else None)

        elif p == "/api/name":
            s, token, created = self._get_session(payload)
            s.name = str(payload.get("name", s.name)).strip()[:32] or "anonymous"
            self._write_json(200, {"name": s.name},
                             set_cookie=token if created else None)

        elif p == "/api/register":
            username = db._sanitize_username(payload.get("username", ""))
            password = str(payload.get("password", ""))
            if not username:
                self._write_json(400, {"error": "choose a username (letters, digits, dots)"})
                return
            if len(password) < 4:
                self._write_json(400, {"error": "password must be at least 4 characters"})
                return
            if not db.create_user(username, password):
                self._write_json(409, {"error": "that username is already taken"})
                return
            s, token, created = self._get_session(payload)
            s.user = username
            s.name = username
            self._write_json(200, {"user": username, "name": s.name},
                             set_cookie=token)

        elif p == "/api/login":
            username = db._sanitize_username(payload.get("username", ""))
            password = str(payload.get("password", ""))
            if not db.verify_user(username, password):
                self._write_json(401, {"error": "wrong username or password"})
                return
            s, token, created = self._get_session(payload)
            s.user = username
            s.name = username
            self._write_json(200, {"user": username, "name": s.name},
                             set_cookie=token)

        elif p == "/api/logout":
            s, token, created = self._get_session(payload)
            s.user = None
            self._write_json(200, {"user": None},
                             set_cookie=token if created else None)

        else:
            self._write_json(404, {"error": "unknown endpoint"})

    # -------------------------------------------------------------- logic
    def _maybe_record(self, s: GameSession):
        """Persist a finished game exactly once; feed it to the online learner."""
        out = s.outcome()
        if out is None or getattr(s, "recorded", False):
            return
        s.recorded = True
        dur = int((time.time() - s.started) * 1000)
        db.record_game(s.name, out, s.difficulty, s.board.history, dur)
        learner.offer(list(s.board.history), out, s.ai_first)

    def _about(self) -> dict:
        return {
            "model_trained": model_trained(),
            "db": db.kind,
            "learner": learner.status(),
        }


def main():
    import argparse
    global db
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8321)))
    ap.add_argument("--difficulty", type=str, default=os.environ.get("C4_DIFFICULTY", "medium"))
    ap.add_argument("--host", default=os.environ.get("HOST", "0.0.0.0"))
    args = ap.parse_args()

    db = open_database()
    torch.set_num_threads(max(1, os.cpu_count() or 4))
    get_net()
    learner.start()
    print(f"Connect Four server: http://{args.host}:{args.port}")
    print(f"Model:   {'trained' if model_trained() else 'untrained (vanilla MCTS)'}")
    print(f"Storage: {db.kind}" + (" (games + leaderboard)"
                                   if db.kind != "none" else " (in-memory only)"))
    print(f"Learner: {learner.status()}")
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Listening on {args.host}:{args.port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
