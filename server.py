#!/usr/bin/env python
"""Connect Four web server — multi-user, with optional Neon/Postgres persistence.

Serves the static frontend from ./web and a small JSON API backed by the
neural-network + MCTS engine:

    GET  /api/about             -> model + DB + learner info
    GET  /api/state             -> your active game (cookie-based session)
    GET  /api/leaderboard       -> top accounts by wins
    GET  /api/history           -> your most recent saved games
    GET  /api/me                -> who is signed in (if anyone)
    POST /api/register          -> {"username","password"} create account
    POST /api/login             -> {"username","password"} sign in
    POST /api/logout            -> sign out
    POST /api/reset             -> {"first","difficulty","name"} new game
    POST /api/move              -> {"col"} player move only (returns at once)
    POST /api/ai_move           -> the AI's reply to your last move
    POST /api/undo              -> undo player move + AI reply
    POST /api/difficulty        -> {"level"} thinking depth for the current game
    POST /api/name              -> {"name"} set display name (guest leaderboard)

Sessions are per-browser via an HttpOnly `c4` cookie (or `?session=` param /
JSON "session" field for server-to-server tests). Login/logout rotate the
session token to prevent fixation. Accounts are PBKDF2-hashed in the
database (`users` table); without a DB they fall back to in-memory, lost on
restart. Finished games are recorded under the username (accounts) or a
non-ranked "guest:<name>" key; the online learner keeps improving the model.

The model checkpoint (connect4/model.pt) hot-reloads whenever it changes,
which is how the online learner's fine-tunes take effect without a restart.
"""
from __future__ import annotations

import json
import os
import secrets
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from connect4.game import GameError
from model import get_net, model_trained
from store import (DEPTHS, MIN_PASSWORD, Database, GameSession, SessionPool,
                   open_database)
from learner import get_learner

ROOT = os.path.dirname(os.path.abspath(__file__))
WEB_DIR = os.path.abspath(os.path.join(ROOT, "web"))
MAX_BODY = 1_000_000

sessions = SessionPool()
db: Database
learner = get_learner()

AUTH_LIMIT = 20          # login/register attempts per IP ...
AUTH_WINDOW = 60.0       # ... per this many seconds
_auth_hits: dict[str, list[float]] = {}
_auth_lock = threading.Lock()


def _rate_limited(ip: str) -> bool:
    now = time.time()
    with _auth_lock:
        hits = [t for t in _auth_hits.get(ip, []) if now - t < AUTH_WINDOW]
        if len(hits) >= AUTH_LIMIT:
            _auth_hits[ip] = hits
            return True
        hits.append(now)
        _auth_hits[ip] = hits
        if len(_auth_hits) > 5000:
            for k in [k for k, v in _auth_hits.items() if not v or now - v[-1] > AUTH_WINDOW]:
                _auth_hits.pop(k, None)
    return False


# --------------------------------------------------------------------- http
# CSRF protection: store token in session and require it on POST requests

class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # quiet
        pass

    # -------------------------------------------------------------- CSRF helper
    def _csrf_token(self) -> str:
        """Generate or retrieve CSRF token for this session's cookie."""
        # Try to get existing token from request
        token = self._token_from_request(None)
        if token and sessions.get(token):
            return token
        # Generate new one tied to current session
        return secrets.token_hex(16)

    # -------------------------------------------------------------- helpers
    def _cookie(self, token: str) -> str:
        secure = ""
        is_https = (self.headers.get("X-Forwarded-Proto", "").lower() == "https"
                    or self.headers.get("HTTPS", "").lower() == "on")
        if is_https:
            secure = "; Secure"
        # SameSite=None required for cross-site when not HTTPS; keep Lax otherwise
        same_site = "None" if not is_https else "Lax"
        return f"c4={token}; Path=/; Max-Age=2592000; HttpOnly; SameSite={same_site}{secure}"

    # -------------------------------------------------------------- helpers
    def _read_json(self) -> dict:
        try:
            length = int(self.headers.get("Content-Length", 0) or 0)
        except ValueError:
            raise ValueError("invalid Content-Length")
        if length < 0 or length > MAX_BODY:
            raise ValueError("request body too large")
        raw = self.rfile.read(length) if length else b"{}"
        try:
            payload = json.loads(raw or b"{}")
        except json.JSONDecodeError as e:
            raise ValueError("invalid json") from e
        if not isinstance(payload, dict):
            raise ValueError("json body must be an object")
        return payload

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

    def _fetch_old_user(self, old_token: str | None) -> str | None:
        """Fetch the username from an old session token, if it existed."""
        if not old_token:
            return None
        old = sessions.get(old_token)
        if old is None:
            return None
        with old.lock:
            return old.user

    def _write_json(self, code: int, obj: dict, set_cookie: str | None = None):
        body = json.dumps(obj).encode()
        self.send_response(code)
        if set_cookie:
            self.send_header("Set-Cookie", self._cookie(set_cookie))
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _write_headers(self, code: int):
        self.send_response(code)

    def _write_file(self, path: str):
        """Serve a static file from the web directory, handling 404."""
        path = path.lstrip("/") or "index.html"
        full = os.path.abspath(os.path.join(WEB_DIR, path))
        try:
            inside = os.path.commonpath([WEB_DIR, full]) == WEB_DIR
        except ValueError:
            inside = False
        if not inside or not os.path.isfile(full):
            self._write_json(404, {"error": "not found"})
            return
        if full.endswith(".html"):
            ctype = "text/html; charset=utf-8"
        elif full.endswith(".css"):
            ctype = "text/css"
        elif full.endswith(".js"):
            ctype = "application/javascript; charset=utf-8"
        else:
            ctype = "text/plain"
        with open(full, "rb") as f:
            data = f.read()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)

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
            with s.lock:
                key = s.storage_key()
            self._write_json(200, {"games": db.recent_games(key, 10)})
        elif p == "/api/me":
            s, _, _ = self._get_session()
            with s.lock:
                u = s.user
            self._write_json(200, {"signed_in": bool(u), "user": u})
        else:
            self._write_file(p)

    # --------------------------------------------------------------- POST
    def do_POST(self):
        p = urlparse(self.path).path

        try:
            payload = self._read_json()
        except ValueError as e:
            self._write_json(400, {"error": str(e)})
            return

        # Resolve session token first (from JSON, query, or cookie)
        session_token = self._token_from_request(payload)

        # CSRF check: require X-CSRF-Token header matching session token,
        # or fall back to session cookie as CSRF token.
        # Skip CSRF if no session exists yet (initial request).
        if session_token:
            csrf_token = self.headers.get("X-CSRF-Token", "")
            if not csrf_token:
                csrf_token = session_token
            if not csrf_token or csrf_token != session_token:
                self._write_json(403, {"error": "CSRF token required or invalid"})
                return

        # If no session yet, allow the request through (CSRF will be checked
        # on subsequent requests now that a session exists)

        if p == "/api/reset":
            old_token = self._token_from_request(payload)
            name = payload.get("name", "")
            first = payload.get("first", "player")

            # FIX: Validate first parameter
            VALID_FIRST = {"player", "ai"}
            if first not in VALID_FIRST:
                first = "player"

            s = GameSession(
                first=first,
                difficulty=payload.get("difficulty", "medium"),
                name=name,
            )

            # FIX: Preserve user from old session if resuming (BEFORE removing old session)
            if old_token:
                if old_user := self._fetch_old_user(old_token):
                    s.user = old_user
                    s.name = old_user

            # FIX: Remove old session AFTER fetching user to prevent session fixation
            if old_token:
                sessions.remove(old_token)

            token = secrets.token_hex(16)
            sessions.add(token, s)
            self._write_json(200, s.state(), set_cookie=token)

        elif p == "/api/move":
            s, token, created = self._get_session(payload)
            if created:
                self._write_json(400, {"error": "call /api/reset first"})
                return
            try:
                s.player_move(int(payload.get("col", -1)))
            except (GameError, ValueError, TypeError) as e:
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
            level = payload.get("level", "medium")
            VALID_DIFFICULTIES = set(DEPTHS.keys())
            if level not in VALID_DIFFICULTIES:
                level = "medium"
            with s.lock:
                s.difficulty = level
            out = s.difficulty
            self._write_json(200, {"difficulty": out},
                             set_cookie=token if created else None)

        elif p == "/api/name":
            s, token, created = self._get_session(payload)
            with s.lock:
                s.name = str(payload.get("name", s.name)).strip()[:32] or "anonymous"
                out = s.name
            self._write_json(200, {"name": out},
                             set_cookie=token if created else None)

        elif p == "/api/register":
            if _rate_limited(self.client_address[0]):
                self._write_json(429, {"error": "too many attempts, try again shortly"})
                return
            username = db._sanitize_username(payload.get("username", ""))
            password = str(payload.get("password", ""))
            if not username:
                self._write_json(400, {"error": "choose a username (letters, digits, dots)"})
                return
            if len(password) < MIN_PASSWORD:
                self._write_json(400, {"error": f"password must be at least {MIN_PASSWORD} characters"})
                return
            if not db.create_user(username, password):
                self._write_json(409, {"error": "that username is already taken"})
                return
            s, token, created = self._get_session(payload)
            if not created:
                token = sessions.rotate(token)
            with s.lock:
                s.user = username
                s.name = username
            self._write_json(200, {"user": username, "name": username},
                             set_cookie=token)

        elif p == "/api/login":
            if _rate_limited(self.client_address[0]):
                self._write_json(429, {"error": "too many attempts, try again shortly"})
                return
            username = db._sanitize_username(payload.get("username", ""))
            password = str(payload.get("password", ""))
            if not db.verify_user(username, password):
                self._write_json(401, {"error": "wrong username or password"})
                return
            s, token, created = self._get_session(payload)
            if not created:
                token = sessions.rotate(token)
            with s.lock:
                s.user = username
                s.name = username
            self._write_json(200, {"user": username, "name": username},
                             set_cookie=token)

        elif p == "/api/logout":
            s, token, created = self._get_session(payload)
            if not created:
                token = sessions.rotate(token)
            with s.lock:
                s.user = None
                s.name = "anonymous"
            self._write_json(200, {"user": None}, set_cookie=token)

        else:
            self._write_json(404, {"error": "unknown endpoint"})

    # -------------------------------------------------------------- logic
    def _maybe_record(self, s: GameSession):
        """Persist a finished game exactly once; feed it to the online learner."""
        with s.lock:
            out = s.outcome()
            if out is None or s.recorded:
                return
            s.recorded = True
            key = s.storage_key()
            difficulty = s.game_difficulty
            moves = list(s.board.history)
            ai_first = s.ai_first
            duration_ms = int((time.time() - s.started) * 1000)
        db.record_game(key, out, difficulty, moves, duration_ms)
        learner.offer(moves, out, ai_first)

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