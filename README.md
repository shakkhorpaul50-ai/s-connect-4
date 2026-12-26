# Connect Four — AI model + web app

An end-to-end Connect Four project:

* **AI model** — a small ResNet that predicts *win probability* and a *move
  distribution*, guided by **Monte Carlo Tree Search**. It is trained by
  MCTS self-play (no hand-written rules).
* **Web app** — a polished, playable game in the browser where you play
  against the model. Difficulty (MCTS depth) is selectable.

No dependencies beyond `numpy` + `torch` and the standard library.

## Layout

```
connect4/
  game.py     engine: Board, moves, win detection, gravity checks
  net.py      neural network + board encoding
  mcts.py     MCTS planner (the "AI brain")
  train.py    self-play trainer + CLI
  model.pt    trained checkpoint (created by the trainer)
web/          index.html / app.js / style.css  (the UI)
server.py     stdlib HTTP server: serves web/ and exposes a JSON API
test_connect4.py
```

## 1. Train the model

```powershell
python -m connect4.train --games 120 --depth 12
```

* `--games`  self-play games per round (more = stronger, slower).
* `--depth`  MCTS simulations per move during training (more = better
  targets, slower).

A good CPU setting is `--games 120 --depth 12` (~a few minutes). The
checkpoint is written to `connect4/model.pt`.

## 2. Run the web app

```powershell
python server.py            # default port 8321
python server.py --port 9000
```

Then open **http://127.0.0.1:8321** in a browser.

The server auto-reloads `model.pt` if it is retrained, so you can train a
better model and see it pick up without restarting.

## 3. Multi-user + persistence

The app is now **multi-user** — each browser gets its own game via a
`c4` cookie, so many players can play at the same time. Each player sets a
name; finished games are recorded and a **leaderboard** (wins) and
**recent-games** list are shown in the sidebar.

* **No database configured** → games live in memory (per session) and a
  local `c4.db` (SQLite) records them. Fully self-contained.
* **`DATABASE_URL` set** (Postgres / Neon) → that database is used instead
  of SQLite. Tables are created automatically on first boot.

Neon setup:
1. Create a Neon project, get the **Pooled** connection string.
2. Put it in the app's `DATABASE_URL` env var (Render does this for you —
   see below).
3. Done — `server.py` connects, auto-creates the `games` and `scores`
   tables, and starts persisting.

## 4. Deploy to Render + Neon

1. `git init && git add -A && git commit` → push to a fresh GitHub repo
   (`model.pt` is committed, so the deployed app uses the trained model).
2. In Render: **New → Blueprint** and pick the repo. `render.yaml` creates
   the web service automatically (CPU torch wheel, `python server.py`).
3. Add the `DATABASE_URL` env var = your Neon **pooled** connection string.
4. Render injects `PORT`; the app binds `0.0.0.0:$PORT`.

> Free-tier Render instances sleep after ~15 min idle, so the first move
> after a sleep takes 20–60 s while Python + torch boot. A paid instance
> stays warm.

## 5. Play

Click a column (or press keys **1–7**) to drop your piece. The AI replies.
* **Difficulty** changes how deep the AI thinks (Easy / Medium / Hard).
* **First move** lets you start or let the AI open.
* **Undo** takes back your last move + the AI's reply.

## How the AI works

1. **Encoding** — the board becomes three 6×7 planes (P1, P2, "who is to
   move"), each normalized to [-1, 1].
2. **Network** — a 3-conv ResNet trunk feeds two heads: a 7-wide
   *move* head (how good each column looks) and a *value* head
   (probability the to-move side wins).
3. **MCTS** — a fixed number of playouts. Each playout descends with PUCT
   (mean Q + prior bonus), the network evaluates the leaf, the result is
   backpropagated. Best child = most visits.
4. **Training** — both sides self-play with MCTS; every position becomes a
   (encoded board, MCTS visit distribution, game outcome) target. Loss is
   policy cross-entropy + value MSE. More self-play → stronger model.

## Notes / limits

* The trained model beats a random player convincingly (10/0 in quick
  tests) and is playable; it is *not* a perfect solver. A deeper MCTS at
  inference time (Hard) plays far better than the network alone.
* To make it near-unbeatable, raise training games/depth and/or raise the
  inference MCTS depth.
* The server keeps one shared session — fine for a single player, not
  multi-user.
