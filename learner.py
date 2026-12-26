"""Online learner — the AI keeps improving from games people actually play.

Finished games are fed into a small bounded buffer. A background thread
periodically:
  1. replays the stored games and annotates positions with MCTS, using the
     *current* model, producing (board, policy, value) targets;
  2. tops the batch up with a little MCTS self-play so the model keeps
     learning even when few users are online;
  3. fine-tunes a copy of the network, then atomically saves the weights
     to connect4/model.pt.

model.get_net() hot-reloads the checkpoint whenever its mtime changes, so
the very next AI move already uses the improved model — no restart needed.

Nothing here can crash the server: the whole cycle runs in a daemon
thread and every step is wrapped in try/except. A failed cycle just
keeps the old checkpoint.

Tuning (env vars):
  C4_LEARN=off            disable online learning entirely
  C4_LEARN_INTERVAL=sec  minimum seconds between train cycles (default 600)
  C4_LEARN_GAMES=n       new user games required to trigger a cycle (default 3)
"""
from __future__ import annotations

import copy
import os
import threading
import time

import numpy as np
import torch

from connect4.game import P1, P2, Board
from connect4.mcts import run_mcts, policy_from_mcts
from connect4.net import encode_board
from model import get_net, MODEL_PATH

MIN_GAMES = int(os.environ.get("C4_LEARN_GAMES", "3"))
MIN_INTERVAL = float(os.environ.get("C4_LEARN_INTERVAL", "600"))
BUFFER_LIMIT = 40          # finished games kept in memory
MAX_SAMPLES = 400          # samples per train cycle
ANNOTATE_EVERY = 2        # annotate 1 of every N plies per game
MCTS_DEPTH_ANNOTATE = 40  # sims per annotated position
SELFPLAY_BACKFILL = 4     # self-play games used when human games are sparse


class OnlineLearner:
    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self.buffer: list[dict] = []          # {"moves","outcome","ai_first"}
        self.new_games = 0
        self.trains = 0
        self.last_trains_at: list[float] = []
        self.last_cycle_error: str | None = None
        self.training = False
        self._lock = threading.Lock()
        self._stop = threading.Event()

    # ------------------------------------------------------------- feeding
    def offer(self, moves: list[int], outcome: str, ai_first: bool) -> None:
        """Store a finished game for later annotation. Bounded memory."""
        if not self.enabled or outcome is None or len(moves) < 4:
            return
        with self._lock:
            self.buffer.append({"moves": list(moves), "outcome": outcome,
                                "ai_first": bool(ai_first)})
            self.new_games += 1
            del self.buffer[:-BUFFER_LIMIT]

    def start(self) -> None:
        if not self.enabled:
            print("[learner] online learning disabled (C4_LEARN=off)")
            return
        t = threading.Thread(target=self._loop, name="c4-learner", daemon=True)
        t.start()
        print(f"[learner] online learning on (cycle >= {MIN_GAMES} new games, "
              f"min every {int(MIN_INTERVAL)}s)")

    def stop(self) -> None:
        self._stop.set()

    # ------------------------------------------------------------- status
    def status(self) -> dict:
        with self._lock:
            return {
                "enabled": self.enabled,
                "trains": self.trains,
                "buffer": len(self.buffer),
                "new_games": self.new_games,
                "training": self.training,
                "last_error": self.last_cycle_error,
            }

    # ------------------------------------------------------------- loop
    def _loop(self) -> None:
        while not self._stop.is_set():
            self._stop.wait(30)
            if self._stop.is_set():
                break
            due = False
            with self._lock:
                due = (self.new_games >= MIN_GAMES
                       and time.time() - self.last_cycle_at() >= MIN_INTERVAL)
            if not due:
                continue
            try:
                self._train_cycle()
            except Exception as e:  # never let the server die on a bad cycle
                with self._lock:
                    self.last_cycle_error = str(e)
                print(f"[learner] cycle failed: {e}")

    def last_cycle_at(self) -> float:
        with self._lock:
            return self.last_trains_at[-1] if self.last_trains_at else 0.0

    # ------------------------------------------------------------- cycle
    def _train_cycle(self) -> None:
        with self._lock:
            games = list(self.buffer)
            self.buffer.clear()
            self.new_games = 0
            self.training = True
        try:
            self._run_cycle(games)
        finally:
            with self._lock:
                self.training = False

    def _run_cycle(self, games: list[dict]) -> None:
        net = copy.deepcopy(get_net())
        samples = self._annotate_games(net, games)

        # Top up with a little self-play when human data is sparse.
        if len(samples) < MAX_SAMPLES // 4:
            from connect4.train import _play_game
            for _ in range(SELFPLAY_BACKFILL):
                for x, pi, v in _play_game(net, mcts_depth=MCTS_DEPTH_ANNOTATE // 2,
                                            device=torch.device("cpu")):
                    samples.append((x, pi, float(v)))

        samples = samples[:MAX_SAMPLES]
        if not samples:
            return

        loss = self._finetune(net, samples)
        self._save(net)
        with self._lock:
            self.trains += 1
            self.last_trains_at.append(time.time())
            del self.last_trains_at[:-8]
            self.last_cycle_error = None
        print(f"[learner] cycle {self.trains}: {len(samples)} samples, "
              f"final loss {loss:.4f} -> saved {os.path.basename(MODEL_PATH)}")

    def _annotate_games(self, net: torch.nn.Module,
                        games: list[dict]) -> list[tuple[torch.Tensor, np.ndarray, float]]:
        """Replay human games; MCTS-annotate every ANNOTATE_EVERY-th ply."""
        out: list[tuple[torch.Tensor, np.ndarray, float]] = []
        for g in games:
            b = Board()
            for c in g["moves"]:
                try:
                    b.make_move(c)
                except Exception:
                    break  # corrupt record; skip the rest
            # replay is done — re-play from scratch per annotated position
            for i in range(0, len(g["moves"]), ANNOTATE_EVERY):
                b2 = Board()
                try:
                    for c in g["moves"][:i]:
                        b2.make_move(c)
                    if b2.done or not b2.legal_moves():
                        continue
                    _, root, _ = run_mcts(net, b2, num_simulations=MCTS_DEPTH_ANNOTATE)
                    pi = policy_from_mcts(root)
                    legal = b2.legal_moves()
                    pi[~np.isin(np.arange(7), legal)] = 0.0
                    s = pi.sum()
                    if s > 0:
                        pi = pi / s
                    out.append((encode_board(b2), pi,
                                self._value_for(g, i, b2.to_move)))
                    if len(out) >= MAX_SAMPLES:
                        return out
                except Exception:
                    break
        return out

    def _value_for(self, g: dict, ply: int, mover: int) -> float:
        """Game value from the mover's perspective at this position.

        P1 always moves first; after `ply` moves the side to move is
        `mover`.  +1 if that mover goes on to win, -1 if they lose, 0 draw.
        """
        if g["outcome"] == "draw":
            return 0.0
        if g["outcome"] == "you":
            winner = P2 if g["ai_first"] else P1      # the human's piece
        else:  # "ai"
            winner = P1 if g["ai_first"] else P2       # the AI's piece
        return 1.0 if winner == mover else -1.0

    @staticmethod
    def _finetune(net: torch.nn.Module,
                  samples: list[tuple[torch.Tensor, np.ndarray, float]],
                  epochs: int = 2, lr: float = 3e-4) -> float:
        """Small fine-tune: policy CE + value MSE, Adam, batch 32."""
        X = torch.stack([s[0] for s in samples])
        PI = torch.stack([torch.as_tensor(s[1], dtype=torch.float32) for s in samples])
        V = torch.tensor([s[2] for s in samples], dtype=torch.float32)
        ds = torch.utils.data.TensorDataset(X, PI, V)
        dl = torch.utils.data.DataLoader(ds, batch_size=32, shuffle=True)
        opt = torch.optim.Adam(net.parameters(), lr=lr)
        net.train()
        last = 0.0
        for _ in range(epochs):
            for xb, pb, vb in dl:
                moves, value = net(xb)
                log_p = torch.log_softmax(moves, dim=1)
                policy_loss = -(pb.clamp_min(1e-8) * log_p).sum(dim=1).mean()
                value_loss = torch.nn.functional.mse_loss(2.0 * value - 1.0, vb)
                loss = policy_loss + value_loss
                opt.zero_grad()
                loss.backward()
                opt.step()
                last = loss.item()
        net.eval()
        return last

    @staticmethod
    def _save(net: torch.nn.Module) -> None:
        """Atomic checkpoint swap — model.get_net() hot-reloads by mtime."""
        tmp = MODEL_PATH + ".tmp"
        torch.save(net.state_dict(), tmp)
        os.replace(tmp, MODEL_PATH)


_learner: OnlineLearner | None = None


def get_learner() -> OnlineLearner:
    """Process-wide learner (created lazily; disabled when C4_LEARN=off)."""
    global _learner
    if _learner is None:
        enabled = os.environ.get("C4_LEARN", "on").lower() not in ("off", "0", "false")
        _learner = OnlineLearner(enabled=enabled)
    return _learner
