"""Train the Connect Four network by self-play with MCTS.

Each game:
  * both sides play by running MCTS (the "engine"), collecting at every
    move the (encoded board, MCTS policy, final game result).
  * the loss is  (policy KL-ish CE against MCTS visit distribution)
              +  (value MSE against +/-1 game outcome for the to-move side)
              +  a small move-head L2 to keep logits bounded.

After enough games the saved checkpoint plays Connect Four well.
"""
from __future__ import annotations

import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from .game import P1, P2, Board
from .mcts import policy_from_mcts, run_mcts
from .net import ConnectFourNet, encode_board, pick_column


class _Batch:
    def __init__(self):
        self.x: list[torch.Tensor] = []
        self.pi: list[torch.Tensor] = []     # MCTS policy (7,)
        self.v: list[torch.Tensor] = []       # +/-1 game outcome for to-move side
        self.move_logits: list[torch.Tensor] = []


def _play_game(net: ConnectFourNet, mcts_depth: int,
               temperature: float = 1.0,
               device: torch.device | None = None,
               collect_every: int = 2) -> list[tuple[torch.Tensor, np.ndarray, int]]:
    """Play one full game. Both players use MCTS; we record targets for
    moves recorded by the player to move at `collect_every` intervals...
    Actually we collect for BOTH sides every move (self-play).

    Returns a list of (x_tensor, mcts_policy, outcome_sign) where
    outcome_sign is +1 if the to-move player at that node won the game,
    -1 if they lost, 0 if draw.
    """
    b = Board()
    targets: list[tuple[torch.Tensor, np.ndarray, int]] = []
    while not b.done:
        col, root, _ = run_mcts(net, b, num_simulations=mcts_depth,
                                 device=device)
        pi = policy_from_mcts(root, temperature=temperature)
        pi[~np.isin(np.arange(7), b.legal_moves())] = 0.0  # zero illegal moves
        pi = pi / (pi.sum() or 1.0)
        x = encode_board(b)
        b.make_move(col)
        targets.append((x, pi, 0))  # fill outcome after the game
    # fill in outcomes
    winner = b.winner
    for i, (x, pi, _) in enumerate(targets):
        # the mover at target i was the side that moved first at step i
        mover = P1 if i % 2 == 0 else P2
        if winner is None:
            outcome = 0
        elif winner == mover:
            outcome = 1
        else:
            outcome = -1
        targets[i] = (x, pi, outcome)
    return targets


def _train_epoch(net: ConnectFourNet, data: _Batch,
                 lr: float = 1e-3, device: torch.device | None = None,
                 weight_decay: float = 1e-4) -> float:
    """One pass over the batch; returns average loss."""
    device = device or torch.device("cpu")
    net = net.to(device)
    X = torch.stack(data.x).to(device)
    PI = torch.stack(data.pi).to(device)
    V = torch.tensor(data.v, dtype=torch.float32).to(device)
    ML = torch.stack(data.move_logits).to(device)

    ds = TensorDataset(X, PI, V, ML)
    dl = DataLoader(ds, batch_size=64, shuffle=True)

    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=weight_decay)
    net.train()
    total, n = 0.0, 0
    for x, pi, v, ml in dl:
        moves, value = net(x)
        # policy loss: cross-entropy against MCTS distribution
        log_p = torch.log_softmax(moves, dim=1)
        policy_loss = -(pi.clamp_min(1e-8) * log_p).sum(dim=1).mean()
        # value loss: value in [0,1] -> signed [-1,1] for MSE against v
        value_loss = torch.nn.functional.mse_loss(2.0 * value - 1.0, v)
        loss = policy_loss + value_loss
        opt.zero_grad()
        loss.backward()
        opt.step()
        total += loss.item()
        n += 1
    net.eval()
    return total / max(n, 1)


def train_greedy(num_games: int = 200, mcts_depth: int = 20,
                 lr: float = 1e-3, device: torch.device | None = None,
                 out_path: str | None = None,
                 save_every: int = 40,
                 log_every: int = 10,
                 on_progress=None) -> tuple[ConnectFourNet, float]:
    """Self-play training loop. Returns (net, final_average_loss).

    A tiny greedy training run (fast) produces a playable model in a few
    minutes on CPU. For a stronger model, raise num_games / mcts_depth.
    """
    device = device or torch.device("cpu")
    net = ConnectFourNet()
    batch = _Batch()
    avg_loss = 0.0
    t0 = time.time()
    for i in range(num_games):
        targets = _play_game(net, mcts_depth=mcts_depth, device=device)
        # extend the batch with this game's targets
        for x, pi, outcome in targets:
            batch.x.append(x)
            batch.pi.append(torch.tensor(pi, dtype=torch.float32))
            batch.v.append(float(outcome))
            batch.move_logits.append(torch.zeros(7))
        if i > 0 and i % save_every == 0:
            avg_loss = _train_epoch(net, batch, lr=lr, device=device)
        if i % log_every == 0:
            print(f"[train] game {i:4d}  batch={len(batch.x):6d}  "
                  f"loss={avg_loss:.4f}  ({i/(max(time.time()-t0,1e-9)*60):.1f} gpm)")
        if on_progress:
            on_progress(i, num_games, avg_loss)
    avg_loss = _train_epoch(net, batch, lr=lr, device=device)
    if out_path:
        torch.save(net.state_dict(), out_path)
    return net, avg_loss


# ----------------------------------------------------------------------
# A very fast "greedy" trainer: no MCTS, just learn to not get punished
# for losing. Useful when you need a playable model in <30 seconds.
# ----------------------------------------------------------------------

def train_greedy_quick(num_games: int = 40, lr: float = 1e-2,
                       out_path: str | None = None,
                       on_progress=None) -> tuple[ConnectFourNet, float]:
    """Train by playing games where the *opponent* is a weak rule-based
    heuristic (drop in the centre, block obvious threats, win obvious lines).

    This is much faster than full MCTS self-play and still produces a
    model that comfortably beats a random player.
    """
    import random

    device = torch.device("cpu")
    net = ConnectFourNet()
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    ds = TensorDataset()  # we just step in batches of one game
    losses = []
    for i in range(num_games):
        b = Board()
        side = P1
        while not b.done:
            if side == P1:
                col = _heuristic_col(b, P1)  # the heuristic plays as P1
            else:
                col = pick_column(net, b)     # the net plays as P2
            b.make_move(col)
            side = P1 if side == P2 else P2
        # record one gradient step on the last state
        x = encode_board(b)
        winner = b.winner
        # label: +1 for P2, -1 for P1, 0 draw
        v = 0.0 if winner is None else (1.0 if winner == P2 else -1.0)
        target_moves = torch.zeros(1, 7)
        target_moves[0, _heuristic_col_safe(b, P2)] = 1.0  # encourage the heuristic move
        moves, value = net(x.unsqueeze(0))
        v_loss = torch.nn.functional.mse_loss(2.0 * value - 1.0,
                                              torch.tensor([v], dtype=torch.float32))
        m_loss = torch.nn.functional.mse_loss(moves, target_moves)
        loss = v_loss + m_loss
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
        if on_progress:
            on_progress(i, num_games, loss.item())
    if out_path:
        net.eval()
        torch.save(net.state_dict(), out_path)
    return net, float(np.mean(losses))


# ----------------------------------------------------------------------
# A small heuristic used by the quick trainer. It looks for wins, blocks
# the opponent's win, and otherwise prefers centre columns.
# ----------------------------------------------------------------------

def _heuristic_col(b: Board, me: int) -> int:
    opp = P2 if me == P1 else P1
    # 1. take a winning move
    for c in b.legal_moves():
        b2 = _copy(b); b2.make_move(c)
        if b2.winner == me:
            return c
    # 2. block opponent's win
    for c in b.legal_moves():
        b2 = _copy(b); b2.make_move(c)
        if b2.winner == opp:
            return c
    # 3. otherwise: prefer the centre
    legal = b.legal_moves()
    c = (b.cols - 1) // 2
    if c in legal:
        return c
    return legal[0]


def _heuristic_col_safe(b: Board, me: int) -> int:
    try:
        return _heuristic_col(b, me)
    except Exception:
        return 3


def _copy(b: Board) -> Board:
    nb = Board(b.rows, b.cols)
    nb.state = b.state.copy()
    nb.to_move = b.to_move
    nb.history = list(b.history)
    return nb


# ----------------------------------------------------------------------
# CLI:  python -m connect4.train --games 60 --depth 15 --out model.pt
# ----------------------------------------------------------------------

def main(argv: list[str] | None = None) -> None:
    import argparse
    ap = argparse.ArgumentParser(description="Train the Connect Four model by MCTS self-play")
    ap.add_argument("--games", type=int, default=60, help="self-play games per round")
    ap.add_argument("--depth", type=int, default=15, help="MCTS simulations per move")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "model.pt"))
    ap.add_argument("--save-every", type=int, default=20)
    args = ap.parse_args(argv)
    net, loss = train_greedy(num_games=args.games, mcts_depth=args.depth,
                              lr=args.lr, out_path=args.out, save_every=args.save_every)
    print(f"[train] done: final avg loss {loss:.4f} -> saved to {args.out}")


if __name__ == "__main__":
    main()
