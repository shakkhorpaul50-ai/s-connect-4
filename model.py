"""Load + cache the trained Connect Four model; hot-reload when model.pt
changes on disk (e.g. after a retrain)."""
from __future__ import annotations

import os
import threading

import torch

from connect4.net import ConnectFourNet

ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(ROOT, "connect4", "model.pt")

_lock = threading.Lock()
_net: ConnectFourNet | None = None
_mtime: float = -1.0


def get_net() -> ConnectFourNet:
    """Return the current network, reloading the checkpoint if it changed."""
    global _net, _mtime
    with _lock:
        mtime = os.path.getmtime(MODEL_PATH) if os.path.exists(MODEL_PATH) else -1.0
        if _net is None or mtime != _mtime:
            if mtime > 0:
                state = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
                n = ConnectFourNet()
                n.load_state_dict(state)
            else:
                n = ConnectFourNet()
            n.eval()
            _net, _mtime = n, mtime
    return _net


def model_trained() -> bool:
    return os.path.exists(MODEL_PATH)
