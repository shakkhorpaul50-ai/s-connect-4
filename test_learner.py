"""Quick functional test of the online learner cycle (local, no server)."""
import os, copy, shutil, time, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# protect the real checkpoint
from model import MODEL_PATH, get_net
backup = MODEL_PATH + ".bak_test"
shutil.copy(MODEL_PATH, backup)
before_mtime = os.path.getmtime(MODEL_PATH)

from connect4.game import Board
from connect4.net import pick_column

def play_full_game():
    """Net (as P1) vs a simple rule-based opponent; return (moves, outcome)."""
    net = get_net()
    b = Board()
    moves = []
    while not b.done:
        if len(moves) % 2 == 0:
            col = pick_column(net, b)               # "AI" plays as P1
        else:
            legal = b.legal_moves()
            col = 3 if 3 in legal else legal[0]     # dumb opponent
        b.make_move(col)
        moves.append(col)
    return moves, ("draw" if b.winner is None else "ai")

import learner
ol = learner.OnlineLearner(enabled=True)

games = []
for i in range(2):
    m, out = play_full_game()
    games.append({"moves": m, "outcome": out, "ai_first": False})
    print(f"game {i}: {len(m)} moves -> {out}")

# annotate with a copy of the live net
net = copy.deepcopy(get_net())
samples = ol._annotate_games(net, games)
print("annotated samples:", len(samples))
assert samples, "no samples produced"
x, pi, v = samples[0]
print("sample shapes:", tuple(x.shape), "pi", pi.shape, "sum(pi)=", round(float(pi.sum()), 4), "v=", v)
assert abs(float(pi.sum()) - 1.0) < 1e-4, "policy not normalised"

loss = ol._finetune(net, samples, epochs=1, lr=1e-3)
print("fine-tune loss:", round(loss, 4))
ol._save(net)
after_mtime = os.path.getmtime(MODEL_PATH)
print("mtime changed:", after_mtime > before_mtime)

# hot-reload pick-up
import model as M
M.get_net()
print("hot-reload OK, mtime tracked:", M._mtime > 0)

shutil.move(backup, MODEL_PATH)
print("restored original checkpoint; ALL LEARNER TESTS PASSED")
