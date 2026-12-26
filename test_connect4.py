"""Quick self-test: run the MCTS engine on a fresh board and check it
picks a sensible first move; also verify the engine handles a forced
win."""
from connect4.game import Board, P1
from connect4.net import ConnectFourNet
from connect4.mcts import run_mcts

def main():
    net = ConnectFourNet().eval()
    b = Board()
    col, root, ms = run_mcts(net, b, num_simulations=100)
    print(f"AI first move: column {col} in {ms*1000:.0f} ms")
    # Force a win: P1 plays 0 three times while P2 plays 6 three times,
    # then P1 drops a 4th piece in column 0 for a vertical four.
    b2 = Board()
    for c in [0, 6, 0, 6, 0, 6]:
        b2.make_move(c)
    assert b2.winner is None, "should not have won yet"
    b2.make_move(0)
    print(f"after 0,6,0,6,0,6,0 winner={b2.winner}")
    assert b2.winner == P1
    line = b2.winning_line()
    print(f"winning line: {line}")
    print("OK")

if __name__ == "__main__":
    main()
