import random
import chess
import numpy as np
from yoru_data.encoder import decode, encode
from yoru_data.positions import is_quiet, see


def random_positions(n, seed=0):
    rng = random.Random(seed)
    while n:
        b = chess.Board()
        for _ in range(rng.randint(1, 120)):
            moves = list(b.legal_moves)
            if not moves:
                break
            b.push(rng.choice(moves))
        yield b
        n -= 1


def test_knight_example():
    b = chess.Board("4k3/8/5n2/8/8/5N2/8/4K3 w - - 0 1")
    A, B, _, _ = encode(b)
    assert A[85] == 1 and B[85] == 1  # 86 in 1-based numbering


def test_start():
    A, B, phi, stm = encode(chess.Board())
    assert (A == B).all() and A.sum() == 16 and phi == 1 and stm == 1


def test_mirror_and_decode():
    for b in random_positions(1000):
        A, B, phi, stm = encode(b)
        A2, B2, phi2, stm2 = encode(b.mirror())
        assert (A == B2).all() and (B == A2).all() and phi == phi2 and stm == -stm2
        assert decode(A, B) == b.board_fen()


def s(fen, uci):
    return see(chess.Board(fen), chess.Move.from_uci(uci))


def test_see():
    assert s("1k1r4/1pp4p/p7/4p3/8/P5P1/1PP4P/2K1R3 w - - 0 1", "e1e5") == 100
    assert s("1k1r3q/1ppn3p/p4b2/4p3/8/P2N2P1/1PP1R1BP/2K1Q3 w - - 0 1", "d3e5") == -200
    assert s("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", "e5d6") == 100
    assert s("3rk3/8/8/3p4/8/8/8/3QK3 w - - 0 1", "d1d5") == -800
    assert s("3rk3/8/8/3p4/8/8/3R4/3QK3 w - - 0 1", "d2d5") == 100


def test_quiet():
    assert is_quiet(chess.Board(), False)
    assert not is_quiet(chess.Board(), True)
    assert not is_quiet(chess.Board("4k3/8/8/3q4/4P3/8/8/4K3 w - - 0 1"), False)
