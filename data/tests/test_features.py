import chess
import numpy as np
from test_encoder import random_positions
from yoru_data.features import NAMES, features, side


def test_mirror_negates():
    for b in random_positions(500, seed=5):
        assert np.allclose(features(b), -features(b.mirror()))


def f(fen, c=True):
    return dict(zip(NAMES, side(chess.Board(fen), c)))


def test_start_is_even():
    assert not features(chess.Board()).any()
    s = side(chess.Board(), True)
    assert s[10] == 3 and s[0] == 1 and s[8] == 0.4


def test_pawns():
    w = f("4k3/P7/8/2P5/8/3P4/P2P2p1/4K3 w - - 0 1")
    assert w["doubled"] == 2 and w["isolated"] == 2
    assert w["passed_7"] == 1 and w["passed_5_6"] == 1 and w["passed_2_4"] == 3


def test_rooks_and_king():
    w = f("4k3/3p4/8/8/8/8/5PPP/R2R2K1 w - - 0 1")
    assert w["rook_open"] == 1 and w["rook_half_open"] == 1 and w["king_shield"] == 3
    assert w["king_attack"] == 0.1  # Rd1xd7 touches d7
