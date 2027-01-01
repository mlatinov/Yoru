"""FEN/board to model inputs. Conventions: CLAUDE.md."""
import chess
import numpy as np

PHASE = {chess.KNIGHT: 1, chess.BISHOP: 1, chess.ROOK: 2, chess.QUEEN: 4}


def indices(board: chess.Board):
    """0-based input indices 64*k0 + s0 for White (A) and mirrored Black (B)."""
    a, b = [], []
    for sq, pc in board.piece_map().items():
        k0 = pc.piece_type - 1
        if pc.color == chess.WHITE:
            a.append(64 * k0 + sq)
        else:
            b.append(64 * k0 + (sq ^ 56))
    return sorted(a), sorted(b)


def phi(board: chess.Board) -> float:
    n = sum(w * chess.popcount(board.pieces_mask(t, c))
            for t, w in PHASE.items() for c in (True, False))
    return min(24, n) / 24


def stm(board: chess.Board) -> int:
    return 1 if board.turn == chess.WHITE else -1


def encode(board: chess.Board):
    A = np.zeros(384, np.float32)
    B = np.zeros(384, np.float32)
    a, b = indices(board)
    A[a] = 1
    B[b] = 1
    return A, B, phi(board), stm(board)


def decode(A, B):
    """Piece placement back from A and B."""
    board = chess.Board(None)
    for p in np.flatnonzero(A):
        board.set_piece_at(int(p) % 64, chess.Piece(int(p) // 64 + 1, True))
    for p in np.flatnonzero(B):
        board.set_piece_at((int(p) % 64) ^ 56, chess.Piece(int(p) // 64 + 1, False))
    return board.board_fen()
