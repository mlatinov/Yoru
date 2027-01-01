"""The 12 handmade features F (data_pipeline.md, phase 4), White's count minus Black's.

    python -m yoru_data.features SPLIT_DIR [SPLIT_DIR ...]      writes F.npy in each

Choices the text leaves open: a doubled passed pawn counts for both pawns; mobility is
attacked squares not held by an own piece (no pawn or king moves); feature 12 counts, for
each piece including pawns, the attacked squares next to the enemy king.
"""
import multiprocessing as mp
import pathlib
import sys

import chess
import numpy as np
import pyarrow.parquet as pq

NAMES = ["bishop_pair", "doubled", "isolated", "passed_2_4", "passed_5_6", "passed_7", "rook_open",
         "rook_half_open", "minor_mobility", "major_mobility", "king_shield", "king_attack"]


def side(b: chess.Board, c: bool):
    f = [0.0] * 12
    own, opp = b.pieces_mask(chess.PAWN, c), b.pieces_mask(chess.PAWN, not c)
    mine = b.occupied_co[c]
    f[0] = float(chess.popcount(b.pieces_mask(chess.BISHOP, c)) >= 2)
    files = [chess.popcount(own & m) for m in chess.BB_FILES]
    f[1] = float(sum(n - 1 for n in files if n > 1))
    f[2] = float(sum(n for i, n in enumerate(files)
                     if n and not (i > 0 and files[i - 1]) and not (i < 7 and files[i + 1])))
    enemy = [(chess.square_file(s), chess.square_rank(s)) for s in chess.scan_forward(opp)]
    for s in chess.scan_forward(own):
        x, y = chess.square_file(s), chess.square_rank(s)
        if not any(abs(ex - x) <= 1 and (ey > y if c else ey < y) for ex, ey in enemy):
            rank = y + 1 if c else 8 - y
            f[3 if rank <= 4 else 4 if rank <= 6 else 5] += 1
    for s in chess.scan_forward(b.pieces_mask(chess.ROOK, c)):
        m = chess.BB_FILES[chess.square_file(s)]
        if not own & m:
            f[7 if opp & m else 6] += 1
    ring = chess.BB_KING_ATTACKS[b.king(not c)]
    for s in chess.scan_forward(mine):
        t, a = b.piece_type_at(s), b.attacks_mask(s)
        if t in (chess.KNIGHT, chess.BISHOP):
            f[8] += chess.popcount(a & ~mine) / 10
        elif t in (chess.ROOK, chess.QUEEN):
            f[9] += chess.popcount(a & ~mine) / 10
        if t != chess.KING:
            f[11] += chess.popcount(a & ring) / 10
    k = b.king(c)
    x, y = chess.square_file(k), chess.square_rank(k)
    for dy in (1, 2):
        r = y + dy if c else y - dy
        if 0 <= r < 8:
            for fx in range(max(0, x - 1), min(8, x + 2)):
                f[10] += bool(own & chess.BB_SQUARES[chess.square(fx, r)])
    return f


def features(b: chess.Board):
    return np.subtract(side(b, True), side(b, False)).astype(np.float32)


def _fen(fen):
    return features(chess.Board(fen))


if __name__ == "__main__":
    with mp.Pool(6) as pool:
        for d in map(pathlib.Path, sys.argv[1:]):
            fens = pq.read_table(d / "meta.parquet", columns=["fen"])["fen"].to_pylist()
            F = np.stack(pool.map(_fen, fens, chunksize=500))
            np.save(d / "F.npy", F)
            print(d, F.shape, dict(zip(NAMES, F.std(0).round(2).tolist())))
