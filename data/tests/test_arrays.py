import chess
import numpy as np
import pyarrow.parquet as pq
import pytest
import pathlib
from yoru_data.arrays import split_of
from yoru_data.encoder import encode

D = pathlib.Path(__file__).resolve().parents[1] / "arrays" / "pilot"


def test_split_shares():
    s = [split_of(str(i)) for i in range(20000)]
    assert abs(s.count("train") / 2e4 - .8) < .01 and abs(s.count("valid") / 2e4 - .1) < .01


@pytest.mark.skipif(not D.exists(), reason="no pilot arrays")
def test_arrays_match_fens():
    d = D / "valid"
    A, B, phi, stm = (np.load(d / f"{n}.npy") for n in ("A", "B", "phi", "stm"))
    for i, fen in enumerate(pq.read_table(d / "meta.parquet")["fen"].to_pylist()):
        a, b, p, s = encode(chess.Board(fen))
        assert (a == A[i]).all() and (b == B[i]).all() and abs(p - phi[i]) < 1e-6 and s == stm[i]
