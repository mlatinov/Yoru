"""Positions parquet to model arrays.

    python -m yoru_data.arrays POSITIONS.parquet OUTDIR [--subsets 5000 20000 ...]

Splits by hash of the game id (80/10/10). Training rows are ordered by a second hash, so
each subset is the head of the next one: random, and nested.
"""
import argparse
import hashlib
import json
import pathlib
import subprocess

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

META = ["game_id", "fen", "ply", "white_elo", "black_elo", "time_control", "date", "termination", "eval"]


def h64(salt, gid):
    return int.from_bytes(hashlib.sha256(f"{salt}:{gid}".encode()).digest()[:8], "big")


def split_of(gid):
    u = h64("split", gid) % 10
    return "train" if u < 8 else "valid" if u == 8 else "test"


def one_hot(lists, out):
    off = np.asarray(lists.offsets)
    out[np.repeat(np.arange(len(lists)), np.diff(off)), np.asarray(lists.flatten())] = 1


def write_split(t, d):
    d.mkdir(parents=True, exist_ok=True)
    n = t.num_rows
    np.save(d / "N.npy", np.int64(n))
    for name, col in (("A", "a_idx"), ("B", "b_idx")):
        m = np.zeros((n, 384), np.float32)
        one_hot(t[col].combine_chunks(), m)
        np.save(d / f"{name}.npy", m)
    for c in ("phi", "stm", "win", "draw", "loss"):
        np.save(d / f"{c}.npy", t[c].to_numpy().astype(np.float32))
    elo = (t["white_elo"].to_numpy() - t["black_elo"].to_numpy()) / 400
    np.save(d / "elo.npy", elo.astype(np.float32))
    pq.write_table(t.select(META), d / "meta.parquet", compression="zstd")


def report(t):
    A = np.zeros((t.num_rows, 384), np.float32)
    B = np.zeros_like(A)
    one_hot(t["a_idx"].combine_chunks(), A)
    one_hot(t["b_idx"].combine_chunks(), B)
    v = np.repeat([1, 3, 3, 5, 9, 0], 64).astype(np.float32)
    mat = np.rint((A - B) @ v).astype(int)
    w, dr, phi = (t[c].to_numpy() for c in ("win", "draw", "phi"))
    s = w + dr / 2
    r = dict(wdl=[round(float(x), 4) for x in (w.mean(), dr.mean(), 1 - w.mean() - dr.mean())],
             phi_deciles=np.quantile(phi, np.linspace(0, 1, 11)).round(3).tolist(), score_by_material={})
    for m in range(-6, 7):
        k = np.clip(mat, -6, 6) == m
        r["score_by_material"][m] = [int(k.sum()), round(float(s[k].mean()), 3) if k.any() else None]
    return r


def sha256(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main(src, out, subsets, source_sha=None):
    out = pathlib.Path(out)
    t = pq.read_table(src)
    ids = t["game_id"].to_pylist()
    assert len(set(ids)) == len(ids), "duplicate games"
    splits = np.array([split_of(g) for g in ids])
    order = np.argsort(np.array([h64("order", g) for g in ids], dtype=np.uint64))
    info = json.loads(pathlib.Path(src).with_suffix(".json").read_text())
    sizes = {}
    for s in ("train", "valid", "test"):
        part = t.take(pa.array(order[splits[order] == s]))
        write_split(part, out / s)
        sizes[s] = part.num_rows
        if s == "train":
            for n in subsets:
                if n <= part.num_rows:
                    name = f"train_{n // 1000}k"
                    write_split(part.slice(0, n), out / name)
                    sizes[name] = n
    code = subprocess.run(["git", "describe", "--always", "--dirty"], capture_output=True, text=True,
                          cwd=pathlib.Path(__file__).parent).stdout.strip()
    man = dict(reader=info, positions_sha256=sha256(src), raw_sha256=source_sha, code_version=code,
               sizes=sizes, report=report(t))
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    return man


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--subsets", type=int, nargs="*", default=[5000, 20000, 50000, 100000])
    ap.add_argument("--raw-sha256")
    a = ap.parse_args()
    m = main(a.src, a.out, a.subsets, a.raw_sha256)
    print(json.dumps({k: m[k] for k in ("sizes", "report")}))
