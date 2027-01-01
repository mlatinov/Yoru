"""Balanced opening book for engine matches, from games with a Stockfish %eval.

    python -m yoru_data.book POSITIONS.parquet OUT.epd [--max-ply 20] [--max-eval 0.5]
"""
import argparse

import pyarrow.parquet as pq

ap = argparse.ArgumentParser()
ap.add_argument("src")
ap.add_argument("out")
ap.add_argument("--max-ply", type=int, default=20)
ap.add_argument("--max-eval", type=float, default=0.5)
a = ap.parse_args()
t = pq.read_table(a.src, columns=["fen", "ply", "eval"]).to_pylist()
seen = {}
for r in t:
    if r["ply"] <= a.max_ply and r["eval"] and "#" not in r["eval"] and abs(float(r["eval"])) <= a.max_eval:
        seen.setdefault(" ".join(r["fen"].split()[:4]), r["fen"])
with open(a.out, "w") as f:
    f.writelines(x + "\n" for x in seen.values())
print(len(seen), "openings")
