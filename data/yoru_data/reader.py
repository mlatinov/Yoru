"""Stream a Lichess month, filter games, choose one quiet position per game.

    python -m yoru_data.reader RAW.pgn.zst OUT.parquet [--target 625000]

Reads a partly downloaded file too. Writes OUT.parquet (one row per position, in file
order) and OUT.json (filters, counts lost at each one, seed, source).
"""
import argparse
import collections
import hashlib
import json
import multiprocessing as mp
import pathlib
import random
import re
import time

import chess
import pyarrow as pa
import pyarrow.parquet as pq
import zstandard

from .encoder import indices, phi
from .positions import is_quiet

DEFAULTS = dict(min_elo=1800, min_duration=480, min_plies=40, first_ply=16, last_margin=10, seed=1)
TAG = re.compile(r'^\[(\w+) "(.*)"\]$', re.M)
TOKEN = re.compile(r"\{([^}]*)\}|(\d+\.+)|(1-0|0-1|1/2-1/2|\*)|([^\s{}]+)")
EVAL = re.compile(r"\[%eval ([^\],]+)")
RESULT = {"1-0": (1, 0, 0), "1/2-1/2": (0, 1, 0), "0-1": (0, 0, 1)}


def duration(tc):
    """Estimated seconds, base + 40 x increment; None for correspondence ('-')."""
    try:
        base, inc = tc.split("+")
        return int(base) + 40 * int(inc)
    except ValueError:
        return None


def header_filter(h, cfg):
    """Name of the first filter a game fails, or None."""
    if not h.get("Event", "").startswith("Rated") or h.get("Variant", "Standard") != "Standard":
        return "not_rated_standard"
    if "FEN" in h or "SetUp" in h:
        return "not_normal_start"
    try:
        if min(int(h["WhiteElo"]), int(h["BlackElo"])) < cfg["min_elo"]:
            return "rating"
    except (KeyError, ValueError):
        return "rating"
    d = duration(h.get("TimeControl", "-"))
    if d is None or d < cfg["min_duration"]:
        return "time_control"
    if h.get("Termination") != "Normal":
        return "termination"
    if "BOT" in (h.get("WhiteTitle"), h.get("BlackTitle")):
        return "bot"
    if h.get("Result") not in RESULT:
        return "no_result"
    return None


def parse_moves(text):
    """SAN list and the %eval string that follows each move (None if absent)."""
    sans, evals = [], []
    for comment, number, result, san in TOKEN.findall(text):
        if san:
            sans.append(san.rstrip("?!"))
            evals.append(None)
        elif comment and sans:
            m = EVAL.search(comment)
            if m:
                evals[-1] = m.group(1)
    return sans, evals


def choose(sans, game_id, cfg):
    """(board, ply) uniform over the quiet candidates, or None."""
    board = chess.Board()
    moves = [board.push_san(s) for s in sans]
    plies = list(range(cfg["first_ply"], len(moves) - cfg["last_margin"] + 1))
    # first quiet one of a random order = uniform over the quiet ones
    random.Random(f"{cfg['seed']}:{game_id}").shuffle(plies)
    for p in plies:
        b = chess.Board()
        for m in moves[: p - 1]:
            b.push(m)
        last = moves[p - 1]
        noisy = b.is_capture(last) or last.promotion is not None
        b.push(last)
        if is_quiet(b, noisy):
            return b, p
    return None


def work(args):
    text, cfg = args
    counts, rows = collections.Counter(), []
    for game in text.split("\n\n[Event "):
        head, _, body = game.partition("\n\n")
        if not head.strip():
            continue
        if not head.startswith("[Event "):
            head = "[Event " + head
        h = dict(TAG.findall(head))
        counts["read"] += 1
        why = header_filter(h, cfg)
        if why:
            counts[why] += 1
            continue
        sans, evals = parse_moves(body)
        if len(sans) < cfg["min_plies"]:
            counts["too_short"] += 1
            continue
        gid = h["Site"].rsplit("/", 1)[-1]
        try:
            got = choose(sans, gid, cfg)
        except ValueError:
            counts["unreadable"] += 1
            continue
        if got is None:
            counts["no_quiet_position"] += 1
            continue
        b, ply = got
        a_idx, b_idx = indices(b)
        w, d, l = RESULT[h["Result"]]
        counts["kept"] += 1
        rows.append((gid, b.fen(), ply, int(h["WhiteElo"]), int(h["BlackElo"]), h["TimeControl"],
                     h.get("UTCDate", h.get("Date")), h["Termination"], evals[ply - 1],
                     w, d, l, phi(b), 1 if b.turn else -1, a_idx, b_idx))
    return counts, rows


COLUMNS = ["game_id", "fen", "ply", "white_elo", "black_elo", "time_control", "date", "termination",
           "eval", "win", "draw", "loss", "phi", "stm", "a_idx", "b_idx"]


def chunks(path, size=8 << 20):
    """Text blocks cut at game boundaries. A truncated file ends quietly."""
    tail = b""
    with open(path, "rb") as f:
        r = zstandard.ZstdDecompressor().stream_reader(f, read_across_frames=True)
        while True:
            try:
                data = r.read(size)
            except zstandard.ZstdError:
                break
            if not data:
                break
            data = tail + data
            cut = data.rfind(b"\n\n[Event ")
            if cut < 0:
                tail = data
                continue
            yield data[:cut].decode("utf-8", "replace")
            tail = data[cut + 2:]
    # the last, possibly incomplete, game is dropped on purpose


def run(path, out, target, workers, cfg, max_seconds=None):
    t0, counts, rows = time.time(), collections.Counter(), []
    gate = mp.BoundedSemaphore(workers * 2)

    def feed():
        for c in chunks(path):
            gate.acquire()
            yield c, cfg

    with mp.Pool(workers) as pool:
        for c, r in pool.imap(work, feed()):
            gate.release()
            counts.update(c)
            rows += r
            if len(rows) >= target or (max_seconds and time.time() - t0 > max_seconds):
                pool.terminate()
                break
    table = pa.table({n: [r[i] for r in rows] for i, n in enumerate(COLUMNS)})
    pq.write_table(table, out, compression="zstd")
    info = dict(source=str(path), url_month=pathlib.Path(path).name, filters=cfg, counts=dict(counts),
                positions=len(rows), seconds=round(time.time() - t0, 1))
    pathlib.Path(out).with_suffix(".json").write_text(json.dumps(info, indent=1))
    return info


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("raw")
    ap.add_argument("out")
    ap.add_argument("--target", type=int, default=625_000)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--max-seconds", type=float)
    for k, v in DEFAULTS.items():
        ap.add_argument("--" + k.replace("_", "-"), type=int, default=v)
    a = ap.parse_args()
    cfg = {k: getattr(a, k) for k in DEFAULTS}
    print(json.dumps(run(a.raw, a.out, a.target, a.workers, cfg, a.max_seconds), indent=1))
