"""PGN -> compact training arrays, with chronological game-level splits.

Every game is assigned to exactly one split by its timestamp (oldest -> train,
then val, newest -> test), so no position from a held-out game, and nothing
played after a held-out game, is ever trained on.

Per position we store:
  x      uint8[144]  the 18x64 input planes, bit-packed (np.packbits)
  y      int16       index of the move actually played
  legal  int16[...]  indices of all legal moves (flat, with offsets)

    python preprocess.py --pgn data/josh/chesscom.pgn --player fearandloathing64 \
        --splits 0.8 0.1 0.1 --out data/cache/josh
    python preprocess.py --pgn data/lichess/sample.pgn --rating-band 1700 2000 \
        --splits 0.95 0.05 0 --out data/cache/lichess
"""
import argparse
import io
import json
import multiprocessing as mp
import pathlib
import re

import chess
import chess.pgn
import numpy as np

from encoding import encode_fen, move_index
from pgn_utils import clock_seconds

CFG: dict = {}


def split_games(text: str) -> list[str]:
    parts = re.split(r"\n\n(?=\[Event )", text)
    return [p for p in parts if p.strip()]


def game_time(h) -> str:
    d = h.get("UTCDate", h.get("Date", "")).replace(".", "-")
    t = h.get("UTCTime", h.get("EndTime", "00:00:00"))
    return f"{d}T{t}"


def parse(chunk: str):
    g = chess.pgn.read_game(io.StringIO(chunk))
    if g is None or g.errors or "FEN" in g.headers:
        return None
    h = g.headers
    names = CFG["names"]
    colors = set()
    if names:
        if h.get("White", "").lower() in names:
            colors.add(chess.WHITE)
        if h.get("Black", "").lower() in names:
            colors.add(chess.BLACK)
    else:
        lo, hi = CFG["band"]
        for c, key in ((chess.WHITE, "WhiteElo"), (chess.BLACK, "BlackElo")):
            try:
                if lo <= int(h.get(key, "0")) <= hi:
                    colors.add(c)
            except ValueError:
                pass
    if not colors:
        return None
    xs, ys, legal, lens = [], [], [], []
    board = g.board()
    skipped_clock = 0
    for node in g.mainline():
        mv = node.move
        if board.turn in colors:
            clk = clock_seconds(node)
            if CFG["min_clock"] and clk is not None and clk < CFG["min_clock"]:
                skipped_clock += 1
            else:
                white = board.turn == chess.WHITE
                xs.append(np.packbits(encode_fen(board.fen()).reshape(-1).astype(np.uint8)))
                ys.append(move_index(mv.uci(), white))
                lm = [move_index(m.uci(), white) for m in board.legal_moves]
                legal.extend(lm)
                lens.append(len(lm))
        board.push(mv)
    gid = h.get("GameId") or h.get("Link") or (h.get("Site", "") if "/" in h.get("Site", "") else "")
    return (
        game_time(h),
        gid,
        np.stack(xs) if xs else np.zeros((0, 144), np.uint8),
        np.array(ys, dtype=np.int16),
        np.array(legal, dtype=np.int16),
        np.array(lens, dtype=np.int32),
        skipped_clock,
    )


def init(cfg):
    CFG.update(cfg)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pgn", nargs="+", required=True)
    ap.add_argument("--player", nargs="*")
    ap.add_argument("--rating-band", nargs=2, type=int, default=[0, 4000])
    ap.add_argument("--min-clock", type=float, default=10.0)
    ap.add_argument("--splits", nargs=3, type=float, default=[0.8, 0.1, 0.1])
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=mp.cpu_count())
    a = ap.parse_args()

    chunks = []
    for p in a.pgn:
        chunks += split_games(pathlib.Path(p).read_text(encoding="utf-8", errors="replace"))
    cfg = {"names": {n.lower() for n in (a.player or [])}, "band": a.rating_band, "min_clock": a.min_clock}
    with mp.Pool(a.workers, initializer=init, initargs=(cfg,)) as pool:
        results = [r for r in pool.imap(parse, chunks, chunksize=64) if r is not None]

    # dedupe by game URL, then chronological order
    seen, games = set(), []
    for r in results:
        if r[1] and r[1] in seen:
            continue
        seen.add(r[1])
        games.append(r)
    games.sort(key=lambda r: r[0])
    n = len(games)
    n_train = int(n * a.splits[0])
    n_val = int(n * a.splits[1])
    bounds = {"train": (0, n_train), "val": (n_train, n_train + n_val), "test": (n_train + n_val, n)}

    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"games_in_pgn": len(chunks), "games_used": n, "skipped_low_clock": sum(r[6] for r in games), "splits": {}}
    for name, (lo, hi) in bounds.items():
        part = games[lo:hi]
        if not part:
            continue
        x = np.concatenate([r[2] for r in part])
        y = np.concatenate([r[3] for r in part])
        legal = np.concatenate([r[4] for r in part])
        lens = np.concatenate([r[5] for r in part])
        offsets = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
        np.savez(out / f"{name}.npz", x=x, y=y, legal=legal, offsets=offsets)
        meta["splits"][name] = {
            "games": len(part),
            "positions": int(len(y)),
            "from": part[0][0],
            "to": part[-1][0],
        }
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
