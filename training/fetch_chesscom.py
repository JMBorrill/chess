"""Download a player's complete Chess.com history via the public API.

Raw monthly archive JSON is cached in data/chesscom/raw/ (past months are
immutable and never re-downloaded; the latest two are refreshed). Games are
validated with python-chess, deduplicated by game UUID and written as one PGN
(original headers incl. ratings, UTC timestamps, TimeControl and [%clk]).

    python fetch_chesscom.py --user fearandloathing64 --out data/josh/chesscom.pgn
"""
import argparse
import io
import json
import pathlib
import sys
import time
import urllib.request
from collections import Counter

import chess.pgn

UA = "josh-chess-training-pipeline/1.0 (personal model training)"


def get(url: str, retries: int = 5) -> dict:
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)
        except Exception as e:  # noqa: BLE001
            if getattr(e, "code", None) == 404:
                raise
            wait = 2 ** i
            print(f"  retry {url} in {wait}s ({e})", file=sys.stderr)
            time.sleep(wait)
    raise RuntimeError(f"failed: {url}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True)
    ap.add_argument("--cache", default="data/chesscom/raw")
    ap.add_argument("--out", default="data/josh/chesscom.pgn")
    ap.add_argument("--refresh-latest", type=int, default=2)
    a = ap.parse_args()
    cache = pathlib.Path(a.cache)
    cache.mkdir(parents=True, exist_ok=True)
    user = a.user.lower()

    archives = get(f"https://api.chess.com/pub/player/{user}/games/archives")["archives"]
    print(f"{len(archives)} monthly archives")
    for i, url in enumerate(archives):
        y, m = url.rstrip("/").split("/")[-2:]
        f = cache / f"{y}-{m}.json"
        if f.exists() and i < len(archives) - a.refresh_latest:
            continue
        data = get(url)
        f.write_text(json.dumps(data))
        print(f"  fetched {y}-{m}: {len(data.get('games', []))} games")
        time.sleep(0.5)

    seen: set[str] = set()
    stats: Counter = Counter()
    out_games = []
    for f in sorted(cache.glob("*.json")):
        for g in json.loads(f.read_text()).get("games", []):
            stats["raw"] += 1
            gid = g.get("uuid") or g.get("url")
            if gid in seen:
                stats["duplicate"] += 1
                continue
            seen.add(gid)
            if g.get("rules") != "chess":
                stats[f"skip_variant_{g.get('rules')}"] += 1
                continue
            pgn = g.get("pgn")
            if not pgn:
                stats["skip_no_pgn"] += 1
                continue
            game = chess.pgn.read_game(io.StringIO(pgn))
            if game is None or game.errors:
                stats["skip_parse_error"] += 1
                continue
            if "FEN" in game.headers and game.headers.get("SetUp") == "1":
                stats["skip_custom_start"] += 1
                continue
            n = sum(1 for _ in game.mainline_moves())
            if n < 2:
                stats["skip_too_short"] += 1
                continue
            white = game.headers.get("White", "").lower()
            black = game.headers.get("Black", "").lower()
            if user not in (white, black):
                stats["skip_not_player"] += 1
                continue
            game.headers["TimeClass"] = g.get("time_class", "")
            game.headers["Rated"] = str(bool(g.get("rated")))
            game.headers["GameId"] = gid
            out_games.append((g.get("end_time", 0), game))
            stats[f"ok_{g.get('time_class')}"] += 1

    out_games.sort(key=lambda t: t[0])
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as fh:
        for _, game in out_games:
            print(game, file=fh, end="\n\n")
    summary = {"games": len(out_games), **dict(sorted(stats.items()))}
    pathlib.Path(a.out).with_suffix(".stats.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
