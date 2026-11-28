"""Stream a Lichess monthly database dump and keep a rating-matched sample.

Nothing large touches disk: the .zst is decompressed on the fly, games are
filtered on their headers (rated standard, bullet/blitz, at least one player
in the rating band, clock data present) and the stream is closed once enough
games are kept. Output is deduplicated by game URL.

    python fetch_lichess.py --month 2026-10 --band 1700 2000 --games 80000 \
        --out data/lichess/sample.pgn
"""
import argparse
import io
import json
import pathlib
import re
import urllib.request

import zstandard

HDR = re.compile(r'^\[(\w+) "(.*)"\]$')


def keep(h: dict, lo: int, hi: int, tmin: int, tmax: int) -> bool:
    if "Rated" not in h.get("Event", "") or h.get("Variant", "Standard") != "Standard":
        return False
    tc = h.get("TimeControl", "-")
    if tc == "-" or "+" not in tc:
        return False
    base, inc = map(int, tc.split("+"))
    est = base + 40 * inc
    if not (tmin <= est <= tmax):
        return False
    if h.get("Termination") not in ("Normal", "Time forfeit"):
        return False
    try:
        we, be = int(h["WhiteElo"]), int(h["BlackElo"])
    except (KeyError, ValueError):
        return False
    return lo <= we <= hi or lo <= be <= hi


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--month", default="2026-10")
    ap.add_argument("--band", nargs=2, type=int, default=[1700, 2000])
    ap.add_argument("--tc", nargs=2, type=int, default=[60, 300], help="estimated game length bounds (s)")
    ap.add_argument("--games", type=int, default=80000)
    ap.add_argument("--out", default="data/lichess/sample.pgn")
    a = ap.parse_args()
    url = f"https://database.lichess.org/standard/lichess_db_standard_rated_{a.month}.pgn.zst"
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    req = urllib.request.Request(url, headers={"User-Agent": "josh-chess-training-pipeline/1.0"})
    seen: set[str] = set()
    scanned = kept = 0
    with urllib.request.urlopen(req, timeout=120) as resp, open(out, "w") as fh:
        text = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(resp), encoding="utf-8", errors="replace")
        headers: dict = {}
        block: list[str] = []
        in_moves = False
        for line in text:
            line = line.rstrip("\n")
            if line.startswith("[") and in_moves:
                # new game begins: decide on the previous one
                scanned += 1
                site = headers.get("Site", "")
                if "%clk" in "".join(block) and keep(headers, *a.band, *a.tc) and site not in seen:
                    seen.add(site)
                    fh.write("\n".join(block).strip() + "\n\n")
                    kept += 1
                    if kept % 10000 == 0:
                        print(f"  kept {kept} / scanned {scanned}", flush=True)
                    if kept >= a.games:
                        break
                headers, block, in_moves = {}, [], False
            m = HDR.match(line)
            if m:
                headers[m.group(1)] = m.group(2)
            elif line.strip():
                in_moves = True
            block.append(line)
    stats = {"source": url, "band": a.band, "tc": a.tc, "scanned": scanned, "kept": kept}
    out.with_suffix(".stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
