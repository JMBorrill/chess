import io
import re
from typing import Iterable, Iterator

import chess
import chess.pgn

CLK_RE = re.compile(r"\[%clk (\d+):(\d+):(\d+(?:\.\d+)?)\]")


def iter_games(paths: Iterable[str]) -> Iterator[chess.pgn.Game]:
    for p in paths:
        with open(p, encoding="utf-8", errors="replace") as f:
            while True:
                g = chess.pgn.read_game(f)
                if g is None:
                    break
                yield g


def player_color(game: chess.pgn.Game, names: set[str]) -> chess.Color | None:
    w = game.headers.get("White", "").lower()
    b = game.headers.get("Black", "").lower()
    if w in names:
        return chess.WHITE
    if b in names:
        return chess.BLACK
    return None


def is_standard(game: chess.pgn.Game) -> bool:
    variant = game.headers.get("Variant", "Standard").lower()
    return variant in ("standard", "chess", "") and "FEN" not in game.headers


def clock_seconds(node: chess.pgn.ChildNode) -> float | None:
    m = CLK_RE.search(node.comment or "")
    if not m:
        return None
    h, mi, s = m.groups()
    return int(h) * 3600 + int(mi) * 60 + float(s)


def position_key(board: chess.Board) -> str:
    """Matches positionKey() in src/core/encoding.ts."""
    return " ".join(board.fen().split(" ")[:4])
