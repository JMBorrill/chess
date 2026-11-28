"""Builds public/models/profile.json from the player's own games:
opening repertoire, rating estimate and measurable style habits.

    python training/build_profile.py --pgn data/josh/*.pgn --player josh_b JoshB \
        --out public/models/profile.json
"""
import argparse
import json
import statistics
from collections import defaultdict

import chess

from pgn_utils import is_standard, iter_games, player_color, position_key

VALUE = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pgn", nargs="+", required=True)
    ap.add_argument("--player", nargs="+", required=True, help="all usernames the player uses")
    ap.add_argument("--display-name", default="Josh")
    ap.add_argument("--book-plies", type=int, default=16, help="repertoire depth in plies (both sides)")
    ap.add_argument("--min-book-count", type=int, default=2)
    ap.add_argument("--time-class", default=None, help="headline rating from this TimeClass (e.g. blitz)")
    ap.add_argument("--out", default="../public/models/profile.json")
    a = ap.parse_args()
    names = {n.lower() for n in a.player}

    book: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    moves = captures = checks = trades = 0
    castled = castled_long = 0
    flank = pawn_early = 0
    early_queen = 0
    games = 0
    ratings: list[tuple[str, int]] = []
    by_class: dict[str, list[tuple[str, int]]] = defaultdict(list)

    for g in iter_games(a.pgn):
        if not is_standard(g):
            continue
        color = player_color(g, names)
        if color is None:
            continue
        games += 1
        elo = g.headers.get("WhiteElo" if color == chess.WHITE else "BlackElo", "")
        if elo.isdigit():
            when = g.headers.get("UTCDate", g.headers.get("Date", "")) + g.headers.get("UTCTime", "")
            tclass = g.headers.get("TimeClass", "")
            by_class[tclass].append((when, int(elo)))
            if a.time_class is None or tclass == a.time_class:
                ratings.append((when, int(elo)))

        board = g.board()
        own_moves = 0
        queen_moved_early = False
        did_castle = None
        for ply, node in enumerate(g.mainline()):
            mv = node.move
            if board.turn == color:
                own_moves += 1
                moves += 1
                if ply < a.book_plies:
                    book[position_key(board)][mv.uci()] += 1
                piece = board.piece_at(mv.from_square)
                if board.is_capture(mv):
                    captures += 1
                    victim = board.piece_at(mv.to_square)
                    if victim and piece and VALUE[victim.piece_type] == VALUE[piece.piece_type]:
                        trades += 1
                if board.gives_check(mv):
                    checks += 1
                if board.is_castling(mv) and did_castle is None:
                    did_castle = "long" if board.is_queenside_castling(mv) else "short"
                if piece and piece.piece_type == chess.PAWN and own_moves <= 20:
                    pawn_early += 1
                    if chess.square_file(mv.from_square) in (0, 1, 6, 7):
                        flank += 1
                if piece and piece.piece_type == chess.QUEEN and own_moves <= 8:
                    queen_moved_early = True
            board.push(mv)
        early_queen += queen_moved_early
        if did_castle:
            castled += 1
            castled_long += did_castle == "long"

    if games == 0:
        raise SystemExit(f"no games found for {sorted(names)}")

    repertoire = {
        k: dict(v) for k, v in book.items() if sum(v.values()) >= a.min_book_count
    }
    recent = [r for _, r in sorted(ratings)[-50:]]
    div = lambda x, y: round(x / y, 4) if y else 0.0  # noqa: E731
    profile = {
        "player": a.display_name,
        "games": games,
        "rating": int(statistics.median(recent)) if recent else None,
        "ratingSource": f"chess.com {a.time_class or 'all'} (median of last 50 games)",
        "ratingsByTimeClass": {
            k: {"games": len(v), "recentMedian": int(statistics.median([r for _, r in sorted(v)[-50:]]))}
            for k, v in by_class.items() if k
        },
        "bookMaxPly": a.book_plies,
        "repertoire": repertoire,
        "style": {
            "captureRate": div(captures, moves),
            "checkRate": div(checks, moves),
            "queensideCastleRate": div(castled_long, castled),
            "flankPawnRate": div(flank, pawn_early),
            "earlyQueenRate": div(early_queen, games),
            "tradeRate": div(trades, moves),
        },
    }
    with open(a.out, "w") as f:
        json.dump(profile, f, separators=(",", ":"))
    print(
        f"{games} games, {len(repertoire)} book positions, rating~{profile['rating']}, "
        f"style={profile['style']}"
    )


if __name__ == "__main__":
    main()
