"""Mirror of src/core/encoding.ts. Keep the two in lock-step.

18 planes x 8 x 8 from the side-to-move's perspective; policy index
from*64+to in the same oriented frame. See the TS file for the layout.
"""
import numpy as np

PLANES = 18
POLICY_SIZE = 4096
PIECE_ORDER = "pnbrqk"


def square_index(sq: str) -> int:
    return (ord(sq[1]) - 49) * 8 + (ord(sq[0]) - 97)


def orient(sq: int, white_to_move: bool) -> int:
    return sq if white_to_move else sq ^ 56


def encode_fen(fen: str) -> np.ndarray:
    x = np.zeros((PLANES, 64), dtype=np.float32)
    placement, turn, castling, ep = fen.split(" ")[:4]
    white = turn == "w"
    rank, file = 7, 0
    for ch in placement:
        if ch == "/":
            rank -= 1
            file = 0
        elif ch.isdigit():
            file += int(ch)
        else:
            own = ch.isupper() == white
            plane = (0 if own else 6) + PIECE_ORDER.index(ch.lower())
            x[plane, orient(rank * 8 + file, white)] = 1
            file += 1
    rights = "" if castling == "-" else castling
    flags = ("K", "Q", "k", "q") if white else ("k", "q", "K", "Q")
    for i, c in enumerate(flags):
        if c in rights:
            x[12 + i, :] = 1
    if ep != "-":
        x[16, orient(square_index(ep), white)] = 1
    x[17, :] = 1
    return x.reshape(PLANES, 8, 8)


def move_index(uci: str, white_to_move: bool) -> int:
    f = orient(square_index(uci[0:2]), white_to_move)
    t = orient(square_index(uci[2:4]), white_to_move)
    return f * 64 + t
