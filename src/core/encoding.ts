/**
 * Board/move encoding shared by the browser policy worker, the Node benchmark
 * harness and (mirrored line-for-line) the Python trainer in
 * training/encoding.py. Any change here MUST be mirrored there; the fixture
 * test (tests/encoding.test.ts + training/test_encoding.py) guards this.
 *
 * Input: 18 planes x 8 x 8, float32, always from the side-to-move's point of
 * view (the board is flipped vertically when Black is to move, so "own pawns"
 * always advance up the board).
 *   0-5   own   P N B R Q K
 *   6-11  their P N B R Q K
 *   12    own   king-side castling right  (whole plane = 1)
 *   13    own   queen-side castling right
 *   14    their king-side castling right
 *   15    their queen-side castling right
 *   16    en-passant target square (one-hot)
 *   17    constant 1 (lets convolutions see the board edge)
 *
 * Output: 4096 logits, index = from * 64 + to in the same oriented frame.
 * Promotions share the from/to index; the piece is resolved afterwards
 * (queen gets almost all of the mass, see UNDERPROMOTION_WEIGHT).
 */

export const PLANES = 18;
export const POLICY_SIZE = 4096;
export const INPUT_SIZE = PLANES * 64;
export const UNDERPROMOTION_WEIGHT = 0.02;

const PIECE_ORDER = 'pnbrqk';

/** a1 = 0, h1 = 7, a8 = 56 */
export function squareIndex(sq: string): number {
  return (sq.charCodeAt(1) - 49) * 8 + (sq.charCodeAt(0) - 97);
}

function orient(sq: number, whiteToMove: boolean): number {
  return whiteToMove ? sq : sq ^ 56;
}

export function encodeFen(fen: string, out?: Float32Array): Float32Array {
  const x = out ?? new Float32Array(INPUT_SIZE);
  x.fill(0);
  const [placement, turn, castling, ep] = fen.split(' ');
  const white = turn === 'w';

  let rank = 7;
  let file = 0;
  for (const ch of placement) {
    if (ch === '/') {
      rank--;
      file = 0;
    } else if (ch >= '1' && ch <= '8') {
      file += ch.charCodeAt(0) - 48;
    } else {
      const isWhitePiece = ch === ch.toUpperCase();
      const type = PIECE_ORDER.indexOf(ch.toLowerCase());
      const own = isWhitePiece === white;
      const plane = (own ? 0 : 6) + type;
      x[plane * 64 + orient(rank * 8 + file, white)] = 1;
      file++;
    }
  }

  const rights = castling === '-' ? '' : castling;
  const [ownK, ownQ, theirK, theirQ] = white ? ['K', 'Q', 'k', 'q'] : ['k', 'q', 'K', 'Q'];
  const flags = [ownK, ownQ, theirK, theirQ].map((c) => rights.includes(c));
  flags.forEach((on, i) => {
    if (on) x.fill(1, (12 + i) * 64, (13 + i) * 64);
  });

  if (ep && ep !== '-') x[16 * 64 + orient(squareIndex(ep), white)] = 1;
  x.fill(1, 17 * 64, 18 * 64);
  return x;
}

/** Policy index of a UCI move (e2e4, e7e8q) for the side to move. */
export function moveIndex(uci: string, whiteToMove: boolean): number {
  const from = orient(squareIndex(uci.slice(0, 2)), whiteToMove);
  const to = orient(squareIndex(uci.slice(2, 4)), whiteToMove);
  return from * 64 + to;
}

/**
 * Masked softmax over the legal moves only. Returns probabilities that sum
 * to 1 across `legalUci`.
 */
export function legalMoveProbs(
  logits: ArrayLike<number>,
  legalUci: string[],
  whiteToMove: boolean,
  temperature = 1,
): Map<string, number> {
  const raw: number[] = legalUci.map((m) => {
    let l = logits[moveIndex(m, whiteToMove)] / temperature;
    if (m.length === 5 && m[4] !== 'q') l += Math.log(UNDERPROMOTION_WEIGHT);
    return l;
  });
  const max = Math.max(...raw);
  const exps = raw.map((l) => Math.exp(l - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  const out = new Map<string, number>();
  legalUci.forEach((m, i) => out.set(m, exps[i] / sum));
  return out;
}

/**
 * Position key used by the opening repertoire: FEN without the move counters.
 * Transpositions therefore hit the same book entry.
 */
export function positionKey(fen: string): string {
  return fen.split(' ').slice(0, 4).join(' ');
}
