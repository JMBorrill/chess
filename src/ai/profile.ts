import { positionKey } from '../core/encoding';
import type { Uci } from '../core/types';

/**
 * Player profile produced by training/build_profile.py from the player's own
 * PGNs. Shipped as public/models/profile.json next to the ONNX model.
 */
export interface StyleStats {
  /** fraction of the player's moves that capture */
  captureRate: number;
  /** fraction that give check */
  checkRate: number;
  /** fraction of castled games that castled queen-side */
  queensideCastleRate: number;
  /** fraction of pawn moves in the first 20 moves that are flank pawn pushes (a,b,g,h) */
  flankPawnRate: number;
  /** fraction of games where the queen moved within the first 8 moves */
  earlyQueenRate: number;
  /** fraction of moves that trade (capture of an equal-value piece) */
  tradeRate: number;
}

export interface PlayerProfile {
  player: string;
  games: number;
  /** Player's estimated rating, used to label the modes and in benchmarks. */
  rating?: number;
  /** Where `rating` comes from, e.g. "chess.com blitz (median of last 50 games)". */
  ratingSource?: string;
  ratingsByTimeClass?: Record<string, { games: number; recentMedian: number }>;
  /** positionKey -> move -> times played (only positions seen >= 2 times) */
  repertoire: Record<string, Record<Uci, number>>;
  /** repertoire is only consulted up to this ply */
  bookMaxPly: number;
  style: StyleStats;
}

/** Generic club-player numbers used until a real profile exists. */
export const DEFAULT_PROFILE: PlayerProfile = {
  player: 'Josh',
  games: 0,
  repertoire: {},
  bookMaxPly: 0,
  style: {
    captureRate: 0.2,
    checkRate: 0.05,
    queensideCastleRate: 0.15,
    flankPawnRate: 0.2,
    earlyQueenRate: 0.15,
    tradeRate: 0.08,
  },
};

export function bookMoves(
  profile: PlayerProfile,
  fen: string,
  ply: number,
  legal: Uci[],
): Map<Uci, number> | null {
  if (ply >= profile.bookMaxPly) return null;
  const entry = profile.repertoire[positionKey(fen)];
  if (!entry) return null;
  const legalSet = new Set(legal);
  const out = new Map<Uci, number>();
  let total = 0;
  for (const [m, n] of Object.entries(entry)) {
    if (legalSet.has(m) && n > 0) {
      out.set(m, n);
      total += n;
    }
  }
  if (total === 0) return null;
  for (const [m, n] of out) out.set(m, n / total);
  return out;
}
