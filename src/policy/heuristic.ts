import { Chess, type Move } from 'chess.js';
import type { PolicyPrediction, PolicyProvider, Uci } from '../core/types';
import { DEFAULT_PROFILE, type PlayerProfile } from '../ai/profile';

const VALUE: Record<string, number> = { p: 1, n: 3, b: 3, r: 5, q: 9, k: 0 };

/**
 * Fallback move prior used until a personal network is trained. It is
 * deliberately crude: it encodes a few measurable habits from the profile
 * (how often the player captures, checks, pushes flank pawns, brings the
 * queen out early, castles long) so that ties between engine-approved moves
 * still lean towards the player's tendencies. Real style comes from the
 * ONNX model.
 */
export function heuristicLogits(fen: string, profile: PlayerProfile): Map<Uci, number> {
  const chess = new Chess(fen);
  const moves = chess.moves({ verbose: true }) as Move[];
  const fullmove = Number(fen.split(' ')[5] ?? 1);
  const opening = fullmove <= 12;
  const s = profile.style;
  const d = DEFAULT_PROFILE.style;
  // >1 when the player does it more often than a generic club player
  const ratio = (a: number, b: number) => Math.log((a + 0.01) / (b + 0.01));

  const out = new Map<Uci, number>();
  for (const m of moves) {
    let l = 0;
    const uci = m.from + m.to + (m.promotion ?? '');
    if (m.captured) {
      const gain = VALUE[m.captured] - (VALUE[m.piece] > VALUE[m.captured] ? 0.5 : 0);
      l += 0.6 + 0.25 * gain + 0.8 * ratio(s.captureRate, d.captureRate);
      if (VALUE[m.captured] === VALUE[m.piece]) l += 0.8 * ratio(s.tradeRate, d.tradeRate);
    }
    if (m.san.includes('+')) l += 0.5 + 0.8 * ratio(s.checkRate, d.checkRate);
    if (m.san.includes('#')) l += 6;
    if (m.promotion) l += m.promotion === 'q' ? 2 : -2;
    if (m.san === 'O-O') l += 1.6 - 0.8 * ratio(s.queensideCastleRate, d.queensideCastleRate);
    if (m.san === 'O-O-O') l += 1.0 + 0.8 * ratio(s.queensideCastleRate, d.queensideCastleRate);
    if (m.piece === 'k' && !m.san.startsWith('O-O') && opening) l -= 1.2;
    if (opening) {
      const backRank = m.color === 'w' ? '1' : '8';
      if ((m.piece === 'n' || m.piece === 'b') && m.from[1] === backRank) l += 1.0;
      if (m.piece === 'q' && fullmove <= 8) l += -0.8 + 1.0 * ratio(s.earlyQueenRate, d.earlyQueenRate);
      if (m.piece === 'p') {
        if ('de'.includes(m.from[0])) l += 0.7;
        if ('abgh'.includes(m.from[0])) l += -0.4 + 0.8 * ratio(s.flankPawnRate, d.flankPawnRate);
      }
      if ((m.piece === 'r' || m.piece === 'k') && fullmove <= 6) l -= 0.5;
    }
    out.set(uci, l);
  }
  return out;
}

export class HeuristicPolicy implements PolicyProvider {
  constructor(private profile: PlayerProfile = DEFAULT_PROFILE) {}

  async predict(fen: string, legal: Uci[]): Promise<PolicyPrediction> {
    return { probs: heuristicProbs(fen, legal, this.profile), source: 'heuristic' };
  }
}

export function heuristicProbs(fen: string, legal: Uci[], profile: PlayerProfile): Map<Uci, number> {
  const logits = heuristicLogits(fen, profile);
  const vals = legal.map((m) => logits.get(m) ?? 0);
  const max = Math.max(...vals);
  const exps = vals.map((v) => Math.exp(v - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  return new Map(legal.map((m, i) => [m, exps[i] / sum]));
}
