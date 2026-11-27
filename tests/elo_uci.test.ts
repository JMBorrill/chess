import { describe, expect, it } from 'vitest';
import { eloFromTally } from '../bench/elo';
import { parseInfo } from '../src/engine/uci';

describe('elo', () => {
  it('maps score to Elo difference', () => {
    expect(eloFromTally({ wins: 50, draws: 0, losses: 50 }).elo).toBeCloseTo(0);
    // 76% score ~ +200 Elo
    expect(eloFromTally({ wins: 76, draws: 0, losses: 24 }).elo).toBeGreaterThan(195);
    expect(eloFromTally({ wins: 76, draws: 0, losses: 24 }).elo).toBeLessThan(205);
  });
  it('CI narrows with more games', () => {
    const a = eloFromTally({ wins: 15, draws: 5, losses: 5 });
    const b = eloFromTally({ wins: 150, draws: 50, losses: 50 });
    expect(b.hi - b.lo).toBeLessThan(a.hi - a.lo);
  });
});

describe('uci', () => {
  it('parses multipv info lines', () => {
    const l = parseInfo('info depth 14 seldepth 20 multipv 2 score cp -36 nodes 1 nps 1 pv e7e5 g1f3');
    expect(l).toMatchObject({ move: 'e7e5', depth: 14, multipv: 2, score: { cp: -36 } });
    expect(parseInfo('info depth 9 multipv 1 score mate -3 pv h7h6')!.score).toEqual({ mate: -3 });
    expect(parseInfo('info string NNUE evaluation')).toBeNull();
  });
});
