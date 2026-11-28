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

describe('UciEngine.bestMove', () => {
  it('returns the engine-chosen bestmove, not the strongest multipv line (strength-limited play)', async () => {
    const { UciEngine } = await import('../src/engine/uci');
    let emit: (l: string) => void = () => {};
    const send = (cmd: string) => {
      setTimeout(() => {
        if (cmd === 'uci') emit('uciok');
        else if (cmd === 'isready') emit('readyok');
        else if (cmd.startsWith('go')) {
          emit('info depth 8 multipv 1 score cp 50 pv e2e4 e7e5');
          emit('bestmove a2a3'); // skill-weakened choice
        }
      }, 0);
    };
    const e = new UciEngine(send, (cb) => (emit = cb));
    const fen = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1';
    expect(await e.bestMove(fen, { movetime: 10 })).toBe('a2a3');
    expect((await e.analyse(fen, { multipv: 1, movetime: 10 }))[0].move).toBe('e2e4');
  });
});
