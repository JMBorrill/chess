import { describe, expect, it } from 'vitest';
import { Chess } from 'chess.js';
import { decideMove, scoreCandidates, topByMass, winProb, type Candidate } from '../src/ai/hybrid';
import { MODES, resolveMode } from '../src/ai/modes';
import { DEFAULT_PROFILE } from '../src/ai/profile';
import type { AnalyseOptions, EngineLine, EngineProvider, PolicyProvider } from '../src/core/types';

const legalOf = (fen: string) =>
  new Chess(fen).moves({ verbose: true }).map((m) => m.from + m.to + (m.promotion ?? ''));

function fakePolicy(weights: Record<string, number>): PolicyProvider {
  return {
    async predict(_fen, legal) {
      const raw = legal.map((m) => weights[m] ?? 0.001);
      const s = raw.reduce((a, b) => a + b, 0);
      return { probs: new Map(legal.map((m, i) => [m, raw[i] / s])), source: 'model' };
    },
  };
}

function fakeEngine(cp: Record<string, number>): EngineProvider & { calls: AnalyseOptions[] } {
  const calls: AnalyseOptions[] = [];
  return {
    calls,
    async newGame() {},
    async analyse(_fen, opts): Promise<EngineLine[]> {
      calls.push(opts);
      const moves = opts.searchmoves ?? Object.keys(cp);
      return moves
        .map((m) => ({ move: m, score: { cp: cp[m] ?? -900 }, depth: 12, pv: [m] }))
        .sort((a, b) => b.score.cp! - a.score.cp!)
        .slice(0, opts.multipv);
    },
  };
}

const START = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1';

describe('win probability', () => {
  it('is 50% at 0 and monotone', () => {
    expect(winProb({ cp: 0 })).toBeCloseTo(0.5);
    expect(winProb({ cp: 300 })).toBeGreaterThan(winProb({ cp: 100 }));
    expect(winProb({ mate: 3 })).toBe(1);
    expect(winProb({ mate: -1 })).toBe(0);
  });
});

describe('candidate filtering', () => {
  it('rejects blunders, keeps small inaccuracies only on slip', () => {
    const mode = MODES.josh2;
    const mk = (): Candidate[] => [
      { move: 'a', policy: 0.5, score: { cp: 20 } },
      { move: 'b', policy: 0.3, score: { cp: -60 } }, // ~7.4% loss
      { move: 'c', policy: 0.2, score: { cp: -400 } }, // blunder
    ];
    const normal = scoreCandidates(mk(), mode, false);
    expect(normal.find((c) => c.move === 'a')!.rejected).toBeUndefined();
    expect(normal.find((c) => c.move === 'b')!.rejected).toBe('inaccuracy-budget');
    expect(normal.find((c) => c.move === 'c')!.rejected).toBe('blunder');
    const slip = scoreCandidates(mk(), mode, true);
    expect(slip.find((c) => c.move === 'b')!.rejected).toBeUndefined();
    expect(slip.find((c) => c.move === 'c')!.rejected).toBe('blunder');
  });

  it('guards material when already winning even though win% barely moves', () => {
    const c = scoreCandidates(
      [
        { move: 'keep', policy: 0.4, score: { cp: 1500 } },
        { move: 'throw', policy: 0.6, score: { cp: 1150 } },
      ],
      MODES.josh2,
      false,
    );
    expect(c.find((x) => x.move === 'throw')!.loss!).toBeLessThan(MODES.josh2.maxLoss);
    expect(c.find((x) => x.move === 'throw')!.rejected).toBe('material');
  });

  it('topByMass respects mass and cap', () => {
    const p = new Map([['a', 0.6], ['b', 0.3], ['c', 0.05], ['d', 0.05]]);
    expect(topByMass(p, 0.85, 10)).toEqual(['a', 'b']);
    expect(topByMass(p, 1, 3)).toEqual(['a', 'b', 'c']);
  });
});

describe('decideMove', () => {
  const legal = legalOf(START);

  it('Josh 2.0 keeps Josh\'s favourite when it is sound', async () => {
    const d = await decideMove({
      fen: START, legal, ply: 0, mode: { ...MODES.josh2, assistRate: 1, slipRate: 0, choiceTemperature: 0 },
      policy: fakePolicy({ e2e4: 0.6, d2d4: 0.3, g2g4: 0.1 }),
      engine: fakeEngine({ d2d4: 35, e2e4: 30, g2g4: -120 }),
      profile: DEFAULT_PROFILE,
    });
    expect(d.move).toBe('e2e4');
    expect(d.reason).toBe('hybrid');
  });

  it('Josh 2.0 vetoes Josh\'s favourite when it blunders', async () => {
    const d = await decideMove({
      fen: START, legal, ply: 0, mode: { ...MODES.josh2, assistRate: 1, slipRate: 0, choiceTemperature: 0 },
      policy: fakePolicy({ g2g4: 0.7, e2e4: 0.2, d2d4: 0.1 }),
      engine: fakeEngine({ e2e4: 30, d2d4: 35, g2g4: -500 }),
      profile: DEFAULT_PROFILE,
    });
    expect(d.move).not.toBe('g2g4');
    expect(d.candidates.find((c) => c.move === 'g2g4')!.rejected).toBe('blunder');
  });

  it('falls back to the engine move closest to Josh\'s style when everything he likes loses', async () => {
    const d = await decideMove({
      fen: START, legal, ply: 0, mode: { ...MODES.josh2, assistRate: 1, slipRate: 0, maxCandidates: 2, engineTopN: 2 },
      policy: fakePolicy({ g2g4: 0.6, f2f3: 0.38, e2e4: 0.01, d2d4: 0.01 }),
      engine: fakeEngine({ d2d4: 40, e2e4: 38, g2g4: -600, f2f3: -500 }),
      profile: DEFAULT_PROFILE,
    });
    expect(['e2e4', 'd2d4']).toContain(d.move);
  });

  it('Classic Josh with a model never consults the engine', async () => {
    const engine = fakeEngine({ e2e4: 30 });
    const d = await decideMove({
      fen: START, legal, ply: 0, mode: resolveMode('classic', { haveModel: true }),
      policy: fakePolicy({ g2g4: 1 }), engine, profile: DEFAULT_PROFILE, rng: () => 0.01,
    });
    expect(engine.calls.length).toBe(0);
    expect(d.move).toBe('g2g4');
  });

  it('plays from the personal repertoire, vetoing refuted book moves', async () => {
    const profile = {
      ...DEFAULT_PROFILE,
      bookMaxPly: 10,
      repertoire: { 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -': { c2c4: 5 } },
    };
    const ok = await decideMove({
      fen: START, legal, ply: 0, mode: { ...MODES.josh2, assistRate: 1 }, profile,
      policy: fakePolicy({ e2e4: 1 }), engine: fakeEngine({ e2e4: 30, c2c4: 25 }),
    });
    expect(ok).toMatchObject({ move: 'c2c4', reason: 'book' });
    const refuted = await decideMove({
      fen: START, legal, ply: 0, mode: { ...MODES.josh2, assistRate: 1, slipRate: 0 }, profile,
      policy: fakePolicy({ e2e4: 1 }), engine: fakeEngine({ e2e4: 30, c2c4: -300 }),
    });
    expect(refuted.reason).not.toBe('book');
  });

  it('assistRate: unassisted moves skip the engine entirely, assisted ones use it', async () => {
    const off = fakeEngine({ e2e4: 30 });
    const d0 = await decideMove({
      fen: START, legal, ply: 0, mode: { ...MODES.josh2, assistRate: 0 },
      policy: fakePolicy({ g2g4: 1 }), engine: off, profile: DEFAULT_PROFILE, rng: () => 0.5,
    });
    expect(off.calls.length).toBe(0);
    expect(d0.reason).toBe('policy');
    const on = fakeEngine({ e2e4: 30, g2g4: -500 });
    const d1 = await decideMove({
      fen: START, legal, ply: 0, mode: { ...MODES.josh2, assistRate: 0.6, slipRate: 0 },
      policy: fakePolicy({ g2g4: 0.9, e2e4: 0.1 }), engine: on, profile: DEFAULT_PROFILE, rng: () => 0.5,
    });
    expect(on.calls.length).toBeGreaterThan(0);
    expect(d1.move).toBe('e2e4');
  });

  it('scores all candidates in one restricted search including the engine top move', async () => {
    const engine = fakeEngine({ d2d4: 35, e2e4: 30, g1f3: 28 });
    await decideMove({
      fen: START, legal, ply: 0, mode: { ...MODES.josh2, assistRate: 1 },
      policy: fakePolicy({ e2e4: 0.9, g1f3: 0.1 }), engine, profile: DEFAULT_PROFILE,
    });
    const restricted = engine.calls.find((c) => c.searchmoves && c.multipv > 1)!;
    expect(restricted.searchmoves).toContain('d2d4');
    expect(restricted.searchmoves).toContain('e2e4');
  });
});
