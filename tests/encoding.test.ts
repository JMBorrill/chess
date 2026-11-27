import { writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { Chess } from 'chess.js';
import { describe, expect, it } from 'vitest';
import { encodeFen, legalMoveProbs, moveIndex, POLICY_SIZE } from '../src/core/encoding';

const FENS = [
  'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1',
  'rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1',
  'rnbqkbnr/1pp1pppp/p7/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3',
  'r3k2r/pPppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PpPBBPPP/R3K2R b Kq - 0 1',
  '8/2k5/8/8/8/8/5K2/8 w - - 0 60',
];

describe('encoding', () => {
  it('is side-to-move relative: mirrored positions encode identically', () => {
    const w = encodeFen('4k3/8/8/8/8/8/4P3/4K3 w - - 0 1');
    const b = encodeFen('4k3/4p3/8/8/8/8/8/4K3 b - - 0 1');
    expect([...w]).toEqual([...b]);
  });

  it('move index mirrors for black', () => {
    expect(moveIndex('e2e4', true)).toBe(moveIndex('e7e5', false));
    expect(moveIndex('e2e4', true)).toBe(12 * 64 + 28);
  });

  it('masked softmax sums to 1 and down-weights underpromotions', () => {
    const fen = '8/P6k/8/8/8/8/8/K7 w - - 0 1';
    const legal = new Chess(fen).moves({ verbose: true }).map((m) => m.from + m.to + (m.promotion ?? ''));
    const p = legalMoveProbs(new Float32Array(POLICY_SIZE), legal, true);
    const sum = [...p.values()].reduce((a, b) => a + b, 0);
    expect(sum).toBeCloseTo(1, 6);
    expect(p.get('a7a8q')!).toBeGreaterThan(p.get('a7a8n')! * 10);
  });

  it('writes the cross-language fixture', () => {
    const cases = FENS.map((fen) => {
      const x = encodeFen(fen);
      const hot: number[] = [];
      x.forEach((v, i) => v && hot.push(i));
      const white = fen.split(' ')[1] === 'w';
      const moves: Record<string, number> = {};
      for (const m of new Chess(fen).moves({ verbose: true })) {
        const u = m.from + m.to + (m.promotion ?? '');
        moves[u] = moveIndex(u, white);
      }
      return { fen, hot, moves };
    });
    writeFileSync(join(import.meta.dirname, 'fixtures', 'encoding.json'), JSON.stringify(cases));
    expect(cases.length).toBe(FENS.length);
  });
});
