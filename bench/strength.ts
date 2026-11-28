/**
 * Move-quality matching on Josh's own held-out positions.
 *
 * For positions from Josh's chronological TEST games (never trained on), the
 * same Stockfish build scores every plausible move. We then compare:
 *   - Josh's actual move: how much win probability he really lost
 *   - Classic Josh at several sampling temperatures (expected loss under
 *     the network's move distribution)
 *   - optionally the full modes (josh2, boss) as configured
 *
 * The Classic temperature whose expected loss matches Josh's real loss is
 * the one that reproduces his *ability*, not just his move distribution.
 *
 *   npm run strength -- --positions 1200 --jobs 4 [--modes josh2,boss]
 *
 * Writes training/reports/strength.json.
 */
import { spawn } from 'node:child_process';
import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { parseArgs } from 'node:util';
import { Chess } from 'chess.js';
import { legalMoveProbs } from '../src/core/encoding';
import { winProb } from '../src/ai/hybrid';
import { JoshPlayer } from '../src/ai/player';
import type { ModeId, Uci } from '../src/core/types';
import { OnnxPolicy } from '../src/policy/onnx';
import { createNodeEngine } from './nodeEngine';
import { loadCalibration, loadPolicy, loadProfile } from './players';

const ROOT = join(import.meta.dirname, '..');
const BLUNDER = 0.15;
const INACCURACY = 0.05;

interface Pos {
  fen: string;
  move: Uci;
}

interface PosResult {
  josh: number;
  /** per temperature: [expected loss, P(blunder), P(inaccuracy)] */
  classic: Record<string, [number, number, number]>;
  modes: Record<string, number>;
}

function loadTestPositions(): Pos[] {
  const meta = JSON.parse(readFileSync(join(ROOT, 'training/data/cache/josh/meta.json'), 'utf8'));
  const from: string = meta.splits.test.from;
  const text = readFileSync(join(ROOT, 'training/data/josh/chesscom.pgn'), 'utf8');
  const out: Pos[] = [];
  for (const chunk of text.split(/\n\n(?=\[Event )/)) {
    const h = (k: string) => new RegExp(`\\[${k} "([^"]*)"\\]`).exec(chunk)?.[1] ?? '';
    const when = `${h('UTCDate').replace(/\./g, '-')}T${h('UTCTime')}`;
    if (when < from) continue;
    const color = h('White').toLowerCase() === 'fearandloathing64' ? 'w' : 'b';
    const c = new Chess();
    try {
      c.loadPgn(chunk);
    } catch {
      continue;
    }
    const comments = new Map(c.getComments().map((x) => [x.fen, x.comment]));
    const moves = c.history({ verbose: true });
    const r = new Chess();
    for (const m of moves) {
      const fenBefore = r.fen();
      r.move(m.san);
      if (m.color !== color) continue;
      const clk = /\[%clk (\d+):(\d+):(\d+(?:\.\d+)?)\]/.exec(comments.get(r.fen()) ?? '');
      if (clk && +clk[1] * 3600 + +clk[2] * 60 + +clk[3] < 10) continue; // same filter as training
      out.push({ fen: fenBefore, move: m.from + m.to + (m.promotion ?? '') });
    }
  }
  return out;
}

function sampleSeeded<T>(xs: T[], n: number, seed = 42): T[] {
  const a = [...xs];
  let s = seed;
  const rnd = () => ((s = (s * 1103515245 + 12345) % 2147483648) / 2147483648);
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(rnd() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a.slice(0, n);
}

async function shard(positions: Pos[], temps: number[], modes: ModeId[], depth: number): Promise<PosResult[]> {
  const profile = loadProfile();
  const { policy, haveModel } = await loadPolicy(profile);
  if (!haveModel) throw new Error('strength matching needs the trained model');
  const net = policy as OnnxPolicy;
  const judge = await createNodeEngine({ Hash: 32 });
  const playEngine = modes.length ? await createNodeEngine() : undefined;
  const player = modes.length
    ? new JoshPlayer(policy, playEngine, profile, true, loadCalibration(), 0.7)
    : undefined;
  const maxT = Math.max(...temps);
  const out: PosResult[] = [];

  for (const p of positions) {
    const chess = new Chess(p.fen);
    const legal = chess.moves({ verbose: true }).map((m) => m.from + m.to + (m.promotion ?? ''));
    const white = chess.turn() === 'w';
    const logits = await net.logits(p.fen);
    const pMax = legalMoveProbs(logits, legal, white, maxT);
    const ranked = [...pMax.entries()].sort((a, b) => b[1] - a[1]);
    const set: Uci[] = [];
    let mass = 0;
    for (const [m, pr] of ranked) {
      if (set.length >= 16 || (mass >= 0.99 && set.length >= 2)) break;
      set.push(m);
      mass += pr;
    }
    const best = await judge.analyse(p.fen, { multipv: 1, depth });
    const evalSet = [...new Set([...set, p.move, best[0]?.move].filter(Boolean))] as Uci[];
    const lines = await judge.analyse(p.fen, { multipv: evalSet.length, depth, searchmoves: evalSet });
    const wp = new Map(lines.map((l) => [l.move, winProb(l.score)]));
    const top = Math.max(...wp.values(), ...best.map((b) => winProb(b.score)));
    const loss = async (m: Uci) => {
      if (!wp.has(m)) {
        const [l] = await judge.analyse(p.fen, { multipv: 1, depth, searchmoves: [m] });
        wp.set(m, l ? winProb(l.score) : top);
      }
      return Math.max(0, top - wp.get(m)!);
    };

    const res: PosResult = { josh: await loss(p.move), classic: {}, modes: {} };
    for (const t of temps) {
      const pt = legalMoveProbs(logits, legal, white, t);
      let z = 0, el = 0, eb = 0, ei = 0;
      for (const m of set) {
        const pr = pt.get(m)!;
        const l = Math.max(0, top - (wp.get(m) ?? top));
        z += pr;
        el += pr * l;
        eb += pr * (l > BLUNDER ? 1 : 0);
        ei += pr * (l > INACCURACY ? 1 : 0);
      }
      res.classic[String(t)] = [el / z, eb / z, ei / z];
    }
    for (const mode of modes) {
      const d = await player!.move(new Chess(p.fen), mode);
      res.modes[mode] = await loss(d.move);
    }
    out.push(res);
  }
  judge.quit();
  playEngine?.quit();
  return out;
}

function stats(xs: number[]) {
  const n = xs.length;
  const mean = xs.reduce((a, b) => a + b, 0) / n;
  const sd = Math.sqrt(xs.reduce((a, b) => a + (b - mean) ** 2, 0) / (n - 1));
  return { mean, se: sd / Math.sqrt(n) };
}

async function main() {
  const { values } = parseArgs({
    options: {
      positions: { type: 'string', default: '1200' },
      jobs: { type: 'string', default: '4' },
      temps: { type: 'string', default: '0.05,0.2,0.35,0.5,0.65,0.8,1,1.12' },
      depth: { type: 'string', default: '10' },
      modes: { type: 'string', default: '' },
      out: { type: 'string', default: join(ROOT, 'training/reports/strength.json') },
      shard: { type: 'string' },
      payload: { type: 'string' },
    },
  });
  const temps = values.temps!.split(',').map(Number);
  const modes = (values.modes ? values.modes.split(',') : []) as ModeId[];
  const depth = Number(values.depth);

  if (values.shard) {
    const pos = JSON.parse(readFileSync(values.payload!, 'utf8')) as Pos[];
    const r = await shard(pos, temps, modes, depth);
    // via a file: process.exit() can truncate large writes to a stdout pipe
    writeFileSync(values.payload! + '.out', JSON.stringify(r));
    process.exit(0);
  }

  const all = loadTestPositions();
  const picked = sampleSeeded(all, Number(values.positions));
  const jobs = Number(values.jobs);
  console.log(`${all.length} eligible test positions; evaluating ${picked.length} at depth ${depth} on ${jobs} jobs`);
  const parts = await Promise.all(
    Array.from({ length: jobs }, (_, i) => {
      const payload = join('/tmp', `strength-shard-${process.pid}-${i}.json`);
      writeFileSync(payload, JSON.stringify(picked.filter((_, j) => j % jobs === i)));
      return new Promise<PosResult[]>((resolve, reject) => {
        const child = spawn(
          process.execPath,
          [...process.execArgv, import.meta.filename, '--shard', String(i), '--payload', payload,
            '--temps', values.temps!, '--depth', String(depth), '--modes', values.modes ?? ''],
          { stdio: ['ignore', 'ignore', 'inherit'] },
        );
        child.on('exit', (code) =>
          code === 0 ? resolve(JSON.parse(readFileSync(payload + '.out', 'utf8'))) : reject(new Error(`shard ${i}: ${code}`)),
        );
      });
    }),
  );
  const rs = parts.flat();
  const josh = stats(rs.map((r) => r.josh));
  const report: Record<string, unknown> = {
    positions: rs.length,
    depth,
    thresholds: { blunder: BLUNDER, inaccuracy: INACCURACY },
    note: 'Loss = drop in Stockfish win probability vs the best move found (0..1). Positions: Josh test-split games, >=10 s on clock.',
    josh: {
      meanLoss: josh.mean,
      se: josh.se,
      blunderRate: rs.filter((r) => r.josh > BLUNDER).length / rs.length,
      inaccuracyRate: rs.filter((r) => r.josh > INACCURACY).length / rs.length,
    },
    classicByTemperature: Object.fromEntries(
      temps.map((t) => {
        const s = stats(rs.map((r) => r.classic[String(t)][0]));
        return [t, {
          meanLoss: s.mean, se: s.se,
          blunderRate: rs.reduce((a, r) => a + r.classic[String(t)][1], 0) / rs.length,
          inaccuracyRate: rs.reduce((a, r) => a + r.classic[String(t)][2], 0) / rs.length,
        }];
      }),
    ),
    modes: Object.fromEntries(
      modes.map((m) => {
        const s = stats(rs.map((r) => r.modes[m]));
        return [m, { meanLoss: s.mean, se: s.se, blunderRate: rs.filter((r) => r.modes[m] > BLUNDER).length / rs.length }];
      }),
    ),
  };
  // Temperature whose expected mean loss matches Josh's. If Josh is at least
  // as accurate as the network's near-argmax play, no temperature crosses his
  // loss; then take the HIGHEST temperature still within one standard error
  // of his mean loss (most variety at statistically equal strength).
  const byT = report.classicByTemperature as Record<string, { meanLoss: number }>;
  const curve = temps.map((t) => [t, byT[t].meanLoss] as const).sort((a, b) => a[0] - b[0]);
  let match: number | null = null;
  let matchRule = 'interpolated crossing of Josh mean loss';
  for (let i = 0; i + 1 < curve.length; i++) {
    const [t0, l0] = curve[i];
    const [t1, l1] = curve[i + 1];
    if ((l0 - josh.mean) * (l1 - josh.mean) <= 0 && l1 !== l0) {
      match = +(t0 + ((josh.mean - l0) / (l1 - l0)) * (t1 - t0)).toFixed(3);
      break;
    }
  }
  if (match === null) {
    const within = curve.filter(([, l]) => Math.abs(l - josh.mean) <= josh.se);
    if (within.length) {
      match = within[within.length - 1][0];
      matchRule = 'highest temperature within 1 SE of Josh mean loss (no exact crossing)';
    } else {
      match = curve.reduce((a, b) => (Math.abs(b[1] - josh.mean) < Math.abs(a[1] - josh.mean) ? b : a))[0];
      matchRule = 'closest temperature (none within 1 SE)';
    }
  }
  report.matchRule = matchRule;
  report.matchedClassicTemperature = match;
  writeFileSync(values.out!, JSON.stringify(report, null, 2) + '\n');
  console.log(JSON.stringify(report, null, 2));
  process.exit(0);
}

main();
