/**
 * Benchmark match between two players, e.g.
 *
 *   npm run bench -- --a josh2 --b classic --games 200 --jobs 4
 *   npm run bench -- --a classic --b sf:1500 --games 100
 *
 * Openings from bench/openings.ts are each played twice with colours
 * swapped. Prints the Elo difference (A - B) with a 95% CI.
 */
import { spawn } from 'node:child_process';
import { createHash } from 'node:crypto';
import { readFileSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { parseArgs } from 'node:util';
import { Chess } from 'chess.js';
import { eloFromTally, fmtElo, type Tally } from './elo';
import { OPENINGS } from './openings';
import { addStats, emptyStats, makePlayer, type StyleStats } from './players';

export function fmtStyle(s: StyleStats): string {
  const pct = (x: number) => `${((100 * x) / Math.max(1, s.decided)).toFixed(1)}%`;
  return `${s.moves} moves, ${s.book} from repertoire; of ${s.decided} decided: network #1 ${pct(s.top1)}, network top-3 ${pct(s.top3)}, engine fallback ${pct(s.engineFallback)}, slips ${pct(s.slips)}`;
}

export interface MatchOptions {
  a: string;
  b: string;
  games: number;
  jobs: number;
  seed: number;
  timeScale: number;
  useCalibration: boolean;
  maxPlies: number;
  quiet?: boolean;
}

const ADJUDICATE_MATERIAL = 6;
const VALUES: Record<string, number> = { p: 1, n: 3, b: 3, r: 5, q: 9, k: 0 };

function materialBalance(chess: Chess): number {
  let s = 0;
  for (const row of chess.board()) for (const sq of row) if (sq) s += (sq.color === 'w' ? 1 : -1) * VALUES[sq.type];
  return s;
}

export interface ShardResult extends Tally {
  pgns: string[];
  statsA: StyleStats;
  statsB: StyleStats;
}

async function playShard(o: MatchOptions, shard: number, shards: number): Promise<ShardResult> {
  const pa = await makePlayer(o.a, { seed: o.seed * 1000 + shard, timeScale: o.timeScale, useCalibration: o.useCalibration });
  const pb = await makePlayer(o.b, { seed: o.seed * 1000 + shard + 500, timeScale: o.timeScale, useCalibration: o.useCalibration });
  const res: ShardResult = { wins: 0, draws: 0, losses: 0, pgns: [], statsA: pa.stats, statsB: pb.stats };

  for (let g = shard; g < o.games; g += shards) {
    const opening = OPENINGS[Math.floor(g / 2) % OPENINGS.length];
    const aIsWhite = g % 2 === 0;
    const chess = new Chess();
    for (const m of opening) chess.move({ from: m.slice(0, 2), to: m.slice(2, 4), promotion: m[4] });
    await pa.newGame();
    await pb.newGame();

    let adjudicated: string | null = null;
    let lopsided = 0;
    while (!chess.isGameOver() && chess.history().length < o.maxPlies) {
      const aToMove = (chess.turn() === 'w') === aIsWhite;
      const mv = await (aToMove ? pa : pb).move(chess);
      chess.move({ from: mv.slice(0, 2), to: mv.slice(2, 4), promotion: mv[4] });
      // Adjudicate a win once one side is a rook+ up for 12 plies in a row;
      // club-level games rarely turn around from there and it halves bench time.
      const bal = materialBalance(chess);
      lopsided = Math.abs(bal) >= ADJUDICATE_MATERIAL ? lopsided + 1 : 0;
      if (lopsided >= 12) {
        adjudicated = bal > 0 ? '1-0' : '0-1';
        break;
      }
    }

    let result = '1/2-1/2';
    if (adjudicated) result = adjudicated;
    else if (chess.isCheckmate()) result = chess.turn() === 'w' ? '0-1' : '1-0';
    const aScore = result === '1/2-1/2' ? 0.5 : (result === '1-0') === aIsWhite ? 1 : 0;
    if (aScore === 1) res.wins++;
    else if (aScore === 0) res.losses++;
    else res.draws++;
    chess.header('White', aIsWhite ? o.a : o.b, 'Black', aIsWhite ? o.b : o.a, 'Result', result, 'Round', String(g + 1));
    res.pgns.push(chess.pgn());
    if (!o.quiet) {
      process.stderr.write(
        `[shard ${shard}] game ${g + 1}/${o.games} ${aIsWhite ? 'A=white' : 'A=black'} ${result} (${chess.history().length} plies)\n`,
      );
    }
  }
  pa.close();
  pb.close();
  return res;
}

function outFile(o: MatchOptions, shard: number): string {
  const tag = createHash('sha1').update(JSON.stringify(o)).digest('hex').slice(0, 12);
  return join(tmpdir(), `josh-match-${tag}-${shard}.json`);
}

/** Runs the match, fanning out to `jobs` child processes (one engine per core). */
export async function runMatch(o: MatchOptions): Promise<ShardResult> {
  if (o.jobs <= 1) return playShard(o, 0, 1);
  const runs = Array.from({ length: o.jobs }, (_, shard) => {
    return new Promise<ShardResult>((resolve, reject) => {
      const child = spawn(
        process.execPath,
        [...process.execArgv, import.meta.filename, '--shard', `${shard}/${o.jobs}`, '--options', JSON.stringify(o)],
        { stdio: ['ignore', 'ignore', 'inherit'] },
      );
      child.on('exit', (code) => {
        if (code !== 0) return reject(new Error(`shard ${shard} exited with ${code}`));
        resolve(JSON.parse(readFileSync(outFile(o, shard), 'utf8')));
      });
    });
  });
  const parts = await Promise.all(runs);
  return parts.reduce(
    (acc, p) => ({
      wins: acc.wins + p.wins,
      draws: acc.draws + p.draws,
      losses: acc.losses + p.losses,
      pgns: [...acc.pgns, ...p.pgns],
      statsA: addStats(acc.statsA, p.statsA),
      statsB: addStats(acc.statsB, p.statsB),
    }),
    { wins: 0, draws: 0, losses: 0, pgns: [] as string[], statsA: emptyStats(), statsB: emptyStats() },
  );
}

async function cli() {
  const { values } = parseArgs({
    options: {
      a: { type: 'string', default: 'josh2' },
      b: { type: 'string', default: 'classic' },
      games: { type: 'string', default: '60' },
      jobs: { type: 'string', default: '1' },
      seed: { type: 'string', default: '1' },
      'time-scale': { type: 'string', default: '0.7' },
      'max-plies': { type: 'string', default: '240' },
      'no-calibration': { type: 'boolean', default: false },
      pgn: { type: 'string' },
      shard: { type: 'string' },
      options: { type: 'string' },
    },
  });

  if (values.shard) {
    // child process mode
    const [i, n] = values.shard.split('/').map(Number);
    const o = JSON.parse(values.options!) as MatchOptions;
    const r = await playShard(o, i, n);
    // via a file: process.exit() can truncate large writes to a stdout pipe
    writeFileSync(outFile(o, i), JSON.stringify(r));
    process.exit(0);
  }

  const o: MatchOptions = {
    a: values.a!,
    b: values.b!,
    games: Number(values.games),
    jobs: Number(values.jobs),
    seed: Number(values.seed),
    timeScale: Number(values['time-scale']),
    maxPlies: Number(values['max-plies']),
    useCalibration: !values['no-calibration'],
  };
  const r = await runMatch(o);
  console.log(`${o.a} vs ${o.b}: +${r.wins} =${r.draws} -${r.losses}`);
  console.log(fmtElo(eloFromTally(r)));
  console.log(`style A: ${fmtStyle(r.statsA)}`);
  console.log(`style B: ${fmtStyle(r.statsB)}`);
  if (values.pgn) {
    const { writeFileSync } = await import('node:fs');
    writeFileSync(values.pgn, r.pgns.join('\n\n') + '\n');
    console.log(`PGNs written to ${values.pgn}`);
  }
  process.exit(0);
}

if (import.meta.filename === process.argv[1]) cli();
