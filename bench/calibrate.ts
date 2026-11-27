/**
 * Calibrates Josh 2.0 against Classic Josh with benchmark games instead of
 * assuming a configuration hits the target. Josh 2.0's filter settings are
 * placed on one monotone "assistance" knob k in [0, 1]; k is bisected until
 * the measured gap lands in the target band. Final Boss is then measured
 * (not tuned) so its real advantage is on record too.
 *
 *   npm run calibrate -- --games 160 --jobs 4
 *
 * Writes public/models/calibration.json, which the app and bench load.
 * Re-run whenever the model is retrained.
 */
import { existsSync, mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { parseArgs } from 'node:util';
import type { ModeConfig } from '../src/ai/modes';
import { eloFromTally, fmtElo, type EloEstimate } from './elo';
import { runMatch } from './match';

const lerp = (a: number, b: number, t: number) => a + (b - a) * t;

/** k = 0: barely filtered (close to Classic); k = 1: strict, deep checks. */
export function josh2AtKnob(k: number): Partial<ModeConfig> {
  return {
    maxLoss: +lerp(0.16, 0.03, k).toFixed(4),
    slipLoss: +lerp(0.32, 0.07, k).toFixed(4),
    slipRate: +lerp(0.15, 0.03, k).toFixed(4),
    accuracyWeight: +lerp(0.02, 0.2, k).toFixed(4),
    materialGuardCp: Math.round(lerp(500, 150, k)),
    movetimeMs: Math.round(lerp(250, 700, k)),
  };
}

async function main() {
  const { values } = parseArgs({
    options: {
      games: { type: 'string', default: '160' },
      jobs: { type: 'string', default: '4' },
      'target-lo': { type: 'string', default: '200' },
      'target-hi': { type: 'string', default: '300' },
      'max-iters': { type: 'string', default: '6' },
      'time-scale': { type: 'string', default: '0.7' },
      'start-k': { type: 'string', default: '0.5' },
      'allow-heuristic': { type: 'boolean', default: false },
      'skip-boss': { type: 'boolean', default: false },
    },
  });
  const models = join(import.meta.dirname, '..', 'public', 'models');
  if (!existsSync(join(models, 'josh-policy.onnx')) && !values['allow-heuristic']) {
    console.error(
      'No personal model at public/models/josh-policy.onnx.\n' +
        'Calibrating against the heuristic stand-in says nothing about the real Josh;\n' +
        'train a model first (training/README.md) or pass --allow-heuristic for a dry run.',
    );
    process.exit(1);
  }

  const lo = Number(values['target-lo']);
  const hi = Number(values['target-hi']);
  const common = {
    games: Number(values.games),
    jobs: Number(values.jobs),
    seed: 7,
    timeScale: Number(values['time-scale']),
    maxPlies: 240,
    useCalibration: false,
    quiet: true,
  };

  let kLo = 0;
  let kHi = 1;
  let k = Number(values['start-k']);
  let chosen: { k: number; est: EloEstimate } | null = null;
  const log: { k: number; est: EloEstimate }[] = [];

  for (let i = 0; i < Number(values['max-iters']); i++) {
    const spec = `josh2${JSON.stringify(josh2AtKnob(k))}`;
    const r = await runMatch({ ...common, a: spec, b: 'classic', seed: common.seed + i });
    const est = eloFromTally(r);
    log.push({ k, est });
    console.log(`k=${k.toFixed(3)}  josh2 - classic: ${fmtElo(est)}`);
    if (est.elo >= lo && est.elo <= hi) {
      chosen = { k, est };
      break;
    }
    if (est.elo < lo) kLo = k;
    else kHi = k;
    k = (kLo + kHi) / 2;
  }
  if (!chosen) {
    // closest to the band centre
    const mid = (lo + hi) / 2;
    chosen = log.reduce((a, b) => (Math.abs(b.est.elo - mid) < Math.abs(a.est.elo - mid) ? b : a));
    console.warn('Did not land inside the band within max-iters; using the closest measurement.');
  }

  let boss: EloEstimate | null = null;
  if (!values['skip-boss']) {
    const r = await runMatch({ ...common, a: 'boss', b: 'classic', seed: 99 });
    boss = eloFromTally(r);
    console.log(`boss - classic: ${fmtElo(boss)}`);
  }

  const out = {
    modes: { josh2: josh2AtKnob(chosen.k) },
    report: {
      generated: new Date().toISOString().slice(0, 10),
      summary:
        `Josh 2.0 ${fmtElo(chosen.est)} vs Classic` + (boss ? `; Final Boss ${Math.round(boss.elo)} Elo vs Classic` : ''),
      target: [lo, hi],
      timeScale: common.timeScale,
      knob: chosen.k,
      search: log.map((l) => ({ k: l.k, elo: Math.round(l.est.elo), lo: Math.round(l.est.lo), hi: Math.round(l.est.hi), games: l.est.games })),
      boss: boss && { elo: Math.round(boss.elo), lo: Math.round(boss.lo), hi: Math.round(boss.hi), games: boss.games },
    },
  };
  mkdirSync(models, { recursive: true });
  writeFileSync(join(models, 'calibration.json'), JSON.stringify(out, null, 2) + '\n');
  console.log(`wrote public/models/calibration.json`);
  process.exit(0);
}

main();
