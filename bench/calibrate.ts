/**
 * Calibrates the three modes with benchmark games instead of assuming a
 * configuration hits a target.
 *
 *   npm run calibrate -- --games 160 --jobs 4
 *
 * 1. Classic Josh: the network's sampling temperature, fitted on Josh's
 *    validation games (training/reports/temperature.json), applied to all modes.
 * 2. Josh 2.0: its filter settings sit on one monotone "assistance" knob
 *    k in [0, 1]; k is bisected until Josh 2.0 - Classic lands in the target
 *    band, then confirmed with a fresh, independently seeded match. The
 *    reported estimate pools both.
 * 3. Final Boss: measured against calibrated Josh 2.0 (against Classic it
 *    would score ~100% and the Elo estimate saturates). Escalates through
 *    stronger levels until it clears Josh 2.0 by --boss-margin.
 *
 * Every match reports style retention: how often the chosen move was the
 * network's #1 / top-3 choice.
 *
 * Writes public/models/calibration.json (loaded by the app and the bench).
 */
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { parseArgs } from 'node:util';
import type { ModeConfig, ModeOverrides } from '../src/ai/modes';
import type { ModeId } from '../src/core/types';
import { eloFromTally, fmtElo, type EloEstimate, type Tally } from './elo';
import { fmtStyle, runMatch, type ShardResult } from './match';
import type { StyleStats } from './players';

const lerp = (a: number, b: number, t: number) => a + (b - a) * t;

/**
 * Filter strictness at strictness s in [0, 1] (s = 0 lenient, 1 strict).
 * Measured: even s = 0.25 is ~+690 Elo over Classic when applied on every
 * move, because removing outright blunders dominates. So strictness is held
 * at its midpoint and the dial is how OFTEN the check runs (assistRate).
 */
function filterAt(s: number): Partial<ModeConfig> {
  return {
    maxLoss: +lerp(0.16, 0.03, s).toFixed(4),
    slipLoss: +lerp(0.32, 0.07, s).toFixed(4),
    slipRate: +lerp(0.15, 0.03, s).toFixed(4),
    accuracyWeight: +lerp(0.02, 0.2, s).toFixed(4),
    materialGuardCp: Math.round(lerp(500, 150, s)),
    movetimeMs: Math.round(lerp(250, 700, s)),
  };
}

/** k = assistRate: fraction of moves on which Josh 2.0 gets the engine check. */
export function josh2AtKnob(k: number): Partial<ModeConfig> {
  return { ...filterAt(0.5), assistRate: +k.toFixed(4) };
}

/** Final Boss escalation ladder (level 0 = defaults in modes.ts). */
export const BOSS_LEVELS: Partial<ModeConfig>[] = [
  {},
  { movetimeMs: 2000, maxLoss: 0.02, slipRate: 0, styleWeight: 0.5, accuracyWeight: 0.7, choiceTemperature: 0.25 },
  { movetimeMs: 3000, maxLoss: 0.015, slipRate: 0, engineTopN: 4, styleWeight: 0.4, accuracyWeight: 1.0, choiceTemperature: 0.2 },
];

interface Measured {
  est: EloEstimate;
  style: StyleStats;
  styleOpp: StyleStats;
}

const models = join(import.meta.dirname, '..', 'public', 'models');
const calPath = join(models, 'calibration.json');

function writeCalibration(modes: ModeOverrides, report?: unknown) {
  mkdirSync(models, { recursive: true });
  writeFileSync(calPath, JSON.stringify({ modes, ...(report ? { report } : {}) }, null, 2) + '\n');
}

function pool(a: Tally, b: Tally): Tally {
  return { wins: a.wins + b.wins, draws: a.draws + b.draws, losses: a.losses + b.losses };
}

function styleSummary(s: StyleStats) {
  const d = Math.max(1, s.decided);
  return {
    moves: s.moves,
    fromRepertoire: s.book,
    networkTop1: +(s.top1 / d).toFixed(3),
    networkTop3: +(s.top3 / d).toFixed(3),
    engineFallback: +(s.engineFallback / d).toFixed(3),
    slips: +(s.slips / d).toFixed(3),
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
      'start-k': { type: 'string', default: '0.35' },
      'boss-margin': { type: 'string', default: '150' },
      'allow-heuristic': { type: 'boolean', default: false },
      'skip-boss': { type: 'boolean', default: false },
    },
  });
  if (!existsSync(join(models, 'josh-policy.onnx')) && !values['allow-heuristic']) {
    console.error(
      'No personal model at public/models/josh-policy.onnx.\n' +
        'Calibrating against the heuristic stand-in says nothing about the real Josh;\n' +
        'train a model first (training/README.md) or pass --allow-heuristic for a dry run.',
    );
    process.exit(1);
  }

  // ---- 1. Classic: fitted temperature ------------------------------------
  const tPath = join(import.meta.dirname, '..', 'training', 'reports', 'temperature.json');
  const fitted = existsSync(tPath) ? (JSON.parse(readFileSync(tPath, 'utf8')).temperature as number) : 1;
  // Prefer the temperature that matches Josh's real per-move quality on his
  // held-out positions (bench/strength.ts): faithful ability, not just a
  // faithful move distribution. Fall back to the NLL-fitted one.
  const sPath = join(import.meta.dirname, '..', 'training', 'reports', 'strength_classic.json');
  const matched = existsSync(sPath) ? (JSON.parse(readFileSync(sPath, 'utf8')).matchedClassicTemperature as number | null) : null;
  const temperature = matched ?? fitted;
  const temperatureSource = matched ? 'matched to Josh per-move quality (strength_classic.json)' : 'NLL fit on validation (temperature.json)';
  const base: ModeOverrides = {
    classic: { policyTemperature: temperature },
    josh2: { policyTemperature: temperature },
    boss: { policyTemperature: temperature },
  };
  writeCalibration(base); // matches below load it (useCalibration: true)
  console.log(`policy temperature: ${temperature} (${temperatureSource}; NLL-fitted was ${fitted})`);

  const lo = Number(values['target-lo']);
  const hi = Number(values['target-hi']);
  const common = {
    games: Number(values.games),
    jobs: Number(values.jobs),
    timeScale: Number(values['time-scale']),
    maxPlies: 240,
    useCalibration: true,
    quiet: true,
  };
  const t0 = Date.now();
  const elapsed = () => `${((Date.now() - t0) / 60000).toFixed(1)} min`;

  async function measure(a: string, b: string, seed: number): Promise<Measured & { raw: ShardResult }> {
    const r = await runMatch({ ...common, a, b, seed });
    return { est: eloFromTally(r), style: r.statsA, styleOpp: r.statsB, raw: r };
  }

  // ---- 2. Josh 2.0 knob ----------------------------------------------------
  let kLo = 0;
  let kHi = 1;
  let k = Number(values['start-k']);
  const search: { k: number; est: EloEstimate; tally: Tally; style: StyleStats; classicStyle: StyleStats }[] = [];
  for (let i = 0; i < Number(values['max-iters']); i++) {
    const m = await measure(`josh2${JSON.stringify(josh2AtKnob(k))}`, 'classic', 100 + i);
    search.push({ k, est: m.est, tally: m.raw, style: m.style, classicStyle: m.styleOpp });
    console.log(`[${elapsed()}] k=assistRate ${k.toFixed(3)}  josh2 - classic: ${fmtElo(m.est)}`);
    console.log(`           josh2 style: ${fmtStyle(m.style)}`);
    if (m.est.elo >= lo && m.est.elo <= hi) break;
    if (m.est.elo < lo) kLo = k;
    else kHi = k;
    k = (kLo + kHi) / 2;
  }
  const mid = (lo + hi) / 2;
  let pick = search.find((s) => s.est.elo >= lo && s.est.elo <= hi) ??
    search.reduce((a, b) => (Math.abs(b.est.elo - mid) < Math.abs(a.est.elo - mid) ? b : a));

  // Independent confirmation run at the chosen k; pool with the search run.
  const confirm = await measure(`josh2${JSON.stringify(josh2AtKnob(pick.k))}`, 'classic', 900);
  let pooled = pool(pick.tally, confirm.raw);
  let josh2Est = eloFromTally(pooled);
  console.log(`[${elapsed()}] confirm k=${pick.k.toFixed(3)}: ${fmtElo(confirm.est)}; pooled: ${fmtElo(josh2Est)}`);
  if (josh2Est.elo < lo || josh2Est.elo > hi) {
    // one corrective step towards the band, re-measured twice
    const k2 = josh2Est.elo < lo ? (pick.k + Math.max(kHi, pick.k + 0.15)) / 2 : (pick.k + Math.min(kLo, pick.k - 0.15)) / 2;
    const kk = Math.min(1, Math.max(0, k2));
    const a = await measure(`josh2${JSON.stringify(josh2AtKnob(kk))}`, 'classic', 950);
    const b = await measure(`josh2${JSON.stringify(josh2AtKnob(kk))}`, 'classic', 960);
    const est2 = eloFromTally(pool(a.raw, b.raw));
    console.log(`[${elapsed()}] corrective k=${kk.toFixed(3)}: pooled ${fmtElo(est2)}`);
    if (Math.abs(est2.elo - mid) < Math.abs(josh2Est.elo - mid)) {
      pick = { k: kk, est: a.est, tally: a.raw, style: addS(a.style, b.style), classicStyle: addS(a.styleOpp, b.styleOpp) };
      pooled = pool(a.raw, b.raw);
      josh2Est = est2;
    }
  }
  const josh2Cfg = { policyTemperature: temperature, ...josh2AtKnob(pick.k) };
  const modes: ModeOverrides = { ...base, josh2: josh2Cfg };
  writeCalibration(modes);

  // ---- 3. Final Boss ---------------------------------------------------------
  let boss: { level: number; est: EloEstimate; style: StyleStats; vsClassic: { elo: number; lo: number; hi: number } } | null = null;
  const bossTrials: unknown[] = [];
  if (!values['skip-boss']) {
    const margin = Number(values['boss-margin']);
    for (let level = 0; level < BOSS_LEVELS.length; level++) {
      const spec = `boss${JSON.stringify(BOSS_LEVELS[level])}`;
      const m = await measure(spec, 'josh2', 500 + level);
      // Boss - Classic via Josh 2.0 (independent matches: SEs add in quadrature)
      const se = (e: EloEstimate) => (e.hi - e.lo) / 3.92;
      const sum = m.est.elo + josh2Est.elo;
      const seSum = Math.sqrt(se(m.est) ** 2 + se(josh2Est) ** 2);
      boss = { level, est: m.est, style: m.style, vsClassic: { elo: sum, lo: sum - 1.96 * seSum, hi: sum + 1.96 * seSum } };
      bossTrials.push({ level, config: BOSS_LEVELS[level], vsJosh2: round(m.est), style: styleSummary(m.style) });
      console.log(`[${elapsed()}] boss level ${level} - josh2: ${fmtElo(m.est)}`);
      console.log(`           boss style: ${fmtStyle(m.style)}`);
      if (m.est.elo >= margin && m.est.lo > 0) break;
    }
    if (boss) modes.boss = { policyTemperature: temperature, ...BOSS_LEVELS[boss.level] };
  }

  const classicStyle = search.reduce((acc, s) => addS(acc, s.classicStyle), emptyS());
  const report = {
    generated: new Date().toISOString().slice(0, 10),
    summary:
      `Josh 2.0 ${sign(josh2Est.elo)} Elo vs Classic (95% CI ${sign(josh2Est.lo)}…${sign(josh2Est.hi)}, ${josh2Est.games} games)` +
      (boss ? `; Final Boss ${sign(boss.est.elo)} vs Josh 2.0 (≈${sign(boss.vsClassic.elo)} vs Classic)` : '') +
      '. Relative to the model of Josh, not human rating points.',
    disclaimer:
      'All Elo figures are relative between engine-driven bots in self-play at mobile time budgets. ' +
      'They are not chess.com/lichess ratings and need not transfer one-to-one to games against humans.',
    target: [lo, hi],
    timeScale: common.timeScale,
    policyTemperature: temperature,
    policyTemperatureSource: temperatureSource,
    nllFittedTemperature: fitted,
    josh2: { knob: pick.k, ...round(josh2Est), style: styleSummary(pick.style) },
    josh2Search: search.map((s) => ({ k: s.k, ...round(s.est) })),
    classicStyle: styleSummary(classicStyle),
    boss: boss && {
      level: boss.level,
      vsJosh2: round(boss.est),
      vsClassicDerived: { elo: Math.round(boss.vsClassic.elo), lo: Math.round(boss.vsClassic.lo), hi: Math.round(boss.vsClassic.hi) },
      style: styleSummary(boss.style),
    },
    bossTrials,
    minutes: +((Date.now() - t0) / 60000).toFixed(1),
  };
  writeCalibration(modes, report);
  console.log(JSON.stringify(report, null, 2));
  console.log('wrote public/models/calibration.json');
  process.exit(0);
}

function round(e: EloEstimate) {
  return { elo: Math.round(e.elo), lo: Math.round(e.lo), hi: Math.round(e.hi), games: e.games, score: +e.score.toFixed(3) };
}
const sign = (x: number) => (x >= 0 ? '+' : '') + Math.round(x);
function emptyS(): StyleStats {
  return { moves: 0, book: 0, decided: 0, top1: 0, top3: 0, engineFallback: 0, slips: 0 };
}
function addS(a: StyleStats, b: StyleStats): StyleStats {
  const o = emptyS();
  for (const key of Object.keys(o) as (keyof StyleStats)[]) o[key] = a[key] + b[key];
  return o;
}
export type { ModeId };

main();
