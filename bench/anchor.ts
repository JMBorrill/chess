/**
 * Places Classic Josh on an absolute scale by playing a ladder of
 * strength-limited Stockfish opponents, then compares with the rating in
 * profile.json. This checks the "faithful ability" claim: Classic Josh
 * should land near the player's real rating.
 *
 *   npm run anchor -- --mode classic --ladder 1320,1500,1700 --games 40 --jobs 4
 *
 * Caveat: Stockfish's UCI_Elo scale (min 1320) is calibrated against
 * engines at longer time controls, not against lichess/chess.com humans,
 * so treat the result as an approximate anchor, not a rating.
 */
import { parseArgs } from 'node:util';
import { eloFromTally, fmtElo } from './elo';
import { runMatch } from './match';
import { loadProfile } from './players';

async function main() {
  const { values } = parseArgs({
    options: {
      mode: { type: 'string', default: 'classic' },
      ladder: { type: 'string', default: '1320,1500,1700,1900' },
      games: { type: 'string', default: '40' },
      jobs: { type: 'string', default: '4' },
      'time-scale': { type: 'string', default: '0.7' },
    },
  });
  const estimates: number[] = [];
  const weights: number[] = [];
  for (const elo of values.ladder!.split(',').map(Number)) {
    const r = await runMatch({
      a: values.mode!,
      b: `sf:${elo}`,
      games: Number(values.games),
      jobs: Number(values.jobs),
      seed: elo,
      timeScale: Number(values['time-scale']),
      maxPlies: 240,
      useCalibration: true,
      quiet: true,
    });
    const est = eloFromTally(r);
    console.log(`${values.mode} vs sf:${elo}: ${fmtElo(est)}  => performance ~${Math.round(elo + est.elo)}`);
    // weight by information: results near 50% say the most
    if (est.score > 0.03 && est.score < 0.97) {
      estimates.push(elo + est.elo);
      weights.push(est.score * (1 - est.score) * est.games);
    }
  }
  const total = weights.reduce((a, b) => a + b, 0);
  const perf = total ? estimates.reduce((a, e, i) => a + e * weights[i], 0) / total : NaN;
  const profile = loadProfile();
  console.log(`\n${values.mode} performance rating (SF scale): ~${Math.round(perf)}`);
  if (profile.rating) console.log(`profile rating for ${profile.player}: ${profile.rating}`);
  process.exit(0);
}

main();
