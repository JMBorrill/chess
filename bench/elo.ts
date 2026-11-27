export interface Tally {
  wins: number;
  draws: number;
  losses: number;
}

export interface EloEstimate {
  games: number;
  score: number;
  elo: number;
  lo: number;
  hi: number;
}

const toElo = (s: number) => {
  const c = Math.min(0.999, Math.max(0.001, s));
  return -400 * Math.log10(1 / c - 1);
};

/** Elo difference (A minus B) with a 95% confidence interval from W/D/L of A. */
export function eloFromTally(t: Tally): EloEstimate {
  const n = t.wins + t.draws + t.losses;
  if (n === 0) return { games: 0, score: 0.5, elo: 0, lo: -Infinity, hi: Infinity };
  const s = (t.wins + 0.5 * t.draws) / n;
  const variance =
    (t.wins * (1 - s) ** 2 + t.draws * (0.5 - s) ** 2 + t.losses * (0 - s) ** 2) / n;
  const se = Math.sqrt(variance / n);
  return { games: n, score: s, elo: toElo(s), lo: toElo(s - 1.96 * se), hi: toElo(s + 1.96 * se) };
}

export function fmtElo(e: EloEstimate): string {
  const f = (x: number) => (Number.isFinite(x) ? (x >= 0 ? '+' : '') + Math.round(x) : '±∞');
  return `${f(e.elo)} Elo [95% CI ${f(e.lo)} … ${f(e.hi)}] over ${e.games} games (score ${(e.score * 100).toFixed(1)}%)`;
}
