import type { EngineLine, EngineProvider, EngineScore, PolicyProvider, Uci } from '../core/types';
import type { ModeConfig } from './modes';
import { bookMoves, type PlayerProfile } from './profile';

/** Lichess' cp -> expected score curve. Returns 0..1 for the side to move. */
export function winProb(score: EngineScore): number {
  if (score.mate !== undefined) return score.mate > 0 ? 1 : 0;
  const cp = Math.max(-2000, Math.min(2000, score.cp ?? 0));
  return 1 / (1 + Math.exp(-0.00368208 * cp));
}

/** Collapse mate scores onto a large centipawn scale for cp comparisons. */
export function scoreCp(score: EngineScore): number {
  if (score.mate !== undefined) {
    return score.mate > 0 ? 100000 - score.mate * 100 : -100000 - score.mate * 100;
  }
  return score.cp ?? 0;
}

export interface Candidate {
  move: Uci;
  /** probability under the personal model (after mode temperature) */
  policy: number;
  score?: EngineScore;
  /** win-prob lost vs. the best move found (0 = best) */
  loss?: number;
  /** centipawns lost vs. the best move found */
  cpLoss?: number;
  rejected?: 'blunder' | 'material' | 'inaccuracy-budget';
  utility?: number;
  chance?: number;
}

export interface Decision {
  move: Uci;
  reason: 'only-move' | 'book' | 'policy' | 'hybrid' | 'engine-fallback';
  /** true when the slip budget was opened for this move */
  slip: boolean;
  candidates: Candidate[];
  engineBest?: Uci;
  policySource: 'model' | 'heuristic';
  timings: { policyMs: number; engineMs: number };
}

export interface DecideInput {
  fen: string;
  legal: Uci[];
  ply: number;
  mode: ModeConfig;
  policy: PolicyProvider;
  engine?: EngineProvider;
  profile: PlayerProfile;
  /** multiplies movetime (mobile devices get < 1) */
  timeScale?: number;
  rng?: () => number;
}

const now = () => (typeof performance !== 'undefined' ? performance.now() : Date.now());

function sample<T>(items: T[], weights: number[], rng: () => number): T {
  const total = weights.reduce((a, b) => a + b, 0);
  let r = rng() * total;
  for (let i = 0; i < items.length; i++) {
    r -= weights[i];
    if (r <= 0) return items[i];
  }
  return items[items.length - 1];
}

function temper(probs: Map<Uci, number>, t: number): Map<Uci, number> {
  if (t === 1) return probs;
  const out = new Map<Uci, number>();
  let sum = 0;
  for (const [m, p] of probs) {
    const v = Math.pow(Math.max(p, 1e-12), 1 / t);
    out.set(m, v);
    sum += v;
  }
  for (const [m, v] of out) out.set(m, v / sum);
  return out;
}

/** Policy moves by descending probability until `mass` is covered or `max` taken. */
export function topByMass(probs: Map<Uci, number>, mass: number, max: number, min = 2): Uci[] {
  const sorted = [...probs.entries()].sort((a, b) => b[1] - a[1]);
  const out: Uci[] = [];
  let acc = 0;
  for (const [m, p] of sorted) {
    if (out.length >= max) break;
    if (acc >= mass && out.length >= min) break;
    out.push(m);
    acc += p;
  }
  return out;
}

/**
 * Score candidates against the best move found and apply the mode's filters.
 * Pure function: exported for tests and for the explanation panel.
 */
export function scoreCandidates(
  cands: Candidate[],
  mode: ModeConfig,
  slip: boolean,
): Candidate[] {
  const scored = cands.filter((c) => c.score);
  if (scored.length === 0) return cands;
  const bestWp = Math.max(...scored.map((c) => winProb(c.score!)));
  const bestCp = Math.max(...scored.map((c) => scoreCp(c.score!)));
  const lossCap = slip ? mode.slipLoss : mode.maxLoss;

  for (const c of cands) {
    if (!c.score) continue;
    c.loss = Math.max(0, bestWp - winProb(c.score));
    c.cpLoss = Math.max(0, bestCp - scoreCp(c.score));
    c.rejected = undefined;
    if (c.loss > mode.slipLoss) c.rejected = 'blunder';
    else if (c.loss > lossCap) c.rejected = 'inaccuracy-budget';
    // Throwing material while already winning barely moves win%, so guard cp
    // separately. Converting a won position into mate is never "material loss".
    else if (c.cpLoss > mode.materialGuardCp && !(c.score.mate && c.score.mate > 0)) {
      c.rejected = 'material';
    }
    c.utility =
      mode.styleWeight * Math.log(Math.max(c.policy, 1e-6)) - mode.accuracyWeight * c.loss * 100;
  }
  return cands;
}

function choose(cands: Candidate[], mode: ModeConfig, rng: () => number): Candidate | null {
  const ok = cands.filter((c) => !c.rejected && c.utility !== undefined);
  if (ok.length === 0) return null;
  if (mode.choiceTemperature <= 0) {
    return ok.reduce((a, b) => (b.utility! > a.utility! ? b : a));
  }
  const max = Math.max(...ok.map((c) => c.utility!));
  const w = ok.map((c) => Math.exp((c.utility! - max) / mode.choiceTemperature));
  const sum = w.reduce((a, b) => a + b, 0);
  ok.forEach((c, i) => (c.chance = w[i] / sum));
  return sample(ok, w, rng);
}

/**
 * The hybrid move picker:
 *   1. personal opening repertoire (engine-vetted outside Classic mode)
 *   2. personal network proposes and ranks candidate moves
 *   3. Stockfish evaluates candidates (plus its own top moves) in one
 *      restricted MultiPV search so all scores share a depth
 *   4. blunders / needless material losses are filtered; an occasional
 *      "slip" widens the tolerance to keep play human
 *   5. among survivors, the move maximising style + accuracy utility is
 *      sampled
 */
export async function decideMove(input: DecideInput): Promise<Decision> {
  const { fen, legal, ply, mode, policy, engine, profile } = input;
  const rng = input.rng ?? Math.random;
  const timeScale = input.timeScale ?? 1;
  const timings = { policyMs: 0, engineMs: 0 };

  if (legal.length === 1) {
    return {
      move: legal[0],
      reason: 'only-move',
      slip: false,
      candidates: [{ move: legal[0], policy: 1 }],
      policySource: 'model',
      timings,
    };
  }

  // On a fraction (1 - assistRate) of moves the engine is not consulted at
  // all: Josh plays on intuition and can miss things, exactly like Classic.
  // This is the main strength dial for Josh 2.0 (see bench/calibrate.ts).
  const assisted = mode.assistRate >= 1 || rng() < mode.assistRate;
  const useEngine = mode.useEngine && !!engine && assisted;
  const t0 = now();
  const policyP = policy.predict(fen, legal);

  // Engine "scout" search runs while the policy worker infers.
  const scoutBudget = Math.max(40, Math.round(mode.movetimeMs * 0.35 * timeScale));
  const scoutP: Promise<EngineLine[]> = useEngine
    ? engine!.analyse(fen, { multipv: Math.max(1, mode.engineTopN), movetime: scoutBudget })
    : Promise.resolve([]);

  const pred = await policyP;
  timings.policyMs = now() - t0;
  const probs = temper(pred.probs, mode.policyTemperature);

  // 1. Opening repertoire
  if (mode.useBook) {
    const book = bookMoves(profile, fen, ply, legal);
    if (book) {
      const moves = [...book.keys()];
      const pick = sample(moves, moves.map((m) => book.get(m)!), rng);
      if (!useEngine || !Number.isFinite(mode.bookMaxLoss)) {
        await scoutP;
        return {
          move: pick,
          reason: 'book',
          slip: false,
          candidates: moves.map((m) => ({ move: m, policy: book.get(m)! })),
          policySource: pred.source,
          timings,
        };
      }
      const scout = await scoutP;
      const te = now();
      const lines = await engine!.analyse(fen, {
        multipv: 2,
        movetime: Math.max(40, Math.round(mode.movetimeMs * 0.3 * timeScale)),
        searchmoves: unique([pick, scout[0]?.move].filter(Boolean) as Uci[]),
      });
      timings.engineMs = now() - te;
      const pickLine = lines.find((l) => l.move === pick);
      const best = Math.max(...lines.map((l) => winProb(l.score)));
      if (pickLine && best - winProb(pickLine.score) <= mode.bookMaxLoss) {
        return {
          move: pick,
          reason: 'book',
          slip: false,
          candidates: moves.map((m) => ({ move: m, policy: book.get(m)! })),
          engineBest: scout[0]?.move,
          policySource: pred.source,
          timings,
        };
      }
      // else: the repertoire move is refuted here; fall through to hybrid.
    }
  }

  // 2. Candidate generation from the personal network
  const policyCands = topByMass(probs, mode.candidateMass, mode.maxCandidates);

  if (!useEngine) {
    const pick = sample(policyCands, policyCands.map((m) => probs.get(m)!), rng);
    await scoutP;
    return {
      move: pick,
      reason: 'policy',
      slip: false,
      candidates: policyCands.map((m) => ({ move: m, policy: probs.get(m)! })),
      policySource: pred.source,
      timings,
    };
  }

  const te = now();
  const scout = await scoutP;
  const engineTop = scout.slice(0, mode.engineTopN).map((l) => l.move);
  const moves = unique([...policyCands, ...engineTop]);

  // 3. One restricted MultiPV search so every candidate is scored at the same depth.
  const evalBudget = Math.max(60, Math.round(mode.movetimeMs * 0.65 * timeScale));
  const lines = await engine!.analyse(fen, {
    multipv: moves.length,
    movetime: evalBudget,
    searchmoves: moves,
  });
  timings.engineMs += now() - te;
  const byMove = new Map(lines.map((l) => [l.move, l]));

  const cands: Candidate[] = moves.map((m) => ({
    move: m,
    policy: probs.get(m) ?? 0,
    score: byMove.get(m)?.score,
  }));

  // 4 + 5. Filter and choose; maybe open the slip budget.
  const slip = mode.slipRate > 0 && rng() < mode.slipRate;
  scoreCandidates(cands, mode, slip);
  let chosen = choose(cands, mode, rng);
  let reason: Decision['reason'] = 'hybrid';

  if (!chosen) {
    // Every move Josh would consider is bad here: play the engine move he
    // finds most natural among the engine's top choices.
    const fallback = cands
      .filter((c) => engineTop.includes(c.move))
      .sort((a, b) => b.policy - a.policy || (a.loss ?? 0) - (b.loss ?? 0));
    chosen = fallback[0] ?? cands.sort((a, b) => (a.loss ?? 1) - (b.loss ?? 1))[0];
    reason = 'engine-fallback';
  }

  return {
    move: chosen.move,
    reason,
    slip: slip && (chosen.loss ?? 0) > mode.maxLoss,
    candidates: cands.sort((a, b) => b.policy - a.policy),
    engineBest: lines.reduce<EngineLine | undefined>(
      (best, l) => (!best || scoreCp(l.score) > scoreCp(best.score) ? l : best),
      undefined,
    )?.move,
    policySource: pred.source,
    timings,
  };
}

function unique<T>(xs: T[]): T[] {
  return [...new Set(xs)];
}
