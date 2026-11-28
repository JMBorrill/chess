import type { ModeId } from '../core/types';

/**
 * Tunable knobs for one difficulty mode. All "loss" values are measured in
 * expected score (win probability, 0..1) from the mover's point of view,
 * which treats a 200cp drop in a level position as serious but a 200cp drop
 * at +9 as nearly irrelevant. `materialGuardCp` separately catches
 * "unnecessary material losses" that win-probability alone would wave
 * through when already winning.
 *
 * IMPORTANT: these defaults are starting points, not claims. The Elo gap a
 * configuration produces depends on the trained model, the device budget and
 * the opponent; `npm run calibrate` measures it with benchmark games and
 * writes public/models/calibration.json, which overrides these values.
 */
export interface ModeConfig {
  id: ModeId;
  label: string;
  blurb: string;

  /** Use the personal opening repertoire while in book. */
  useBook: boolean;
  /** Max win-prob loss for a book move before the engine vetoes it (Infinity = never veto). */
  bookMaxLoss: number;

  /** Stockfish involvement. false = pure personal network. */
  useEngine: boolean;
  /** Search budget per move on a desktop-class device, split across two searches. */
  movetimeMs: number;
  /** Always add this many engine top moves to the candidate set. */
  engineTopN: number;

  /** Sharpen (<1) or flatten (>1) the network's move distribution. */
  policyTemperature: number;
  /** Take policy moves until this much probability mass is covered... */
  candidateMass: number;
  /** ...but never more than this many. */
  maxCandidates: number;

  /** Normal play: candidates losing more than this are filtered out. */
  maxLoss: number;
  /** Chance per move of a believable human slip... */
  slipRate: number;
  /** ...which may lose up to this much (still well short of a blunder). */
  slipLoss: number;
  /** Hard guard against throwing material when the win% barely moves. */
  materialGuardCp: number;

  /**
   * Fraction of moves on which the engine check runs at all (1 = every move).
   * Unassisted moves are sampled straight from the network, like Classic.
   */
  assistRate: number;
  /** Utility = styleWeight * ln(p_policy) - accuracyWeight * loss(in %). */
  styleWeight: number;
  accuracyWeight: number;
  /** Softmax temperature over utilities (0 = always the argmax). */
  choiceTemperature: number;
}

export const MODES: Record<ModeId, ModeConfig> = {
  classic: {
    id: 'classic',
    label: 'Classic Josh',
    blurb: 'Your real style and strength, mistakes included. Pure personal network, no engine help.',
    useBook: true,
    bookMaxLoss: Infinity,
    useEngine: false,
    movetimeMs: 0,
    engineTopN: 0,
    policyTemperature: 1.0,
    candidateMass: 1.0,
    maxCandidates: 64,
    maxLoss: 1,
    slipRate: 0,
    slipLoss: 1,
    materialGuardCp: Infinity,
    assistRate: 0,
    styleWeight: 1,
    accuracyWeight: 0,
    choiceTemperature: 1,
  },
  josh2: {
    id: 'josh2',
    label: 'Josh 2.0',
    blurb: 'Your style with blunders and needless material losses filtered out. Tuned by benchmark games to sit 200–300 Elo above Classic.',
    useBook: true,
    bookMaxLoss: 0.08,
    useEngine: true,
    movetimeMs: 450,
    engineTopN: 1,
    policyTemperature: 1.0,
    candidateMass: 0.9,
    maxCandidates: 6,
    maxLoss: 0.07,
    slipRate: 0.08,
    slipLoss: 0.14,
    materialGuardCp: 250,
    assistRate: 0.5,
    styleWeight: 1.0,
    accuracyWeight: 0.08,
    choiceTemperature: 0.8,
  },
  boss: {
    id: 'boss',
    label: 'Final Boss',
    blurb: 'Your style with heavy engine backing. Style only breaks ties between strong moves.',
    useBook: true,
    bookMaxLoss: 0.03,
    useEngine: true,
    movetimeMs: 1400,
    engineTopN: 3,
    policyTemperature: 1.0,
    candidateMass: 0.95,
    maxCandidates: 8,
    maxLoss: 0.025,
    slipRate: 0.01,
    slipLoss: 0.05,
    materialGuardCp: 120,
    assistRate: 1,
    styleWeight: 0.6,
    accuracyWeight: 0.5,
    choiceTemperature: 0.3,
  },
};

export const DEFAULT_MODE: ModeId = 'josh2';

/**
 * Used for Classic Josh when no personal model has been trained yet: the
 * heuristic prior alone is far too weak to stand in for a real player, so
 * the engine keeps it in a plausible club-player band instead. Clearly
 * labelled in the UI as an approximation.
 */
export const CLASSIC_FALLBACK: Partial<ModeConfig> = {
  useEngine: true,
  movetimeMs: 200,
  engineTopN: 4,
  candidateMass: 0.85,
  maxCandidates: 8,
  maxLoss: 0.2,
  slipRate: 0.15,
  slipLoss: 0.45,
  materialGuardCp: Infinity,
  assistRate: 1,
  styleWeight: 1,
  accuracyWeight: 0.03,
  choiceTemperature: 1,
};

export type ModeOverrides = Partial<Record<ModeId, Partial<ModeConfig>>>;

export function resolveMode(
  id: ModeId,
  opts: { haveModel: boolean; overrides?: ModeOverrides },
): ModeConfig {
  let cfg: ModeConfig = { ...MODES[id] };
  if (id === 'classic' && !opts.haveModel) cfg = { ...cfg, ...CLASSIC_FALLBACK };
  const o = opts.overrides?.[id];
  if (o) cfg = { ...cfg, ...o, id: cfg.id, label: cfg.label, blurb: cfg.blurb };
  return cfg;
}
