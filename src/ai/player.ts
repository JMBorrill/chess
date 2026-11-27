import { Chess } from 'chess.js';
import type { EngineProvider, ModeId, PolicyProvider, Uci } from '../core/types';
import { decideMove, type Decision } from './hybrid';
import { resolveMode, type ModeOverrides } from './modes';
import type { PlayerProfile } from './profile';

/** Binds policy + engine + profile + calibration into "Josh, in mode X". */
export class JoshPlayer {
  constructor(
    private policy: PolicyProvider,
    private engine: EngineProvider | undefined,
    private profile: PlayerProfile,
    private haveModel: boolean,
    private overrides: ModeOverrides = {},
    private timeScale = 1,
    private rng: () => number = Math.random,
  ) {}

  async move(chess: Chess, mode: ModeId): Promise<Decision> {
    const legal: Uci[] = chess.moves({ verbose: true }).map((m) => m.from + m.to + (m.promotion ?? ''));
    return decideMove({
      fen: chess.fen(),
      legal,
      ply: chess.history().length,
      mode: resolveMode(mode, { haveModel: this.haveModel, overrides: this.overrides }),
      policy: this.policy,
      engine: this.engine,
      profile: this.profile,
      timeScale: this.timeScale,
      rng: this.rng,
    });
  }
}
