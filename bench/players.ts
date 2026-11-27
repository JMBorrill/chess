import { existsSync, readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { join } from 'node:path';
import { Chess } from 'chess.js';
import { JoshPlayer } from '../src/ai/player';
import { MODES, type ModeOverrides, type ModeConfig } from '../src/ai/modes';
import { DEFAULT_PROFILE, type PlayerProfile } from '../src/ai/profile';
import { OnnxPolicy } from '../src/policy/onnx';
import { HeuristicPolicy } from '../src/policy/heuristic';
import type { ModeId, PolicyProvider, Uci } from '../src/core/types';
import { createNodeEngine } from './nodeEngine';

const require = createRequire(import.meta.url);
const MODELS = join(import.meta.dirname, '..', 'public', 'models');

export interface BenchPlayer {
  name: string;
  move(chess: Chess): Promise<Uci>;
  newGame(): Promise<void>;
  close(): void;
}

export function loadProfile(): PlayerProfile {
  const p = join(MODELS, 'profile.json');
  return existsSync(p) ? (JSON.parse(readFileSync(p, 'utf8')) as PlayerProfile) : DEFAULT_PROFILE;
}

export function loadCalibration(): ModeOverrides {
  const p = join(MODELS, 'calibration.json');
  return existsSync(p) ? (JSON.parse(readFileSync(p, 'utf8')).modes as ModeOverrides) : {};
}

export async function loadPolicy(profile: PlayerProfile): Promise<{ policy: PolicyProvider; haveModel: boolean }> {
  const p = join(MODELS, 'josh-policy.onnx');
  if (existsSync(p)) {
    try {
      const ort = require('onnxruntime-node');
      const session = await ort.InferenceSession.create(p, { intraOpNumThreads: 1 });
      return { policy: new OnnxPolicy(ort, session), haveModel: true };
    } catch (err) {
      console.warn('[bench] could not load onnxruntime-node, using heuristic policy:', err);
    }
  }
  return { policy: new HeuristicPolicy(profile), haveModel: false };
}

function mulberry32(seed: number) {
  return () => {
    seed |= 0;
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Player spec strings:
 *   classic | josh2 | boss       a Josh mode (uses calibration.json unless --no-calibration)
 *   josh2{"maxLoss":0.05}        a mode with ad-hoc overrides (used by calibrate)
 *   sf:1500                      Stockfish limited to UCI_Elo 1500 (anchor)
 */
export async function makePlayer(
  spec: string,
  opts: { seed: number; timeScale: number; useCalibration: boolean },
): Promise<BenchPlayer> {
  if (spec.startsWith('sf:')) {
    const elo = Number(spec.slice(3));
    const engine = await createNodeEngine({ UCI_LimitStrength: 'true', UCI_Elo: elo });
    return {
      name: spec,
      async move(chess) {
        const [line] = await engine.analyse(chess.fen(), { multipv: 1, movetime: 100 });
        return line.move;
      },
      newGame: () => engine.newGame(),
      close: () => engine.quit(),
    };
  }

  const m = /^(classic|josh2|boss)(\{.*\})?$/.exec(spec);
  if (!m) throw new Error(`unknown player spec ${spec}`);
  const id = m[1] as ModeId;
  const adhoc = m[2] ? (JSON.parse(m[2]) as Partial<ModeConfig>) : undefined;
  const profile = loadProfile();
  const { policy, haveModel } = await loadPolicy(profile);
  const overrides: ModeOverrides = opts.useCalibration ? loadCalibration() : {};
  if (adhoc) overrides[id] = { ...overrides[id], ...adhoc };
  const needsEngine = MODES[id].useEngine || !haveModel || adhoc?.useEngine;
  const engine = needsEngine ? await createNodeEngine() : undefined;
  const player = new JoshPlayer(policy, engine, profile, haveModel, overrides, opts.timeScale, mulberry32(opts.seed));
  return {
    name: spec,
    async move(chess) {
      return (await player.move(chess, id)).move;
    },
    newGame: async () => {
      await engine?.newGame();
    },
    close: () => engine?.quit(),
  };
}
