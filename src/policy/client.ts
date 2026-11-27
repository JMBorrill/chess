import type { PolicyPrediction, PolicyProvider, Uci } from '../core/types';
import type { PlayerProfile } from '../ai/profile';

export class PolicyWorkerClient implements PolicyProvider {
  private worker = new Worker(new URL('./policy.worker.ts', import.meta.url), { type: 'module' });
  private pending = new Map<number, { resolve: (p: PolicyPrediction) => void; reject: (e: Error) => void }>();
  private nextId = 1;
  readonly ready: Promise<'model' | 'heuristic'>;

  constructor(modelUrl: string, profile: PlayerProfile) {
    this.ready = new Promise((resolve) => {
      this.worker.onmessage = (e) => {
        const m = e.data;
        if (m.type === 'ready') resolve(m.source);
        else if (m.type === 'result') {
          this.pending.get(m.id)?.resolve({ probs: new Map(m.probs), source: m.source });
          this.pending.delete(m.id);
        } else if (m.type === 'error') {
          this.pending.get(m.id)?.reject(new Error(m.error));
          this.pending.delete(m.id);
        }
      };
    });
    this.worker.postMessage({ type: 'init', modelUrl, profile });
  }

  predict(fen: string, legal: Uci[]): Promise<PolicyPrediction> {
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.worker.postMessage({ type: 'predict', id, fen, legal });
    });
  }
}
