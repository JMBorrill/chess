/// <reference lib="webworker" />
/**
 * Runs the personal network off the main thread. Falls back to the
 * heuristic style prior when no model has been trained/shipped yet.
 *
 * Protocol:
 *   -> { type: 'init', modelUrl, profile }      <- { type: 'ready', source }
 *   -> { type: 'predict', id, fen, legal }     <- { type: 'result', id, probs, source }
 */
import * as ort from 'onnxruntime-web/wasm';
import { OnnxPolicy } from './onnx';
import { HeuristicPolicy } from './heuristic';
import type { PolicyProvider } from '../core/types';
import type { PlayerProfile } from '../ai/profile';

let policy: PolicyProvider | null = null;
let ready: Promise<void> | null = null;

async function init(modelUrl: string, profile: PlayerProfile) {
  // Single thread: avoids needing cross-origin isolation (and SharedArrayBuffer)
  // and leaves the other core to Stockfish on low-end phones.
  ort.env.wasm.numThreads = 1;
  try {
    const res = await fetch(modelUrl);
    // SPA-style hosts answer unknown paths with index.html and a 200.
    if (!res.ok || (res.headers.get('content-type') ?? '').includes('text/html')) {
      throw new Error(`model not found (${res.status})`);
    }
    const bytes = new Uint8Array(await res.arrayBuffer());
    const session = await ort.InferenceSession.create(bytes, {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all',
    });
    policy = new OnnxPolicy(ort, session);
  } catch (err) {
    console.info('[policy] no personal model, using heuristic prior:', err);
    policy = new HeuristicPolicy(profile);
  }
}

self.onmessage = async (e: MessageEvent) => {
  const msg = e.data;
  if (msg.type === 'init') {
    ready = init(msg.modelUrl, msg.profile);
    await ready;
    self.postMessage({ type: 'ready', source: policy instanceof OnnxPolicy ? 'model' : 'heuristic' });
  } else if (msg.type === 'predict') {
    await ready;
    try {
      const pred = await policy!.predict(msg.fen, msg.legal);
      self.postMessage({ type: 'result', id: msg.id, probs: [...pred.probs], source: pred.source });
    } catch (err) {
      self.postMessage({ type: 'error', id: msg.id, error: String(err) });
    }
  }
};
