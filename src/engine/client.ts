import { UciEngine } from './uci';

/**
 * Stockfish 18 lite (single-threaded WASM, ~7 MB) in a dedicated Web Worker.
 * The stockfish.js build is itself a worker script speaking UCI over
 * postMessage, so no wrapper worker is needed.
 */
export function createBrowserEngine(): UciEngine {
  const base = import.meta.env.BASE_URL;
  const worker = new Worker(`${base}engine/stockfish.js`);
  // Small hash keeps memory modest on phones; searches are short anyway.
  return new UciEngine(
    (cmd) => worker.postMessage(cmd),
    (cb) => worker.addEventListener('message', (e) => cb(String(e.data))),
    { Hash: 16, Threads: 1 },
  );
}
