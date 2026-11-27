import { createRequire } from 'node:module';
import { UciEngine } from '../src/engine/uci';

const require = createRequire(import.meta.url);

/**
 * Same Stockfish build the browser uses (lite, single-threaded WASM), run
 * in-process under Node, so benchmark strength matches what players get.
 */
export async function createNodeEngine(
  options: Record<string, string | number> = {},
): Promise<UciEngine & { quit(): void }> {
  // The emscripten factory can only be instantiated once per module load, so
  // drop it from the require cache to get an independent engine each time.
  for (const k of Object.keys(require.cache)) if (k.includes('/stockfish/')) delete require.cache[k];
  const init = require('stockfish');
  const sf = await init('lite-single');
  const listeners: ((l: string) => void)[] = [];
  sf.listener = (line: string) => listeners.forEach((cb) => cb(line));
  const engine = new UciEngine(
    (cmd) => sf.sendCommand(cmd),
    (cb) => listeners.push(cb),
    { Hash: 16, Threads: 1, ...options },
  ) as UciEngine & { quit(): void };
  engine.quit = () => {
    try {
      sf.sendCommand('quit');
      sf.terminate?.();
    } catch {
      /* ignore */
    }
  };
  return engine;
}
