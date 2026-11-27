// Copies the browser runtime files (Stockfish WASM + ONNX Runtime WASM) into
// public/ so Vite serves them as static assets with stable URLs. These files
// are large and are not committed; they are regenerated on every `npm install`.
import { cpSync, existsSync, mkdirSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const nm = join(root, 'node_modules');

function copy(from, to) {
  const src = join(nm, from);
  if (!existsSync(src)) {
    console.warn(`[copy-assets] missing ${from} (skipped)`);
    return;
  }
  mkdirSync(dirname(join(root, to)), { recursive: true });
  cpSync(src, join(root, to));
}

// Lite single-threaded Stockfish: ~7 MB, runs without COOP/COEP headers,
// which keeps it working on iOS Safari and ordinary static hosting.
copy('stockfish/bin/stockfish-18-lite-single.js', 'public/engine/stockfish.js');
copy('stockfish/bin/stockfish-18-lite-single.wasm', 'public/engine/stockfish.wasm');

console.log('[copy-assets] engine assets copied to public/');
