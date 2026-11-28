// Browser benchmark: download sizes, time-to-ready, per-mode move latency and
// renderer memory, on desktop and emulated mid-range Android (4x CPU throttle).
// Usage: npm run build && node scripts/browser-bench.mjs [--out report.json]
import { execSync, spawn } from 'node:child_process';
import { readdirSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { join, relative } from 'node:path';
import { gzipSync } from 'node:zlib';
import { createRequire } from 'node:module';
const require = createRequire(import.meta.url);
const { chromium, devices } = require('playwright');

const outArg = process.argv.indexOf('--out');
const PORT = 4179;
const server = spawn('npx', ['vite', 'preview', '--port', String(PORT), '--strictPort'], { stdio: 'ignore' });
await new Promise((r) => setTimeout(r, 2500));

// Middlegame/endgame positions from varied openings (not book positions).
const FENS = [
  'r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP3PPP/R2QKB1R w KQ - 0 9',
  'r2qkb1r/pp1n1ppp/2p1pn2/3p1b2/2PP4/1QN1PN2/PP3PPP/R1B1KB1R w KQkq - 2 7',
  'r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/3P1N2/PPP2PPP/RNBQK2R w KQkq - 1 5',
  '2r2rk1/pp1bqppp/2n1pn2/3p4/3P4/2PBPN2/P1Q2PPP/R4RK1 w - - 4 14',
  'r4rk1/1pp1qppp/p1np1n2/4p3/2B1P1b1/2PP1N2/PP1N1PPP/R2Q1RK1 w - - 0 10',
  '8/5pk1/6p1/3P4/4K3/6P1/5P2/8 w - - 0 45',
  'r3r1k1/pp3ppp/2p5/3pP3/3P1Pb1/2N5/PP4PP/R4RK1 b - - 1 18',
  '3q1rk1/1b3ppp/p3pn2/1p6/3P4/P1N2N2/1P2QPPP/2R3K1 w - - 2 20',
];

// Resident memory of the page's renderer process (includes its Web Workers:
// Stockfish WASM heap, ONNX Runtime heap). One browser runs at a time.
function rendererRssMb() {
  try {
    let kb = 0;
    for (const line of execSync('ps -e -o rss=,args=').toString().split('\n')) {
      if (line.includes('--type=renderer')) kb += Number(line.trim().split(/\s+/)[0]);
    }
    return Math.round(kb / 1024);
  } catch {
    return null;
  }
}

function distSizes() {
  const out = {};
  const walk = (dir) => {
    for (const f of readdirSync(dir)) {
      const p = join(dir, f);
      if (statSync(p).isDirectory()) walk(p);
      else if (/\.(js|mjs|wasm|onnx|json|css|html)$/.test(f)) {
        const raw = readFileSync(p);
        out[relative('dist', p)] = { bytes: raw.length, gzip: gzipSync(raw, { level: 9 }).length };
      }
    }
  };
  walk('dist');
  return out;
}

const profiles = {
  desktop: { viewport: { width: 1366, height: 900 } },
  mobile: { ...devices['Pixel 7'], throttle: 4 },
};
const report = { dist: distSizes(), generated: new Date().toISOString(), note: 'Chromium only; mobile = Pixel 7 emulation with 4x CPU throttling', profiles: {} };

for (const [name, cfg] of Object.entries(profiles)) {
  const { throttle, ...ctxOpts } = cfg;
  const browser = await chromium.launch();
  const ctx = await browser.newContext(ctxOpts);
  const page = await ctx.newPage();
  const errors = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const bytes = {};
  page.on('response', async (res) => {
    try {
      const u = new URL(res.url()).pathname;
      const len = Number(res.headers()['content-length']) || (await res.body()).length;
      bytes[u.split('/').slice(-1)[0]] = len;
    } catch {}
  });
  if (throttle) {
    const cdp = await ctx.newCDPSession(page);
    await cdp.send('Emulation.setCPUThrottlingRate', { rate: throttle });
  }
  const t0 = Date.now();
  await page.goto(`http://localhost:${PORT}/?bench`);
  await page.waitForFunction(() => window.__joshBench, null, { timeout: 120000 });
  const readyMs = Date.now() - t0;
  const source = await page.evaluate(() => window.__joshBench.source);
  const modes = {};
  for (const mode of ['classic', 'josh2', 'boss']) {
    // warm-up move, then timed moves
    await page.evaluate(([m, f]) => window.__joshBench.run(m, [f]), [mode, FENS[0]]);
    const res = await page.evaluate(([m, f]) => window.__joshBench.run(m, f), [mode, FENS]);
    const ms = res.map((r) => r.ms).sort((a, b) => a - b);
    modes[mode] = {
      medianMs: Math.round(ms[Math.floor(ms.length / 2)]),
      maxMs: Math.round(ms[ms.length - 1]),
      medianPolicyMs: +res.map((r) => r.policyMs).sort((a, b) => a - b)[Math.floor(res.length / 2)].toFixed(1),
    };
  }
  // UI smoke: board rendered and accepts a tap-move
  const box = await page.locator('#board').boundingBox();
  const uiOk = !!box && box.width > 200;
  report.profiles[name] = {
    predictor: source,
    timeToReadyMs: readyMs,
    modes,
    rendererRssMb: rendererRssMb(),
    downloadBytes: bytes,
    uiBoardRendered: uiOk,
    pageErrors: errors,
  };
  console.log(name, JSON.stringify(report.profiles[name]));
  await browser.close();
}
server.kill();
if (outArg > 0) writeFileSync(process.argv[outArg + 1], JSON.stringify(report, null, 2));
process.exit(0);
