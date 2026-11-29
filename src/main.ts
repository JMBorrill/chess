import { Chess, type Square } from 'chess.js';
import { Chessground } from 'chessground';
import type { Api } from 'chessground/api';
import type { Key } from 'chessground/types';
import 'chessground/assets/chessground.base.css';
import 'chessground/assets/chessground.brown.css';
import 'chessground/assets/chessground.cburnett.css';
import './styles.css';

import { createBrowserEngine } from './engine/client';
import { PolicyWorkerClient } from './policy/client';
import { JoshPlayer } from './ai/player';
import type { ModeOverrides } from './ai/modes';
import { DEFAULT_PROFILE, type PlayerProfile } from './ai/profile';
import { deviceTimeScale } from './ai/device';
import type { ModeId } from './core/types';

const BASE = import.meta.env.BASE_URL;
const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;

async function fetchJson<T>(url: string): Promise<T | null> {
  try {
    const r = await fetch(url);
    if (!r.ok || (r.headers.get('content-type') ?? '').includes('text/html')) return null;
    return (await r.json()) as T;
  } catch {
    return null;
  }
}

interface CalibrationFile {
  modes: ModeOverrides;
}

/**
 * The one opponent on offer: the personal network with the engine checking most of its moves, so
 * it plays in the same style without the blunders. The page does not name the mode or offer others.
 */
const OPPONENT: ModeId = 'josh2';

async function boot() {
  // Workers start immediately; the WASM downloads overlap with UI setup.
  const engine = createBrowserEngine();
  const [profile, calibration] = await Promise.all([
    fetchJson<PlayerProfile>(`${BASE}models/profile.json`),
    fetchJson<CalibrationFile>(`${BASE}models/calibration.json`),
  ]);
  const prof = profile ?? DEFAULT_PROFILE;
  const policy = new PolicyWorkerClient(new URL(`${BASE}models/josh-policy.onnx`, document.baseURI).href, prof);

  const source = await policy.ready;
  // Not shown, but checkable: 'model' when the personal network loaded, 'heuristic' when the
  // generic stand-in is playing instead.
  document.documentElement.dataset.predictor = source;

  const player = new JoshPlayer(
    policy,
    engine,
    prof,
    source === 'model',
    calibration?.modes ?? {},
    deviceTimeScale(),
  );

  startUi(player);
  if (new URLSearchParams(location.search).has('bench')) exposeBench(player, source);
  // Warm the engine so the first reply isn't slowed by WASM compilation.
  engine.newGame();
}

/**
 * Benchmark hook (only with ?bench): lets scripts/browser-bench.mjs time the
 * real decision path (workers, WASM, model) for each mode.
 */
function exposeBench(player: JoshPlayer, source: string) {
  (window as unknown as Record<string, unknown>).__joshBench = {
    source,
    async run(mode: ModeId, fens: string[]) {
      const out = [];
      for (const fen of fens) {
        const t = performance.now();
        const d = await player.move(new Chess(fen), mode);
        out.push({ ms: performance.now() - t, reason: d.reason, policyMs: d.timings.policyMs, engineMs: d.timings.engineMs });
      }
      return out;
    },
  };
}

function startUi(player: JoshPlayer) {
  let chess = new Chess();
  let humanColor: 'white' | 'black' = 'white';
  let thinkingToken = 0;
  const cg: Api = Chessground($('board'), {
    orientation: humanColor,
    movable: { free: false, showDests: true, events: { after: onHumanMove } },
    premovable: { enabled: true },
    animation: { duration: 180 },
    highlight: { lastMove: true, check: true },
  });

  function dests(): Map<Key, Key[]> {
    const d = new Map<Key, Key[]>();
    for (const m of chess.moves({ verbose: true })) {
      const list = d.get(m.from as Key) ?? [];
      list.push(m.to as Key);
      d.set(m.from as Key, list);
    }
    return d;
  }

  function turnColor(): 'white' | 'black' {
    return chess.turn() === 'w' ? 'white' : 'black';
  }

  function sync() {
    const humanToMove = turnColor() === humanColor && !chess.isGameOver();
    const hist = chess.history({ verbose: true });
    const last = hist[hist.length - 1];
    cg.set({
      fen: chess.fen(),
      turnColor: turnColor(),
      check: chess.inCheck(),
      lastMove: last ? [last.from as Key, last.to as Key] : undefined,
      movable: { color: humanToMove ? humanColor : undefined, dests: humanToMove ? dests() : new Map() },
    });
    $('status').textContent = statusText();
  }

  function statusText(): string {
    if (chess.isCheckmate()) return turnColor() === humanColor ? 'Checkmate — Josh wins.' : 'Checkmate — you win!';
    if (chess.isDraw()) return 'Draw.';
    if (chess.isGameOver()) return 'Game over.';
    return turnColor() === humanColor ? 'Your move.' : 'Josh is thinking…';
  }

  function askPromotion(color: 'w' | 'b'): Promise<'q' | 'r' | 'b' | 'n'> {
    const el = $('promo');
    el.innerHTML = '';
    el.hidden = false;
    return new Promise((resolve) => {
      for (const p of ['q', 'r', 'b', 'n'] as const) {
        const b = document.createElement('button');
        b.className = `cg-wrap`;
        const piece = document.createElement('piece');
        piece.className = `${color === 'w' ? 'white' : 'black'} ${{ q: 'queen', r: 'rook', b: 'bishop', n: 'knight' }[p]}`;
        piece.style.cssText = 'position:static;display:block;width:100%;height:100%';
        b.appendChild(piece);
        b.setAttribute('aria-label', p);
        b.onclick = () => {
          el.hidden = true;
          resolve(p);
        };
        el.appendChild(b);
      }
    });
  }

  async function onHumanMove(from: Key, to: Key) {
    const piece = chess.get(from as Square);
    let promotion: 'q' | 'r' | 'b' | 'n' | undefined;
    if (piece?.type === 'p' && (to[1] === '8' || to[1] === '1')) promotion = await askPromotion(piece.color);
    try {
      chess.move({ from, to, promotion });
    } catch {
      sync();
      return;
    }
    sync();
    void aiTurn();
  }

  async function aiTurn() {
    if (chess.isGameOver() || turnColor() === humanColor) return;
    const token = ++thinkingToken;
    const started = performance.now();
    $('thinking').hidden = false;
    try {
      const decision = await player.move(new Chess(chess.fen()), OPPONENT).catch(async () => {
        // Defensive: never leave the user waiting if a worker dies.
        return player.move(new Chess(chess.fen()), 'classic');
      });
      // Tiny human-feeling pause so instant book replies don't feel robotic.
      const elapsed = performance.now() - started;
      if (elapsed < 350) await new Promise((r) => setTimeout(r, 350 - elapsed));
      if (token !== thinkingToken) return; // game was reset/undone meanwhile
      const m = decision.move;
      chess.move({ from: m.slice(0, 2), to: m.slice(2, 4), promotion: m[4] });
      sync();
      cg.playPremove();
    } finally {
      if (token === thinkingToken) $('thinking').hidden = true;
    }
  }

  function newGame(color: 'white' | 'black') {
    thinkingToken++;
    chess = new Chess();
    humanColor = color;
    cg.set({ orientation: color });
    cg.cancelPremove();
    $('thinking').hidden = true;
    sync();
    void aiTurn();
  }

  $('new-white').onclick = () => newGame('white');
  $('new-black').onclick = () => newGame('black');
  sync();
}

boot();
