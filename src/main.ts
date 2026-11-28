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
import { DEFAULT_MODE, MODES, type ModeOverrides } from './ai/modes';
import { DEFAULT_PROFILE, type PlayerProfile } from './ai/profile';
import { deviceTimeScale } from './ai/device';
import type { Decision } from './ai/hybrid';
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

type EloRange = { elo: number; lo: number; hi: number; games: number };
interface CalibrationFile {
  modes: ModeOverrides;
  report?: {
    generated: string;
    summary: string;
    josh2?: EloRange;
    boss?: { vsJosh2: EloRange; vsClassicDerived: { elo: number; lo: number; hi: number } } | null;
  };
}

const signed = (x: number) => (x >= 0 ? '+' : '') + Math.round(x);

function loadMode(): ModeId {
  try {
    const m = localStorage.getItem('josh.mode') as ModeId | null;
    if (m && m in MODES) return m;
  } catch {
    /* storage unavailable */
  }
  return DEFAULT_MODE;
}

async function boot() {
  // Workers start immediately; the WASM downloads overlap with UI setup.
  const engine = createBrowserEngine();
  const [profile, calibration] = await Promise.all([
    fetchJson<PlayerProfile>(`${BASE}models/profile.json`),
    fetchJson<CalibrationFile>(`${BASE}models/calibration.json`),
  ]);
  const prof = profile ?? DEFAULT_PROFILE;
  const policy = new PolicyWorkerClient(new URL(`${BASE}models/josh-policy.onnx`, document.baseURI).href, prof);

  const badge = $('model-badge');
  const source = await policy.ready;
  badge.textContent = source === 'model' ? `${prof.player}'s network` : 'no personal model';
  badge.className = `badge ${source}`;
  badge.title =
    source === 'model'
      ? `Personal network trained on ${prof.games} games`
      : 'Train a model (see training/README.md). Until then a generic style prior is used and Classic Josh is only an approximation.';

  const rep = calibration?.report;
  $('calibration').textContent = rep
    ? `Calibrated ${rep.generated} from benchmark games: ${rep.summary}`
    : 'Mode strengths are uncalibrated defaults — run `npm run calibrate` after training.';
  // Show measured (not assumed) gaps on the mode buttons.
  const sub = (mode: ModeId, text: string) => {
    const el = document.querySelector(`[data-mode=${mode}] small`);
    if (el) el.textContent = text;
  };
  if (rep?.josh2) sub('josh2', `${signed(rep.josh2.elo)} measured`);
  else sub('josh2', 'uncalibrated');
  if (rep?.boss) sub('boss', `≈${signed(rep.boss.vsClassicDerived.elo)} measured`);
  if (prof.rating) {
    $('rating-note').textContent = `Trained on ${prof.games} of ${prof.player}'s Chess.com games (blitz rating ${prof.rating}). Mode gaps are bot-vs-bot Elo measured against Classic Josh, not site ratings.`;
  }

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
  let mode: ModeId = loadMode();
  let thinkingToken = 0;
  let lastDecision: Decision | null = null;
  let lastFen = '';
  const san = (uci: string) => {
    try {
      return new Chess(lastFen).move({ from: uci.slice(0, 2), to: uci.slice(2, 4), promotion: uci[4] }).san;
    } catch {
      return uci;
    }
  };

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
    $('moves').textContent = chess
      .history()
      .map((san, i) => (i % 2 === 0 ? `${i / 2 + 1}. ${san}` : san))
      .join(' ');
    ($('undo') as HTMLButtonElement).disabled = chess.history().length < 2;
  }

  function statusText(): string {
    if (chess.isCheckmate()) return turnColor() === humanColor ? 'Checkmate — Josh wins.' : 'Checkmate — you win!';
    if (chess.isDraw()) return 'Draw.';
    if (chess.isGameOver()) return 'Game over.';
    return turnColor() === humanColor ? 'Your move.' : `${MODES[mode].label} is thinking…`;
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
      const decision = await player.move(new Chess(chess.fen()), mode).catch(async () => {
        // Defensive: never leave the user waiting if a worker dies.
        return player.move(new Chess(chess.fen()), 'classic');
      });
      // Tiny human-feeling pause so instant book replies don't feel robotic.
      const elapsed = performance.now() - started;
      if (elapsed < 350) await new Promise((r) => setTimeout(r, 350 - elapsed));
      if (token !== thinkingToken) return; // game was reset/undone meanwhile
      lastFen = chess.fen();
      const m = decision.move;
      chess.move({ from: m.slice(0, 2), to: m.slice(2, 4), promotion: m[4] });
      lastDecision = decision;
      renderInsight();
      sync();
      cg.playPremove();
    } finally {
      if (token === thinkingToken) $('thinking').hidden = true;
    }
  }

  function renderInsight() {
    const body = $('insight-body');
    const d = lastDecision;
    if (!d) return;
    const reasonText: Record<Decision['reason'], string> = {
      'only-move': 'Only legal move.',
      book: 'From your opening repertoire.',
      policy: 'Played on intuition from your personal network (no engine check on this move).',
      hybrid: d.slip
        ? 'Your style, engine-checked — and allowed a small human slip this move.'
        : 'Your style, engine-checked.',
      'engine-fallback': 'Every move you would usually consider loses here, so it took the engine move closest to your style.',
    };
    const rows = d.candidates
      .slice(0, 8)
      .map((c) => {
        const cls = c.move === d.move ? 'chosen' : c.rejected ? 'rejected' : '';
        const loss = c.loss === undefined ? '' : `${(c.loss * 100).toFixed(1)}%`;
        const why = c.rejected ?? (c.chance !== undefined ? `${Math.round(c.chance * 100)}% pick` : '');
        return `<tr class="${cls}"><td>${san(c.move)}</td><td>${Math.round(c.policy * 100)}%</td><td>${loss}</td><td>${why}</td></tr>`;
      })
      .join('');
    body.innerHTML = `<p>${reasonText[d.reason]}${d.engineBest ? ` Engine's choice: <strong>${san(d.engineBest)}</strong>.` : ''}</p>
      <table><thead><tr><th>Move</th><th>You'd play</th><th>Win% lost</th><th></th></tr></thead><tbody>${rows}</tbody></table>
      <p class="muted small">Predictor: ${d.policySource} · network ${Math.round(d.timings.policyMs)} ms · engine ${Math.round(d.timings.engineMs)} ms</p>`;
  }

  function newGame(color: 'white' | 'black') {
    thinkingToken++;
    chess = new Chess();
    humanColor = color;
    lastDecision = null;
    cg.set({ orientation: color });
    cg.cancelPremove();
    $('insight-body').innerHTML = '<p class="muted">Make a move to see Josh\'s reasoning.</p>';
    sync();
    void aiTurn();
  }

  function setMode(m: ModeId) {
    mode = m;
    try {
      localStorage.setItem('josh.mode', m);
    } catch {
      /* ignore */
    }
    document.querySelectorAll<HTMLButtonElement>('.mode').forEach((b) => {
      b.setAttribute('aria-checked', String(b.dataset.mode === m));
    });
    $('mode-blurb').textContent = MODES[m].blurb;
    sync();
  }

  document.querySelectorAll<HTMLButtonElement>('.mode').forEach((b) => {
    b.onclick = () => setMode(b.dataset.mode as ModeId);
  });
  $('new-white').onclick = () => newGame('white');
  $('new-black').onclick = () => newGame('black');
  $('flip').onclick = () => cg.toggleOrientation();
  $('undo').onclick = () => {
    thinkingToken++;
    $('thinking').hidden = true;
    chess.undo();
    if (turnColor() !== humanColor) chess.undo();
    sync();
  };

  setMode(mode);
  sync();
}

boot();
