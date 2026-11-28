import type { AnalyseOptions, EngineLine, EngineProvider } from '../core/types';

export function parseInfo(line: string): (EngineLine & { multipv: number }) | null {
  if (!line.startsWith('info ') || !line.includes(' pv ')) return null;
  const t = line.split(' ');
  const get = (k: string) => {
    const i = t.indexOf(k);
    return i >= 0 ? t[i + 1] : undefined;
  };
  const depth = Number(get('depth') ?? 0);
  const multipv = Number(get('multipv') ?? 1);
  const si = t.indexOf('score');
  if (si < 0) return null;
  // bound scores (lowerbound/upperbound) are fine for our coarse filtering
  const kind = t[si + 1];
  const val = Number(t[si + 2]);
  const score = kind === 'mate' ? { mate: val } : { cp: val };
  const pv = t.slice(t.indexOf('pv') + 1);
  if (!pv.length) return null;
  return { move: pv[0], score, depth, pv, multipv };
}

/**
 * Drives any UCI engine given a raw `send` and a stream of output lines.
 * Requests are serialised; each `analyse` resolves on `bestmove` with the
 * deepest line seen for every multipv slot.
 */
export class UciEngine implements EngineProvider {
  private queue: Promise<unknown> = Promise.resolve();
  private onLine: ((l: string) => void) | null = null;
  private ready: Promise<void>;

  constructor(
    private send: (cmd: string) => void,
    subscribe: (cb: (line: string) => void) => void,
    private options: Record<string, string | number> = {},
  ) {
    subscribe((l) => this.onLine?.(l));
    this.ready = this.init();
  }

  private waitFor(pred: (l: string) => boolean, cmd?: string): Promise<void> {
    return new Promise((resolve) => {
      this.onLine = (l) => {
        if (pred(l)) {
          this.onLine = null;
          resolve();
        }
      };
      if (cmd) this.send(cmd);
    });
  }

  private async init() {
    await this.waitFor((l) => l === 'uciok', 'uci');
    for (const [k, v] of Object.entries(this.options)) this.send(`setoption name ${k} value ${v}`);
    await this.waitFor((l) => l === 'readyok', 'isready');
  }

  private run<T>(fn: () => Promise<T>): Promise<T> {
    const p = this.queue.then(() => this.ready).then(fn);
    this.queue = p.catch(() => undefined);
    return p;
  }

  setOption(name: string, value: string | number): Promise<void> {
    return this.run(async () => {
      this.send(`setoption name ${name} value ${value}`);
      await this.waitFor((l) => l === 'readyok', 'isready');
    });
  }

  newGame(): Promise<void> {
    return this.run(async () => {
      this.send('ucinewgame');
      await this.waitFor((l) => l === 'readyok', 'isready');
    });
  }

  analyse(fen: string, opts: AnalyseOptions): Promise<EngineLine[]> {
    return this.search(fen, opts).then((r) => r.lines);
  }

  /**
   * The move the engine actually chose. With UCI_LimitStrength / Skill Level
   * this deliberately differs from lines[0] (the strongest line it saw), so
   * strength-limited opponents must use this, never analyse()[0].
   */
  bestMove(fen: string, opts: Omit<AnalyseOptions, 'multipv'>): Promise<string> {
    return this.search(fen, { ...opts, multipv: 1 }).then((r) => r.bestmove);
  }

  private search(fen: string, opts: AnalyseOptions): Promise<{ lines: EngineLine[]; bestmove: string }> {
    return this.run(
      () =>
        new Promise<{ lines: EngineLine[]; bestmove: string }>((resolve) => {
          const slots = new Map<number, EngineLine>();
          let bestmove: string | undefined;
          this.onLine = (l) => {
            const info = parseInfo(l);
            if (info) {
              const prev = slots.get(info.multipv);
              if (!prev || info.depth >= prev.depth) slots.set(info.multipv, info);
            } else if (l.startsWith('bestmove')) {
              bestmove = l.split(' ')[1];
              this.onLine = null;
              const lines = [...slots.entries()].sort((a, b) => a[0] - b[0]).map(([, v]) => v);
              // Engine found no scored line (e.g. ultra-short search): at least report bestmove.
              if (lines.length === 0 && bestmove && bestmove !== '(none)') {
                lines.push({ move: bestmove, score: { cp: 0 }, depth: 0, pv: [bestmove] });
              }
              resolve({ lines: dedupe(lines), bestmove: bestmove ?? '(none)' });
            }
          };
          this.send(`setoption name MultiPV value ${Math.max(1, opts.multipv)}`);
          this.send(`position fen ${fen}`);
          let go = 'go';
          if (opts.depth) go += ` depth ${opts.depth}`;
          if (opts.nodes) go += ` nodes ${opts.nodes}`;
          if (opts.movetime) go += ` movetime ${opts.movetime}`;
          if (opts.searchmoves?.length) go += ` searchmoves ${opts.searchmoves.join(' ')}`;
          this.send(go);
        }),
    );
  }
}

function dedupe(lines: EngineLine[]): EngineLine[] {
  const seen = new Set<string>();
  return lines.filter((l) => (seen.has(l.move) ? false : (seen.add(l.move), true)));
}
