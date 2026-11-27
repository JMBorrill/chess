/** UCI move string, e.g. "e2e4", "e7e8q". */
export type Uci = string;

/** Score from the side-to-move's point of view. */
export interface EngineScore {
  cp?: number;
  mate?: number;
}

export interface EngineLine {
  move: Uci;
  score: EngineScore;
  depth: number;
  pv: Uci[];
}

export interface AnalyseOptions {
  multipv: number;
  movetime?: number;
  depth?: number;
  nodes?: number;
  /** restrict the search to these root moves */
  searchmoves?: Uci[];
}

/** Anything that can evaluate positions: browser worker or Node process. */
export interface EngineProvider {
  analyse(fen: string, opts: AnalyseOptions): Promise<EngineLine[]>;
  /** Reset internal state (new game). */
  newGame(): Promise<void>;
}

export interface PolicyPrediction {
  probs: Map<Uci, number>;
  /** "model" = personalised network, "heuristic" = built-in style prior */
  source: 'model' | 'heuristic';
}

/** Anything that predicts "what would Josh play here": ONNX net or fallback. */
export interface PolicyProvider {
  predict(fen: string, legal: Uci[]): Promise<PolicyPrediction>;
}

export type ModeId = 'classic' | 'josh2' | 'boss';
