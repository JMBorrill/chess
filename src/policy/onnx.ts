import { encodeFen, INPUT_SIZE, legalMoveProbs, PLANES } from '../core/encoding';
import type { PolicyPrediction, PolicyProvider, Uci } from '../core/types';

/** Minimal slice of the onnxruntime API shared by onnxruntime-web and -node. */
export interface OrtLike {
  Tensor: new (type: 'float32', data: Float32Array, dims: number[]) => unknown;
}
export interface SessionLike {
  inputNames: readonly string[];
  outputNames: readonly string[];
  run(feeds: Record<string, unknown>): Promise<Record<string, { data: unknown }>>;
}

/**
 * Personal policy network ("what would Josh play?"). Input/output layout is
 * defined in src/core/encoding.ts and produced by training/export_onnx.py.
 */
export class OnnxPolicy implements PolicyProvider {
  private buf = new Float32Array(INPUT_SIZE);

  constructor(
    private ort: OrtLike,
    private session: SessionLike,
  ) {}

  async logits(fen: string): Promise<Float32Array> {
    encodeFen(fen, this.buf);
    const input = new this.ort.Tensor('float32', this.buf, [1, PLANES, 8, 8]);
    const out = await this.session.run({ [this.session.inputNames[0]]: input });
    return out[this.session.outputNames[0]].data as Float32Array;
  }

  async predict(fen: string, legal: Uci[]): Promise<PolicyPrediction> {
    const logits = await this.logits(fen);
    return { probs: legalMoveProbs(logits, legal, fen.split(' ')[1] === 'w'), source: 'model' };
  }
}
