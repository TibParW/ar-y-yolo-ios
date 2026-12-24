import type {
  BackendMode,
  FrameInferenceResult,
  InferenceRunner,
  RunnerInitOptions,
  VideoFrameInput,
} from '../../types/benchmark';
import {
  CanvasPreprocessor,
  ensureOrtInitialized,
  ort,
  runCanvasSessionFrame,
} from '../ortSetup';

/**
 * Mode 3: WebGL2 Execution Provider fallback for older iOS / browsers without WebGPU.
 * Surfaces explicit diagnostic messages when models contain operators unsupported by WebGL EP.
 */
export class WebGlRunner implements InferenceRunner {
  readonly mode: BackendMode = 'webgl';
  readonly label = 'WebGL2';

  private session: ort.InferenceSession | null = null;
  private preprocessor: CanvasPreprocessor | null = null;
  private opts: RunnerInitOptions | null = null;
  private _activeEp = 'webgl';

  get activeEp(): string {
    return this._activeEp;
  }

  async init(opts: RunnerInitOptions): Promise<void> {
    ensureOrtInitialized();
    this.opts = opts;
    this.preprocessor = new CanvasPreprocessor(opts.inputSize);

    try {
      this.session = await ort.InferenceSession.create(opts.modelBytes, {
        executionProviders: ['webgl'],
      });
      this._activeEp = 'webgl2';
      opts.onLog('INFO', `WebGL2 session ready for ${opts.modelName} (${opts.inputSize}px).`);
    } catch (err) {
      const detail = err instanceof Error ? err.message : String(err);
      const msg = `WebGL EP failed to load "${opts.modelName}". Many modern YOLO ops (e.g. TopK/Scatter/Split variants) are unsupported in ORT WebGL EP — switch to WebGPU or WASM. Detail: ${detail}`;
      opts.onLog('ERROR', msg);
      throw new Error(msg);
    }
  }

  async runFrame(input: VideoFrameInput): Promise<FrameInferenceResult> {
    if (!this.session || !this.preprocessor || !this.opts) {
      throw new Error('WebGlRunner is not initialized.');
    }

    try {
      return await runCanvasSessionFrame(
        this.session,
        this.preprocessor,
        input.source,
        input.width,
        input.height,
        this.opts.inputSize,
        this.opts.confThreshold,
        this.opts.iouThreshold
      );
    } catch (err) {
      const detail = err instanceof Error ? err.message : String(err);
      const msg = `WebGL EP inference error on "${this.opts.modelName}": ${detail}`;
      this.opts.onLog('ERROR', msg);
      throw new Error(msg);
    }
  }

  async dispose(): Promise<void> {
    const s = this.session;
    this.session = null;
    this.preprocessor = null;
    this.opts = null;
    if (s) {
      await s.release();
    }
  }
}
