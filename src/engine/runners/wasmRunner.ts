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
 * Mode 4: CPU WASM Execution Provider with SIMD and cross-origin-isolated multithreading.
 */
export class WasmRunner implements InferenceRunner {
  readonly mode: BackendMode = 'wasm';
  readonly label = 'WASM (SIMD)';

  private session: ort.InferenceSession | null = null;
  private preprocessor: CanvasPreprocessor | null = null;
  private opts: RunnerInitOptions | null = null;
  private _activeEp = 'wasm';

  get activeEp(): string {
    return this._activeEp;
  }

  async init(opts: RunnerInitOptions): Promise<void> {
    ensureOrtInitialized();
    this.opts = opts;

    const isolated = typeof self !== 'undefined' && Boolean(self.crossOriginIsolated);
    const numThreads = isolated
      ? Math.min(4, (typeof navigator !== 'undefined' && navigator.hardwareConcurrency) || 4)
      : 1;

    ort.env.wasm.simd = true;
    ort.env.wasm.numThreads = numThreads;

    this.preprocessor = new CanvasPreprocessor(opts.inputSize);
    this.session = await ort.InferenceSession.create(opts.modelBytes, {
      executionProviders: ['wasm'],
    });

    this._activeEp = `wasm (simd, ${numThreads}t)`;
    opts.onLog(
      'INFO',
      `WASM session ready for ${opts.modelName} (${opts.inputSize}px, threads=${numThreads}, isolated=${isolated}).`
    );
  }

  async runFrame(input: VideoFrameInput): Promise<FrameInferenceResult> {
    if (!this.session || !this.preprocessor || !this.opts) {
      throw new Error('WasmRunner is not initialized.');
    }

    return runCanvasSessionFrame(
      this.session,
      this.preprocessor,
      input.source,
      input.width,
      input.height,
      this.opts.inputSize,
      this.opts.confThreshold,
      this.opts.iouThreshold
    );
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
