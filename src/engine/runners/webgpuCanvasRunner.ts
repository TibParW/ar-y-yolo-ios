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
  getOrtWebGpuDevice,
  ort,
  runCanvasSessionFrame,
} from '../ortSetup';

/**
 * Mode 1: WebGPU Execution Provider paired with classic 2D <canvas> drawImage +
 * getImageData CPU preprocessing (baseline to measure CPU->GPU upload overhead).
 */
export class WebGpuCanvasRunner implements InferenceRunner {
  readonly mode: BackendMode = 'webgpu-canvas';
  readonly label = 'WebGPU (Canvas)';

  private session: ort.InferenceSession | null = null;
  private preprocessor: CanvasPreprocessor | null = null;
  private opts: RunnerInitOptions | null = null;
  private _activeEp = 'webgpu';

  get activeEp(): string {
    return this._activeEp;
  }

  async init(opts: RunnerInitOptions): Promise<void> {
    ensureOrtInitialized();
    this.opts = opts;
    this.preprocessor = new CanvasPreprocessor(opts.inputSize);
    this.session = await ort.InferenceSession.create(opts.modelBytes, {
      executionProviders: ['webgpu'],
    });
    try {
      await getOrtWebGpuDevice(opts.onLog);
    } catch {
      // Diagnostic device lookup is optional for Canvas path.
    }
    this._activeEp = 'webgpu (canvas)';
    opts.onLog('INFO', `WebGPU Canvas session ready for ${opts.modelName} (${opts.inputSize}px).`);
  }

  async runFrame(input: VideoFrameInput): Promise<FrameInferenceResult> {
    if (!this.session || !this.preprocessor || !this.opts) {
      throw new Error('WebGpuCanvasRunner is not initialized.');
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
