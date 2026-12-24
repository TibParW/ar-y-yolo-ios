import type {
  BackendMode,
  Detection,
  FrameInferenceResult,
  InferenceRunner,
  RunnerInitOptions,
  VideoFrameInput,
} from '../../types/benchmark';
import { computeLetterbox } from '../postprocess';
import {
  CanvasPreprocessor,
  createInputTensorForSession,
  decodeOutputsToDetections,
  ensureOrtInitialized,
  extractOutputFloat32,
  getOrtWebGpuDevice,
  getSharedGpuHasF16,
  ort,
  runCanvasSessionFrame,
} from '../ortSetup';
import { WgslPreprocessor } from '../wgslPreprocess';
import {
  computeMeanAbsDiff,
  computeOutputProbMeanAbsDiff,
  detectionsMatchReference,
  type OutputTensorSnapshot,
} from '../zeroCopyCheck';

type ZeroCopyStage =
  | 'external-texture'
  | 'copy-texture'
  | 'cpu-upload'
  | 'cpu-tensor';

const MAX_VALIDATION_ATTEMPTS = 30;
const PIXEL_DIFF_THRESHOLD = 0.08;
const PROB_DIFF_THRESHOLD = 0.1;

function nextDemotedStage(stage: ZeroCopyStage): ZeroCopyStage {
  switch (stage) {
    case 'external-texture':
      return 'copy-texture';
    case 'copy-texture':
      return 'cpu-upload';
    case 'cpu-upload':
      return 'cpu-tensor';
    case 'cpu-tensor':
      return 'cpu-tensor';
  }
}

function formatActiveEp(stage: ZeroCopyStage, hasF16: boolean): string {
  const f16Suffix = hasF16 ? ' +f16' : '';
  const stageTag = stage === 'cpu-tensor' ? 'cpu-tensor fallback' : stage;
  return `webgpu zero-copy [${stageTag}]${f16Suffix}`;
}

function isSourceReady(source: HTMLVideoElement | HTMLCanvasElement): boolean {
  if (typeof HTMLVideoElement !== 'undefined' && source instanceof HTMLVideoElement) {
    return source.readyState >= 2 && source.videoWidth > 0 && source.videoHeight > 0;
  }
  return source.width > 0 && source.height > 0;
}

/**
 * Mode 2: Self-validating and self-healing WebGPU Zero-Copy pipeline.
 * Probes stages in order:
 *   1. external-texture (WGSL importExternalTexture, video only)
 *   2. copy-texture (WGSL copyExternalImageToTexture)
 *   3. cpu-upload (CanvasPreprocessor -> queue.writeBuffer -> Tensor.fromGpuBuffer)
 *   4. cpu-tensor fallback (plain Float32Array CPU tensor, identical to Mode 1)
 */
export class WebGpuZeroCopyRunner implements InferenceRunner {
  readonly mode: BackendMode = 'webgpu-zerocopy';
  readonly label = 'WebGPU (Zero-Copy)';

  private session: ort.InferenceSession | null = null;
  private device: GPUDevice | null = null;
  private preprocessor: WgslPreprocessor | null = null;
  private canvasPreprocessor: CanvasPreprocessor | null = null;
  private opts: RunnerInitOptions | null = null;

  private stage: ZeroCopyStage = 'external-texture';
  private validated = false;
  private validationAttempts = 0;
  private _activeEp = 'webgpu zero-copy [external-texture]';

  get activeEp(): string {
    return this._activeEp;
  }

  async init(opts: RunnerInitOptions): Promise<void> {
    ensureOrtInitialized();
    this.opts = opts;
    this.stage = 'external-texture';
    this.validated = false;
    this.validationAttempts = 0;

    if (opts.graphCapture) {
      opts.onLog(
        'INFO',
        'Graph capture requires GPU-bound outputs; running standard WebGPU zero-copy IO input binding.'
      );
    }

    // Create the ORT WebGPU session FIRST so ORT initializes its internal GPUDevice,
    // then bind WgslPreprocessor to that exact ORT-owned GPUDevice.
    this.session = await ort.InferenceSession.create(opts.modelBytes, {
      executionProviders: ['webgpu'],
      freeDimensionOverrides: { batch_size: 1 },
      enableGraphCapture: false,
    });

    const device = await getOrtWebGpuDevice(opts.onLog);
    this.device = device;
    this.preprocessor = new WgslPreprocessor(device, opts.inputSize);
    this.canvasPreprocessor = new CanvasPreprocessor(opts.inputSize);

    const inputMeta = this.session.inputMetadata?.[0];
    if (inputMeta?.isTensor && inputMeta.type !== 'float32') {
      opts.onLog(
        'WARN',
        `Model input dtype is ${inputMeta.type}; zero-copy WGSL buffer feeds float32.`
      );
    }

    this.updateActiveEp();
    opts.onLog(
      'INFO',
      `WebGPU Zero-Copy session ready for ${opts.modelName} (${opts.inputSize}px, ${this._activeEp}).`
    );
  }

  async runFrame(input: VideoFrameInput): Promise<FrameInferenceResult> {
    if (!this.session || !this.preprocessor || !this.canvasPreprocessor || !this.device || !this.opts) {
      throw new Error('WebGpuZeroCopyRunner is not initialized.');
    }

    if (!this.validated) {
      return this.runValidationAndFrame(input);
    }

    if (this.stage === 'cpu-tensor') {
      return runCanvasSessionFrame(
        this.session,
        this.canvasPreprocessor,
        input.source,
        input.width,
        input.height,
        this.opts.inputSize,
        this.opts.confThreshold,
        this.opts.iouThreshold
      );
    }

    const { inputSize, confThreshold, iouThreshold } = this.opts;
    const t0 = performance.now();

    if (this.stage === 'cpu-upload') {
      const chw = this.canvasPreprocessor.preprocess(input.source, input.width, input.height);
      this.preprocessor.uploadCpuTensor(chw);
    } else {
      const isVideo =
        typeof HTMLVideoElement !== 'undefined' && input.source instanceof HTMLVideoElement;
      if (this.stage === 'external-texture' && !isVideo) {
        this.transitionStage('copy-texture', 'INFO', 'Non-video source detected; using copy-texture.');
      }
      this.preprocessor.setForceCopyTexture(this.stage === 'copy-texture');
      const usedPath = this.preprocessor.preprocess(input.source, input.width, input.height);
      if (this.stage === 'external-texture' && usedPath === 'copy-texture') {
        this.transitionStage(
          'copy-texture',
          'WARN',
          'importExternalTexture threw during steady-state; switched to copy-texture.'
        );
      }
    }

    const inputTensor = ort.Tensor.fromGpuBuffer(this.preprocessor.getOutputBuffer(), {
      dataType: 'float32',
      dims: [1, 3, inputSize, inputSize],
    });
    const t1 = performance.now();

    const inputName = this.session.inputNames[0] ?? 'images';
    let outputs: ort.InferenceSession.OnnxValueMapType | undefined;

    try {
      outputs = await this.session.run({ [inputName]: inputTensor });
      const t2 = performance.now();
      const letterbox = computeLetterbox(input.width, input.height, inputSize);
      const detections = await decodeOutputsToDetections(
        outputs,
        this.session.outputNames,
        letterbox,
        confThreshold,
        iouThreshold
      );
      const t3 = performance.now();

      return {
        detections,
        preMs: t1 - t0,
        inferMs: t2 - t1,
        postMs: t3 - t2,
      };
    } finally {
      inputTensor.dispose();
      if (outputs) {
        for (const tensor of Object.values(outputs)) {
          tensor.dispose();
        }
      }
    }
  }

  private async runValidationAndFrame(input: VideoFrameInput): Promise<FrameInferenceResult> {
    const session = this.session!;
    const preprocessor = this.preprocessor!;
    const canvasPreprocessor = this.canvasPreprocessor!;
    const opts = this.opts!;

    if (!isSourceReady(input.source)) {
      this.validationAttempts += 1;
      if (this.validationAttempts >= MAX_VALIDATION_ATTEMPTS) {
        this.validated = true;
        opts.onLog(
          'WARN',
          `Zero-Copy validation timed out after ${MAX_VALIDATION_ATTEMPTS} unready frames; keeping ${this.stage}.`
        );
      }
      return { detections: [], preMs: 0, inferMs: 0, postMs: 0 };
    }

    this.validationAttempts += 1;
    if (this.validationAttempts >= MAX_VALIDATION_ATTEMPTS) {
      this.validated = true;
      opts.onLog(
        'WARN',
        `Zero-Copy validation limit (${MAX_VALIDATION_ATTEMPTS}) reached; keeping ${this.stage}.`
      );
      return this.runFrame(input);
    }

    const t0 = performance.now();
    const isVideo =
      typeof HTMLVideoElement !== 'undefined' && input.source instanceof HTMLVideoElement;
    if (this.stage === 'external-texture' && !isVideo) {
      this.transitionStage(
        'copy-texture',
        'INFO',
        'Canvas source uses copy-texture instead of external-texture.'
      );
    }

    const cpuRef = canvasPreprocessor.preprocess(input.source, input.width, input.height);
    const cpuRefCopy = new Float32Array(cpuRef);

    // Step 1: Pixel-level validation across GPU stages
    while (this.stage !== 'cpu-tensor') {
      const stageBefore = this.stage;
      let valErrMsg: string | null = null;

      try {
        const valErr = await this.runWithValidationScope(() => {
          if (stageBefore === 'cpu-upload') {
            preprocessor.uploadCpuTensor(cpuRefCopy);
          } else {
            preprocessor.setForceCopyTexture(stageBefore === 'copy-texture');
            const usedPath = preprocessor.preprocess(input.source, input.width, input.height);
            if (stageBefore === 'external-texture' && usedPath === 'copy-texture') {
              valErrMsg = 'importExternalTexture unavailable/threw';
            }
          }
        });
        if (valErr) {
          valErrMsg = valErr;
        }
      } catch (err) {
        valErrMsg = err instanceof Error ? err.message : String(err);
      }

      if (valErrMsg) {
        const next = nextDemotedStage(stageBefore);
        this.transitionStage(
          next,
          'WARN',
          `Zero-Copy PIXEL check failed [${stageBefore}]: ${valErrMsg}; demoting -> ${next}.`
        );
        continue;
      }

      const gpuPixels = await preprocessor.readFullOutputBuffer();
      const pixelDiff = computeMeanAbsDiff(gpuPixels, cpuRefCopy);

      if (!Number.isFinite(pixelDiff) || pixelDiff >= PIXEL_DIFF_THRESHOLD) {
        const next = nextDemotedStage(stageBefore);
        this.transitionStage(
          next,
          'WARN',
          `Zero-Copy PIXEL check failed [${stageBefore}]: meanAbsDiff=${pixelDiff.toFixed(4)} (>= ${PIXEL_DIFF_THRESHOLD}); demoting -> ${next}.`
        );
        continue;
      }

      opts.onLog(
        'INFO',
        `Zero-Copy PIXEL check passed [${stageBefore}]: meanAbsDiff=${pixelDiff.toFixed(4)} (< ${PIXEL_DIFF_THRESHOLD}).`
      );
      break;
    }

    if (this.stage === 'cpu-tensor') {
      this.validated = true;
      return runCanvasSessionFrame(
        session,
        canvasPreprocessor,
        input.source,
        input.width,
        input.height,
        opts.inputSize,
        opts.confThreshold,
        opts.iouThreshold
      );
    }

    // Step 2: Same-session Binding Check (GPU-buffer tensor vs CPU reference tensor)
    const t1 = performance.now();
    const gpuRun = await this.runSessionForCheck(
      ort.Tensor.fromGpuBuffer(preprocessor.getOutputBuffer(), {
        dataType: 'float32',
        dims: [1, 3, opts.inputSize, opts.inputSize],
      }),
      input.width,
      input.height,
      true
    );

    const cpuRun = await this.runSessionForCheck(
      createInputTensorForSession(session, cpuRefCopy, opts.inputSize),
      input.width,
      input.height,
      false
    );
    const t2 = performance.now();

    const probDiff = computeOutputProbMeanAbsDiff(gpuRun.snapshots, cpuRun.snapshots);
    const detMatch = detectionsMatchReference(gpuRun.detections, cpuRun.detections, 0.5, 0.3);

    if (
      gpuRun.valErr ||
      !Number.isFinite(probDiff) ||
      probDiff >= PROB_DIFF_THRESHOLD ||
      !detMatch
    ) {
      this.transitionStage(
        'cpu-tensor',
        'WARN',
        `Zero-Copy BINDING check failed [${this.stage}]: probDiff=${probDiff.toFixed(4)}, detMatch=${detMatch}${gpuRun.valErr ? `, gpuErr=${gpuRun.valErr}` : ''}; demoting directly -> cpu-tensor fallback.`
      );
      this.validated = true;
      return {
        detections: cpuRun.detections,
        preMs: t1 - t0,
        inferMs: cpuRun.inferMs,
        postMs: t2 - t1,
      };
    }

    opts.onLog(
      'INFO',
      `Zero-Copy BINDING check passed [${this.stage}]: probDiff=${probDiff.toFixed(4)} (< ${PROB_DIFF_THRESHOLD}), detMatch=${detMatch}, dets=${gpuRun.detections.length}.`
    );
    this.validated = true;

    return {
      detections: gpuRun.detections,
      preMs: t1 - t0,
      inferMs: gpuRun.inferMs,
      postMs: t2 - t1,
    };
  }

  private async runSessionForCheck(
    inputTensor: ort.Tensor,
    srcW: number,
    srcH: number,
    captureValidationScope: boolean
  ): Promise<{
    detections: Detection[];
    snapshots: OutputTensorSnapshot[];
    inferMs: number;
    valErr: string | null;
  }> {
    const session = this.session!;
    const device = this.device!;
    const opts = this.opts!;
    const inputName = session.inputNames[0] ?? 'images';
    const hasScope =
      captureValidationScope &&
      typeof device.pushErrorScope === 'function' &&
      typeof device.popErrorScope === 'function';

    let outputs: ort.InferenceSession.OnnxValueMapType | undefined;
    if (hasScope) {
      device.pushErrorScope('validation');
    }

    const tStart = performance.now();
    try {
      outputs = await session.run({ [inputName]: inputTensor });
      const inferMs = performance.now() - tStart;

      const snapshots: OutputTensorSnapshot[] = [];
      for (const [name, tensor] of Object.entries(outputs)) {
        const data = await extractOutputFloat32(tensor);
        snapshots.push({ name, dims: tensor.dims, data });
      }

      const letterbox = computeLetterbox(srcW, srcH, opts.inputSize);
      const detections = await decodeOutputsToDetections(
        outputs,
        session.outputNames,
        letterbox,
        opts.confThreshold,
        opts.iouThreshold
      );

      const err = hasScope ? await device.popErrorScope() : null;
      return {
        detections,
        snapshots,
        inferMs,
        valErr: err ? err.message || String(err) : null,
      };
    } catch (e) {
      if (hasScope) {
        await device.popErrorScope().catch(() => null);
      }
      throw e;
    } finally {
      inputTensor.dispose();
      if (outputs) {
        for (const tensor of Object.values(outputs)) {
          tensor.dispose();
        }
      }
    }
  }

  private async runWithValidationScope(fn: () => void): Promise<string | null> {
    const device = this.device!;
    const hasScope =
      typeof device.pushErrorScope === 'function' &&
      typeof device.popErrorScope === 'function';
    if (hasScope) {
      device.pushErrorScope('validation');
    }
    try {
      fn();
      const err = hasScope ? await device.popErrorScope() : null;
      return err ? err.message || String(err) : null;
    } catch (e) {
      if (hasScope) {
        await device.popErrorScope().catch(() => null);
      }
      throw e;
    }
  }

  private transitionStage(next: ZeroCopyStage, level: 'INFO' | 'WARN', reason: string): void {
    this.stage = next;
    this.updateActiveEp();
    this.opts?.onLog(level, `${reason} [activeEp=${this._activeEp}]`);
  }

  private updateActiveEp(): void {
    this._activeEp = formatActiveEp(this.stage, getSharedGpuHasF16());
  }

  async dispose(): Promise<void> {
    const s = this.session;
    const pre = this.preprocessor;
    this.session = null;
    this.device = null;
    this.preprocessor = null;
    this.canvasPreprocessor = null;
    this.opts = null;
    this.validated = false;
    this.validationAttempts = 0;
    pre?.destroy();
    if (s) {
      await s.release();
    }
  }
}
