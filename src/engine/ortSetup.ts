import * as ort from 'onnxruntime-web/all';
import type { Detection, FrameInferenceResult, InputResolution, LogLevel } from '../types/benchmark';
import {
  computeLetterbox,
  decodeSplitYoloOutput,
  decodeYoloOutput,
  type LetterboxInfo,
} from './postprocess';

let ortInitialized = false;
let sharedGpuHasF16 = false;
const monitoredGpuDevices = new WeakSet<GPUDevice>();
let latestGpuLog: ((level: LogLevel, msg: string) => void) | undefined;

/**
 * Ensures onnxruntime-web global WASM asset paths are configured once.
 */
export function ensureOrtInitialized(): void {
  if (ortInitialized) return;
  ort.env.wasm.wasmPaths = `${import.meta.env.BASE_URL}ort/`;
  ortInitialized = true;
}

export function getSharedGpuHasF16(): boolean {
  return sharedGpuHasF16;
}

/**
 * Retrieves the ORT-owned WebGPU GPUDevice AFTER `InferenceSession.create`
 * has initialized the WebGPU execution provider, ensuring zero-copy buffers
 * live on the exact same GPUDevice that ORT executes on.
 */
export async function getOrtWebGpuDevice(
  onLog?: (level: LogLevel, msg: string) => void
): Promise<GPUDevice> {
  ensureOrtInitialized();
  if (onLog) {
    latestGpuLog = onLog;
  }

  const device = await ort.env.webgpu.device;
  if (!device) {
    throw new Error(
      'ORT WebGPU GPUDevice is unavailable (ort.env.webgpu.device resolved empty).'
    );
  }

  sharedGpuHasF16 = device.features?.has('shader-f16') ?? false;

  if (!monitoredGpuDevices.has(device)) {
    monitoredGpuDevices.add(device);
    if ('onuncapturederror' in device) {
      device.onuncapturederror = (event) => {
        const msg = event.error?.message ?? String(event.error);
        latestGpuLog?.('ERROR', `WebGPU uncaptured error: ${msg}`);
      };
    }
    device.lost?.then((info) => {
      sharedGpuHasF16 = false;
      latestGpuLog?.('WARN', `WebGPU device lost (${info.reason}): ${info.message}`);
    });
  }

  onLog?.(
    'INFO',
    `ORT WebGPU device active (shader-f16: ${sharedGpuHasF16 ? 'enabled' : 'unavailable'}).`
  );

  return device;
}

/**
 * Reusable HTMLCanvasElement preprocessor producing NCHW RGB float32 [0..1]
 * with aspect-preserving letterboxing (padding 114/255).
 */
export class CanvasPreprocessor {
  private readonly inputSize: InputResolution;
  private readonly canvas: HTMLCanvasElement;
  private readonly ctx: CanvasRenderingContext2D;
  private readonly chwBuffer: Float32Array;

  constructor(inputSize: InputResolution) {
    this.inputSize = inputSize;
    this.canvas = document.createElement('canvas');
    this.canvas.width = inputSize;
    this.canvas.height = inputSize;

    const ctx = this.canvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) {
      throw new Error('2D canvas context unavailable for preprocessing.');
    }
    this.ctx = ctx;
    this.chwBuffer = new Float32Array(3 * inputSize * inputSize);
  }

  preprocess(
    source: HTMLVideoElement | HTMLCanvasElement,
    srcW: number,
    srcH: number
  ): Float32Array {
    const size = this.inputSize;
    const lb = computeLetterbox(srcW, srcH, size);
    const drawW = srcW * lb.scale;
    const drawH = srcH * lb.scale;

    this.ctx.fillStyle = '#727272';
    this.ctx.fillRect(0, 0, size, size);
    this.ctx.drawImage(source, lb.padX, lb.padY, drawW, drawH);

    const { data } = this.ctx.getImageData(0, 0, size, size);
    const plane = size * size;
    const out = this.chwBuffer;
    const inv255 = 1 / 255;

    for (let i = 0; i < plane; i++) {
      const p = i * 4;
      out[i] = data[p] * inv255;
      out[plane + i] = data[p + 1] * inv255;
      out[2 * plane + i] = data[p + 2] * inv255;
    }

    return out;
  }
}

function fp32ToFp16Bits(val: number): number {
  const floatView = new Float32Array(1);
  const intView = new Uint32Array(floatView.buffer);
  floatView[0] = val;
  const x = intView[0];
  const sign = (x >> 16) & 0x8000;
  let mantissa = x & 0x007fffff;
  let exp = ((x >> 23) & 0xff) - 127 + 15;

  if (exp <= 0) {
    if (exp < -10) return sign;
    mantissa = (mantissa | 0x00800000) >> (1 - exp);
    return sign | ((mantissa + 0x00001000) >> 13);
  }
  if (exp >= 31) {
    return sign | 0x7c00;
  }
  return sign | (exp << 10) | ((mantissa + 0x00001000) >> 13);
}

function fp16BitsToFp32(h: number): number {
  const sign = (h & 0x8000) << 16;
  const exp = (h & 0x7c00) >> 10;
  const frac = h & 0x03ff;

  let bits: number;
  if (exp === 0) {
    if (frac === 0) {
      bits = sign;
    } else {
      let e = -1;
      let f = frac;
      do {
        e += 1;
        f <<= 1;
      } while ((f & 0x0400) === 0);
      bits = sign | ((127 - 15 - e) << 23) | ((f & 0x03ff) << 13);
    }
  } else if (exp === 31) {
    bits = sign | 0x7f800000 | (frac << 13);
  } else {
    bits = sign | ((exp - 15 + 127) << 23) | (frac << 13);
  }

  const buf = new ArrayBuffer(4);
  new Uint32Array(buf)[0] = bits >>> 0;
  return new Float32Array(buf)[0];
}

export function fp32ToFp16Array(src: Float32Array): Uint16Array {
  const out = new Uint16Array(src.length);
  for (let i = 0; i < src.length; i++) {
    out[i] = fp32ToFp16Bits(src[i]);
  }
  return out;
}

export function fp16ToFp32Array(src: Uint16Array): Float32Array {
  const out = new Float32Array(src.length);
  for (let i = 0; i < src.length; i++) {
    out[i] = fp16BitsToFp32(src[i]);
  }
  return out;
}

export function createInputTensorForSession(
  session: ort.InferenceSession,
  chwFloat32: Float32Array,
  inputSize: InputResolution
): ort.Tensor {
  const meta = session.inputMetadata?.[0];
  const dims = [1, 3, inputSize, inputSize] as const;
  if (meta?.isTensor && meta.type === 'float16') {
    return new ort.Tensor('float16', fp32ToFp16Array(chwFloat32), dims);
  }
  return new ort.Tensor('float32', chwFloat32, dims);
}

export async function extractOutputFloat32(tensor: ort.Tensor): Promise<Float32Array> {
  const raw = await tensor.getData();
  if (raw instanceof Float32Array) {
    return raw;
  }
  if (tensor.type === 'float16' && raw instanceof Uint16Array) {
    return fp16ToFp32Array(raw);
  }
  return Float32Array.from(raw as ArrayLike<number>);
}

export async function decodeOutputsToDetections(
  outputs: ort.InferenceSession.OnnxValueMapType,
  outputNames: readonly string[],
  letterbox: LetterboxInfo,
  confThreshold: number,
  iouThreshold: number
): Promise<Detection[]> {
  const entries = Object.entries(outputs);
  if (entries.length === 0) {
    throw new Error('Model produced no output tensor.');
  }

  // Detect split-head outputs (e.g. Hugging Face yolo26n-ONNX: `logits` [1,300,80] + `pred_boxes` [1,300,4])
  if (entries.length >= 2) {
    let logitsTensor: ort.Tensor | undefined = outputs['logits'];
    let boxesTensor: ort.Tensor | undefined = outputs['pred_boxes'];

    if (!logitsTensor || !boxesTensor) {
      const tensors = entries.map(([, t]) => t);
      boxesTensor = tensors.find((t) => t.dims[t.dims.length - 1] === 4);
      logitsTensor = tensors.find((t) => t !== boxesTensor && (t.dims[t.dims.length - 1] ?? 0) > 4);
    }

    if (logitsTensor && boxesTensor) {
      const [logitsData, boxesData] = await Promise.all([
        extractOutputFloat32(logitsTensor),
        extractOutputFloat32(boxesTensor),
      ]);
      return decodeSplitYoloOutput(
        logitsData,
        logitsTensor.dims,
        boxesData,
        boxesTensor.dims,
        letterbox,
        confThreshold,
        iouThreshold
      );
    }
  }

  const primaryName = outputNames[0] ?? 'output0';
  const primaryTensor = outputs[primaryName] ?? entries[0][1];
  const outData = await extractOutputFloat32(primaryTensor);
  return decodeYoloOutput(
    outData,
    primaryTensor.dims,
    letterbox,
    confThreshold,
    iouThreshold
  );
}

export async function runCanvasSessionFrame(
  session: ort.InferenceSession,
  preprocessor: CanvasPreprocessor,
  source: HTMLVideoElement | HTMLCanvasElement,
  srcW: number,
  srcH: number,
  inputSize: InputResolution,
  confThreshold: number,
  iouThreshold: number
): Promise<FrameInferenceResult> {
  const t0 = performance.now();
  const chw = preprocessor.preprocess(source, srcW, srcH);
  const inputTensor = createInputTensorForSession(session, chw, inputSize);
  const t1 = performance.now();

  const inputName = session.inputNames[0] ?? 'images';
  let outputs: ort.InferenceSession.OnnxValueMapType | undefined;

  try {
    outputs = await session.run({ [inputName]: inputTensor });
    const t2 = performance.now();
    const letterbox = computeLetterbox(srcW, srcH, inputSize);
    const detections: Detection[] = await decodeOutputsToDetections(
      outputs,
      session.outputNames,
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

export { ort };
