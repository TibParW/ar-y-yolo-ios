/**
 * Shared TypeScript contracts for AR-y YOLO Lab inference runners,
 * telemetry collection, device capability detection, and HUD/bench state.
 */

export type BackendMode =
  | 'webgpu-canvas'
  | 'webgpu-zerocopy'
  | 'webgl'
  | 'wasm'
  | 'edge-ws';

export type InputResolution = 320 | 416 | 480 | 640;

export type VideoSourceKind = 'rear' | 'front' | 'synthetic' | 'sample';

export type ModelSourceKind =
  | 'synthetic-light'
  | 'synthetic-heavy'
  | 'uploaded'
  | 'url'
  | 'manifest';

export type PrecisionKind = 'fp32' | 'fp16' | 'int8' | 'synthetic';

export type LogLevel = 'INFO' | 'WARN' | 'ERROR' | 'PERF';

export interface DeviceCapabilities {
  hasWebGPU: boolean;
  hasShaderF16: boolean;
  adapterVendor: string;
  adapterArchitecture: string;
  hasWebGL2: boolean;
  hasWasmSimd: boolean;
  hasWasmThreads: boolean;
  crossOriginIsolated: boolean;
  hasRVFC: boolean;
  hasOffscreenCanvas: boolean;
  hasWebGPUWorker: boolean;
  hasWakeLock: boolean;
  hasOPFS: boolean;
  isIOS: boolean;
  iosVersion: string | null;
  userAgent: string;
}

/**
 * Normalized bounding box detection with coordinates in [0..1]
 * relative to the original video frame dimensions.
 */
export interface Detection {
  id?: number;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  score: number;
  classId: number;
  label: string;
}

export interface FrameMetrics {
  mode: BackendMode;
  timestamp: number;
  preMs: number;
  inferMs: number;
  postMs: number;
  e2eMs: number;
  rttMs?: number;
  aiFps: number;
  uiFps: number;
  detectionsCount: number;
}

export interface BenchmarkRunSummary {
  id: string;
  mode: BackendMode;
  modeLabel: string;
  modelName: string;
  precision: PrecisionKind;
  inputSize: InputResolution;
  durationSec: number;
  totalFrames: number;
  avgAiFps: number;
  avgUiFps: number;
  avgPreMs: number;
  avgInferMs: number;
  avgPostMs: number;
  avgE2eMs: number;
  p50E2eMs: number;
  p95E2eMs: number;
  thermalDriftPct: number | null;
  notes: string;
  isReference?: boolean;
  createdAt: number;
}

export interface LogEntry {
  id: string;
  time: number;
  level: LogLevel;
  source: string;
  message: string;
}

export interface ModelDescriptor {
  id: string;
  name: string;
  kind: ModelSourceKind;
  precision: PrecisionKind;
  inputSize: InputResolution;
  url?: string;
  bytes?: Uint8Array;
  isSynthetic: boolean;
}

export interface BenchSettings {
  inputSize: InputResolution;
  smoothOverlay: boolean;
  graphCapture: boolean;
  pacingFps: 0 | 10 | 15 | 20;
  confThreshold: number;
  iouThreshold: number;
  cameraSource: VideoSourceKind;
  edgeWsUrl: string;
  benchDurationSec: 15 | 60 | 180;
}

export interface RunnerInitOptions {
  modelBytes: Uint8Array;
  modelName: string;
  inputSize: InputResolution;
  confThreshold: number;
  iouThreshold: number;
  graphCapture: boolean;
  edgeWsUrl: string;
  onLog: (level: LogLevel, msg: string) => void;
}

export interface VideoFrameInput {
  source: HTMLVideoElement | HTMLCanvasElement;
  width: number;
  height: number;
  ptsMs: number;
}

export interface FrameInferenceResult {
  detections: Detection[];
  preMs: number;
  inferMs: number;
  postMs: number;
  rttMs?: number;
}

export interface InferenceRunner {
  readonly mode: BackendMode;
  readonly label: string;
  readonly activeEp: string;
  init(opts: RunnerInitOptions): Promise<void>;
  runFrame(input: VideoFrameInput): Promise<FrameInferenceResult>;
  dispose(): Promise<void>;
}
