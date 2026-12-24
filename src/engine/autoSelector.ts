import type {
  BackendMode,
  Detection,
  DeviceCapabilities,
  FrameInferenceResult,
  InputResolution,
  LogLevel,
} from '../types/benchmark';
import { createRunner } from './runnerFactory';

export interface CandidateProbeResult {
  mode: BackendMode;
  ok: boolean;
  avgE2eMs: number;
  medianE2eMs?: number;
  avgPreMs: number;
  avgInferMs: number;
  detectionsCount?: number;
  error?: string;
}

export interface AutoTuneReport {
  winner: BackendMode;
  recommendedPrecision: 'fp16' | 'fp32' | 'int8';
  candidates: CandidateProbeResult[];
  fingerprint: string;
  timestamp: number;
  ttlMs?: number;
}

export const PROFILE_TTL_MS = 7 * 24 * 60 * 60 * 1000;
export const SUBOPTIMAL_TTL_MS = 30 * 60 * 1000;

const PROFILE_VERSION = 'v1';
const PROFILE_STORAGE_KEY = 'ar-y-autotune-v1';
const MIN_VALID_INFER_MS = 0.5;
const SLOW_WARMUP_THRESHOLD_MS = 1200;
const REFERENCE_CONF_MIN = 0.4;
const CROSS_CHECK_IOU_MIN = 0.2;

/**
 * Computes the median (P50) of a numeric array.
 */
export function median(values: number[]): number {
  const finite = values.filter((v) => Number.isFinite(v)).sort((a, b) => a - b);
  if (finite.length === 0) return values.length === 0 ? 0 : Infinity;
  const mid = Math.floor(finite.length / 2);
  if (finite.length % 2 === 1) {
    return finite[mid];
  }
  return (finite[mid - 1] + finite[mid]) / 2;
}

function detectionIoU(a: Detection, b: Detection): number {
  const ix1 = Math.max(a.x1, b.x1);
  const iy1 = Math.max(a.y1, b.y1);
  const ix2 = Math.min(a.x2, b.x2);
  const iy2 = Math.min(a.y2, b.y2);
  const iw = Math.max(0, ix2 - ix1);
  const ih = Math.max(0, iy2 - iy1);
  const inter = iw * ih;
  if (inter <= 0) return 0;
  const areaA = Math.max(0, a.x2 - a.x1) * Math.max(0, a.y2 - a.y1);
  const areaB = Math.max(0, b.x2 - b.x1) * Math.max(0, b.y2 - b.y1);
  const union = areaA + areaB - inter;
  return union > 0 ? inter / union : 0;
}

function stripTopBoxes(
  candidate: CandidateProbeResult & { topBoxes?: Detection[] }
): CandidateProbeResult {
  const { topBoxes: _ignored, ...rest } = candidate;
  return rest;
}

/**
 * Cross-checks candidate detections on a frozen frame against the first valid
 * reference backend (`webgpu-canvas` or `wasm`) to catch silent zero/corrupt GPU paths.
 */
export function crossCheckCandidates(
  candidates: Array<CandidateProbeResult & { topBoxes?: Detection[] }>
): CandidateProbeResult[] {
  const refOrder: BackendMode[] = ['webgpu-canvas', 'wasm'];
  let refCandidate: (CandidateProbeResult & { topBoxes?: Detection[] }) | undefined;

  for (let i = 0; i < refOrder.length; i++) {
    const found = candidates.find((c) => c.mode === refOrder[i] && c.ok);
    if (found) {
      refCandidate = found;
      break;
    }
  }

  if (!refCandidate) {
    return candidates.map(stripTopBoxes);
  }

  const confidentRefBoxes = (refCandidate.topBoxes ?? []).filter(
    (b) => b.score >= REFERENCE_CONF_MIN
  );
  if (confidentRefBoxes.length === 0) {
    return candidates.map(stripTopBoxes);
  }

  let refTopBox = confidentRefBoxes[0];
  for (let i = 1; i < confidentRefBoxes.length; i++) {
    if (confidentRefBoxes[i].score > refTopBox.score) {
      refTopBox = confidentRefBoxes[i];
    }
  }

  return candidates.map((candidate) => {
    const clean = stripTopBoxes(candidate);
    if (!candidate.ok || candidate.mode === refCandidate.mode) {
      return clean;
    }

    const boxes = candidate.topBoxes ?? [];
    const hasOverlap =
      boxes.length > 0 && boxes.some((box) => detectionIoU(box, refTopBox) >= CROSS_CHECK_IOU_MIN);

    if (!hasOverlap) {
      return {
        ...clean,
        ok: false,
        error: 'Output mismatch vs reference (0 matching detections)',
      };
    }

    return clean;
  });
}

/**
 * Builds a deterministic capability fingerprint so cached auto-tune winners
 * invalidate automatically across hardware, Safari/iOS updates, or COOP/COEP changes.
 */
export function buildDeviceFingerprint(caps: DeviceCapabilities): string {
  return [
    PROFILE_VERSION,
    caps.adapterVendor || 'unknown',
    caps.adapterArchitecture || 'unknown',
    caps.hasWebGPU ? 'gpu1' : 'gpu0',
    caps.hasShaderF16 ? 'f16_1' : 'f16_0',
    caps.crossOriginIsolated ? 'coi1' : 'coi0',
    caps.isIOS ? 'ios1' : 'ios0',
    caps.iosVersion ?? 'none',
  ].join('|');
}

/**
 * Returns the ordered candidate fallback chain for the current device capabilities.
 */
export function getFallbackChain(caps: DeviceCapabilities | null): BackendMode[] {
  if (caps?.hasWebGPU) {
    return ['webgpu-zerocopy', 'webgpu-canvas', 'wasm'];
  }
  return ['wasm', 'webgl'];
}

/**
 * Selects the fastest valid backend candidate (using P50 median latency when available)
 * while rejecting failed probes and suspicious <0.5ms silent GPU no-op results.
 */
export function pickBestCandidate(candidates: CandidateProbeResult[]): BackendMode | null {
  let best: CandidateProbeResult | null = null;
  let bestLatency = Infinity;

  for (let i = 0; i < candidates.length; i++) {
    const c = candidates[i];
    const latency = c.medianE2eMs ?? c.avgE2eMs;
    if (!c.ok || !Number.isFinite(latency) || c.avgInferMs < MIN_VALID_INFER_MS) {
      continue;
    }
    if (!best || latency < bestLatency) {
      best = c;
      bestLatency = latency;
    }
  }
  return best ? best.mode : null;
}

/**
 * Loads a cached auto-tune report if its device fingerprint matches and its TTL
 * (7 days for optimal, 30 minutes for suboptimal fallback) has not expired.
 */
export function loadCachedProfile(
  caps: DeviceCapabilities,
  nowMs: number = Date.now()
): AutoTuneReport | null {
  if (typeof localStorage === 'undefined') {
    return null;
  }

  try {
    const raw = localStorage.getItem(PROFILE_STORAGE_KEY);
    if (!raw) return null;

    const parsed = JSON.parse(raw) as Partial<AutoTuneReport> | null;
    if (
      !parsed ||
      typeof parsed.winner !== 'string' ||
      typeof parsed.fingerprint !== 'string' ||
      typeof parsed.timestamp !== 'number' ||
      !Number.isFinite(parsed.timestamp)
    ) {
      return null;
    }

    if (parsed.fingerprint !== buildDeviceFingerprint(caps)) {
      return null;
    }

    const ttlMs =
      typeof parsed.ttlMs === 'number' && Number.isFinite(parsed.ttlMs) && parsed.ttlMs > 0
        ? parsed.ttlMs
        : PROFILE_TTL_MS;

    if (nowMs - parsed.timestamp > ttlMs || parsed.timestamp > nowMs) {
      return null;
    }

    return parsed as AutoTuneReport;
  } catch {
    return null;
  }
}

/**
 * Persists an auto-tune report in localStorage (safe no-op if unavailable).
 */
export function saveCachedProfile(report: AutoTuneReport): void {
  if (typeof localStorage === 'undefined') {
    return;
  }
  try {
    localStorage.setItem(PROFILE_STORAGE_KEY, JSON.stringify(report));
  } catch {
    // Ignore quota or storage restriction errors.
  }
}

/**
 * Removes any cached auto-tune profile from localStorage.
 */
export function clearCachedProfile(): void {
  if (typeof localStorage === 'undefined') {
    return;
  }
  try {
    localStorage.removeItem(PROFILE_STORAGE_KEY);
  } catch {
    // Ignore storage restriction errors.
  }
}

function captureFrozenSource(
  source: HTMLVideoElement | HTMLCanvasElement,
  width: number,
  height: number
): HTMLVideoElement | HTMLCanvasElement {
  if (typeof document === 'undefined' || width <= 0 || height <= 0) {
    return source;
  }
  try {
    const canvas = document.createElement('canvas');
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext('2d');
    if (!ctx) return source;
    ctx.drawImage(source, 0, 0, width, height);
    return canvas;
  } catch {
    return source;
  }
}

/**
 * Sequentially benchmarks each backend in the device's fallback chain on a frozen
 * frame with 2 warmup frames + 3 timed frames (P50 median scoring), cross-checks
 * outputs against a reference backend, disposes every runner cleanly, and caches
 * the profile with asymmetric TTL (7d optimal, 30m suboptimal fallback).
 */
export async function runAutoTuneProbe(opts: {
  caps: DeviceCapabilities;
  modelBytes: Uint8Array;
  modelName: string;
  inputSize: InputResolution;
  confThreshold: number;
  iouThreshold: number;
  source: HTMLVideoElement | HTMLCanvasElement;
  width: number;
  height: number;
  onProgress?: (msg: string) => void;
  onLog: (level: LogLevel, msg: string) => void;
}): Promise<AutoTuneReport> {
  const chain = getFallbackChain(opts.caps);
  const frozenSource = captureFrozenSource(opts.source, opts.width, opts.height);
  const rawCandidates: Array<CandidateProbeResult & { topBoxes?: Detection[] }> = [];

  for (let i = 0; i < chain.length; i++) {
    const mode = chain[i];
    opts.onProgress?.(`Probing ${mode} (${i + 1}/${chain.length})...`);
    opts.onLog('INFO', `Auto-Tune probing candidate: ${mode}`);

    const runner = createRunner(mode);
    try {
      await runner.init({
        modelBytes: opts.modelBytes,
        modelName: opts.modelName,
        inputSize: opts.inputSize,
        confThreshold: opts.confThreshold,
        iouThreshold: opts.iouThreshold,
        graphCapture: false,
        edgeWsUrl: '',
        onLog: opts.onLog,
      });

      const warmup1 = await runner.runFrame({
        source: frozenSource,
        width: opts.width,
        height: opts.height,
        ptsMs: performance.now(),
      });
      const warmup1E2e = warmup1.preMs + warmup1.inferMs + warmup1.postMs;

      const samples: FrameInferenceResult[] = [];
      if (warmup1E2e > SLOW_WARMUP_THRESHOLD_MS) {
        samples.push(warmup1);
      } else {
        // 2nd warmup frame stabilizes shader/JIT caches before timed measurement.
        await runner.runFrame({
          source: frozenSource,
          width: opts.width,
          height: opts.height,
          ptsMs: performance.now(),
        });
        for (let f = 0; f < 3; f++) {
          const res = await runner.runFrame({
            source: frozenSource,
            width: opts.width,
            height: opts.height,
            ptsMs: performance.now(),
          });
          samples.push(res);
        }
      }

      let sumPre = 0;
      let sumInfer = 0;
      const e2eValues: number[] = [];
      for (let s = 0; s < samples.length; s++) {
        const sample = samples[s];
        sumPre += sample.preMs;
        sumInfer += sample.inferMs;
        e2eValues.push(sample.preMs + sample.inferMs + sample.postMs);
      }

      const avgPreMs = sumPre / samples.length;
      const avgInferMs = sumInfer / samples.length;
      const medianE2eMs = median(e2eValues);
      const lastSample = samples[samples.length - 1];

      if (avgInferMs < MIN_VALID_INFER_MS) {
        opts.onLog(
          'WARN',
          `Auto-Tune rejected ${mode}: suspicious ${avgInferMs.toFixed(2)}ms (<0.5ms no-op inference).`
        );
        rawCandidates.push({
          mode,
          ok: false,
          avgE2eMs: medianE2eMs,
          medianE2eMs,
          avgPreMs,
          avgInferMs,
          detectionsCount: lastSample.detections.length,
          topBoxes: lastSample.detections,
          error: 'Suspicious <0.5ms no-op inference',
        });
      } else {
        opts.onLog(
          'PERF',
          `Auto-Tune ${mode}: p50E2E=${medianE2eMs.toFixed(1)}ms (pre=${avgPreMs.toFixed(1)}ms, infer=${avgInferMs.toFixed(1)}ms, dets=${lastSample.detections.length})`
        );
        rawCandidates.push({
          mode,
          ok: true,
          avgE2eMs: medianE2eMs,
          medianE2eMs,
          avgPreMs,
          avgInferMs,
          detectionsCount: lastSample.detections.length,
          topBoxes: lastSample.detections,
        });
      }
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      opts.onLog('WARN', `Auto-Tune ${mode} failed: ${message}`);
      rawCandidates.push({
        mode,
        ok: false,
        avgE2eMs: Infinity,
        medianE2eMs: Infinity,
        avgPreMs: 0,
        avgInferMs: 0,
        detectionsCount: 0,
        error: message,
      });
    } finally {
      await runner.dispose().catch(() => {});
    }
  }

  const candidates = crossCheckCandidates(rawCandidates);
  for (let i = 0; i < candidates.length; i++) {
    if (rawCandidates[i].ok && !candidates[i].ok) {
      opts.onLog(
        'WARN',
        `Auto-Tune disqualified ${candidates[i].mode}: ${candidates[i].error ?? 'output mismatch'}`
      );
    }
  }

  const winner = pickBestCandidate(candidates) ?? 'wasm';
  const recommendedPrecision: AutoTuneReport['recommendedPrecision'] =
    winner.startsWith('webgpu') && opts.caps.hasShaderF16
      ? 'fp16'
      : winner === 'wasm'
        ? 'int8'
        : 'fp32';

  const ttlMs =
    opts.caps.hasWebGPU && !winner.startsWith('webgpu') ? SUBOPTIMAL_TTL_MS : PROFILE_TTL_MS;

  const report: AutoTuneReport = {
    winner,
    recommendedPrecision,
    candidates,
    fingerprint: buildDeviceFingerprint(opts.caps),
    timestamp: Date.now(),
    ttlMs,
  };

  saveCachedProfile(report);
  opts.onProgress?.(`Selected ${winner} (${recommendedPrecision.toUpperCase()})`);
  return report;
}
