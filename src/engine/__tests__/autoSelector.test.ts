import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { Detection, DeviceCapabilities } from '../../types/benchmark';
import {
  buildDeviceFingerprint,
  clearCachedProfile,
  crossCheckCandidates,
  getFallbackChain,
  loadCachedProfile,
  median,
  pickBestCandidate,
  PROFILE_TTL_MS,
  saveCachedProfile,
  SUBOPTIMAL_TTL_MS,
  type AutoTuneReport,
} from '../autoSelector';

function makeCaps(overrides: Partial<DeviceCapabilities> = {}): DeviceCapabilities {
  return {
    hasWebGPU: true,
    hasShaderF16: true,
    adapterVendor: 'apple',
    adapterArchitecture: 'apple-gpu',
    hasWebGL2: true,
    hasWasmSimd: true,
    hasWasmThreads: true,
    crossOriginIsolated: true,
    hasRVFC: true,
    hasOffscreenCanvas: true,
    hasWebGPUWorker: true,
    hasWakeLock: true,
    hasOPFS: true,
    isIOS: true,
    iosVersion: '26.0',
    userAgent: 'Mozilla/5.0 (iPhone; CPU iPhone OS 26_0 like Mac OS X)',
    ...overrides,
  };
}

function makeBox(
  x1: number,
  y1: number,
  x2: number,
  y2: number,
  score = 0.85,
  classId = 0
): Detection {
  return { x1, y1, x2, y2, score, classId, label: 'person' };
}

function createMemoryStorage(): Storage {
  const store = new Map<string, string>();
  return {
    get length() {
      return store.size;
    },
    clear() {
      store.clear();
    },
    getItem(key: string) {
      return store.get(key) ?? null;
    },
    key(index: number) {
      return Array.from(store.keys())[index] ?? null;
    },
    removeItem(key: string) {
      store.delete(key);
    },
    setItem(key: string, value: string) {
      store.set(key, value);
    },
  };
}

describe('autoSelector', () => {
  beforeEach(() => {
    vi.stubGlobal('localStorage', createMemoryStorage());
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('returns WebGPU fallback chain when WebGPU is supported and WASM->WebGL chain otherwise', () => {
    const iphone16Pro = makeCaps({ hasWebGPU: true });
    const iphoneX = makeCaps({ hasWebGPU: false, hasShaderF16: false, iosVersion: '16.7' });

    expect(getFallbackChain(iphone16Pro)).toEqual(['webgpu-zerocopy', 'webgpu-canvas', 'wasm']);
    expect(getFallbackChain(iphoneX)).toEqual(['wasm', 'webgl']);
    expect(getFallbackChain(null)).toEqual(['wasm', 'webgl']);
  });

  it('computes median P50 resisting a single cold-start outlier', () => {
    expect(median([14.2, 180.5, 13.8])).toBeCloseTo(14.2, 5);
    expect(median([10, 20, 30, 40])).toBeCloseTo(25, 5);

    // pickBestCandidate prefers medianE2eMs over outlier-skewed avgE2eMs
    expect(
      pickBestCandidate([
        {
          mode: 'webgpu-zerocopy',
          ok: true,
          avgE2eMs: 70.0,
          medianE2eMs: 14.0,
          avgPreMs: 1.5,
          avgInferMs: 12.0,
        },
        {
          mode: 'webgpu-canvas',
          ok: true,
          avgE2eMs: 22.0,
          medianE2eMs: 22.0,
          avgPreMs: 8.0,
          avgInferMs: 13.0,
        },
      ])
    ).toBe('webgpu-zerocopy');
  });

  it('picks fastest valid candidate and rejects failed or <0.5ms no-op candidates', () => {
    expect(
      pickBestCandidate([
        { mode: 'webgpu-zerocopy', ok: true, avgE2eMs: 0.4, avgPreMs: 0.2, avgInferMs: 0.1 },
        { mode: 'webgpu-canvas', ok: false, avgE2eMs: 5.0, avgPreMs: 1.0, avgInferMs: 3.0, error: 'boom' },
        { mode: 'wasm', ok: true, avgE2eMs: 42.0, avgPreMs: 4.0, avgInferMs: 36.0 },
      ])
    ).toBe('wasm');

    expect(
      pickBestCandidate([
        { mode: 'webgpu-zerocopy', ok: true, avgE2eMs: 0.3, avgPreMs: 0.1, avgInferMs: 0.2 },
        { mode: 'wasm', ok: false, avgE2eMs: Infinity, avgPreMs: 0, avgInferMs: 0, error: 'fail' },
      ])
    ).toBeNull();
  });

  it('disqualifies a faster candidate returning 0 matching detections when reference detects an object', () => {
    const refBox = makeBox(0.2, 0.2, 0.6, 0.7, 0.9);
    const checked = crossCheckCandidates([
      {
        mode: 'webgpu-zerocopy',
        ok: true,
        avgE2eMs: 11.0,
        medianE2eMs: 11.0,
        avgPreMs: 1.0,
        avgInferMs: 9.5,
        detectionsCount: 0,
        topBoxes: [],
      },
      {
        mode: 'webgpu-canvas',
        ok: true,
        avgE2eMs: 18.0,
        medianE2eMs: 18.0,
        avgPreMs: 6.0,
        avgInferMs: 11.5,
        detectionsCount: 1,
        topBoxes: [refBox],
      },
      {
        mode: 'wasm',
        ok: true,
        avgE2eMs: 45.0,
        medianE2eMs: 45.0,
        avgPreMs: 5.0,
        avgInferMs: 39.0,
        detectionsCount: 1,
        topBoxes: [makeBox(0.21, 0.21, 0.59, 0.69, 0.88)],
      },
    ]);

    expect(checked[0].ok).toBe(false);
    expect(checked[0].error).toMatch(/Output mismatch/i);
    expect(checked[1].ok).toBe(true);
    expect(checked[2].ok).toBe(true);
    expect(pickBestCandidate(checked)).toBe('webgpu-canvas');
  });

  it('applies asymmetric TTL (30m suboptimal vs 7d optimal) and fingerprint invalidation', () => {
    const caps = makeCaps({ hasWebGPU: true });
    const t0 = 1_700_000_000_000;

    // Suboptimal WASM fallback on a WebGPU device expires after 30 minutes
    const suboptimalReport: AutoTuneReport = {
      winner: 'wasm',
      recommendedPrecision: 'int8',
      candidates: [
        { mode: 'wasm', ok: true, avgE2eMs: 44.0, medianE2eMs: 44.0, avgPreMs: 4.0, avgInferMs: 38.0 },
      ],
      fingerprint: buildDeviceFingerprint(caps),
      timestamp: t0,
      ttlMs: SUBOPTIMAL_TTL_MS,
    };

    saveCachedProfile(suboptimalReport);
    expect(loadCachedProfile(caps, t0 + 29 * 60 * 1000)).toEqual(suboptimalReport);
    expect(loadCachedProfile(caps, t0 + 31 * 60 * 1000)).toBeNull();

    // Optimal WebGPU winner stays valid for 7 days
    const optimalReport: AutoTuneReport = {
      winner: 'webgpu-zerocopy',
      recommendedPrecision: 'fp16',
      candidates: [
        { mode: 'webgpu-zerocopy', ok: true, avgE2eMs: 14.2, medianE2eMs: 14.2, avgPreMs: 1.4, avgInferMs: 12.0 },
      ],
      fingerprint: buildDeviceFingerprint(caps),
      timestamp: t0,
      ttlMs: PROFILE_TTL_MS,
    };

    saveCachedProfile(optimalReport);
    expect(loadCachedProfile(caps, t0 + 6 * 24 * 60 * 60 * 1000)).toEqual(optimalReport);
    expect(loadCachedProfile(caps, t0 + 7 * 24 * 60 * 60 * 1000 + 1)).toBeNull();

    // Fingerprint mismatch invalidation
    expect(loadCachedProfile(makeCaps({ iosVersion: '26.1' }), t0 + 1000)).toBeNull();
    expect(loadCachedProfile(makeCaps({ hasShaderF16: false }), t0 + 1000)).toBeNull();

    clearCachedProfile();
    expect(loadCachedProfile(caps, t0 + 1000)).toBeNull();
  });
});
