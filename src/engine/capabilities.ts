import type { DeviceCapabilities } from '../types/benchmark';

// Minimal WASM module using v128 SIMD opcode (i32x4.splat) to probe fixed-width SIMD support.
const WASM_SIMD_PROBE = new Uint8Array([
  0, 97, 115, 109, 1, 0, 0, 0,
  1, 5, 1, 96, 0, 1, 123,
  3, 2, 1, 0,
  10, 10, 1, 8, 0, 65, 0, 253, 15, 253, 98, 11,
]);

function detectIOS(ua: string): { isIOS: boolean; iosVersion: string | null } {
  const isTouchMac =
    typeof navigator !== 'undefined' &&
    navigator.platform === 'MacIntel' &&
    (navigator.maxTouchPoints ?? 0) > 1;
  const isIOS = /iPad|iPhone|iPod/.test(ua) || isTouchMac;
  if (!isIOS) {
    return { isIOS: false, iosVersion: null };
  }

  const osMatch = ua.match(/OS (\d+[_.]\d+(?:[_.]\d+)?)/);
  if (osMatch?.[1]) {
    return { isIOS: true, iosVersion: osMatch[1].replace(/_/g, '.') };
  }

  const versionMatch = ua.match(/Version\/(\d+\.\d+(?:\.\d+)?)/);
  if (versionMatch?.[1]) {
    return { isIOS: true, iosVersion: versionMatch[1] };
  }

  return { isIOS: true, iosVersion: null };
}

function detectWebGL2(): boolean {
  if (typeof document === 'undefined') {
    return false;
  }
  try {
    const canvas = document.createElement('canvas');
    const gl = canvas.getContext('webgl2');
    if (!gl) {
      return false;
    }
    const loseExt = gl.getExtension('WEBGL_lose_context');
    loseExt?.loseContext();
    return true;
  } catch {
    return false;
  }
}

function detectOffscreenWebGPU(): boolean {
  if (typeof OffscreenCanvas === 'undefined') {
    return false;
  }
  try {
    const offscreen = new OffscreenCanvas(1, 1);
    const ctx = offscreen.getContext('webgpu');
    return ctx !== null;
  } catch {
    return false;
  }
}

/**
 * Probes browser and device capabilities relevant to WebGPU, WebGL2,
 * WASM SIMD/Threads, OPFS caching, Wake Lock, and iOS/Safari constraints.
 */
export async function detectCapabilities(): Promise<DeviceCapabilities> {
  const userAgent = typeof navigator !== 'undefined' ? navigator.userAgent : '';
  const { isIOS, iosVersion } = detectIOS(userAgent);

  let hasWebGPU = false;
  let hasShaderF16 = false;
  let adapterVendor = '';
  let adapterArchitecture = '';

  if (typeof navigator !== 'undefined' && 'gpu' in navigator && navigator.gpu) {
    try {
      const adapter = await navigator.gpu.requestAdapter({
        powerPreference: 'high-performance',
      });
      if (adapter) {
        hasWebGPU = true;
        hasShaderF16 = adapter.features?.has('shader-f16') ?? false;
        const info = (adapter as GPUAdapter & { info?: GPUAdapterInfo }).info;
        if (info) {
          adapterVendor = info.vendor || '';
          adapterArchitecture = info.architecture || '';
        }
      }
    } catch {
      hasWebGPU = false;
    }
  }

  const hasWebGL2 = detectWebGL2();

  let hasWasmSimd = false;
  if (typeof WebAssembly !== 'undefined' && typeof WebAssembly.validate === 'function') {
    try {
      hasWasmSimd = WebAssembly.validate(WASM_SIMD_PROBE);
    } catch {
      hasWasmSimd = false;
    }
  }

  const crossOriginIsolated =
    typeof self !== 'undefined' ? Boolean(self.crossOriginIsolated) : false;
  const hasWasmThreads =
    crossOriginIsolated && typeof SharedArrayBuffer !== 'undefined';

  const hasRVFC =
    typeof HTMLVideoElement !== 'undefined' &&
    'requestVideoFrameCallback' in HTMLVideoElement.prototype;

  const hasOffscreenCanvas = typeof OffscreenCanvas !== 'undefined';
  const hasWebGPUWorker =
    hasWebGPU &&
    hasOffscreenCanvas &&
    typeof Worker !== 'undefined' &&
    detectOffscreenWebGPU();

  const hasWakeLock = typeof navigator !== 'undefined' && 'wakeLock' in navigator;
  const hasOPFS =
    typeof navigator !== 'undefined' &&
    'storage' in navigator &&
    typeof navigator.storage?.getDirectory === 'function';

  return {
    hasWebGPU,
    hasShaderF16,
    adapterVendor,
    adapterArchitecture,
    hasWebGL2,
    hasWasmSimd,
    hasWasmThreads,
    crossOriginIsolated,
    hasRVFC,
    hasOffscreenCanvas,
    hasWebGPUWorker,
    hasWakeLock,
    hasOPFS,
    isIOS,
    iosVersion,
    userAgent,
  };
}
