import type { BackendMode, InferenceRunner } from '../types/benchmark';
import { EdgeWsRunner } from './runners/edgeWsRunner';
import { WasmRunner } from './runners/wasmRunner';
import { WebGlRunner } from './runners/webglRunner';
import { WebGpuCanvasRunner } from './runners/webgpuCanvasRunner';
import { WebGpuZeroCopyRunner } from './runners/webgpuZeroCopyRunner';

export const BACKEND_MODE_META: Record<
  BackendMode,
  { id: BackendMode; shortLabel: string; label: string; description: string }
> = {
  'webgpu-canvas': {
    id: 'webgpu-canvas',
    shortLabel: '1 WebGPU',
    label: 'WebGPU (Canvas)',
    description: 'WebGPU EP with 2D <canvas> getImageData CPU preprocessing.',
  },
  'webgpu-zerocopy': {
    id: 'webgpu-zerocopy',
    shortLabel: '2 Zero-Copy',
    label: 'WebGPU (Zero-Copy)',
    description: 'Shared GPUDevice + WGSL compute letterbox directly into ORT GPUBuffer.',
  },
  webgl: {
    id: 'webgl',
    shortLabel: '3 WebGL2',
    label: 'WebGL2',
    description: 'WebGL2 EP fallback with 2D <canvas> preprocessing.',
  },
  wasm: {
    id: 'wasm',
    shortLabel: '4 WASM',
    label: 'WASM (SIMD)',
    description: 'CPU WebAssembly SIMD (+ threads when cross-origin isolated).',
  },
  'edge-ws': {
    id: 'edge-ws',
    shortLabel: '5 Edge WS',
    label: 'Edge WebSocket',
    description: 'JPEG-over-WebSocket offload to local GPU/ANE edge inference server.',
  },
};

export function createRunner(mode: BackendMode): InferenceRunner {
  switch (mode) {
    case 'webgpu-canvas':
      return new WebGpuCanvasRunner();
    case 'webgpu-zerocopy':
      return new WebGpuZeroCopyRunner();
    case 'webgl':
      return new WebGlRunner();
    case 'wasm':
      return new WasmRunner();
    case 'edge-ws':
      return new EdgeWsRunner();
  }
}
