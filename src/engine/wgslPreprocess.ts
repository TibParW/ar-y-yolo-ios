import type { InputResolution } from '../types/benchmark';
import { computeLetterbox } from './postprocess';

const WGSL_EXTERNAL_TEXTURE = /* wgsl */ `
struct Params {
  dstSize: u32,
  srcW: f32,
  srcH: f32,
  scale: f32,
  padX: f32,
  padY: f32,
  padVal: f32,
  taps: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var extTex: texture_external;
@group(0) @binding(3) var<storage, read_write> outBuf: array<f32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.dstSize || gid.y >= params.dstSize) {
    return;
  }

  let nTaps = max(1u, params.taps);
  let fTaps = f32(nTaps);
  var acc = vec3<f32>(0.0, 0.0, 0.0);

  for (var iy: u32 = 0u; iy < nTaps; iy = iy + 1u) {
    let oy = (f32(iy) + 0.5) / fTaps;
    let fy = (f32(gid.y) + oy - params.padY) / params.scale;
    let v = fy / params.srcH;

    for (var ix: u32 = 0u; ix < nTaps; ix = ix + 1u) {
      let ox = (f32(ix) + 0.5) / fTaps;
      let fx = (f32(gid.x) + ox - params.padX) / params.scale;
      let u = fx / params.srcW;

      let inBounds = (u >= 0.0 && u < 1.0 && v >= 0.0 && v < 1.0);
      let uv = clamp(vec2<f32>(u, v), vec2<f32>(0.0), vec2<f32>(1.0));
      let color = textureSampleBaseClampToEdge(extTex, samp, uv);
      if (inBounds) {
        acc = acc + color.rgb;
      } else {
        acc = acc + vec3<f32>(params.padVal);
      }
    }
  }

  let rgb = acc / (fTaps * fTaps);
  let plane = params.dstSize * params.dstSize;
  let idx = gid.y * params.dstSize + gid.x;
  outBuf[idx] = rgb.r;
  outBuf[plane + idx] = rgb.g;
  outBuf[2u * plane + idx] = rgb.b;
}
`;

const WGSL_TEXTURE_2D = /* wgsl */ `
struct Params {
  dstSize: u32,
  srcW: f32,
  srcH: f32,
  scale: f32,
  padX: f32,
  padY: f32,
  padVal: f32,
  taps: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var tex2d: texture_2d<f32>;
@group(0) @binding(3) var<storage, read_write> outBuf: array<f32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.dstSize || gid.y >= params.dstSize) {
    return;
  }

  let nTaps = max(1u, params.taps);
  let fTaps = f32(nTaps);
  var acc = vec3<f32>(0.0, 0.0, 0.0);

  for (var iy: u32 = 0u; iy < nTaps; iy = iy + 1u) {
    let oy = (f32(iy) + 0.5) / fTaps;
    let fy = (f32(gid.y) + oy - params.padY) / params.scale;
    let v = fy / params.srcH;

    for (var ix: u32 = 0u; ix < nTaps; ix = ix + 1u) {
      let ox = (f32(ix) + 0.5) / fTaps;
      let fx = (f32(gid.x) + ox - params.padX) / params.scale;
      let u = fx / params.srcW;

      let inBounds = (u >= 0.0 && u < 1.0 && v >= 0.0 && v < 1.0);
      let uv = clamp(vec2<f32>(u, v), vec2<f32>(0.0), vec2<f32>(1.0));
      let color = textureSampleLevel(tex2d, samp, uv, 0.0);
      if (inBounds) {
        acc = acc + color.rgb;
      } else {
        acc = acc + vec3<f32>(params.padVal);
      }
    }
  }

  let rgb = acc / (fTaps * fTaps);
  let plane = params.dstSize * params.dstSize;
  let idx = gid.y * params.dstSize + gid.x;
  outBuf[idx] = rgb.r;
  outBuf[plane + idx] = rgb.g;
  outBuf[2u * plane + idx] = rgb.b;
}
`;

export type WgslPreprocessPath = 'external-texture' | 'copy-texture';

const PAD_VALUE = 114 / 255;

// WebGPU spec bitmask constants (avoids requiring @webgpu/types global namespaces)
const BUFFER_USAGE_MAP_READ = 0x0001;
const BUFFER_USAGE_COPY_SRC = 0x0004;
const BUFFER_USAGE_COPY_DST = 0x0008;
const BUFFER_USAGE_UNIFORM = 0x0040;
const BUFFER_USAGE_STORAGE = 0x0080;
const MAP_MODE_READ = 0x0001;
const SHADER_STAGE_COMPUTE = 0x0004;
const TEXTURE_USAGE_COPY_DST = 0x0002;
const TEXTURE_USAGE_TEXTURE_BINDING = 0x0004;
const TEXTURE_USAGE_RENDER_ATTACHMENT = 0x0010;

/**
 * WebGPU compute shader preprocessor writing aspect-preserving letterboxed RGB
 * CHW float32 data directly into a pre-allocated GPUBuffer on the shared GPUDevice.
 */
export class WgslPreprocessor {
  private readonly device: GPUDevice;
  private readonly inputSize: InputResolution;
  private readonly outputBuffer: GPUBuffer;
  private readonly uniformBuffer: GPUBuffer;
  private readonly uniformScratch = new ArrayBuffer(32);
  private readonly uniformU32 = new Uint32Array(this.uniformScratch);
  private readonly uniformF32 = new Float32Array(this.uniformScratch);
  private readonly sampler: GPUSampler;

  private readonly extLayout: GPUBindGroupLayout;
  private readonly extPipeline: GPUComputePipeline;
  private readonly tex2dLayout: GPUBindGroupLayout;
  private readonly tex2dPipeline: GPUComputePipeline;

  private fallbackTex: GPUTexture | null = null;
  private fallbackTexW = 0;
  private fallbackTexH = 0;
  private fallbackBindGroup: GPUBindGroup | null = null;
  private forceCopyTexture = false;
  private destroyed = false;
  private lastPath: WgslPreprocessPath = 'copy-texture';

  constructor(device: GPUDevice, inputSize: InputResolution) {
    this.device = device;
    this.inputSize = inputSize;

    this.outputBuffer = device.createBuffer({
      label: `ary-chw-input-${inputSize}`,
      size: 3 * inputSize * inputSize * 4,
      usage: BUFFER_USAGE_STORAGE | BUFFER_USAGE_COPY_SRC | BUFFER_USAGE_COPY_DST,
    });

    this.uniformBuffer = device.createBuffer({
      label: 'ary-letterbox-uniforms',
      size: 32,
      usage: BUFFER_USAGE_UNIFORM | BUFFER_USAGE_COPY_DST,
    });

    this.sampler = device.createSampler({
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
    });

    this.extLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: SHADER_STAGE_COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: SHADER_STAGE_COMPUTE, sampler: { type: 'filtering' } },
        { binding: 2, visibility: SHADER_STAGE_COMPUTE, externalTexture: {} },
        { binding: 3, visibility: SHADER_STAGE_COMPUTE, buffer: { type: 'storage' } },
      ],
    });

    this.extPipeline = device.createComputePipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [this.extLayout] }),
      compute: {
        module: device.createShaderModule({ code: WGSL_EXTERNAL_TEXTURE }),
        entryPoint: 'main',
      },
    });

    this.tex2dLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: SHADER_STAGE_COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: SHADER_STAGE_COMPUTE, sampler: { type: 'filtering' } },
        { binding: 2, visibility: SHADER_STAGE_COMPUTE, texture: { sampleType: 'float' } },
        { binding: 3, visibility: SHADER_STAGE_COMPUTE, buffer: { type: 'storage' } },
      ],
    });

    this.tex2dPipeline = device.createComputePipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [this.tex2dLayout] }),
      compute: {
        module: device.createShaderModule({ code: WGSL_TEXTURE_2D }),
        entryPoint: 'main',
      },
    });
  }

  getOutputBuffer(): GPUBuffer {
    return this.outputBuffer;
  }

  getLastPath(): WgslPreprocessPath {
    return this.lastPath;
  }

  setForceCopyTexture(force: boolean): void {
    this.forceCopyTexture = force;
  }

  /**
   * Uploads a CPU-preprocessed CHW Float32Array directly into the pre-allocated GPUBuffer
   * (Stage 3 fallback when GPU texture sampling is unreliable).
   */
  uploadCpuTensor(chwData: Float32Array): void {
    if (this.destroyed) {
      throw new Error('WgslPreprocessor has been destroyed.');
    }
    this.device.queue.writeBuffer(
      this.outputBuffer,
      0,
      chwData.buffer,
      chwData.byteOffset,
      chwData.byteLength
    );
  }

  /**
   * Reads back the full GPU CHW output buffer once for validation against a CPU reference.
   */
  async readFullOutputBuffer(): Promise<Float32Array> {
    if (this.destroyed) {
      throw new Error('WgslPreprocessor has been destroyed.');
    }

    const totalBytes = 3 * this.inputSize * this.inputSize * 4;
    const staging = this.device.createBuffer({
      label: 'ary-wgsl-full-readback',
      size: totalBytes,
      usage: BUFFER_USAGE_MAP_READ | BUFFER_USAGE_COPY_DST,
    });

    try {
      const encoder = this.device.createCommandEncoder();
      encoder.copyBufferToBuffer(this.outputBuffer, 0, staging, 0, totalBytes);
      this.device.queue.submit([encoder.finish()]);

      await staging.mapAsync(MAP_MODE_READ);
      const mapped = new Float32Array(staging.getMappedRange());
      return new Float32Array(mapped);
    } finally {
      try {
        staging.unmap();
      } catch {
        // Ignore if mapAsync failed before mapping completed.
      }
      staging.destroy();
    }
  }

  /**
   * Copies a 16 KB slice (4096 floats) from the middle of the R plane into a temporary
   * staging buffer to verify the WGSL compute pass produced non-constant image data.
   */
  async inspectOutputSample(): Promise<{ min: number; max: number; nonZeroCount: number }> {
    if (this.destroyed) {
      throw new Error('WgslPreprocessor has been destroyed.');
    }

    const planeBytes = this.inputSize * this.inputSize * 4;
    const sampleBytes = Math.min(16384, planeBytes);
    const rawOffset = Math.max(0, Math.floor((planeBytes - sampleBytes) / 2));
    const alignedOffset = rawOffset - (rawOffset % 4);
    const alignedBytes = Math.min(sampleBytes, planeBytes - alignedOffset) & ~3;

    const staging = this.device.createBuffer({
      label: 'ary-wgsl-inspect-staging',
      size: Math.max(4, alignedBytes),
      usage: BUFFER_USAGE_MAP_READ | BUFFER_USAGE_COPY_DST,
    });

    try {
      const encoder = this.device.createCommandEncoder();
      encoder.copyBufferToBuffer(this.outputBuffer, alignedOffset, staging, 0, alignedBytes);
      this.device.queue.submit([encoder.finish()]);

      await staging.mapAsync(MAP_MODE_READ);
      const view = new Float32Array(staging.getMappedRange());
      let min = Infinity;
      let max = -Infinity;
      let nonZeroCount = 0;

      for (let i = 0; i < view.length; i++) {
        const v = view[i];
        if (!Number.isFinite(v)) continue;
        if (v < min) min = v;
        if (v > max) max = v;
        if (v !== 0) nonZeroCount += 1;
      }

      return {
        min: min === Infinity ? 0 : min,
        max: max === -Infinity ? 0 : max,
        nonZeroCount,
      };
    } finally {
      try {
        staging.unmap();
      } catch {
        // Ignore if mapAsync threw before mapping completed.
      }
      staging.destroy();
    }
  }

  /**
   * Executes the WGSL compute letterbox pass on the shared GPUDevice, using
   * importExternalTexture for live video when supported and copyExternalImageToTexture
   * as fallback for canvases or devices without external-texture support.
   */
  preprocess(
    source: HTMLVideoElement | HTMLCanvasElement,
    srcW: number,
    srcH: number
  ): WgslPreprocessPath {
    if (this.destroyed) {
      throw new Error('WgslPreprocessor has been destroyed.');
    }

    const lb = computeLetterbox(srcW, srcH, this.inputSize);
    const taps = Math.max(1, Math.min(4, Math.ceil(1 / Math.max(lb.scale, 1e-4))));

    this.uniformU32[0] = this.inputSize;
    this.uniformF32[1] = srcW;
    this.uniformF32[2] = srcH;
    this.uniformF32[3] = lb.scale;
    this.uniformF32[4] = lb.padX;
    this.uniformF32[5] = lb.padY;
    this.uniformF32[6] = PAD_VALUE;
    this.uniformU32[7] = taps;
    this.device.queue.writeBuffer(this.uniformBuffer, 0, this.uniformScratch);

    const workgroups = Math.ceil(this.inputSize / 8);

    // Primary zero-copy path for HTMLVideoElement when importExternalTexture is available.
    if (
      !this.forceCopyTexture &&
      typeof HTMLVideoElement !== 'undefined' &&
      source instanceof HTMLVideoElement &&
      typeof this.device.importExternalTexture === 'function'
    ) {
      try {
        const extTexture = this.device.importExternalTexture({ source });
        const bindGroup = this.device.createBindGroup({
          layout: this.extLayout,
          entries: [
            { binding: 0, resource: { buffer: this.uniformBuffer } },
            { binding: 1, resource: this.sampler },
            { binding: 2, resource: extTexture },
            { binding: 3, resource: { buffer: this.outputBuffer } },
          ],
        });

        const encoder = this.device.createCommandEncoder();
        const pass = encoder.beginComputePass();
        pass.setPipeline(this.extPipeline);
        pass.setBindGroup(0, bindGroup);
        pass.dispatchWorkgroups(workgroups, workgroups, 1);
        pass.end();
        this.device.queue.submit([encoder.finish()]);

        this.lastPath = 'external-texture';
        return this.lastPath;
      } catch {
        // Fall through to copyExternalImageToTexture fallback below.
      }
    }

    this.ensureFallbackTexture(srcW, srcH);
    if (!this.fallbackTex || !this.fallbackBindGroup) {
      throw new Error('Failed to allocate fallback GPUTexture.');
    }

    this.device.queue.copyExternalImageToTexture(
      { source },
      { texture: this.fallbackTex },
      { width: srcW, height: srcH }
    );

    const encoder = this.device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(this.tex2dPipeline);
    pass.setBindGroup(0, this.fallbackBindGroup);
    pass.dispatchWorkgroups(workgroups, workgroups, 1);
    pass.end();
    this.device.queue.submit([encoder.finish()]);

    this.lastPath = 'copy-texture';
    return this.lastPath;
  }

  private ensureFallbackTexture(width: number, height: number): void {
    if (this.fallbackTex && this.fallbackTexW === width && this.fallbackTexH === height) {
      return;
    }

    this.fallbackTex?.destroy();
    this.fallbackTex = this.device.createTexture({
      label: 'ary-fallback-src-tex',
      size: { width, height },
      format: 'rgba8unorm',
      usage:
        TEXTURE_USAGE_TEXTURE_BINDING |
        TEXTURE_USAGE_COPY_DST |
        TEXTURE_USAGE_RENDER_ATTACHMENT,
    });
    this.fallbackTexW = width;
    this.fallbackTexH = height;

    this.fallbackBindGroup = this.device.createBindGroup({
      layout: this.tex2dLayout,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuffer } },
        { binding: 1, resource: this.sampler },
        { binding: 2, resource: this.fallbackTex.createView() },
        { binding: 3, resource: { buffer: this.outputBuffer } },
      ],
    });
  }

  destroy(): void {
    if (this.destroyed) return;
    this.destroyed = true;
    this.fallbackBindGroup = null;
    this.fallbackTex?.destroy();
    this.fallbackTex = null;
    this.uniformBuffer.destroy();
    this.outputBuffer.destroy();
  }
}
