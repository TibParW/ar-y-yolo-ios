import { describe, expect, it } from 'vitest';
import * as ort from 'onnxruntime-web';
import { generateSyntheticYoloOnnx } from '../syntheticOnnx';

function containsAscii(bytes: Uint8Array, text: string): boolean {
  const target = new TextEncoder().encode(text);
  outer: for (let i = 0; i <= bytes.length - target.length; i++) {
    for (let j = 0; j < target.length; j++) {
      if (bytes[i + j] !== target[j]) continue outer;
    }
    return true;
  }
  return false;
}

function encodeVarint(value: number): number[] {
  const out: number[] = [];
  let v = value >>> 0;
  while (v >= 0x80) {
    out.push((v & 0x7f) | 0x80);
    v >>>= 7;
  }
  out.push(v);
  return out;
}

function bytesEqual(a: Uint8Array, b: Uint8Array): boolean {
  if (a.byteLength !== b.byteLength) return false;
  for (let i = 0; i < a.byteLength; i++) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}

function containsSequence(bytes: Uint8Array, seq: readonly number[]): boolean {
  outer: for (let i = 0; i <= bytes.length - seq.length; i++) {
    for (let j = 0; j < seq.length; j++) {
      if (bytes[i + j] !== seq[j]) continue outer;
    }
    return true;
  }
  return false;
}

describe('generateSyntheticYoloOnnx', () => {
  it('writes valid ONNX protobuf header, metadata, and operator names', () => {
    const bytes = generateSyntheticYoloOnnx(480, 'light');

    // Field 1 (ir_version = 8): tag 0x08, val 0x08; Field 2 (producer_name): tag 0x12
    expect(bytes[0]).toBe(0x08);
    expect(bytes[1]).toBe(0x08);
    expect(bytes[2]).toBe(0x12);

    expect(containsAscii(bytes, 'ar-y-yolo-lab')).toBe(true);
    expect(containsAscii(bytes, 'images')).toBe(true);
    expect(containsAscii(bytes, 'output0')).toBe(true);
    expect(containsAscii(bytes, 'Conv')).toBe(true);
    expect(containsAscii(bytes, 'Relu')).toBe(true);
    expect(containsAscii(bytes, 'MaxPool')).toBe(true);
    expect(containsAscii(bytes, 'GlobalAveragePool')).toBe(true);
    expect(containsAscii(bytes, 'Reshape')).toBe(true);
  });

  it('produces larger weights/graph for heavy than light across resolutions', () => {
    const light320 = generateSyntheticYoloOnnx(320, 'light');
    const light480 = generateSyntheticYoloOnnx(480, 'light');
    const light640 = generateSyntheticYoloOnnx(640, 'light');
    const heavy320 = generateSyntheticYoloOnnx(320, 'heavy');
    const heavy480 = generateSyntheticYoloOnnx(480, 'heavy');
    const heavy640 = generateSyntheticYoloOnnx(640, 'heavy');

    expect(heavy320.byteLength).toBeGreaterThan(light320.byteLength);
    expect(heavy480.byteLength).toBeGreaterThan(light480.byteLength);
    expect(heavy640.byteLength).toBeGreaterThan(light640.byteLength);

    // Distinct encoded input dimensions for 320 / 480 / 640
    expect(containsSequence(light320, [0x08, ...encodeVarint(320)])).toBe(true);
    expect(containsSequence(light480, [0x08, ...encodeVarint(480)])).toBe(true);
    expect(containsSequence(light640, [0x08, ...encodeVarint(640)])).toBe(true);
    expect(bytesEqual(light320, light640)).toBe(false);
  });

  it('loads and executes in ONNX Runtime returning [1, 300, 6]', async () => {
    const bytes = generateSyntheticYoloOnnx(320, 'light');
    const session = await ort.InferenceSession.create(bytes, {
      executionProviders: ['wasm'],
    });

    try {
      expect(session.inputNames).toEqual(['images']);
      expect(session.outputNames).toEqual(['output0']);

      const inputData = new Float32Array(1 * 3 * 320 * 320);
      inputData.fill(0.5);
      const inputTensor = new ort.Tensor('float32', inputData, [1, 3, 320, 320]);
      const outputs = await session.run({ images: inputTensor });
      const output = outputs.output0;

      expect(output.dims).toEqual([1, 300, 6]);
      const data = await output.getData();
      expect(data.length).toBe(1800);

      inputTensor.dispose();
      output.dispose();
    } finally {
      await session.release();
    }
  });
});
