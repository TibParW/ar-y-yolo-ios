import { describe, expect, it } from 'vitest';
import type { Detection } from '../../types/benchmark';
import {
  computeMeanAbsDiff,
  computeOutputProbMeanAbsDiff,
  detectionsMatchReference,
} from '../zeroCopyCheck';

function makeDet(
  x1: number,
  y1: number,
  x2: number,
  y2: number,
  score: number,
  classId: number
): Detection {
  return { x1, y1, x2, y2, score, classId, label: `cls_${classId}` };
}

describe('zeroCopyCheck', () => {
  it('computes mean absolute difference and rejects empty/mismatched/NaN arrays', () => {
    const a = new Float32Array([0.1, 0.5, 0.9]);
    const b = new Float32Array([0.15, 0.5, 0.85]);
    expect(computeMeanAbsDiff(a, b)).toBeCloseTo(0.1 / 3, 5);

    expect(computeMeanAbsDiff(new Float32Array(0), new Float32Array(0))).toBe(Infinity);
    expect(computeMeanAbsDiff(a, new Float32Array([0.1, 0.5]))).toBe(Infinity);
    expect(computeMeanAbsDiff(new Float32Array([NaN]), new Float32Array([0.5]))).toBe(Infinity);
  });

  it('computes per-query max class probability MAD on split-head logits', () => {
    // 2 queries x 3 classes; raw logits (>1 / <0)
    const cpu = new Float32Array([
      2.0, -1.0, 0.0,   // max = 2.0 -> sigmoid(2) ~ 0.8808
      -3.0, -4.0, -2.0, // max = -2.0 -> sigmoid(-2) ~ 0.1192
    ]);
    const gpuGood = new Float32Array([
      2.05, -1.0, 0.0,
      -3.0, -4.0, -1.95,
    ]);
    const gpuZeroed = new Float32Array(6); // sigmoid(0) = 0.5 for every query

    const goodDiff = computeOutputProbMeanAbsDiff(
      [{ name: 'logits', dims: [1, 2, 3], data: gpuGood }],
      [{ name: 'logits', dims: [1, 2, 3], data: cpu }]
    );
    const badDiff = computeOutputProbMeanAbsDiff(
      [{ name: 'logits', dims: [1, 2, 3], data: gpuZeroed }],
      [{ name: 'logits', dims: [1, 2, 3], data: cpu }]
    );

    expect(goodDiff).toBeLessThan(0.02);
    expect(badDiff).toBeGreaterThan(0.35);
  });

  it('requires same-class IoU >= 0.3 match when reference has detection >= 0.5', () => {
    const cpuDets = [makeDet(0.2, 0.2, 0.6, 0.8, 0.91, 5)];
    const gpuMatch = [makeDet(0.22, 0.22, 0.58, 0.78, 0.89, 5)];
    const gpuWrongClass = [makeDet(0.2, 0.2, 0.6, 0.8, 0.9, 0)];
    const gpuEmpty: Detection[] = [];

    expect(detectionsMatchReference(gpuMatch, cpuDets, 0.5, 0.3)).toBe(true);
    expect(detectionsMatchReference(gpuWrongClass, cpuDets, 0.5, 0.3)).toBe(false);
    expect(detectionsMatchReference(gpuEmpty, cpuDets, 0.5, 0.3)).toBe(false);

    // No confident reference detection >= 0.5 -> does not reject empty GPU detections
    expect(detectionsMatchReference(gpuEmpty, [makeDet(0.2, 0.2, 0.5, 0.5, 0.38, 0)], 0.5, 0.3)).toBe(
      true
    );
  });
});
