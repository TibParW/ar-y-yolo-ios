import type { Detection } from '../types/benchmark';

export interface OutputTensorSnapshot {
  name: string;
  dims: readonly number[];
  data: Float32Array;
}

export function sigmoid(x: number): number {
  if (x >= 0) {
    const z = Math.exp(-x);
    return 1 / (1 + z);
  }
  const z = Math.exp(x);
  return z / (1 + z);
}

/**
 * Computes mean absolute difference between two equal-length float buffers.
 * Returns Infinity if buffers are empty or mismatched in length.
 */
export function computeMeanAbsDiff(a: Float32Array, b: Float32Array): number {
  if (a.length === 0 || a.length !== b.length) {
    return Infinity;
  }
  let sum = 0;
  let validCount = 0;
  for (let i = 0; i < a.length; i++) {
    const va = a[i];
    const vb = b[i];
    if (!Number.isFinite(va) || !Number.isFinite(vb)) {
      return Infinity;
    }
    sum += Math.abs(va - vb);
    validCount += 1;
  }
  return validCount > 0 ? sum / validCount : Infinity;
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

/**
 * Computes per-query max class probability mean absolute difference between GPU
 * and CPU outputs (applying sigmoid to raw `logits` or comparing probabilities directly).
 */
export function computeOutputProbMeanAbsDiff(
  gpuOutputs: readonly OutputTensorSnapshot[],
  cpuOutputs: readonly OutputTensorSnapshot[]
): number {
  if (gpuOutputs.length === 0 || cpuOutputs.length === 0) {
    return Infinity;
  }

  const cpuLogits =
    cpuOutputs.find((o) => o.name === 'logits') ??
    cpuOutputs.find((o) => (o.dims[o.dims.length - 1] ?? 0) > 6) ??
    cpuOutputs[0];
  const gpuLogits =
    gpuOutputs.find((o) => o.name === cpuLogits.name) ?? gpuOutputs[0];

  if (!gpuLogits || !cpuLogits || gpuLogits.data.length !== cpuLogits.data.length) {
    return Infinity;
  }

  const dims = cpuLogits.dims;
  if (dims.length < 2) {
    return computeMeanAbsDiff(gpuLogits.data, cpuLogits.data);
  }

  const d1 = dims.length === 2 ? dims[0] : dims[1];
  const d2 = dims.length === 2 ? dims[1] : dims[2];
  if (!d1 || !d2 || d1 <= 0 || d2 <= 0) {
    return Infinity;
  }

  const isExplicitSplitLogits = cpuLogits.name === 'logits';

  // Case 1: End-to-end [1, N, 6] -> compare confidence score column (index 4)
  if (!isExplicitSplitLogits && d2 === 6) {
    const count = Math.min(d1, Math.floor(cpuLogits.data.length / 6));
    let sum = 0;
    for (let i = 0; i < count; i++) {
      const sg = gpuLogits.data[i * 6 + 4];
      const sc = cpuLogits.data[i * 6 + 4];
      if (!Number.isFinite(sg) || !Number.isFinite(sc)) return Infinity;
      sum += Math.abs(sg - sc);
    }
    return count > 0 ? sum / count : Infinity;
  }

  // Case 2: Transposed [1, 4+C, N]
  if (
    !isExplicitSplitLogits &&
    d1 >= 5 &&
    (d2 < 5 || (d1 === 84 && d2 !== 84) || (d1 <= 128 && d2 > d1 && d2 !== 84))
  ) {
    const anchors = Math.min(d2, Math.floor(cpuLogits.data.length / d1));
    const numClasses = d1 - 4;
    let sum = 0;
    for (let i = 0; i < anchors; i++) {
      let maxG = -Infinity;
      let maxC = -Infinity;
      for (let c = 0; c < numClasses; c++) {
        const idx = (4 + c) * anchors + i;
        if (gpuLogits.data[idx] > maxG) maxG = gpuLogits.data[idx];
        if (cpuLogits.data[idx] > maxC) maxC = cpuLogits.data[idx];
      }
      if (!Number.isFinite(maxG) || !Number.isFinite(maxC)) return Infinity;
      sum += Math.abs(maxG - maxC);
    }
    return anchors > 0 ? sum / anchors : Infinity;
  }

  // Case 3: Split-head logits [1, N, C] (raw logits -> sigmoid of per-query max)
  const queries = Math.min(d1, Math.floor(cpuLogits.data.length / d2));
  let hasRawLogits = false;
  const probeCount = Math.min(cpuLogits.data.length, 256);
  for (let i = 0; i < probeCount; i++) {
    const v = cpuLogits.data[i];
    if (v < 0 || v > 1.0001) {
      hasRawLogits = true;
      break;
    }
  }

  let sum = 0;
  for (let q = 0; q < queries; q++) {
    const base = q * d2;
    let maxG = -Infinity;
    let maxC = -Infinity;
    for (let c = 0; c < d2; c++) {
      const vg = gpuLogits.data[base + c];
      const vc = cpuLogits.data[base + c];
      if (vg > maxG) maxG = vg;
      if (vc > maxC) maxC = vc;
    }
    if (!Number.isFinite(maxG) || !Number.isFinite(maxC)) return Infinity;
    const pg = hasRawLogits ? sigmoid(maxG) : maxG;
    const pc = hasRawLogits ? sigmoid(maxC) : maxC;
    sum += Math.abs(pg - pc);
  }
  return queries > 0 ? sum / queries : Infinity;
}

/**
 * Verifies that if the CPU reference produces a confident detection (>= minRefScore),
 * the GPU run contains at least one detection of the same class with IoU >= minIou.
 */
export function detectionsMatchReference(
  gpuDetections: readonly Detection[],
  cpuDetections: readonly Detection[],
  minRefScore = 0.5,
  minIou = 0.3
): boolean {
  let topRef: Detection | null = null;
  for (let i = 0; i < cpuDetections.length; i++) {
    const det = cpuDetections[i];
    if (det.score >= minRefScore && (!topRef || det.score > topRef.score)) {
      topRef = det;
    }
  }

  if (!topRef) {
    return true;
  }

  for (let i = 0; i < gpuDetections.length; i++) {
    const det = gpuDetections[i];
    if (det.classId === topRef.classId && detectionIoU(det, topRef) >= minIou) {
      return true;
    }
  }
  return false;
}
