import type { Detection } from '../types/benchmark';

export const COCO_CLASSES: string[] = [
  'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck',
  'boat', 'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench',
  'bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra',
  'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee',
  'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove',
  'skateboard', 'surfboard', 'tennis racket', 'bottle', 'wine glass', 'cup',
  'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange',
  'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
  'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse',
  'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink',
  'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier',
  'toothbrush',
];

export interface LetterboxInfo {
  scale: number;
  padX: number;
  padY: number;
  srcW: number;
  srcH: number;
  dstSize: number;
}

interface RawBox {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  score: number;
  classId: number;
}

const MAX_PRE_NMS_CANDIDATES = 300;
const MIN_BOX_EXTENT = 1e-6;

/**
 * Computes aspect-preserving letterbox scale and padding for fitting a
 * srcW x srcH source image into a square dstSize x dstSize tensor.
 */
export function computeLetterbox(srcW: number, srcH: number, dstSize: number): LetterboxInfo {
  if (srcW <= 0 || srcH <= 0 || dstSize <= 0) {
    return { scale: 1, padX: 0, padY: 0, srcW, srcH, dstSize };
  }
  const scale = Math.min(dstSize / srcW, dstSize / srcH);
  const resizedW = srcW * scale;
  const resizedH = srcH * scale;
  const padX = (dstSize - resizedW) / 2;
  const padY = (dstSize - resizedH) / 2;
  return { scale, padX, padY, srcW, srcH, dstSize };
}

function clamp01(value: number): number {
  if (value < 0) return 0;
  if (value > 1) return 1;
  return value;
}

function isValidScore(score: number, confThreshold: number): boolean {
  return Number.isFinite(score) && score > 0 && score <= 1.0001 && score >= confThreshold;
}

function labelForClass(classId: number): string {
  return COCO_CLASSES[classId] ?? `cls_${classId}`;
}

function boxIoU(a: RawBox, b: RawBox): number {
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

function runClassAwareNms(candidates: RawBox[], iouThreshold: number): RawBox[] {
  if (candidates.length === 0) return [];

  const sorted = candidates
    .slice()
    .sort((a, b) => b.score - a.score)
    .slice(0, MAX_PRE_NMS_CANDIDATES);

  const kept: RawBox[] = [];
  for (let i = 0; i < sorted.length; i++) {
    const candidate = sorted[i];
    let suppressed = false;
    for (let j = 0; j < kept.length; j++) {
      const existing = kept[j];
      if (existing.classId === candidate.classId && boxIoU(existing, candidate) > iouThreshold) {
        suppressed = true;
        break;
      }
    }
    if (!suppressed) {
      kept.push(candidate);
    }
  }
  return kept;
}

function unmapBoxes(boxes: RawBox[], letterbox: LetterboxInfo): Detection[] {
  const { scale, padX, padY, srcW, srcH, dstSize } = letterbox;
  if (scale <= 0 || srcW <= 0 || srcH <= 0) {
    return [];
  }

  let maxCoord = 0;
  for (let i = 0; i < boxes.length; i++) {
    const b = boxes[i];
    if (b.x2 > maxCoord) maxCoord = b.x2;
    if (b.y2 > maxCoord) maxCoord = b.y2;
  }
  const coordsAreNormalized = dstSize > 2 && maxCoord > 0 && maxCoord <= 1.5;
  const coordScale = coordsAreNormalized ? dstSize : 1;

  const invW = 1 / (scale * srcW);
  const invH = 1 / (scale * srcH);
  const detections: Detection[] = [];

  for (let i = 0; i < boxes.length; i++) {
    const b = boxes[i];
    const px1 = b.x1 * coordScale;
    const py1 = b.y1 * coordScale;
    const px2 = b.x2 * coordScale;
    const py2 = b.y2 * coordScale;

    const nx1 = clamp01((px1 - padX) * invW);
    const ny1 = clamp01((py1 - padY) * invH);
    const nx2 = clamp01((px2 - padX) * invW);
    const ny2 = clamp01((py2 - padY) * invH);

    if (nx2 - nx1 <= MIN_BOX_EXTENT || ny2 - ny1 <= MIN_BOX_EXTENT) {
      continue;
    }

    detections.push({
      x1: nx1,
      y1: ny1,
      x2: nx2,
      y2: ny2,
      score: Math.min(1, b.score),
      classId: b.classId,
      label: labelForClass(b.classId),
    });
  }

  return detections;
}

function decodeEndToEnd(
  data: Float32Array,
  count: number,
  confThreshold: number
): RawBox[] {
  const boxes: RawBox[] = [];
  for (let i = 0; i < count; i++) {
    const base = i * 6;
    const x1 = data[base];
    const y1 = data[base + 1];
    const x2 = data[base + 2];
    const y2 = data[base + 3];
    const score = data[base + 4];
    const rawCls = data[base + 5];

    if (
      !Number.isFinite(x1) ||
      !Number.isFinite(y1) ||
      !Number.isFinite(x2) ||
      !Number.isFinite(y2) ||
      !Number.isFinite(rawCls)
    ) {
      continue;
    }
    if (!isValidScore(score, confThreshold)) {
      continue;
    }
    if (x2 <= x1 || y2 <= y1) {
      continue;
    }

    const classId = Math.round(rawCls);
    if (classId < 0 || classId >= 1000) {
      continue;
    }

    boxes.push({ x1, y1, x2, y2, score, classId });
  }
  return boxes;
}

function decodeTransposed(
  data: Float32Array,
  features: number,
  anchors: number,
  confThreshold: number,
  iouThreshold: number
): RawBox[] {
  const numClasses = features - 4;
  if (numClasses <= 0) return [];

  const candidates: RawBox[] = [];
  for (let i = 0; i < anchors; i++) {
    const cx = data[i];
    const cy = data[anchors + i];
    const w = data[2 * anchors + i];
    const h = data[3 * anchors + i];

    if (
      !Number.isFinite(cx) ||
      !Number.isFinite(cy) ||
      !Number.isFinite(w) ||
      !Number.isFinite(h) ||
      w <= 0 ||
      h <= 0
    ) {
      continue;
    }

    let bestScore = -Infinity;
    let bestClass = -1;
    for (let c = 0; c < numClasses; c++) {
      const s = data[(4 + c) * anchors + i];
      if (Number.isFinite(s) && s > bestScore) {
        bestScore = s;
        bestClass = c;
      }
    }

    if (bestClass < 0 || !isValidScore(bestScore, confThreshold)) {
      continue;
    }

    candidates.push({
      x1: cx - w / 2,
      y1: cy - h / 2,
      x2: cx + w / 2,
      y2: cy + h / 2,
      score: bestScore,
      classId: bestClass,
    });
  }

  return runClassAwareNms(candidates, iouThreshold);
}

function decodeRowMajor(
  data: Float32Array,
  anchors: number,
  features: number,
  confThreshold: number,
  iouThreshold: number
): RawBox[] {
  const numClasses = features - 4;
  if (numClasses <= 0) return [];

  const candidates: RawBox[] = [];
  for (let i = 0; i < anchors; i++) {
    const base = i * features;
    const cx = data[base];
    const cy = data[base + 1];
    const w = data[base + 2];
    const h = data[base + 3];

    if (
      !Number.isFinite(cx) ||
      !Number.isFinite(cy) ||
      !Number.isFinite(w) ||
      !Number.isFinite(h) ||
      w <= 0 ||
      h <= 0
    ) {
      continue;
    }

    let bestScore = -Infinity;
    let bestClass = -1;
    for (let c = 0; c < numClasses; c++) {
      const s = data[base + 4 + c];
      if (Number.isFinite(s) && s > bestScore) {
        bestScore = s;
        bestClass = c;
      }
    }

    if (bestClass < 0 || !isValidScore(bestScore, confThreshold)) {
      continue;
    }

    candidates.push({
      x1: cx - w / 2,
      y1: cy - h / 2,
      x2: cx + w / 2,
      y2: cy + h / 2,
      score: bestScore,
      classId: bestClass,
    });
  }

  return runClassAwareNms(candidates, iouThreshold);
}

/**
 * Decodes YOLO output tensors across NMS-free [1, N, 6], transposed [1, 4+C, N],
 * and row-major [1, N, 4+C] layouts, applying Top-K + IoU NMS and letterbox unmapping
 * into normalized [0..1] Detection coordinates.
 */
export function decodeYoloOutput(
  data: Float32Array,
  dims: readonly number[],
  letterbox: LetterboxInfo,
  confThreshold: number,
  iouThreshold: number
): Detection[] {
  if (data.length === 0 || dims.length < 2) {
    return [];
  }

  const d1 = dims.length === 2 ? dims[0] : dims[1];
  const d2 = dims.length === 2 ? dims[1] : dims[2];

  if (!d1 || !d2 || d1 <= 0 || d2 <= 0) {
    return [];
  }

  let rawBoxes: RawBox[];
  if (d2 === 6) {
    const maxRows = Math.min(d1, Math.floor(data.length / 6));
    rawBoxes = decodeEndToEnd(data, maxRows, confThreshold);
  } else if (
    d2 < 5 ||
    (d1 === 84 && d2 !== 84) ||
    (d1 >= 5 && d1 <= 128 && d2 > d1 && d2 !== 84)
  ) {
    const maxAnchors = Math.min(d2, Math.floor(data.length / d1));
    rawBoxes = decodeTransposed(data, d1, maxAnchors, confThreshold, iouThreshold);
  } else {
    const maxAnchors = Math.min(d1, Math.floor(data.length / d2));
    rawBoxes = decodeRowMajor(data, maxAnchors, d2, confThreshold, iouThreshold);
  }

  return unmapBoxes(rawBoxes, letterbox);
}

/**
 * Decodes split-head YOLO/DETR-style outputs (`logits` [1, N, C] + `pred_boxes` [1, N, 4])
 * where `pred_boxes` are [cx, cy, w, h] (normalized [0..1] or pixel coords) and `logits`
 * may be raw logits (sigmoid applied automatically) or probabilities.
 */
export function decodeSplitYoloOutput(
  logitsData: Float32Array,
  logitsDims: readonly number[],
  boxesData: Float32Array,
  boxesDims: readonly number[],
  letterbox: LetterboxInfo,
  confThreshold: number,
  iouThreshold: number
): Detection[] {
  if (
    logitsData.length === 0 ||
    boxesData.length === 0 ||
    logitsDims.length < 2 ||
    boxesDims.length < 2
  ) {
    return [];
  }

  const nLogits = logitsDims.length === 2 ? logitsDims[0] : logitsDims[1];
  const numClasses = logitsDims.length === 2 ? logitsDims[1] : logitsDims[2];
  const nBoxes = boxesDims.length === 2 ? boxesDims[0] : boxesDims[1];
  const boxCoords = boxesDims.length === 2 ? boxesDims[1] : boxesDims[2];

  if (!nLogits || !numClasses || !nBoxes || boxCoords < 4) {
    return [];
  }

  const count = Math.min(
    nLogits,
    nBoxes,
    Math.floor(logitsData.length / numClasses),
    Math.floor(boxesData.length / boxCoords)
  );
  if (count <= 0) {
    return [];
  }

  let hasRawLogits = false;
  const sampleLimit = Math.min(logitsData.length, 256);
  for (let i = 0; i < sampleLimit; i++) {
    const v = logitsData[i];
    if (v < 0 || v > 1.0001) {
      hasRawLogits = true;
      break;
    }
  }

  const candidates: RawBox[] = [];
  for (let i = 0; i < count; i++) {
    const baseL = i * numClasses;
    let bestVal = -Infinity;
    let bestClass = -1;
    for (let c = 0; c < numClasses; c++) {
      const val = logitsData[baseL + c];
      if (Number.isFinite(val) && val > bestVal) {
        bestVal = val;
        bestClass = c;
      }
    }

    if (bestClass < 0 || !Number.isFinite(bestVal)) {
      continue;
    }

    const prob = hasRawLogits ? 1 / (1 + Math.exp(-bestVal)) : bestVal;
    if (!isValidScore(prob, confThreshold)) {
      continue;
    }

    const baseB = i * boxCoords;
    const cx = boxesData[baseB];
    const cy = boxesData[baseB + 1];
    const w = boxesData[baseB + 2];
    const h = boxesData[baseB + 3];

    if (
      !Number.isFinite(cx) ||
      !Number.isFinite(cy) ||
      !Number.isFinite(w) ||
      !Number.isFinite(h) ||
      w <= 0 ||
      h <= 0
    ) {
      continue;
    }

    candidates.push({
      x1: cx - w / 2,
      y1: cy - h / 2,
      x2: cx + w / 2,
      y2: cy + h / 2,
      score: prob,
      classId: bestClass,
    });
  }

  const kept = runClassAwareNms(candidates, iouThreshold);
  return unmapBoxes(kept, letterbox);
}
