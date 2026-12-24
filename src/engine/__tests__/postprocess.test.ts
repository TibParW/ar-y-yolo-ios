import { describe, expect, it } from 'vitest';
import {
  COCO_CLASSES,
  computeLetterbox,
  decodeSplitYoloOutput,
  decodeYoloOutput,
} from '../postprocess';

describe('postprocess', () => {
  it('computes centered aspect-preserving letterbox parameters', () => {
    // 1920x1080 into 640x640 -> scale = 640/1920 = 1/3, resized = 640x360, padY = (640-360)/2 = 140
    const lb = computeLetterbox(1920, 1080, 640);
    expect(lb.scale).toBeCloseTo(1 / 3, 6);
    expect(lb.padX).toBeCloseTo(0, 6);
    expect(lb.padY).toBeCloseTo(140, 6);
  });

  it('decodes [1, N, 6] NMS-free pixel boxes with letterbox unmapping and filters garbage', () => {
    const lb = computeLetterbox(1920, 1080, 640);
    // Box covering center of 1920x1080 image: normalized [0.25, 0.25, 0.75, 0.75]
    // In 640x360 resized area (padX=0, padY=140):
    // x1 = 0.25*640 = 160, y1 = 140 + 0.25*360 = 230
    // x2 = 0.75*640 = 480, y2 = 140 + 0.75*360 = 410
    const data = new Float32Array([
      160, 230, 480, 410, 0.92, 0,          // valid person
      NaN, 10, 50, 50, 0.95, 1,             // NaN garbage
      10, 10, 10, 50, 0.9, 2,               // zero-area garbage
      10, 10, 100, 100, 1.5, 0,             // score > 1.0001 garbage
      10, 10, 100, 100, -0.2, 0,            // score <= 0 garbage
      10, 10, 100, 100, 0.1, 0,             // below confThreshold
    ]);

    const dets = decodeYoloOutput(data, [1, 6, 6], lb, 0.35, 0.45);
    expect(dets).toHaveLength(1);
    expect(dets[0].classId).toBe(0);
    expect(dets[0].label).toBe(COCO_CLASSES[0]);
    expect(dets[0].score).toBeCloseTo(0.92, 5);
    expect(dets[0].x1).toBeCloseTo(0.25, 4);
    expect(dets[0].y1).toBeCloseTo(0.25, 4);
    expect(dets[0].x2).toBeCloseTo(0.75, 4);
    expect(dets[0].y2).toBeCloseTo(0.75, 4);
  });

  it('decodes [1, N, 6] normalized coords and clamps to [0, 1]', () => {
    const lb = computeLetterbox(640, 640, 640);
    const data = new Float32Array([
      -0.1, 0.2, 0.8, 1.1, 0.85, 2,
    ]);
    const dets = decodeYoloOutput(data, [1, 1, 6], lb, 0.35, 0.45);
    expect(dets).toHaveLength(1);
    expect(dets[0].label).toBe('car');
    expect(dets[0].x1).toBe(0);
    expect(dets[0].y1).toBeCloseTo(0.2, 5);
    expect(dets[0].x2).toBeCloseTo(0.8, 5);
    expect(dets[0].y2).toBe(1);
  });

  it('decodes transposed [1, 84, N] YOLOv8/11 output and applies class-aware IoU NMS', () => {
    const lb = computeLetterbox(480, 480, 480);
    const N = 3;
    const F = 84;
    const data = new Float32Array(F * N);

    // Anchor 0: car (cls 2) high score 0.91 at center (240, 240, 120, 120)
    data[0 * N + 0] = 240;
    data[1 * N + 0] = 240;
    data[2 * N + 0] = 120;
    data[3 * N + 0] = 120;
    data[(4 + 2) * N + 0] = 0.91;

    // Anchor 1: overlapping car (cls 2) lower score 0.75 -> should be suppressed by NMS
    data[0 * N + 1] = 245;
    data[1 * N + 1] = 245;
    data[2 * N + 1] = 120;
    data[3 * N + 1] = 120;
    data[(4 + 2) * N + 1] = 0.75;

    // Anchor 2: overlapping person (cls 0) score 0.8 -> different class, kept!
    data[0 * N + 2] = 240;
    data[1 * N + 2] = 240;
    data[2 * N + 2] = 100;
    data[3 * N + 2] = 100;
    data[(4 + 0) * N + 2] = 0.8;

    const dets = decodeYoloOutput(data, [1, 84, N], lb, 0.35, 0.45);
    expect(dets).toHaveLength(2);
    expect(dets[0].label).toBe('car');
    expect(dets[0].score).toBeCloseTo(0.91, 5);
    expect(dets[0].x1).toBeCloseTo((240 - 60) / 480, 4);
    expect(dets[0].x2).toBeCloseTo((240 + 60) / 480, 4);
    expect(dets[1].label).toBe('person');
  });

  it('decodes split-head YOLO26n outputs (raw logits [1,N,80] + pred_boxes [1,N,4])', () => {
    const lb = computeLetterbox(640, 640, 640);
    const N = 2;
    const logits = new Float32Array(N * 80).fill(-10);
    const boxes = new Float32Array(N * 4);

    // Query 0: bus (cls 5) with logit +2.5 (~0.924 prob), normalized [cx,cy,w,h] = [0.5, 0.5, 0.8, 0.4]
    logits[0 * 80 + 5] = 2.5;
    boxes[0] = 0.5;
    boxes[1] = 0.5;
    boxes[2] = 0.8;
    boxes[3] = 0.4;

    // Query 1: low-confidence logit -3.0 (~0.047 prob) -> filtered out
    logits[1 * 80 + 0] = -3.0;
    boxes[4] = 0.2;
    boxes[5] = 0.2;
    boxes[6] = 0.1;
    boxes[7] = 0.1;

    const dets = decodeSplitYoloOutput(logits, [1, N, 80], boxes, [1, N, 4], lb, 0.35, 0.45);
    expect(dets).toHaveLength(1);
    expect(dets[0].label).toBe('bus');
    expect(dets[0].score).toBeGreaterThan(0.9);
    expect(dets[0].x1).toBeCloseTo(0.1, 4);
    expect(dets[0].y1).toBeCloseTo(0.3, 4);
    expect(dets[0].x2).toBeCloseTo(0.9, 4);
    expect(dets[0].y2).toBeCloseTo(0.7, 4);
  });
});
