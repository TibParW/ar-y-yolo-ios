import { describe, expect, it } from 'vitest';
import type { Detection } from '../../types/benchmark';
import { BoxTracker } from '../tracker';

function makeDet(
  x1: number,
  y1: number,
  x2: number,
  y2: number,
  classId = 0,
  score = 0.9
): Detection {
  return { x1, y1, x2, y2, score, classId, label: classId === 0 ? 'person' : 'car' };
}

describe('BoxTracker', () => {
  it('assigns persistent IDs across frames and smooths coordinates via LERP', () => {
    const tracker = new BoxTracker(0.5, 0.3, 2);

    const frame1 = tracker.update([makeDet(0.1, 0.1, 0.3, 0.3)]);
    expect(frame1).toHaveLength(1);
    const id1 = frame1[0].id;
    expect(id1).toBe(1);

    // Move slightly with high IoU overlap
    const frame2 = tracker.update([makeDet(0.14, 0.14, 0.34, 0.34)]);
    expect(frame2).toHaveLength(1);
    expect(frame2[0].id).toBe(id1);
    // alpha = 0.5 -> 0.1 + (0.14 - 0.1) * 0.5 = 0.12
    expect(frame2[0].x1).toBeCloseTo(0.12, 5);

    // 60 FPS intermediate smoothing moves closer to target 0.14
    const interp = tracker.stepSmooth();
    expect(interp[0].x1).toBeCloseTo(0.13, 5);
  });

  it('retains missed tracks up to maxMissedFrames and drops them afterwards', () => {
    const tracker = new BoxTracker(0.5, 0.3, 2);
    tracker.update([makeDet(0.2, 0.2, 0.5, 0.5)]);

    expect(tracker.update([])).toHaveLength(1); // missed = 1
    expect(tracker.update([])).toHaveLength(1); // missed = 2
    expect(tracker.update([])).toHaveLength(0); // missed = 3 > maxMissedFrames(2)
  });

  it('resets track state and ID counter', () => {
    const tracker = new BoxTracker();
    tracker.update([makeDet(0.1, 0.1, 0.2, 0.2)]);
    tracker.reset();
    const afterReset = tracker.update([makeDet(0.5, 0.5, 0.7, 0.7)]);
    expect(afterReset[0].id).toBe(1);
  });
});
