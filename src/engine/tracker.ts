import type { Detection } from '../types/benchmark';

interface TrackState {
  id: number;
  target: Detection;
  smooth: Detection;
  missed: number;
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

function lerp(a: number, b: number, alpha: number): number {
  return a + (b - a) * alpha;
}

/**
 * Lightweight IoU tracker with exponential LERP smoothing so the 60 FPS overlay
 * stays fluid and jitter-free between lower-rate inference updates.
 */
export class BoxTracker {
  private readonly alpha: number;
  private readonly iouThreshold: number;
  private readonly maxMissedFrames: number;
  private tracks: TrackState[] = [];
  private nextId = 1;

  constructor(alpha = 0.45, iouThreshold = 0.35, maxMissedFrames = 5) {
    this.alpha = Math.min(1, Math.max(0.05, alpha));
    this.iouThreshold = Math.min(1, Math.max(0, iouThreshold));
    this.maxMissedFrames = Math.max(0, maxMissedFrames);
  }

  /**
   * Matches new inference detections to active tracks via greedy IoU assignment
   * and returns the updated smoothed detections with persistent track IDs.
   */
  update(detections: Detection[]): Detection[] {
    const pairs: Array<{ trackIdx: number; detIdx: number; iou: number }> = [];

    for (let t = 0; t < this.tracks.length; t++) {
      const track = this.tracks[t];
      for (let d = 0; d < detections.length; d++) {
        const det = detections[d];
        if (track.target.classId !== det.classId) {
          continue;
        }
        const iou = detectionIoU(track.target, det);
        if (iou >= this.iouThreshold) {
          pairs.push({ trackIdx: t, detIdx: d, iou });
        }
      }
    }

    pairs.sort((a, b) => b.iou - a.iou);

    const matchedTracks = new Set<number>();
    const matchedDets = new Set<number>();

    for (let i = 0; i < pairs.length; i++) {
      const { trackIdx, detIdx } = pairs[i];
      if (matchedTracks.has(trackIdx) || matchedDets.has(detIdx)) {
        continue;
      }
      matchedTracks.add(trackIdx);
      matchedDets.add(detIdx);

      const track = this.tracks[trackIdx];
      const det = detections[detIdx];
      track.target = { ...det, id: track.id };
      track.missed = 0;
      this.lerpTrack(track);
    }

    const nextTracks: TrackState[] = [];

    for (let t = 0; t < this.tracks.length; t++) {
      const track = this.tracks[t];
      if (matchedTracks.has(t)) {
        nextTracks.push(track);
      } else {
        track.missed += 1;
        if (track.missed <= this.maxMissedFrames) {
          nextTracks.push(track);
        }
      }
    }

    for (let d = 0; d < detections.length; d++) {
      if (matchedDets.has(d)) {
        continue;
      }
      const det = detections[d];
      const id = this.nextId++;
      const withId: Detection = { ...det, id };
      nextTracks.push({
        id,
        target: withId,
        smooth: { ...withId },
        missed: 0,
      });
    }

    this.tracks = nextTracks;
    return this.snapshot();
  }

  /**
   * Advances LERP interpolation by one render frame for decoupled 60 FPS overlays.
   */
  stepSmooth(): Detection[] {
    for (let i = 0; i < this.tracks.length; i++) {
      this.lerpTrack(this.tracks[i]);
    }
    return this.snapshot();
  }

  /**
   * Clears all tracked boxes and resets track ID allocation.
   */
  reset(): void {
    this.tracks = [];
    this.nextId = 1;
  }

  private lerpTrack(track: TrackState): void {
    const s = track.smooth;
    const t = track.target;
    s.x1 = lerp(s.x1, t.x1, this.alpha);
    s.y1 = lerp(s.y1, t.y1, this.alpha);
    s.x2 = lerp(s.x2, t.x2, this.alpha);
    s.y2 = lerp(s.y2, t.y2, this.alpha);
    s.score = lerp(s.score, t.score, this.alpha);
    s.classId = t.classId;
    s.label = t.label;
    s.id = track.id;
  }

  private snapshot(): Detection[] {
    return this.tracks.map((track) => ({ ...track.smooth }));
  }
}
