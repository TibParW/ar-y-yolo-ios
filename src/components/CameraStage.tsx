import { useEffect, useRef } from 'react';
import { BoxTracker } from '../engine/tracker';
import type { Detection, VideoSourceKind } from '../types/benchmark';

export interface CameraStageProps {
  cameraSource: VideoSourceKind;
  videoRef: React.RefObject<HTMLVideoElement | null>;
  syntheticCanvasRef: React.RefObject<HTMLCanvasElement | null>;
  sourceDimensions: { width: number; height: number };
  smoothOverlay: boolean;
  latestDetectionsRef: React.MutableRefObject<Detection[]>;
  detectionsVersionRef: React.MutableRefObject<number>;
  onUiFpsSample: (fps: number) => void;
  onTapViewfinder?: () => void;
}

const BOX_PALETTE = [
  '#22C55E', // Primary emerald accent
  '#38BDF8', // Sky cyan
  '#F59E0B', // Amber
  '#A78BFA', // Soft violet
  '#34D399', // Mint
];

export function CameraStage({
  cameraSource,
  videoRef,
  syntheticCanvasRef,
  sourceDimensions,
  smoothOverlay,
  latestDetectionsRef,
  detectionsVersionRef,
  onUiFpsSample,
  onTapViewfinder,
}: CameraStageProps) {
  const isCanvasSource = cameraSource === 'synthetic' || cameraSource === 'sample';
  const containerRef = useRef<HTMLDivElement | null>(null);
  const overlayCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const trackerRef = useRef<BoxTracker | null>(null);
  const smoothRef = useRef<boolean>(smoothOverlay);
  const dimsRef = useRef(sourceDimensions);
  const onUiFpsRef = useRef(onUiFpsSample);

  smoothRef.current = smoothOverlay;
  dimsRef.current = sourceDimensions;
  onUiFpsRef.current = onUiFpsSample;

  useEffect(() => {
    trackerRef.current?.reset();
  }, [cameraSource]);

  useEffect(() => {
    if (!trackerRef.current) {
      trackerRef.current = new BoxTracker(0.45, 0.35, 4);
    }

    const container = containerRef.current;
    const overlay = overlayCanvasRef.current;
    if (!container || !overlay) return;

    const ctx = overlay.getContext('2d');
    if (!ctx) return;

    let viewW = container.clientWidth || window.innerWidth;
    let viewH = container.clientHeight || window.innerHeight;
    let dpr = Math.min(window.devicePixelRatio || 1, 3);

    const syncCanvasSize = () => {
      viewW = container.clientWidth || window.innerWidth;
      viewH = container.clientHeight || window.innerHeight;
      dpr = Math.min(window.devicePixelRatio || 1, 3);
      const targetW = Math.max(1, Math.round(viewW * dpr));
      const targetH = Math.max(1, Math.round(viewH * dpr));
      if (overlay.width !== targetW || overlay.height !== targetH) {
        overlay.width = targetW;
        overlay.height = targetH;
      }
    };

    syncCanvasSize();
    const resizeObs = new ResizeObserver(syncCanvasSize);
    resizeObs.observe(container);

    let lastSeenVersion = -1;
    let frameCounter = 0;
    let fpsWindowStart = performance.now();
    let rafId = 0;

    const drawOverlay = (now: number) => {
      frameCounter += 1;
      const elapsed = now - fpsWindowStart;
      if (elapsed >= 500) {
        onUiFpsRef.current(Math.round((frameCounter * 1000) / elapsed));
        frameCounter = 0;
        fpsWindowStart = now;
      }

      const tracker = trackerRef.current!;
      if (detectionsVersionRef.current !== lastSeenVersion) {
        lastSeenVersion = detectionsVersionRef.current;
        tracker.update(latestDetectionsRef.current);
      }

      const boxes = smoothRef.current
        ? tracker.stepSmooth()
        : latestDetectionsRef.current;

      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, viewW, viewH);

      if (boxes.length > 0) {
        const srcW = Math.max(1, dimsRef.current.width);
        const srcH = Math.max(1, dimsRef.current.height);
        // Match CSS object-fit: cover geometry
        const coverScale = Math.max(viewW / srcW, viewH / srcH);
        const drawW = srcW * coverScale;
        const drawH = srcH * coverScale;
        const offsetX = (viewW - drawW) * 0.5;
        const offsetY = (viewH - drawH) * 0.5;

        ctx.font = '600 12px "JetBrains Mono", monospace';
        ctx.textBaseline = 'middle';

        for (let i = 0; i < boxes.length; i += 1) {
          const det = boxes[i];
          const x1 = offsetX + det.x1 * drawW;
          const y1 = offsetY + det.y1 * drawH;
          const x2 = offsetX + det.x2 * drawW;
          const y2 = offsetY + det.y2 * drawH;
          const bw = Math.max(2, x2 - x1);
          const bh = Math.max(2, y2 - y1);

          if (x2 < 0 || y2 < 0 || x1 > viewW || y1 > viewH) {
            continue;
          }

          const color = BOX_PALETTE[Math.abs(det.classId) % BOX_PALETTE.length];

          // Subtle box outline
          ctx.strokeStyle = color;
          ctx.lineWidth = 1.5;
          ctx.globalAlpha = 0.72;
          ctx.strokeRect(x1, y1, bw, bh);

          // Crisp HUD corner brackets
          ctx.globalAlpha = 1;
          ctx.lineWidth = 2.5;
          const corner = Math.min(16, Math.max(6, Math.min(bw, bh) * 0.22));
          ctx.beginPath();
          // Top-left
          ctx.moveTo(x1, y1 + corner);
          ctx.lineTo(x1, y1);
          ctx.lineTo(x1 + corner, y1);
          // Top-right
          ctx.moveTo(x2 - corner, y1);
          ctx.lineTo(x2, y1);
          ctx.lineTo(x2, y1 + corner);
          // Bottom-right
          ctx.moveTo(x2, y2 - corner);
          ctx.lineTo(x2, y2);
          ctx.lineTo(x2 - corner, y2);
          // Bottom-left
          ctx.moveTo(x1 + corner, y2);
          ctx.lineTo(x1, y2);
          ctx.lineTo(x1, y2 - corner);
          ctx.stroke();

          // Label pill
          const pct = Math.round(det.score * 100);
          const text = `${det.label} ${pct}%`;
          const textMetrics = ctx.measureText(text);
          const padX = 6;
          const pillW = textMetrics.width + padX * 2;
          const pillH = 20;
          const pillX = Math.max(4, Math.min(viewW - pillW - 4, x1));
          const pillY = y1 > pillH + 6 ? y1 - pillH - 3 : Math.min(viewH - pillH - 4, y1 + 4);

          ctx.fillStyle = 'rgba(15, 23, 42, 0.86)';
          ctx.fillRect(pillX, pillY, pillW, pillH);
          ctx.fillStyle = color;
          ctx.fillRect(pillX, pillY, 3, pillH);

          ctx.fillStyle = '#F8FAFC';
          ctx.fillText(text, pillX + padX + 2, pillY + pillH * 0.5);
        }
      }

      rafId = requestAnimationFrame(drawOverlay);
    };

    rafId = requestAnimationFrame(drawOverlay);

    return () => {
      if (rafId) cancelAnimationFrame(rafId);
      resizeObs.disconnect();
    };
  }, [latestDetectionsRef, detectionsVersionRef]);

  return (
    <div
      ref={containerRef}
      onClick={onTapViewfinder}
      className="stage-touch-lock fixed inset-0 z-0 overflow-hidden bg-[#0F172A]"
      aria-label="Camera and detection viewport"
    >
      <video
        ref={videoRef}
        autoPlay
        playsInline
        muted
        className={`absolute inset-0 h-full w-full object-cover ${
          isCanvasSource ? 'hidden' : 'block'
        }`}
      />
      <canvas
        ref={syntheticCanvasRef}
        className={`absolute inset-0 h-full w-full object-cover ${
          isCanvasSource ? 'block' : 'hidden'
        }`}
      />
      <canvas
        ref={overlayCanvasRef}
        className="pointer-events-none absolute inset-0 h-full w-full"
      />
    </div>
  );
}
