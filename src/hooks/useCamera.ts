import { useCallback, useEffect, useRef, useState } from 'react';
import type { LogLevel, VideoSourceKind } from '../types/benchmark';

export type CameraStatus = 'idle' | 'starting' | 'active' | 'error';

export interface CameraDimensions {
  width: number;
  height: number;
}

export interface UseCameraOptions {
  sourceKind: VideoSourceKind;
  onFallbackToSample?: (reason: string) => void;
  onLog?: (level: LogLevel, source: string, message: string) => void;
}

export interface UseCameraResult {
  videoRef: React.RefObject<HTMLVideoElement | null>;
  syntheticCanvasRef: React.RefObject<HTMLCanvasElement | null>;
  activeSource: HTMLVideoElement | HTMLCanvasElement | null;
  dimensions: CameraDimensions;
  status: CameraStatus;
  errorMessage: string | null;
  videoFps: number;
  wakeLockActive: boolean;
  retryCamera: () => void;
  registerFrameListener: (listener: ((ptsMs: number) => void) | null) => void;
}

// Singleton MediaStream cache across re-renders / view toggles so iOS standalone PWA
// retains camera permission without unnecessary cold-reopen prompts.
let singletonStream: MediaStream | null = null;
let singletonKind: VideoSourceKind | null = null;

function stopSingletonStream(): void {
  if (singletonStream) {
    for (const track of singletonStream.getTracks()) {
      track.stop();
    }
    singletonStream = null;
    singletonKind = null;
  }
}

interface SyntheticActor {
  label: string;
  color: string;
  baseX: number;
  baseY: number;
  ampX: number;
  ampY: number;
  freqX: number;
  freqY: number;
  phase: number;
  w: number;
  h: number;
}

const SYNTHETIC_ACTORS: SyntheticActor[] = [
  {
    label: 'vehicle',
    color: '#22C55E',
    baseX: 0.28,
    baseY: 0.52,
    ampX: 0.2,
    ampY: 0.08,
    freqX: 0.85,
    freqY: 1.25,
    phase: 0.2,
    w: 0.2,
    h: 0.14,
  },
  {
    label: 'person',
    color: '#38BDF8',
    baseX: 0.65,
    baseY: 0.44,
    ampX: 0.18,
    ampY: 0.14,
    freqX: 1.15,
    freqY: 0.75,
    phase: 1.6,
    w: 0.1,
    h: 0.24,
  },
  {
    label: 'drone',
    color: '#A78BFA',
    baseX: 0.5,
    baseY: 0.25,
    ampX: 0.28,
    ampY: 0.09,
    freqX: 1.55,
    freqY: 2.1,
    phase: 3.1,
    w: 0.11,
    h: 0.08,
  },
  {
    label: 'bicycle',
    color: '#F59E0B',
    baseX: 0.42,
    baseY: 0.7,
    ampX: 0.26,
    ampY: 0.05,
    freqX: 0.95,
    freqY: 1.7,
    phase: 4.5,
    w: 0.15,
    h: 0.13,
  },
];

function drawSyntheticScene(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  tSec: number,
  frameCount: number
): void {
  const grad = ctx.createLinearGradient(0, 0, 0, h);
  grad.addColorStop(0, '#0B1222');
  grad.addColorStop(0.55, '#111C33');
  grad.addColorStop(1, '#09101D');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, w, h);

  ctx.strokeStyle = 'rgba(71, 85, 105, 0.28)';
  ctx.lineWidth = 1;
  const step = 64;
  const scrollX = (tSec * 28) % step;
  for (let x = -step + scrollX; x < w + step; x += step) {
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, h);
    ctx.stroke();
  }
  for (let y = 0; y < h; y += step) {
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(w, y);
    ctx.stroke();
  }

  const scanY = ((tSec * 120) % (h - 40)) + 20;
  ctx.strokeStyle = 'rgba(34, 197, 94, 0.22)';
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(0, scanY);
  ctx.lineTo(w, scanY);
  ctx.stroke();

  for (const actor of SYNTHETIC_ACTORS) {
    const cx = (actor.baseX + actor.ampX * Math.sin(tSec * actor.freqX + actor.phase)) * w;
    const cy = (actor.baseY + actor.ampY * Math.cos(tSec * actor.freqY + actor.phase)) * h;
    const bw = actor.w * w;
    const bh = actor.h * h;
    const x = cx - bw * 0.5;
    const y = cy - bh * 0.5;

    ctx.fillStyle = 'rgba(30, 41, 59, 0.88)';
    ctx.fillRect(x, y, bw, bh);

    ctx.strokeStyle = actor.color;
    ctx.lineWidth = 2;
    ctx.strokeRect(x, y, bw, bh);

    ctx.fillStyle = actor.color;
    ctx.globalAlpha = 0.22;
    ctx.fillRect(x + 8, y + 8, Math.max(8, bw - 16), Math.max(8, bh - 16));
    ctx.globalAlpha = 1;

    ctx.fillStyle = '#F8FAFC';
    ctx.font = '600 13px "JetBrains Mono", monospace';
    ctx.fillText(actor.label.toUpperCase(), x + 8, y + 22);
  }

  ctx.fillStyle = 'rgba(148, 163, 184, 0.72)';
  ctx.font = '500 12px "JetBrains Mono", monospace';
  ctx.fillText(`SYNTHETIC 60FPS TEST SCENE  FRAME ${String(frameCount).padStart(6, '0')}`, 18, h - 18);
}

function drawCoverImage(
  ctx: CanvasRenderingContext2D,
  img: HTMLImageElement,
  w: number,
  h: number
): void {
  const iw = img.naturalWidth || img.width || w;
  const ih = img.naturalHeight || img.height || h;
  const scale = Math.max(w / iw, h / ih);
  const dw = iw * scale;
  const dh = ih * scale;
  const dx = (w - dw) * 0.5;
  const dy = (h - dh) * 0.5;
  ctx.fillStyle = '#0F172A';
  ctx.fillRect(0, 0, w, h);
  ctx.drawImage(img, dx, dy, dw, dh);
}

function describeCameraError(err: unknown): string {
  if (typeof window !== 'undefined' && !window.isSecureContext) {
    return 'Camera needs HTTPS — using Sample (bus.jpg)';
  }
  if (err instanceof Error) {
    if (err.name === 'NotAllowedError' || err.name === 'PermissionDeniedError') {
      return 'Camera blocked — using Sample (bus.jpg)';
    }
    if (err.name === 'NotFoundError' || err.name === 'DevicesNotFoundError') {
      return 'No camera found — using Sample (bus.jpg)';
    }
    if (err.name === 'NotReadableError' || err.name === 'TrackStartError') {
      return 'Camera busy — using Sample (bus.jpg)';
    }
    return `Camera unavailable — using Sample (bus.jpg)`;
  }
  return 'Camera unavailable — using Sample (bus.jpg)';
}

export function useCamera({
  sourceKind,
  onFallbackToSample,
  onLog,
}: UseCameraOptions): UseCameraResult {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const syntheticCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const frameListenerRef = useRef<((ptsMs: number) => void) | null>(null);
  const wakeLockRef = useRef<WakeLockSentinel | null>(null);
  const onFallbackRef = useRef(onFallbackToSample);
  const onLogRef = useRef(onLog);

  onFallbackRef.current = onFallbackToSample;
  onLogRef.current = onLog;

  const [status, setStatus] = useState<CameraStatus>('idle');
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [dimensions, setDimensions] = useState<CameraDimensions>({ width: 1280, height: 720 });
  const [videoFps, setVideoFps] = useState<number>(0);
  const [wakeLockActive, setWakeLockActive] = useState<boolean>(false);
  const [activeSource, setActiveSource] = useState<HTMLVideoElement | HTMLCanvasElement | null>(null);
  const [retryToken, setRetryToken] = useState<number>(0);

  const retryCamera = useCallback(() => {
    stopSingletonStream();
    setRetryToken((v) => v + 1);
  }, []);

  const registerFrameListener = useCallback((listener: ((ptsMs: number) => void) | null) => {
    frameListenerRef.current = listener;
  }, []);

  // Screen Wake Lock acquisition + visibilitychange re-acquisition
  useEffect(() => {
    let cancelled = false;

    const acquireWakeLock = async () => {
      if (typeof navigator === 'undefined' || !('wakeLock' in navigator)) return;
      if (document.visibilityState !== 'visible') return;
      try {
        const sentinel = await navigator.wakeLock.request('screen');
        if (cancelled) {
          await sentinel.release();
          return;
        }
        wakeLockRef.current = sentinel;
        setWakeLockActive(true);
        sentinel.addEventListener('release', () => {
          if (!cancelled) {
            setWakeLockActive(false);
          }
        });
      } catch {
        setWakeLockActive(false);
      }
    };

    void acquireWakeLock();

    const handleVisibility = () => {
      if (document.visibilityState === 'visible') {
        void acquireWakeLock();
      }
    };

    document.addEventListener('visibilitychange', handleVisibility);
    return () => {
      cancelled = true;
      document.removeEventListener('visibilitychange', handleVisibility);
      const sentinel = wakeLockRef.current;
      wakeLockRef.current = null;
      if (sentinel) {
        void sentinel.release().catch(() => {});
      }
      setWakeLockActive(false);
    };
  }, [sourceKind]);

  // Camera, Sample Photo, or Synthetic Scene lifecycle
  useEffect(() => {
    let cancelled = false;
    let rafId = 0;
    let rvfcId = 0;
    let fpsCounterFrames = 0;
    let fpsWindowStart = performance.now();
    let syntheticFrameCount = 0;

    const recordFrameTick = (ptsMs: number) => {
      fpsCounterFrames += 1;
      const now = performance.now();
      const elapsed = now - fpsWindowStart;
      if (elapsed >= 500) {
        const measured = Math.round((fpsCounterFrames * 1000) / elapsed);
        setVideoFps(measured);
        fpsCounterFrames = 0;
        fpsWindowStart = now;
      }
      frameListenerRef.current?.(ptsMs);
    };

    if (sourceKind === 'sample') {
      stopSingletonStream();
      setErrorMessage(null);
      setStatus('starting');

      const canvas = syntheticCanvasRef.current;
      if (!canvas) {
        setStatus('error');
        setErrorMessage('Sample canvas unavailable.');
        return;
      }

      const w = 1280;
      const h = 720;
      if (canvas.width !== w) canvas.width = w;
      if (canvas.height !== h) canvas.height = h;
      const ctx = canvas.getContext('2d', { alpha: false });
      if (!ctx) {
        setStatus('error');
        setErrorMessage('2D context unavailable for sample photo.');
        return;
      }

      const img = new Image();
      img.decoding = 'async';
      img.onload = () => {
        if (cancelled) return;
        drawCoverImage(ctx, img, w, h);
        setDimensions({ width: w, height: h });
        setActiveSource(canvas);
        setStatus('active');
        onLogRef.current?.('INFO', 'camera', 'Loaded sample photo (/samples/bus.jpg, 1280x720).');

        const renderLoop = (nowMs: number) => {
          if (cancelled) return;
          drawCoverImage(ctx, img, w, h);
          recordFrameTick(nowMs);
          rafId = requestAnimationFrame(renderLoop);
        };
        rafId = requestAnimationFrame(renderLoop);
      };
      img.onerror = () => {
        if (cancelled) return;
        const msg = 'Failed to load /samples/bus.jpg; drawing test scene instead.';
        onLogRef.current?.('WARN', 'camera', msg);
        setDimensions({ width: w, height: h });
        setActiveSource(canvas);
        setStatus('active');
        const startMs = performance.now();
        const fallbackLoop = (nowMs: number) => {
          if (cancelled) return;
          syntheticFrameCount += 1;
          drawSyntheticScene(ctx, w, h, (nowMs - startMs) * 0.001, syntheticFrameCount);
          recordFrameTick(nowMs);
          rafId = requestAnimationFrame(fallbackLoop);
        };
        rafId = requestAnimationFrame(fallbackLoop);
      };
      img.src = `${import.meta.env.BASE_URL}samples/bus.jpg`;

      return () => {
        cancelled = true;
        if (rafId) cancelAnimationFrame(rafId);
      };
    }

    if (sourceKind === 'synthetic') {
      stopSingletonStream();
      setErrorMessage(null);
      setStatus('starting');

      const canvas = syntheticCanvasRef.current;
      if (!canvas) {
        setStatus('error');
        setErrorMessage('Synthetic canvas unavailable.');
        return;
      }

      const w = 1280;
      const h = 720;
      if (canvas.width !== w) canvas.width = w;
      if (canvas.height !== h) canvas.height = h;
      const ctx = canvas.getContext('2d', { alpha: false });
      if (!ctx) {
        setStatus('error');
        setErrorMessage('2D context unavailable for synthetic scene.');
        return;
      }

      setDimensions({ width: w, height: h });
      setActiveSource(canvas);
      setStatus('active');
      onLogRef.current?.('INFO', 'camera', 'Started 60 FPS moving test scene (1280x720).');

      const startMs = performance.now();
      const renderLoop = (nowMs: number) => {
        if (cancelled) return;
        syntheticFrameCount += 1;
        drawSyntheticScene(ctx, w, h, (nowMs - startMs) * 0.001, syntheticFrameCount);
        recordFrameTick(nowMs);
        rafId = requestAnimationFrame(renderLoop);
      };
      rafId = requestAnimationFrame(renderLoop);

      return () => {
        cancelled = true;
        if (rafId) cancelAnimationFrame(rafId);
      };
    }

    // Real camera path ('rear' or 'front')
    const startCamera = async () => {
      setStatus('starting');
      setErrorMessage(null);

      if (typeof navigator === 'undefined' || !navigator.mediaDevices?.getUserMedia) {
        const friendly =
          typeof window !== 'undefined' && !window.isSecureContext
            ? 'Camera needs HTTPS on iPhone. Showing Sample Photo (bus.jpg).'
            : 'Camera API unavailable. Showing Sample Photo (bus.jpg).';
        setStatus('error');
        setErrorMessage(friendly);
        onLogRef.current?.('WARN', 'camera', friendly);
        onFallbackRef.current?.(friendly);
        return;
      }

      try {
        let stream: MediaStream;
        if (singletonStream && singletonKind === sourceKind) {
          const activeTracks = singletonStream.getVideoTracks().filter((t) => t.readyState === 'live');
          if (activeTracks.length > 0) {
            stream = singletonStream;
          } else {
            stopSingletonStream();
            stream = await acquireStream(sourceKind);
          }
        } else {
          stopSingletonStream();
          stream = await acquireStream(sourceKind);
        }

        if (cancelled) {
          return;
        }

        singletonStream = stream;
        singletonKind = sourceKind;

        const video = videoRef.current;
        if (!video) {
          setStatus('error');
          setErrorMessage('Video element not mounted.');
          return;
        }

        video.playsInline = true;
        video.muted = true;
        video.autoplay = true;
        if (video.srcObject !== stream) {
          video.srcObject = stream;
        }

        await video.play();
        if (cancelled) return;

        const vw = video.videoWidth || 1280;
        const vh = video.videoHeight || 720;
        setDimensions({ width: vw, height: vh });
        setActiveSource(video);
        setStatus('active');
        onLogRef.current?.('INFO', 'camera', `Camera active (${sourceKind}) at ${vw}x${vh}.`);

        const videoWithRvfc = video as HTMLVideoElement & {
          requestVideoFrameCallback?: (
            cb: (now: DOMHighResTimeStamp, metadata: { mediaTime: number }) => void
          ) => number;
          cancelVideoFrameCallback?: (handle: number) => void;
        };

        if (typeof videoWithRvfc.requestVideoFrameCallback === 'function') {
          const onVideoFrame = (now: DOMHighResTimeStamp) => {
            if (cancelled) return;
            if (video.videoWidth > 0 && video.videoHeight > 0) {
              setDimensions((prev) =>
                prev.width === video.videoWidth && prev.height === video.videoHeight
                  ? prev
                  : { width: video.videoWidth, height: video.videoHeight }
              );
            }
            recordFrameTick(now);
            rvfcId = videoWithRvfc.requestVideoFrameCallback!(onVideoFrame);
          };
          rvfcId = videoWithRvfc.requestVideoFrameCallback(onVideoFrame);
        } else {
          let lastMediaTime = -1;
          const onRaf = (now: number) => {
            if (cancelled) return;
            if (video.readyState >= 2 && video.currentTime !== lastMediaTime) {
              lastMediaTime = video.currentTime;
              if (video.videoWidth > 0 && video.videoHeight > 0) {
                setDimensions((prev) =>
                  prev.width === video.videoWidth && prev.height === video.videoHeight
                    ? prev
                    : { width: video.videoWidth, height: video.videoHeight }
                );
              }
              recordFrameTick(now);
            }
            rafId = requestAnimationFrame(onRaf);
          };
          rafId = requestAnimationFrame(onRaf);
        }
      } catch (err) {
        if (cancelled) return;
        const friendly = describeCameraError(err);
        setStatus('error');
        setErrorMessage(friendly);
        onLogRef.current?.('WARN', 'camera', `${friendly} (source=${sourceKind})`);
        onFallbackRef.current?.(friendly);
      }
    };

    const acquireStream = async (kind: VideoSourceKind): Promise<MediaStream> => {
      if (kind === 'rear') {
        try {
          return await navigator.mediaDevices.getUserMedia({
            video: {
              facingMode: { exact: 'environment' },
              width: { ideal: 1280 },
              height: { ideal: 720 },
            },
            audio: false,
          });
        } catch (err) {
          const name = err instanceof Error ? err.name : '';
          if (name === 'OverconstrainedError' || name === 'NotFoundError' || name === 'ConstraintNotSatisfiedError') {
            onLogRef.current?.(
              'INFO',
              'camera',
              'Exact rear camera unavailable; retrying with ideal environment constraint.'
            );
            return await navigator.mediaDevices.getUserMedia({
              video: {
                facingMode: { ideal: 'environment' },
                width: { ideal: 1280 },
                height: { ideal: 720 },
              },
              audio: false,
            });
          }
          throw err;
        }
      }

      return await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: 'user',
          width: { ideal: 1280 },
          height: { ideal: 720 },
        },
        audio: false,
      });
    };

    void startCamera();

    return () => {
      cancelled = true;
      if (rafId) cancelAnimationFrame(rafId);
      const video = videoRef.current as
        | (HTMLVideoElement & { cancelVideoFrameCallback?: (handle: number) => void })
        | null;
      if (rvfcId && video?.cancelVideoFrameCallback) {
        video.cancelVideoFrameCallback(rvfcId);
      }
    };
  }, [sourceKind, retryToken]);

  return {
    videoRef,
    syntheticCanvasRef,
    activeSource,
    dimensions,
    status,
    errorMessage,
    videoFps,
    wakeLockActive,
    retryCamera,
    registerFrameListener,
  };
}
