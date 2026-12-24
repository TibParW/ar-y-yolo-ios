import { useRef } from 'react';
import { X } from 'lucide-react';
import type { RunnerStatus } from '../hooks/useBenchmarkLoop';
import type {
  FrameMetrics,
  InputResolution,
  PrecisionKind,
  VideoSourceKind,
} from '../types/benchmark';

export interface StatsPanelProps {
  open: boolean;
  metrics: FrameMetrics;
  thermalDriftPct: number | null;
  activeEp: string;
  runnerStatus: RunnerStatus;
  modelName: string;
  precision: PrecisionKind;
  inputSize: InputResolution;
  cameraSource: VideoSourceKind;
  videoFps: number;
  onClose: () => void;
}

const CAMERA_LABELS: Record<VideoSourceKind, string> = {
  rear: 'Rear',
  front: 'Front',
  sample: 'Sample',
  synthetic: 'Test',
};

export function StatsPanel({
  open,
  metrics,
  thermalDriftPct,
  activeEp,
  runnerStatus,
  modelName,
  precision,
  inputSize,
  cameraSource,
  videoFps,
  onClose,
}: StatsPanelProps) {
  const dragStartYRef = useRef<number | null>(null);
  const dragStartTimeRef = useRef<number>(0);

  if (!open) return null;

  const preStr = metrics.preMs > 0 ? metrics.preMs.toFixed(1) : '0.0';
  const infStr = metrics.inferMs > 0 ? metrics.inferMs.toFixed(1) : '0.0';
  const postStr = metrics.postMs > 0 ? metrics.postMs.toFixed(1) : '0.0';
  const uiFpsStr = metrics.uiFps > 0 ? `${Math.round(metrics.uiFps)}` : '--';

  const driftStr =
    thermalDriftPct === null
      ? '--'
      : `${thermalDriftPct >= 0 ? '+' : ''}${thermalDriftPct.toFixed(1)}%`;

  const driftColor =
    thermalDriftPct === null
      ? 'text-[#94A3B8]'
      : thermalDriftPct > 12
        ? 'text-[#EF4444]'
        : thermalDriftPct > 5
          ? 'text-amber-400'
          : 'text-[#22C55E]';

  const isFallback = activeEp.toLowerCase().includes('fallback');
  const epTone =
    runnerStatus === 'error'
      ? 'text-[#EF4444]'
      : isFallback || runnerStatus === 'initializing'
        ? 'text-amber-300'
        : 'text-[#22C55E]';

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    dragStartYRef.current = e.clientY;
    dragStartTimeRef.current = performance.now();
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
    if (dragStartYRef.current === null) return;
    const dy = e.clientY - dragStartYRef.current;
    const dt = Math.max(1, performance.now() - dragStartTimeRef.current);
    dragStartYRef.current = null;
    if (dy < -36 || (dy < -16 && dy / dt < -0.35)) {
      onClose();
    }
  };

  return (
    <section
      aria-label="Detailed inference telemetry"
      onPointerDown={handlePointerDown}
      onPointerUp={handlePointerUp}
      className="hud-glass-strong pointer-events-auto w-full max-w-md rounded-2xl border border-[#F8FAFC]/15 p-3 shadow-2xl transition-[transform,opacity] duration-200"
    >
      <div className="flex items-center justify-between gap-2 border-b border-[#334155]/80 pb-2">
        <div className="min-w-0">
          <div className="text-xs font-semibold text-[#F8FAFC]">
            Live Telemetry · ข้อมูลการประมวลผล
          </div>
          <div className={`font-mono-tabular truncate text-[11px] ${epTone}`}>
            {activeEp}
          </div>
        </div>
        <button
          type="button"
          onClick={onClose}
          aria-label="Close telemetry panel"
          className="inline-flex min-h-[44px] min-w-[44px] shrink-0 items-center justify-center rounded-xl border border-[#475569]/70 bg-[#1E293B]/80 text-[#94A3B8] active:opacity-80 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#22C55E]"
        >
          <X className="h-4 w-4" aria-hidden="true" />
        </button>
      </div>

      <div className="mt-2.5 grid grid-cols-2 gap-x-3 gap-y-2 text-xs sm:grid-cols-3">
        <div>
          <div className="text-[11px] text-[#94A3B8]">Pre / Inf / Post</div>
          <div className="font-mono-tabular font-semibold text-[#F8FAFC]">
            {preStr} / {infStr} / {postStr} ms
          </div>
        </div>

        <div>
          <div className="text-[11px] text-[#94A3B8]">UI Overlay</div>
          <div className="font-mono-tabular font-semibold text-[#F8FAFC]">
            {uiFpsStr} FPS
          </div>
        </div>

        <div>
          <div className="text-[11px] text-[#94A3B8]">Thermal Drift</div>
          <div className={`font-mono-tabular font-semibold ${driftColor}`}>
            {driftStr}
          </div>
        </div>

        <div>
          <div className="text-[11px] text-[#94A3B8]">Camera Feed</div>
          <div className="font-mono-tabular truncate font-medium text-[#F8FAFC]">
            {CAMERA_LABELS[cameraSource]}{videoFps > 0 ? ` · ${videoFps} fps` : ''}
          </div>
        </div>

        <div className="col-span-2 sm:col-span-2">
          <div className="text-[11px] text-[#94A3B8]">Model</div>
          <div className="truncate font-medium text-[#F8FAFC]">
            {modelName}{' '}
            <span className="font-mono-tabular text-[11px] text-[#94A3B8]">
              ·{' '}
              {modelName.toUpperCase().includes(precision.toUpperCase())
                ? `${inputSize}px`
                : `${precision.toUpperCase()} · ${inputSize}px`}
            </span>
          </div>
        </div>

        {metrics.rttMs !== undefined && (
          <div>
            <div className="text-[11px] text-[#94A3B8]">Edge RTT</div>
            <div className="font-mono-tabular font-semibold text-[#38BDF8]">
              {metrics.rttMs.toFixed(0)} ms
            </div>
          </div>
        )}
      </div>
    </section>
  );
}
