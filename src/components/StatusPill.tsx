import { ChevronDown } from 'lucide-react';
import type { RunnerStatus } from '../hooks/useBenchmarkLoop';
import type { BackendMode } from '../types/benchmark';

export const ENGINE_SHORT_NAMES: Record<BackendMode, string> = {
  'webgpu-canvas': 'WebGPU',
  'webgpu-zerocopy': 'Zero-Copy',
  webgl: 'WebGL2',
  wasm: 'WASM',
  'edge-ws': 'Edge',
};

export interface StatusPillProps {
  mode: BackendMode;
  runnerStatus: RunnerStatus;
  activeEp: string;
  aiFps: number;
  e2eMs: number;
  expanded: boolean;
  onToggle: () => void;
}

export function StatusPill({
  mode,
  runnerStatus,
  activeEp,
  aiFps,
  e2eMs,
  expanded,
  onToggle,
}: StatusPillProps) {
  const isFallback = activeEp.toLowerCase().includes('fallback');

  const dotClass =
    runnerStatus === 'error'
      ? 'bg-[#EF4444] shadow-[0_0_8px_rgba(239,68,68,0.75)]'
      : runnerStatus === 'initializing' || isFallback
        ? 'bg-amber-400 shadow-[0_0_8px_rgba(251,191,36,0.65)]'
        : 'bg-[#22C55E] shadow-[0_0_8px_rgba(34,197,94,0.75)]';

  const shortName = ENGINE_SHORT_NAMES[mode];
  const fpsLabel = aiFps > 0 ? `${aiFps.toFixed(1)} FPS` : '-- FPS';
  const e2eLabel = e2eMs > 0 ? `${Math.round(e2eMs)} ms` : '-- ms';

  return (
    <button
      type="button"
      onClick={onToggle}
      aria-expanded={expanded}
      aria-label={`Engine status ${shortName}, ${fpsLabel}, ${e2eLabel}. Tap to ${expanded ? 'hide' : 'show'} telemetry details`}
      className="hud-glass pointer-events-auto inline-flex min-h-[44px] min-w-[44px] items-center gap-2 rounded-full border border-[#F8FAFC]/15 px-3.5 py-2 text-xs text-[#F8FAFC] shadow-lg transition-opacity active:opacity-80 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#22C55E]"
    >
      <span
        aria-hidden="true"
        className={`h-2.5 w-2.5 shrink-0 rounded-full ${dotClass}`}
      />
      <span className="font-semibold tracking-tight text-[#F8FAFC]">
        {shortName}
      </span>
      <span aria-hidden="true" className="h-3 w-px bg-[#475569]/80" />
      <span
        className={`font-mono-tabular font-semibold ${
          aiFps >= 15 ? 'text-[#22C55E]' : 'text-[#F8FAFC]'
        }`}
      >
        {fpsLabel}
      </span>
      <span aria-hidden="true" className="h-3 w-px bg-[#475569]/80" />
      <span className="font-mono-tabular text-[#94A3B8]">{e2eLabel}</span>
      <ChevronDown
        aria-hidden="true"
        className={`h-4 w-4 text-[#94A3B8] transition-transform duration-200 ${
          expanded ? 'rotate-180' : 'rotate-0'
        }`}
      />
    </button>
  );
}
