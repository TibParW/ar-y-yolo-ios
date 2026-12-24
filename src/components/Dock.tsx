import { useRef, useState } from 'react';
import {
  BarChart3,
  BookmarkPlus,
  ChevronDown,
  ChevronUp,
  Gauge,
  Loader2,
  MoreHorizontal,
  Settings,
  Square,
  Terminal,
} from 'lucide-react';
import type { BenchRunState } from '../hooks/useBenchmarkLoop';
import type { BackendMode } from '../types/benchmark';
import { ENGINE_SHORT_NAMES } from './StatusPill';

const MODE_ORDER: BackendMode[] = [
  'webgpu-canvas',
  'webgpu-zerocopy',
  'webgl',
  'wasm',
  'edge-ws',
];

const ENGINE_DESCRIPTIONS: Record<BackendMode, string> = {
  'webgpu-canvas': 'GPU · เรนเดอร์ผ่าน Canvas (WebGPU Canvas)',
  'webgpu-zerocopy': 'GPU · ภาพเข้า GPU ตรง ๆ (Zero-Copy WGSL)',
  webgl: 'GPU · โหมดสำรองสำหรับอุปกรณ์รุ่นเก่า (WebGL2)',
  wasm: 'CPU · ประมวลผลบนซีพียู (WASM SIMD)',
  'edge-ws': 'Edge · ส่งภาพไปประมวลผลที่เซิร์ฟเวอร์ (WebSocket)',
};

export interface DockProps {
  activeMode: BackendMode;
  onSelectMode: (mode: BackendMode) => void;
  benchState: BenchRunState;
  benchDurationSec: 15 | 60 | 180;
  onToggleBench: () => void;
  onSaveSnapshot: () => void;
  autoTuning: boolean;
  autoTuneMessage: string | null;
  onAutoTune: () => void;
  runsCount: number;
  hasLogErrors: boolean;
  onOpenCompare: () => void;
  onOpenLogs: () => void;
  onOpenSettings: () => void;
}

export function Dock({
  activeMode,
  onSelectMode,
  benchState,
  benchDurationSec,
  onToggleBench,
  onSaveSnapshot,
  autoTuning,
  autoTuneMessage,
  onAutoTune,
  runsCount,
  hasLogErrors,
  onOpenCompare,
  onOpenLogs,
  onOpenSettings,
}: DockProps) {
  const [collapsed, setCollapsed] = useState(false);
  const [moreOpen, setMoreOpen] = useState(false);
  const [dragOffsetY, setDragOffsetY] = useState(0);

  const dragStartRef = useRef<{ y: number; time: number; moved: boolean } | null>(null);

  const progressRatio = benchState.active
    ? Math.min(1, Math.max(0, benchState.elapsedSec / Math.max(1, benchState.totalSec)))
    : 0;
  const remainingSec = benchState.active
    ? Math.max(0, Math.ceil(benchState.totalSec - benchState.elapsedSec))
    : benchDurationSec;

  const ringRadius = 31;
  const ringCirc = 2 * Math.PI * ringRadius;
  const ringOffset = ringCirc * (1 - progressRatio);

  const handlePointerDown = (e: React.PointerEvent<HTMLButtonElement>) => {
    e.currentTarget.setPointerCapture(e.pointerId);
    dragStartRef.current = { y: e.clientY, time: performance.now(), moved: false };
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLButtonElement>) => {
    if (!dragStartRef.current) return;
    const dy = e.clientY - dragStartRef.current.y;
    if (Math.abs(dy) > 6) {
      dragStartRef.current.moved = true;
    }
    if (!collapsed && dy > 0) {
      setDragOffsetY(Math.min(72, dy));
    } else if (collapsed && dy < 0) {
      setDragOffsetY(Math.max(-48, dy));
    }
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLButtonElement>) => {
    if (!dragStartRef.current) return;
    const { y, time, moved } = dragStartRef.current;
    dragStartRef.current = null;
    setDragOffsetY(0);

    const dy = e.clientY - y;
    const dt = Math.max(1, performance.now() - time);
    const velocity = dy / dt;

    if (!moved) {
      setMoreOpen(false);
      setCollapsed((v) => !v);
      return;
    }

    if (!collapsed && (dy > 40 || velocity > 0.35)) {
      setMoreOpen(false);
      setCollapsed(true);
    } else if (collapsed && (dy < -32 || velocity < -0.3)) {
      setCollapsed(false);
    }
  };

  const handlePointerCancel = () => {
    dragStartRef.current = null;
    setDragOffsetY(0);
  };

  const captionText =
    autoTuning && autoTuneMessage
      ? autoTuneMessage
      : ENGINE_DESCRIPTIONS[activeMode];

  return (
    <nav
      aria-label="Camera inference dock"
      style={dragOffsetY !== 0 ? { transform: `translateY(${dragOffsetY}px)` } : undefined}
      className="pointer-events-auto relative mx-auto w-full max-w-2xl landscape:max-w-4xl transition-transform duration-200"
    >
      {/* Overflow popover for Snapshot & Logs */}
      {moreOpen && !collapsed && (
        <div
          role="menu"
          aria-label="Additional actions"
          className="hud-glass-strong absolute bottom-full right-1 mb-2 flex flex-col gap-1.5 rounded-2xl border border-[#F8FAFC]/15 p-2 shadow-2xl"
        >
          <button
            type="button"
            role="menuitem"
            onClick={() => {
              setMoreOpen(false);
              onSaveSnapshot();
            }}
            className="flex min-h-[44px] items-center gap-2.5 rounded-xl px-3 py-2 text-left text-xs font-medium text-[#F8FAFC] hover:bg-[#1E293B] active:opacity-80"
          >
            <BookmarkPlus className="h-4 w-4 text-[#22C55E]" aria-hidden="true" />
            <span>Save Snapshot · บันทึกค่าทันที</span>
          </button>

          <button
            type="button"
            role="menuitem"
            onClick={() => {
              setMoreOpen(false);
              onOpenLogs();
            }}
            className="flex min-h-[44px] items-center justify-between gap-2.5 rounded-xl px-3 py-2 text-left text-xs font-medium text-[#F8FAFC] hover:bg-[#1E293B] active:opacity-80"
          >
            <span className="flex items-center gap-2.5">
              <Terminal className="h-4 w-4 text-[#94A3B8]" aria-hidden="true" />
              <span>Diagnostic Logs · บันทึกระบบ</span>
            </span>
            {hasLogErrors && (
              <span
                aria-label="Has error logs"
                className="h-2 w-2 rounded-full bg-[#EF4444]"
              />
            )}
          </button>
        </div>
      )}

      <div className="hud-glass flex flex-col rounded-3xl border border-[#F8FAFC]/15 px-3 pb-2.5 pt-1 shadow-2xl landscape:py-1.5">
        {/* Drag handle row (overlapped -my-1.5 so touch box stays >= 44px while visual height is ~26px) */}
        <div className="flex items-center justify-center">
          <button
            type="button"
            onPointerDown={handlePointerDown}
            onPointerMove={handlePointerMove}
            onPointerUp={handlePointerUp}
            onPointerCancel={handlePointerCancel}
            aria-expanded={!collapsed}
            aria-label={collapsed ? 'Expand camera dock' : 'Collapse camera dock'}
            className="flex min-h-[44px] -my-2 w-28 touch-none items-center justify-center gap-1.5 text-[#94A3B8] focus-visible:outline-2 focus-visible:outline-[#22C55E]"
          >
            <span
              aria-hidden="true"
              className="h-1 w-9 rounded-full bg-[#94A3B8]/60"
            />
            {collapsed ? (
              <ChevronUp className="h-3.5 w-3.5" aria-hidden="true" />
            ) : (
              <ChevronDown className="h-3.5 w-3.5" aria-hidden="true" />
            )}
          </button>
        </div>

        {/* Collapsed View: Handle + Big Shutter Button only (portrait & landscape) */}
        {collapsed ? (
          <div className="mt-1 flex items-center justify-center">
            <button
              type="button"
              onClick={onToggleBench}
              aria-label={
                benchState.active
                  ? `Stop benchmark (${remainingSec}s remaining)`
                  : `Run ${benchDurationSec}s benchmark`
              }
              className="relative inline-flex h-[72px] w-[72px] items-center justify-center rounded-full focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#22C55E] active:scale-95 transition-transform"
            >
              <svg
                viewBox="0 0 72 72"
                className="pointer-events-none absolute inset-0 h-full w-full -rotate-90"
                aria-hidden="true"
              >
                <circle
                  cx="36"
                  cy="36"
                  r={ringRadius}
                  fill="none"
                  stroke="rgba(248,250,252,0.22)"
                  strokeWidth="4"
                />
                {benchState.active && (
                  <circle
                    cx="36"
                    cy="36"
                    r={ringRadius}
                    fill="none"
                    stroke="#EF4444"
                    strokeWidth="4"
                    strokeLinecap="round"
                    strokeDasharray={ringCirc}
                    strokeDashoffset={ringOffset}
                  />
                )}
              </svg>
              <span
                className={`flex h-[56px] w-[56px] items-center justify-center rounded-full transition-colors ${
                  benchState.active
                    ? 'bg-[#EF4444]/20 text-[#EF4444]'
                    : 'bg-[#F8FAFC] text-[#0F172A]'
                }`}
              >
                {benchState.active ? (
                  <Square className="h-5 w-5 fill-current" aria-hidden="true" />
                ) : (
                  <span className="font-mono-tabular text-[11px] font-bold">
                    {benchDurationSec}s
                  </span>
                )}
              </span>
            </button>
          </div>
        ) : (
          <div className="landscape-dock-row mt-1 flex flex-col gap-1.5">
            {/* Row 1: Auto button + Single horizontally scrollable engine selector */}
            <div className="flex items-center gap-2 min-w-0 flex-1">
              <button
                type="button"
                disabled={autoTuning}
                onClick={onAutoTune}
                aria-label="Auto-tune best backend for this device"
                className="inline-flex min-h-[44px] min-w-[44px] shrink-0 items-center justify-center gap-1.5 rounded-xl border border-[#22C55E]/50 bg-[#1E293B] px-3 text-xs font-semibold text-[#22C55E] active:opacity-80 disabled:opacity-60"
              >
                {autoTuning ? (
                  <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
                ) : (
                  <Gauge className="h-4 w-4" aria-hidden="true" />
                )}
                <span>{autoTuning ? 'Tuning' : 'Auto'}</span>
              </button>

              <div
                role="radiogroup"
                aria-label="Execution backend"
                className="pills-scroll-x snap-x-row flex flex-1 items-center gap-2 overflow-x-auto"
              >
                {MODE_ORDER.map((modeId) => {
                  const selected = activeMode === modeId;
                  return (
                    <button
                      key={modeId}
                      type="button"
                      role="radio"
                      aria-checked={selected}
                      onClick={() => onSelectMode(modeId)}
                      className={`snap-x-item min-h-[44px] min-w-[44px] shrink-0 rounded-xl border px-3 text-xs font-semibold whitespace-nowrap transition-opacity active:opacity-80 ${
                        selected
                          ? 'border-[#22C55E] bg-[#22C55E] text-[#0F172A]'
                          : 'border-[#475569]/80 bg-[#1E293B]/90 text-[#F8FAFC]'
                      }`}
                    >
                      {ENGINE_SHORT_NAMES[modeId]}
                    </button>
                  );
                })}
              </div>
            </div>

            {/* 1-line Thai+English description under engine chips (hidden in short landscape) */}
            <div className="landscape-compact-hidden truncate px-1 text-[11px] leading-4 text-[#94A3B8]">
              {captionText}
            </div>

            {/* Row 2: Results | 72px Shutter | Menu + Overflow */}
            <div className="landscape-dock-actions flex items-center justify-between gap-2">
              <button
                type="button"
                onClick={onOpenCompare}
                aria-label="Open benchmark results comparison"
                className="relative inline-flex min-h-[44px] min-w-[44px] items-center justify-center gap-1.5 rounded-2xl border border-[#475569]/80 bg-[#1E293B]/90 px-3 text-xs font-medium text-[#F8FAFC] active:opacity-80"
              >
                <BarChart3 className="h-4 w-4 text-[#94A3B8]" aria-hidden="true" />
                <span className="landscape-action-label">Results</span>
                {runsCount > 0 && (
                  <span className="font-mono-tabular flex h-4 min-w-[16px] items-center justify-center rounded-full bg-[#22C55E] px-1 text-[10px] font-bold text-[#0F172A]">
                    {runsCount}
                  </span>
                )}
              </button>

              {/* Center Big Shutter Button */}
              <div className="flex flex-col items-center">
                <button
                  type="button"
                  onClick={onToggleBench}
                  aria-label={
                    benchState.active
                      ? `Stop benchmark (${remainingSec}s remaining)`
                      : `Run ${benchDurationSec}s benchmark`
                  }
                  className="landscape-shutter relative inline-flex h-[72px] w-[72px] items-center justify-center rounded-full transition-transform active:scale-95 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#22C55E]"
                >
                  <svg
                    viewBox="0 0 72 72"
                    className="pointer-events-none absolute inset-0 h-full w-full -rotate-90"
                    aria-hidden="true"
                  >
                    <circle
                      cx="36"
                      cy="36"
                      r={ringRadius}
                      fill="none"
                      stroke="rgba(248,250,252,0.25)"
                      strokeWidth="4"
                    />
                    {benchState.active && (
                      <circle
                        cx="36"
                        cy="36"
                        r={ringRadius}
                        fill="none"
                        stroke="#EF4444"
                        strokeWidth="4"
                        strokeLinecap="round"
                        strokeDasharray={ringCirc}
                        strokeDashoffset={ringOffset}
                      />
                    )}
                  </svg>
                  <span
                    className={`landscape-shutter-inner flex h-[56px] w-[56px] items-center justify-center rounded-full transition-colors ${
                      benchState.active
                        ? 'bg-[#EF4444]/20 text-[#EF4444]'
                        : 'bg-[#F8FAFC] text-[#0F172A]'
                    }`}
                  >
                    {benchState.active ? (
                      <Square className="h-5 w-5 fill-current" aria-hidden="true" />
                    ) : (
                      <span className="h-4 w-4 rounded-full bg-[#22C55E]" aria-hidden="true" />
                    )}
                  </span>
                </button>
                <span className="landscape-compact-hidden font-mono-tabular mt-0.5 text-[11px] leading-3 text-[#94A3B8]">
                  {benchState.active
                    ? `Stop · ${remainingSec}s`
                    : `Benchmark ${benchDurationSec}s`}
                </span>
              </div>

              {/* Right: Menu + Overflow (...) */}
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={onOpenSettings}
                  aria-label="Open settings menu"
                  className="inline-flex min-h-[44px] min-w-[44px] items-center justify-center gap-1.5 rounded-2xl border border-[#475569]/80 bg-[#1E293B]/90 px-3 text-xs font-medium text-[#F8FAFC] active:opacity-80"
                >
                  <Settings className="h-4 w-4 text-[#94A3B8]" aria-hidden="true" />
                  <span className="landscape-action-label hidden min-[380px]:inline">Menu</span>
                </button>

                <button
                  type="button"
                  onClick={() => setMoreOpen((v) => !v)}
                  aria-expanded={moreOpen}
                  aria-haspopup="menu"
                  aria-label="More actions: snapshot and logs"
                  className="relative inline-flex min-h-[44px] min-w-[44px] items-center justify-center rounded-2xl border border-[#475569]/80 bg-[#1E293B]/90 text-[#F8FAFC] active:opacity-80"
                >
                  <MoreHorizontal className="h-4 w-4" aria-hidden="true" />
                  {hasLogErrors && (
                    <span
                      aria-hidden="true"
                      className="absolute right-2 top-2 h-2 w-2 rounded-full bg-[#EF4444]"
                    />
                  )}
                </button>
              </div>
            </div>
          </div>
        )}
      </div>
    </nav>
  );
}
