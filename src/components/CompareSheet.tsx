import { useMemo, useState } from 'react';
import {
  Check,
  Copy,
  Download,
  FileCode2,
  Plus,
  Smartphone,
  Trash2,
} from 'lucide-react';
import type {
  BenchmarkRunSummary,
  InputResolution,
  PrecisionKind,
} from '../types/benchmark';
import { BottomSheet } from './BottomSheet';

export interface CompareSheetProps {
  open: boolean;
  runs: BenchmarkRunSummary[];
  onClose: () => void;
  onAddReference: (
    refRun: Omit<BenchmarkRunSummary, 'id' | 'createdAt' | 'isReference'>
  ) => void;
  onDeleteRun: (id: string) => void;
  onClearRuns: () => void;
}

function downloadBlob(filename: string, mime: string, content: string): void {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

function escapeCsvCell(val: string | number | boolean | null | undefined): string {
  const s = val === null || val === undefined ? '' : String(val);
  if (s.includes(',') || s.includes('"') || s.includes('\n')) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

function buildCsv(runs: BenchmarkRunSummary[]): string {
  const headers = [
    'id',
    'isReference',
    'mode',
    'modeLabel',
    'modelName',
    'precision',
    'inputSize',
    'durationSec',
    'totalFrames',
    'avgAiFps',
    'avgUiFps',
    'avgPreMs',
    'avgInferMs',
    'avgPostMs',
    'avgE2eMs',
    'p50E2eMs',
    'p95E2eMs',
    'thermalDriftPct',
    'notes',
    'createdAt',
  ];
  const lines = [headers.join(',')];
  for (const r of runs) {
    lines.push(
      [
        r.id,
        Boolean(r.isReference),
        r.mode,
        r.modeLabel,
        r.modelName,
        r.precision,
        r.inputSize,
        r.durationSec,
        r.totalFrames,
        r.avgAiFps,
        r.avgUiFps,
        r.avgPreMs,
        r.avgInferMs,
        r.avgPostMs,
        r.avgE2eMs,
        r.p50E2eMs,
        r.p95E2eMs,
        r.thermalDriftPct,
        r.notes,
        new Date(r.createdAt).toISOString(),
      ]
        .map(escapeCsvCell)
        .join(',')
    );
  }
  return lines.join('\n');
}

function buildMarkdown(runs: BenchmarkRunSummary[]): string {
  const header =
    '| Mode | Model | Size | Avg AI FPS | P50 / P95 ms | Pre / Inf / Post ms | UI FPS | Thermal Drift | Notes |';
  const sep = '| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |';
  const rows = runs.map((r) => {
    const modeCol = r.isReference ? `${r.modeLabel} [REF]` : r.modeLabel;
    const pCol = `${r.p50E2eMs.toFixed(1)} / ${r.p95E2eMs.toFixed(1)}`;
    const pipCol = `${r.avgPreMs.toFixed(1)} / ${r.avgInferMs.toFixed(1)} / ${r.avgPostMs.toFixed(1)}`;
    const driftCol =
      r.thermalDriftPct === null
        ? '--'
        : `${r.thermalDriftPct >= 0 ? '+' : ''}${r.thermalDriftPct.toFixed(1)}%`;
    return `| ${modeCol} | ${r.modelName} (${r.precision}) | ${r.inputSize} | ${r.avgAiFps.toFixed(1)} | ${pCol} | ${pipCol} | ${r.avgUiFps.toFixed(0)} | ${driftCol} | ${r.notes} |`;
  });
  return [header, sep, ...rows].join('\n');
}

function formatDrift(pct: number | null): string {
  if (pct === null) return '--';
  return `${pct >= 0 ? '+' : ''}${pct.toFixed(1)}%`;
}

export function CompareSheet({
  open,
  runs,
  onClose,
  onAddReference,
  onDeleteRun,
  onClearRuns,
}: CompareSheetProps) {
  const [showRefForm, setShowRefForm] = useState(false);
  const [copiedMd, setCopiedMd] = useState(false);

  const [refLabel, setRefLabel] = useState('iPhone 17 Pro ANE Ref');
  const [refModel, setRefModel] = useState('YOLO26n CoreML');
  const [refPrecision, setRefPrecision] = useState<PrecisionKind>('fp16');
  const [refSize, setRefSize] = useState<InputResolution>(640);
  const [refInferMs, setRefInferMs] = useState('3.7');
  const [refE2eMs, setRefE2eMs] = useState('5.2');
  const [refAiFps, setRefAiFps] = useState('60.0');
  const [refNotes, setRefNotes] = useState('Published native CoreML / ANE baseline');

  const maxAiFps = useMemo(() => {
    let maxVal = 30;
    for (const r of runs) {
      if (r.avgAiFps > maxVal) maxVal = r.avgAiFps;
    }
    return maxVal;
  }, [runs]);

  const handleQuickPreset = () => {
    onAddReference({
      mode: 'webgpu-zerocopy',
      modeLabel: 'iPhone 17 Pro ANE Ref 3.7ms',
      modelName: 'YOLO26n CoreML (ANE)',
      precision: 'fp16',
      inputSize: 640,
      durationSec: 60,
      totalFrames: 3600,
      avgAiFps: 60.0,
      avgUiFps: 60.0,
      avgPreMs: 0.8,
      avgInferMs: 3.7,
      avgPostMs: 0.4,
      avgE2eMs: 4.9,
      p50E2eMs: 4.8,
      p95E2eMs: 5.9,
      thermalDriftPct: 0,
      notes: 'Reference CoreML ANE baseline (3.7ms infer, camera-capped 60 FPS)',
    });
  };

  const handleSubmitCustomRef = (e: React.FormEvent) => {
    e.preventDefault();
    const infer = Math.max(0.1, Number.parseFloat(refInferMs) || 3.7);
    const e2e = Math.max(infer, Number.parseFloat(refE2eMs) || infer);
    const fps = Math.max(1, Number.parseFloat(refAiFps) || 1000 / e2e);
    onAddReference({
      mode: 'webgpu-zerocopy',
      modeLabel: refLabel.trim() || 'CoreML Reference',
      modelName: refModel.trim() || 'YOLO CoreML',
      precision: refPrecision,
      inputSize: refSize,
      durationSec: 60,
      totalFrames: Math.round(fps * 60),
      avgAiFps: Math.round(fps * 10) / 10,
      avgUiFps: 60,
      avgPreMs: Math.round(Math.max(0, (e2e - infer) * 0.6) * 100) / 100,
      avgInferMs: infer,
      avgPostMs: Math.round(Math.max(0, (e2e - infer) * 0.4) * 100) / 100,
      avgE2eMs: e2e,
      p50E2eMs: e2e,
      p95E2eMs: Math.round(e2e * 1.15 * 100) / 100,
      thermalDriftPct: 0,
      notes: refNotes.trim() || 'Manual native CoreML reference',
    });
    setShowRefForm(false);
  };

  const handleCopyMarkdown = async () => {
    try {
      await navigator.clipboard.writeText(buildMarkdown(runs));
      setCopiedMd(true);
      window.setTimeout(() => setCopiedMd(false), 1800);
    } catch {
      // Clipboard unavailable
    }
  };

  const subtitle =
    runs.length > 0
      ? `${runs.length} recorded ${runs.length === 1 ? 'run' : 'runs'} vs Native CoreML`
      : 'Compare engine modes against Native CoreML';

  const footer = (
    <div className="flex flex-wrap items-center justify-between gap-2">
      <div className="flex flex-wrap items-center gap-2">
        <button
          type="button"
          disabled={runs.length === 0}
          onClick={() =>
            downloadBlob(`ar-y-bench-${Date.now()}.csv`, 'text/csv;charset=utf-8', buildCsv(runs))
          }
          className="inline-flex min-h-[44px] items-center gap-1.5 rounded-xl border border-[#475569] bg-[#1E293B] px-3 text-xs font-medium text-[#F8FAFC] active:bg-[#334155] disabled:opacity-40"
        >
          <Download className="h-4 w-4" aria-hidden="true" />
          <span>CSV</span>
        </button>

        <button
          type="button"
          disabled={runs.length === 0}
          onClick={() =>
            downloadBlob(
              `ar-y-bench-${Date.now()}.json`,
              'application/json',
              JSON.stringify(runs, null, 2)
            )
          }
          className="inline-flex min-h-[44px] items-center gap-1.5 rounded-xl border border-[#475569] bg-[#1E293B] px-3 text-xs font-medium text-[#F8FAFC] active:bg-[#334155] disabled:opacity-40"
        >
          <FileCode2 className="h-4 w-4" aria-hidden="true" />
          <span>JSON</span>
        </button>

        <button
          type="button"
          disabled={runs.length === 0}
          onClick={handleCopyMarkdown}
          className="inline-flex min-h-[44px] items-center gap-1.5 rounded-xl border border-[#475569] bg-[#1E293B] px-3 text-xs font-medium text-[#F8FAFC] active:bg-[#334155] disabled:opacity-40"
        >
          {copiedMd ? (
            <Check className="h-4 w-4 text-[#22C55E]" aria-hidden="true" />
          ) : (
            <Copy className="h-4 w-4" aria-hidden="true" />
          )}
          <span>{copiedMd ? 'Copied' : 'Copy MD'}</span>
        </button>
      </div>

      {runs.length > 0 && (
        <button
          type="button"
          onClick={onClearRuns}
          aria-label="Clear all recorded runs"
          className="inline-flex min-h-[44px] items-center gap-1.5 rounded-xl border border-[#EF4444]/50 bg-[#EF4444]/10 px-3 text-xs font-medium text-[#EF4444] active:bg-[#EF4444]/20"
        >
          <Trash2 className="h-4 w-4" aria-hidden="true" />
          <span>Clear</span>
        </button>
      )}
    </div>
  );

  return (
    <BottomSheet
      open={open}
      onClose={onClose}
      title="Benchmark comparison"
      subtitle={subtitle}
      footer={footer}
      maxHeightVh={88}
    >
      <div className="space-y-4 p-4">
        {/* Reference Actions */}
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={handleQuickPreset}
            className="inline-flex min-h-[44px] flex-1 items-center justify-center gap-1.5 rounded-xl border border-[#22C55E]/60 bg-[#22C55E]/15 px-3 text-xs font-semibold text-[#22C55E] active:bg-[#22C55E]/25 sm:flex-initial"
          >
            <Smartphone className="h-4 w-4 shrink-0" aria-hidden="true" />
            <span>Add Native CoreML Ref (3.7ms)</span>
          </button>
          <button
            type="button"
            onClick={() => setShowRefForm((v) => !v)}
            className="inline-flex min-h-[44px] items-center justify-center gap-1.5 rounded-xl border border-[#475569] bg-[#1E293B] px-3 text-xs font-medium text-[#F8FAFC] active:bg-[#334155]"
          >
            <Plus className="h-4 w-4" aria-hidden="true" />
            <span>Custom Ref</span>
          </button>
        </div>

        {/* Custom Reference Form */}
        {showRefForm && (
          <form
            onSubmit={handleSubmitCustomRef}
            className="grid grid-cols-1 gap-3 rounded-2xl border border-[#475569] bg-[#0F172A]/70 p-3.5 sm:grid-cols-2"
          >
            <label className="flex flex-col gap-1 text-xs text-[#94A3B8]">
              Reference label
              <input
                type="text"
                value={refLabel}
                onChange={(e) => setRefLabel(e.target.value)}
                className="min-h-[44px] rounded-xl border border-[#475569] bg-[#0F172A] px-3 text-xs text-[#F8FAFC]"
              />
            </label>
            <label className="flex flex-col gap-1 text-xs text-[#94A3B8]">
              Model name
              <input
                type="text"
                value={refModel}
                onChange={(e) => setRefModel(e.target.value)}
                className="min-h-[44px] rounded-xl border border-[#475569] bg-[#0F172A] px-3 text-xs text-[#F8FAFC]"
              />
            </label>
            <div className="flex flex-col gap-1 text-xs text-[#94A3B8]">
              <span>Precision &amp; size</span>
              <div className="flex gap-2">
                <select
                  value={refPrecision}
                  onChange={(e) => setRefPrecision(e.target.value as PrecisionKind)}
                  aria-label="Reference precision"
                  className="min-h-[44px] flex-1 rounded-xl border border-[#475569] bg-[#0F172A] px-2.5 text-xs text-[#F8FAFC]"
                >
                  <option value="fp16">fp16</option>
                  <option value="int8">int8</option>
                  <option value="fp32">fp32</option>
                </select>
                <select
                  value={refSize}
                  onChange={(e) => setRefSize(Number(e.target.value) as InputResolution)}
                  aria-label="Reference input size"
                  className="min-h-[44px] flex-1 rounded-xl border border-[#475569] bg-[#0F172A] px-2.5 text-xs text-[#F8FAFC]"
                >
                  <option value={320}>320</option>
                  <option value={416}>416</option>
                  <option value={480}>480</option>
                  <option value={640}>640</option>
                </select>
              </div>
            </div>
            <div className="flex flex-col gap-1 text-xs text-[#94A3B8]">
              <span>AI FPS / Infer ms / E2E ms</span>
              <div className="flex gap-2">
                <input
                  type="number"
                  step="0.1"
                  value={refAiFps}
                  onChange={(e) => setRefAiFps(e.target.value)}
                  aria-label="Reference AI FPS"
                  className="font-mono-tabular min-h-[44px] w-full rounded-xl border border-[#475569] bg-[#0F172A] px-2 text-xs text-[#F8FAFC]"
                />
                <input
                  type="number"
                  step="0.1"
                  value={refInferMs}
                  onChange={(e) => setRefInferMs(e.target.value)}
                  aria-label="Reference Infer ms"
                  className="font-mono-tabular min-h-[44px] w-full rounded-xl border border-[#475569] bg-[#0F172A] px-2 text-xs text-[#F8FAFC]"
                />
                <input
                  type="number"
                  step="0.1"
                  value={refE2eMs}
                  onChange={(e) => setRefE2eMs(e.target.value)}
                  aria-label="Reference E2E ms"
                  className="font-mono-tabular min-h-[44px] w-full rounded-xl border border-[#475569] bg-[#0F172A] px-2 text-xs text-[#F8FAFC]"
                />
              </div>
            </div>
            <label className="flex flex-col gap-1 text-xs text-[#94A3B8] sm:col-span-2">
              Notes
              <input
                type="text"
                value={refNotes}
                onChange={(e) => setRefNotes(e.target.value)}
                className="min-h-[44px] rounded-xl border border-[#475569] bg-[#0F172A] px-3 text-xs text-[#F8FAFC]"
              />
            </label>
            <div className="flex justify-end gap-2 sm:col-span-2">
              <button
                type="button"
                onClick={() => setShowRefForm(false)}
                className="min-h-[44px] rounded-xl border border-[#475569] bg-[#1E293B] px-4 text-xs font-medium text-[#94A3B8]"
              >
                Cancel
              </button>
              <button
                type="submit"
                className="min-h-[44px] rounded-xl bg-[#22C55E] px-4 text-xs font-semibold text-[#0F172A]"
              >
                Save reference
              </button>
            </div>
          </form>
        )}

        {runs.length === 0 ? (
          <div className="rounded-2xl border border-dashed border-[#475569] bg-[#0F172A]/50 px-4 py-8 text-center">
            <p className="text-sm font-medium text-[#F8FAFC]">No benchmark runs yet</p>
            <p className="mt-1 text-xs text-[#94A3B8]">
              กดปุ่มชัตเตอร์เพื่อเริ่มวัดผล หรือเพิ่มค่าอ้างอิง CoreML ด้านบน / Tap the shutter button to run a benchmark, or add a CoreML reference above.
            </p>
          </div>
        ) : (
          <>
            {/* Horizontal Bar Chart */}
            <div className="rounded-2xl border border-[#334155] bg-[#0F172A]/60 p-3.5">
              <div className="mb-2.5 flex items-center justify-between gap-2 text-xs">
                <span className="font-semibold text-[#F8FAFC]">Throughput (Avg AI FPS)</span>
                <span className="font-mono-tabular text-[#94A3B8]">
                  0 – {Math.ceil(maxAiFps)} FPS
                </span>
              </div>
              <div className="space-y-2.5">
                {runs.map((r) => {
                  const ratio = Math.min(1, Math.max(0.03, r.avgAiFps / maxAiFps));
                  return (
                    <div key={`bar-${r.id}`} className="space-y-1">
                      <div className="flex items-center justify-between gap-2 text-xs">
                        <div className="flex min-w-0 items-center gap-1.5">
                          {r.isReference && (
                            <span className="font-mono-tabular shrink-0 rounded border border-amber-400/40 bg-amber-400/15 px-1.5 py-0.5 text-[10px] font-semibold text-amber-300">
                              REF
                            </span>
                          )}
                          <span className="truncate font-medium text-[#F8FAFC]">{r.modeLabel}</span>
                        </div>
                        <span className="font-mono-tabular shrink-0 text-[#F8FAFC]">
                          {r.avgAiFps.toFixed(1)} fps
                        </span>
                      </div>
                      <div className="h-2 w-full overflow-hidden rounded-full bg-[#1E293B]">
                        <div
                          className={`h-full w-full origin-left rounded-full ${
                            r.isReference ? 'bg-amber-400' : 'bg-[#22C55E]'
                          }`}
                          style={{ transform: `scaleX(${ratio})` }}
                        />
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>

            {/* Mobile Card List (<640px) */}
            <div className="space-y-2.5 sm:hidden">
              {runs.map((r) => (
                <article
                  key={`card-${r.id}`}
                  className="rounded-2xl border border-[#334155] bg-[#0F172A]/70 p-3.5"
                >
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0">
                      <div className="flex items-center gap-1.5">
                        {r.isReference && (
                          <span className="font-mono-tabular shrink-0 rounded border border-amber-400/40 bg-amber-400/15 px-1.5 py-0.5 text-[10px] font-semibold text-amber-300">
                            REF
                          </span>
                        )}
                        <h3 className="truncate text-sm font-semibold text-[#F8FAFC]">
                          {r.modeLabel}
                        </h3>
                      </div>
                      <p className="truncate text-xs text-[#94A3B8]">
                        {r.modelName} ({r.precision.toUpperCase()}, {r.inputSize}px)
                      </p>
                    </div>

                    <div className="flex shrink-0 items-center gap-1">
                      <div className="text-right">
                        <div
                          className={`font-mono-tabular text-xl font-bold leading-none ${
                            r.isReference ? 'text-amber-300' : 'text-[#22C55E]'
                          }`}
                        >
                          {r.avgAiFps.toFixed(1)}
                        </div>
                        <div className="font-mono-tabular text-[10px] text-[#94A3B8]">AI FPS</div>
                      </div>
                      <button
                        type="button"
                        onClick={() => onDeleteRun(r.id)}
                        aria-label={`Delete benchmark run ${r.modeLabel}`}
                        className="inline-flex h-11 w-11 items-center justify-center rounded-xl text-[#94A3B8] active:bg-[#1E293B] active:text-[#EF4444]"
                      >
                        <Trash2 className="h-4 w-4" aria-hidden="true" />
                      </button>
                    </div>
                  </div>

                  <div className="mt-3 grid grid-cols-3 gap-2 border-t border-[#334155] pt-2.5 text-xs">
                    <div>
                      <div className="text-[11px] text-[#94A3B8]">P50 / P95</div>
                      <div className="font-mono-tabular font-medium text-[#F8FAFC]">
                        {r.p50E2eMs.toFixed(1)} / {r.p95E2eMs.toFixed(1)} ms
                      </div>
                    </div>
                    <div>
                      <div className="text-[11px] text-[#94A3B8]">Infer avg</div>
                      <div className="font-mono-tabular font-medium text-[#F8FAFC]">
                        {r.avgInferMs.toFixed(1)} ms
                      </div>
                    </div>
                    <div>
                      <div className="text-[11px] text-[#94A3B8]">Thermal</div>
                      <div
                        className={`font-mono-tabular font-medium ${
                          r.thermalDriftPct !== null && r.thermalDriftPct > 12
                            ? 'text-[#EF4444]'
                            : 'text-[#F8FAFC]'
                        }`}
                      >
                        {formatDrift(r.thermalDriftPct)}
                      </div>
                    </div>
                  </div>
                </article>
              ))}
            </div>

            {/* Desktop Table (>=640px) */}
            <div className="hidden overflow-x-auto rounded-2xl border border-[#334155] bg-[#0F172A]/70 sm:block">
              <table className="w-full border-collapse text-left text-xs">
                <thead>
                  <tr className="border-b border-[#334155] bg-[#1E293B] text-[11px] font-semibold text-[#94A3B8]">
                    <th className="px-3 py-2.5">Mode</th>
                    <th className="px-3 py-2.5">Model</th>
                    <th className="px-3 py-2.5 text-right">Size</th>
                    <th className="px-3 py-2.5 text-right">AI FPS</th>
                    <th className="px-3 py-2.5 text-right">P50 / P95 ms</th>
                    <th className="px-3 py-2.5 text-right">Pre / Inf / Post</th>
                    <th className="px-3 py-2.5 text-right">UI FPS</th>
                    <th className="px-3 py-2.5 text-right">Thermal</th>
                    <th className="px-3 py-2.5 text-right">Delete</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#334155]/70">
                  {runs.map((r) => (
                    <tr key={r.id}>
                      <td className="px-3 py-2.5 font-medium text-[#F8FAFC]">
                        <div className="flex items-center gap-1.5">
                          {r.isReference && (
                            <span className="font-mono-tabular rounded border border-amber-400/40 bg-amber-400/15 px-1.5 py-0.5 text-[10px] font-semibold text-amber-300">
                              REF
                            </span>
                          )}
                          <span>{r.modeLabel}</span>
                        </div>
                      </td>
                      <td className="px-3 py-2.5 text-[#94A3B8]">
                        <div className="max-w-[160px] truncate text-[#F8FAFC]">{r.modelName}</div>
                        <div className="font-mono-tabular text-[10px] uppercase">{r.precision}</div>
                      </td>
                      <td className="font-mono-tabular px-3 py-2.5 text-right text-[#F8FAFC]">
                        {r.inputSize}
                      </td>
                      <td className="font-mono-tabular px-3 py-2.5 text-right font-semibold text-[#22C55E]">
                        {r.avgAiFps.toFixed(1)}
                      </td>
                      <td className="font-mono-tabular px-3 py-2.5 text-right text-[#F8FAFC]">
                        {r.p50E2eMs.toFixed(1)} / {r.p95E2eMs.toFixed(1)}
                      </td>
                      <td className="font-mono-tabular px-3 py-2.5 text-right text-[#94A3B8]">
                        {r.avgPreMs.toFixed(1)} / {r.avgInferMs.toFixed(1)} / {r.avgPostMs.toFixed(1)}
                      </td>
                      <td className="font-mono-tabular px-3 py-2.5 text-right text-[#F8FAFC]">
                        {r.avgUiFps.toFixed(0)}
                      </td>
                      <td
                        className={`font-mono-tabular px-3 py-2.5 text-right ${
                          r.thermalDriftPct !== null && r.thermalDriftPct > 12
                            ? 'text-[#EF4444]'
                            : 'text-[#94A3B8]'
                        }`}
                      >
                        {formatDrift(r.thermalDriftPct)}
                      </td>
                      <td className="px-2 py-1.5 text-right">
                        <button
                          type="button"
                          onClick={() => onDeleteRun(r.id)}
                          aria-label={`Delete benchmark run ${r.modeLabel}`}
                          className="inline-flex h-11 w-11 items-center justify-center rounded-xl text-[#94A3B8] hover:text-[#EF4444]"
                        >
                          <Trash2 className="h-4 w-4" aria-hidden="true" />
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </>
        )}
      </div>
    </BottomSheet>
  );
}
