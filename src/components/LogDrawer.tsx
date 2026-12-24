import { useMemo, useState } from 'react';
import { ArrowUpDown, Check, Copy, FileCode2, Trash2 } from 'lucide-react';
import type { LogEntry, LogLevel } from '../types/benchmark';
import { BottomSheet } from './BottomSheet';

export interface LogDrawerProps {
  open: boolean;
  logs: LogEntry[];
  onClose: () => void;
  onClear: () => void;
}

type FilterOption = 'ALL' | LogLevel;
const FILTERS: FilterOption[] = ['ALL', 'INFO', 'WARN', 'ERROR', 'PERF'];

function formatTime(ms: number): string {
  const d = new Date(ms);
  const hh = String(d.getHours()).padStart(2, '0');
  const mm = String(d.getMinutes()).padStart(2, '0');
  const ss = String(d.getSeconds()).padStart(2, '0');
  const mmm = String(d.getMilliseconds()).padStart(3, '0');
  return `${hh}:${mm}:${ss}.${mmm}`;
}

function levelBadgeClass(level: LogLevel): string {
  switch (level) {
    case 'ERROR':
      return 'border-[#EF4444]/60 bg-[#EF4444]/15 text-[#EF4444]';
    case 'WARN':
      return 'border-amber-400/50 bg-amber-400/15 text-amber-300';
    case 'PERF':
      return 'border-[#22C55E]/50 bg-[#22C55E]/15 text-[#22C55E]';
    default:
      return 'border-[#475569] bg-[#1E293B] text-[#94A3B8]';
  }
}

export function LogDrawer({ open, logs, onClose, onClear }: LogDrawerProps) {
  const [filter, setFilter] = useState<FilterOption>('ALL');
  const [newestFirst, setNewestFirst] = useState(true);
  const [copied, setCopied] = useState(false);

  const filtered = useMemo(() => {
    const list = filter === 'ALL' ? logs : logs.filter((entry) => entry.level === filter);
    return newestFirst ? [...list].reverse() : list;
  }, [logs, filter, newestFirst]);

  const handleCopy = async () => {
    const text = filtered
      .map((l) => `[${formatTime(l.time)}] [${l.level}] [${l.source}] ${l.message}`)
      .join('\n');
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1600);
    } catch {
      // Clipboard unavailable
    }
  };

  const handleExportJson = () => {
    const blob = new Blob([JSON.stringify(logs, null, 2)], {
      type: 'application/json',
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `ar-y-logs-${Date.now()}.json`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  };

  const footer = (
    <div className="flex flex-wrap items-center justify-between gap-2">
      <div className="flex items-center gap-2">
        <button
          type="button"
          onClick={handleCopy}
          disabled={filtered.length === 0}
          className="inline-flex min-h-[44px] items-center gap-1.5 rounded-xl border border-[#475569] bg-[#1E293B] px-3 text-xs font-medium text-[#F8FAFC] active:bg-[#334155] disabled:opacity-40"
        >
          {copied ? (
            <Check className="h-4 w-4 text-[#22C55E]" aria-hidden="true" />
          ) : (
            <Copy className="h-4 w-4" aria-hidden="true" />
          )}
          <span>{copied ? 'Copied' : 'Copy'}</span>
        </button>

        <button
          type="button"
          onClick={handleExportJson}
          disabled={logs.length === 0}
          className="inline-flex min-h-[44px] items-center gap-1.5 rounded-xl border border-[#475569] bg-[#1E293B] px-3 text-xs font-medium text-[#F8FAFC] active:bg-[#334155] disabled:opacity-40"
        >
          <FileCode2 className="h-4 w-4" aria-hidden="true" />
          <span>Export JSON</span>
        </button>
      </div>

      <button
        type="button"
        onClick={onClear}
        disabled={logs.length === 0}
        aria-label="Clear diagnostic logs"
        className="inline-flex min-h-[44px] items-center gap-1.5 rounded-xl border border-[#EF4444]/50 bg-[#EF4444]/10 px-3 text-xs font-medium text-[#EF4444] active:bg-[#EF4444]/20 disabled:opacity-40"
      >
        <Trash2 className="h-4 w-4" aria-hidden="true" />
        <span>Clear</span>
      </button>
    </div>
  );

  return (
    <BottomSheet
      open={open}
      onClose={onClose}
      title="Diagnostic logs"
      subtitle={`${filtered.length} of ${logs.length} entries`}
      footer={footer}
      maxHeightVh={86}
    >
      <div className="flex flex-col">
        {/* Level Filter Chips + Sort Order */}
        <div className="sticky top-0 z-10 flex items-center justify-between gap-2 border-b border-[#334155] bg-[#1B2336] px-4 py-2.5">
          <div className="pills-scroll-x flex min-w-0 flex-1 items-center gap-2 overflow-x-auto">
            {FILTERS.map((lvl) => {
              const active = filter === lvl;
              return (
                <button
                  key={lvl}
                  type="button"
                  onClick={() => setFilter(lvl)}
                  aria-pressed={active}
                  className={`font-mono-tabular min-h-[44px] shrink-0 rounded-xl border px-3 text-xs font-semibold transition-colors ${
                    active
                      ? 'border-[#22C55E] bg-[#22C55E]/20 text-[#22C55E]'
                      : 'border-[#475569] bg-[#1E293B] text-[#94A3B8]'
                  }`}
                >
                  {lvl}
                </button>
              );
            })}
          </div>

          <button
            type="button"
            onClick={() => setNewestFirst((v) => !v)}
            aria-pressed={newestFirst}
            aria-label={newestFirst ? 'Order: newest first' : 'Order: oldest first'}
            className="inline-flex min-h-[44px] shrink-0 items-center gap-1.5 rounded-xl border border-[#475569] bg-[#1E293B] px-3 text-xs font-medium text-[#F8FAFC] active:bg-[#334155]"
          >
            <ArrowUpDown className="h-3.5 w-3.5 text-[#94A3B8]" aria-hidden="true" />
            <span>{newestFirst ? 'Newest' : 'Oldest'}</span>
          </button>
        </div>

        {/* Log Stream */}
        <div className="font-mono-tabular bg-[#0F172A]/75 p-3 text-xs">
          {filtered.length === 0 ? (
            <div className="py-10 text-center text-[#94A3B8]">
              No log entries match "{filter}".
            </div>
          ) : (
            <ul className="space-y-1.5">
              {filtered.map((entry) => (
                <li
                  key={entry.id}
                  className="rounded-xl border border-[#334155]/70 bg-[#1B2336]/80 px-3 py-2"
                >
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="text-[11px] text-[#94A3B8]">{formatTime(entry.time)}</span>
                    <span
                      className={`rounded border px-1.5 py-0.5 text-[10px] font-semibold ${levelBadgeClass(
                        entry.level
                      )}`}
                    >
                      {entry.level}
                    </span>
                    <span className="text-[11px] font-semibold text-[#38BDF8]">
                      [{entry.source}]
                    </span>
                  </div>
                  <p className="mt-1 whitespace-pre-wrap break-words text-[#F8FAFC]">
                    {entry.message}
                  </p>
                </li>
              ))}
            </ul>
          )}
        </div>
      </div>
    </BottomSheet>
  );
}
