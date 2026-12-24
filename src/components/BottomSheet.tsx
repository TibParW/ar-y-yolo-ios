import { useCallback, useEffect, useId, useRef, useState } from 'react';
import { X } from 'lucide-react';

export interface BottomSheetProps {
  open: boolean;
  onClose: () => void;
  title: string;
  subtitle?: string;
  children: React.ReactNode;
  footer?: React.ReactNode;
  maxHeightVh?: number;
}

const EXIT_MS = 220;
const DISMISS_PX = 90;
const FLICK_PX_PER_MS = 0.6;

function prefersReducedMotion(): boolean {
  return (
    typeof window !== 'undefined' &&
    typeof window.matchMedia === 'function' &&
    window.matchMedia('(prefers-reduced-motion: reduce)').matches
  );
}

export function BottomSheet({
  open,
  onClose,
  title,
  subtitle,
  children,
  footer,
  maxHeightVh = 85,
}: BottomSheetProps) {
  const [mounted, setMounted] = useState(open);
  const [visible, setVisible] = useState(false);
  const [dragY, setDragY] = useState(0);
  const [dragging, setDragging] = useState(false);
  const drag = useRef<{ id: number; startY: number; lastY: number; lastT: number; v: number } | null>(
    null
  );
  const onCloseRef = useRef(onClose);
  onCloseRef.current = onClose;
  const titleId = useId();

  useEffect(() => {
    if (open) {
      setMounted(true);
      setDragY(0);
      if (prefersReducedMotion()) {
        setVisible(true);
        return;
      }
      const raf = requestAnimationFrame(() => requestAnimationFrame(() => setVisible(true)));
      return () => cancelAnimationFrame(raf);
    }
    setVisible(false);
    if (prefersReducedMotion()) {
      setMounted(false);
      return;
    }
    const t = window.setTimeout(() => setMounted(false), EXIT_MS);
    return () => window.clearTimeout(t);
  }, [open]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onCloseRef.current();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open]);

  const onPointerDown = useCallback((e: React.PointerEvent<HTMLDivElement>) => {
    if ((e.target as HTMLElement).closest('button')) return;
    drag.current = { id: e.pointerId, startY: e.clientY, lastY: e.clientY, lastT: e.timeStamp, v: 0 };
    e.currentTarget.setPointerCapture(e.pointerId);
    setDragging(true);
  }, []);

  const onPointerMove = useCallback((e: React.PointerEvent<HTMLDivElement>) => {
    const d = drag.current;
    if (!d || d.id !== e.pointerId) return;
    const dt = Math.max(1, e.timeStamp - d.lastT);
    d.v = (e.clientY - d.lastY) / dt;
    d.lastY = e.clientY;
    d.lastT = e.timeStamp;
    setDragY(Math.max(0, e.clientY - d.startY));
  }, []);

  const endDrag = useCallback((e: React.PointerEvent<HTMLDivElement>) => {
    const d = drag.current;
    if (!d || d.id !== e.pointerId) return;
    drag.current = null;
    setDragging(false);
    const dy = Math.max(0, e.clientY - d.startY);
    if (e.type !== 'pointercancel' && (dy > DISMISS_PX || (d.v > FLICK_PX_PER_MS && dy > 20))) {
      onCloseRef.current();
    } else {
      setDragY(0);
    }
  }, []);

  if (!mounted) return null;

  const animate = !prefersReducedMotion();
  const sheetTransform = visible ? `translateY(${dragY}px)` : 'translateY(100%)';
  const backdropOpacity = visible ? Math.max(0, 1 - dragY / 400) : 0;

  return (
    <div
      className="fixed inset-0 z-50 flex items-end justify-center sm:items-center sm:p-4"
      role="presentation"
    >
      <div
        aria-hidden="true"
        onClick={onClose}
        className="absolute inset-0 bg-[#0F172A]/75"
        style={{
          opacity: backdropOpacity,
          transition: animate && !dragging ? `opacity ${EXIT_MS}ms ease-out` : 'none',
        }}
      />
      <div
        role="dialog"
        aria-modal="true"
        aria-labelledby={titleId}
        className="relative flex w-full max-w-full flex-col rounded-t-3xl border border-b-0 border-[#475569] bg-[#1B2336] shadow-2xl sm:max-w-2xl sm:rounded-3xl sm:border-b"
        style={{
          maxHeight: `${maxHeightVh}dvh`,
          transform: sheetTransform,
          transition: animate && !dragging ? `transform ${EXIT_MS}ms cubic-bezier(0.32,0.72,0,1)` : 'none',
          willChange: 'transform',
        }}
      >
        {/* Drag zone: handle + header */}
        <div
          onPointerDown={onPointerDown}
          onPointerMove={onPointerMove}
          onPointerUp={endDrag}
          onPointerCancel={endDrag}
          className="shrink-0 cursor-grab select-none border-b border-[#334155]"
          style={{ touchAction: 'none' }}
        >
          <div className="flex justify-center pb-1 pt-2.5" aria-hidden="true">
            <span className="h-1.5 w-10 rounded-full bg-[#475569]" />
          </div>
          <div className="flex items-center justify-between gap-3 px-4 pb-2.5">
            <div className="min-w-0">
              <h2 id={titleId} className="truncate text-base font-semibold text-[#F8FAFC]">
                {title}
              </h2>
              {subtitle && <p className="truncate text-xs text-[#94A3B8]">{subtitle}</p>}
            </div>
            <button
              type="button"
              onClick={onClose}
              aria-label={`Close ${title}`}
              className="inline-flex h-11 w-11 shrink-0 items-center justify-center rounded-xl border border-[#475569] bg-[#1E293B] text-[#F8FAFC] active:bg-[#334155]"
            >
              <X className="h-5 w-5" aria-hidden="true" />
            </button>
          </div>
        </div>

        {/* Body: the only scroll area */}
        <div
          className="min-h-0 flex-1 overflow-y-auto"
          style={{
            overscrollBehavior: 'contain',
            touchAction: 'pan-y',
            WebkitOverflowScrolling: 'touch',
          }}
        >
          {children}
        </div>

        {footer && (
          <div className="shrink-0 border-t border-[#334155] bg-[#1B2336] px-4 py-3">{footer}</div>
        )}
        <div className="pb-safe shrink-0 sm:hidden" aria-hidden="true" />
      </div>
    </div>
  );
}
