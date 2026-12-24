import { useCallback, useEffect, useMemo, useState } from 'react';
import { AlertTriangle, ChevronUp, Info, RefreshCw, X } from 'lucide-react';
import { CameraStage } from './components/CameraStage';
import { CompareSheet } from './components/CompareSheet';
import { Dock } from './components/Dock';
import { LogDrawer } from './components/LogDrawer';
import { SettingsDrawer } from './components/SettingsDrawer';
import { StatsPanel } from './components/StatsPanel';
import { StatusPill } from './components/StatusPill';
import { useBenchmarkLoop } from './hooks/useBenchmarkLoop';
import { useCamera } from './hooks/useCamera';

type ActiveDrawer = 'none' | 'compare' | 'logs' | 'settings';

const CLEAN_VIEW_KEY = 'ar-y-clean-view-v1';
const HINT_DISMISSED_KEY = 'ar-y-hint-dismissed-v1';

function readStoredFlag(key: string): boolean {
  try {
    return localStorage.getItem(key) === '1';
  } catch {
    return false;
  }
}

function writeStoredFlag(key: string, val: boolean): void {
  try {
    localStorage.setItem(key, val ? '1' : '0');
  } catch {
    // Ignore storage restriction
  }
}

interface ToastItem {
  id: string;
  tone: 'error' | 'warn' | 'info';
  message: string;
  onDismiss: () => void;
  actionLabel?: string;
  onAction?: () => void;
}

export default function App() {
  const [activeDrawer, setActiveDrawer] = useState<ActiveDrawer>('none');
  const [statsOpen, setStatsOpen] = useState(false);
  const [cleanView, setCleanView] = useState(() => readStoredFlag(CLEAN_VIEW_KEY));
  const [hintDismissed, setHintDismissed] = useState(() =>
    readStoredFlag(HINT_DISMISSED_KEY)
  );

  const loop = useBenchmarkLoop();

  const camera = useCamera({
    sourceKind: loop.settings.cameraSource,
    onFallbackToSample: loop.handleCameraFallback,
    onLog: loop.addLog,
  });

  useEffect(() => {
    return loop.attachCamera(
      camera.activeSource,
      camera.dimensions,
      camera.registerFrameListener
    );
  }, [
    loop.attachCamera,
    camera.activeSource,
    camera.dimensions,
    camera.registerFrameListener,
  ]);

  // Sync --app-height to window.innerHeight inside requestAnimationFrame
  // to eliminate iOS Safari toolbar resize & rotation layout jank.
  useEffect(() => {
    let rafId = 0;

    const syncHeight = () => {
      if (rafId) cancelAnimationFrame(rafId);
      rafId = requestAnimationFrame(() => {
        document.documentElement.style.setProperty(
          '--app-height',
          `${window.innerHeight}px`
        );
      });
    };

    syncHeight();
    window.addEventListener('resize', syncHeight);
    window.addEventListener('orientationchange', syncHeight);
    window.visualViewport?.addEventListener('resize', syncHeight);

    return () => {
      if (rafId) cancelAnimationFrame(rafId);
      window.removeEventListener('resize', syncHeight);
      window.removeEventListener('orientationchange', syncHeight);
      window.visualViewport?.removeEventListener('resize', syncHeight);
    };
  }, []);

  const dismissHintForever = useCallback(() => {
    setHintDismissed((prev) => {
      if (!prev) writeStoredFlag(HINT_DISMISSED_KEY, true);
      return true;
    });
  }, []);

  const toggleCleanView = useCallback(() => {
    dismissHintForever();
    setStatsOpen(false);
    setCleanView((prev) => {
      const next = !prev;
      writeStoredFlag(CLEAN_VIEW_KEY, next);
      return next;
    });
  }, [dismissHintForever]);

  // Auto-dismiss transient non-error notices after ~6s
  useEffect(() => {
    if (!loop.cameraFallbackNotice) return;
    const id = window.setTimeout(loop.dismissCameraFallbackNotice, 6000);
    return () => window.clearTimeout(id);
  }, [loop.cameraFallbackNotice, loop.dismissCameraFallbackNotice]);

  useEffect(() => {
    if (!loop.slowdownNotice) return;
    const id = window.setTimeout(loop.dismissSlowdownNotice, 6000);
    return () => window.clearTimeout(id);
  }, [loop.slowdownNotice, loop.dismissSlowdownNotice]);

  useEffect(() => {
    if (loop.autoTuning || !loop.autoTuneMessage) return;
    const id = window.setTimeout(loop.dismissAutoTuneMessage, 6000);
    return () => window.clearTimeout(id);
  }, [loop.autoTuning, loop.autoTuneMessage, loop.dismissAutoTuneMessage]);

  const hasLogErrors = useMemo(
    () => loop.logs.some((entry) => entry.level === 'ERROR'),
    [loop.logs]
  );

  const handleRetryCamera = useCallback(() => {
    loop.dismissCameraFallbackNotice();
    if (
      loop.settings.cameraSource === 'sample' ||
      loop.settings.cameraSource === 'synthetic'
    ) {
      loop.updateSettings({ cameraSource: 'rear' });
    } else {
      camera.retryCamera();
    }
  }, [loop, camera]);

  // Build stacked toast list (max 2 visible in the top flow container)
  const visibleToasts = useMemo<ToastItem[]>(() => {
    const items: ToastItem[] = [];

    if (loop.runnerError) {
      items.push({
        id: 'runner-error',
        tone: 'error',
        message: loop.runnerError,
        onDismiss: loop.dismissRunnerError,
      });
    }

    if (loop.cameraFallbackNotice) {
      items.push({
        id: 'camera-fallback',
        tone: 'warn',
        message: loop.cameraFallbackNotice,
        onDismiss: loop.dismissCameraFallbackNotice,
        actionLabel: 'Retry',
        onAction: handleRetryCamera,
      });
    }

    if (loop.slowdownNotice) {
      items.push({
        id: 'slowdown',
        tone: 'warn',
        message: loop.slowdownNotice,
        onDismiss: loop.dismissSlowdownNotice,
      });
    }

    if (!loop.autoTuning && loop.autoTuneMessage) {
      items.push({
        id: 'autotune-result',
        tone: 'info',
        message: loop.autoTuneMessage,
        onDismiss: loop.dismissAutoTuneMessage,
      });
    }

    if (!hintDismissed && !cleanView) {
      items.push({
        id: 'onboarding-hint',
        tone: 'info',
        message: 'Tap video to hide · Swipe dock to collapse',
        onDismiss: dismissHintForever,
      });
    }

    return items.slice(0, 2);
  }, [
    loop.runnerError,
    loop.dismissRunnerError,
    loop.cameraFallbackNotice,
    loop.dismissCameraFallbackNotice,
    loop.slowdownNotice,
    loop.dismissSlowdownNotice,
    loop.autoTuning,
    loop.autoTuneMessage,
    loop.dismissAutoTuneMessage,
    hintDismissed,
    cleanView,
    dismissHintForever,
    handleRetryCamera,
  ]);

  return (
    <main className="relative h-full w-full overflow-hidden bg-[#0F172A] text-[#F8FAFC]">
      <CameraStage
        cameraSource={loop.settings.cameraSource}
        videoRef={camera.videoRef}
        syntheticCanvasRef={camera.syntheticCanvasRef}
        sourceDimensions={camera.dimensions}
        smoothOverlay={loop.settings.smoothOverlay}
        latestDetectionsRef={loop.latestDetectionsRef}
        detectionsVersionRef={loop.detectionsVersionRef}
        onUiFpsSample={loop.reportUiFps}
        onTapViewfinder={toggleCleanView}
      />

      {/* Tap-outside backdrop for StatsPanel */}
      {statsOpen && !cleanView && (
        <div
          aria-hidden="true"
          onClick={() => setStatsOpen(false)}
          className="fixed inset-0 z-10"
        />
      )}

      {/* Top flow container: Status Pill -> Stats Panel -> Toasts (max 2) */}
      <header
        className={`pointer-events-none fixed inset-x-0 top-0 z-20 flex flex-col items-center gap-2 pt-safe px-safe transition-[transform,opacity] duration-200 ${
          cleanView ? '-translate-y-full opacity-0' : 'translate-y-0 opacity-100'
        }`}
      >
        <StatusPill
          mode={loop.mode}
          runnerStatus={loop.runnerStatus}
          activeEp={loop.activeEp}
          aiFps={loop.metrics.aiFps}
          e2eMs={loop.metrics.e2eMs}
          expanded={statsOpen}
          onToggle={() => {
            dismissHintForever();
            setStatsOpen((v) => !v);
          }}
        />

        <StatsPanel
          open={statsOpen && !cleanView}
          metrics={loop.metrics}
          thermalDriftPct={loop.thermalDriftPct}
          activeEp={loop.activeEp}
          runnerStatus={loop.runnerStatus}
          modelName={loop.model.name}
          precision={loop.model.precision}
          inputSize={loop.settings.inputSize}
          cameraSource={loop.settings.cameraSource}
          videoFps={camera.videoFps}
          onClose={() => setStatsOpen(false)}
        />

        {visibleToasts.length > 0 && (
          <div className="flex w-full max-w-md flex-col gap-2">
            {visibleToasts.map((toast) => (
              <div
                key={toast.id}
                role="status"
                className={`hud-glass pointer-events-auto flex items-center justify-between gap-2 rounded-2xl border px-3 py-1 text-xs shadow-lg ${
                  toast.id === 'onboarding-hint' ? 'landscape-compact-hidden' : ''
                } ${
                  toast.tone === 'error'
                    ? 'border-[#EF4444]/70 text-[#F8FAFC]'
                    : toast.tone === 'warn'
                      ? 'border-amber-400/50 text-[#F8FAFC]'
                      : 'border-[#F8FAFC]/15 text-[#F8FAFC]'
                }`}
              >
                <div className="flex min-w-0 items-center gap-2">
                  {toast.tone === 'error' ? (
                    <AlertTriangle
                      className="h-4 w-4 shrink-0 text-[#EF4444]"
                      aria-hidden="true"
                    />
                  ) : toast.tone === 'warn' ? (
                    <AlertTriangle
                      className="h-4 w-4 shrink-0 text-amber-400"
                      aria-hidden="true"
                    />
                  ) : (
                    <Info
                      className="h-4 w-4 shrink-0 text-[#22C55E]"
                      aria-hidden="true"
                    />
                  )}
                  <span className="truncate text-[#F8FAFC]">{toast.message}</span>
                </div>

                <div className="flex shrink-0 items-center gap-1">
                  {toast.actionLabel && toast.onAction && (
                    <button
                      type="button"
                      onClick={toast.onAction}
                      className="inline-flex min-h-[44px] min-w-[44px] items-center justify-center gap-1 rounded-xl px-2.5 text-xs font-semibold text-[#22C55E] active:opacity-80"
                    >
                      <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
                      <span>{toast.actionLabel}</span>
                    </button>
                  )}
                  <button
                    type="button"
                    onClick={toast.onDismiss}
                    aria-label="Dismiss notification"
                    className="inline-flex min-h-[44px] min-w-[44px] items-center justify-center rounded-xl text-[#94A3B8] active:opacity-80"
                  >
                    <X className="h-4 w-4" aria-hidden="true" />
                  </button>
                </div>
              </div>
            ))}
          </div>
        )}
      </header>

      {/* Bottom flow container: Collapsible Camera Dock */}
      <div
        className={`pointer-events-none fixed inset-x-0 bottom-0 z-20 pb-safe px-safe transition-[transform,opacity] duration-200 ${
          cleanView ? 'translate-y-full opacity-0' : 'translate-y-0 opacity-100'
        }`}
      >
        <Dock
          activeMode={loop.mode}
          onSelectMode={(next) => {
            dismissHintForever();
            loop.setMode(next);
          }}
          benchState={loop.benchState}
          benchDurationSec={loop.settings.benchDurationSec}
          onToggleBench={() => {
            dismissHintForever();
            loop.startBenchmark();
          }}
          onSaveSnapshot={() => {
            dismissHintForever();
            loop.saveSnapshot();
          }}
          autoTuning={loop.autoTuning}
          autoTuneMessage={loop.autoTuneMessage}
          onAutoTune={() => {
            dismissHintForever();
            void loop.runAutoTune();
          }}
          runsCount={loop.runs.length}
          hasLogErrors={hasLogErrors}
          onOpenCompare={() => {
            dismissHintForever();
            setStatsOpen(false);
            setActiveDrawer('compare');
          }}
          onOpenLogs={() => {
            dismissHintForever();
            setStatsOpen(false);
            setActiveDrawer('logs');
          }}
          onOpenSettings={() => {
            dismissHintForever();
            setStatsOpen(false);
            setActiveDrawer('settings');
          }}
        />
      </div>

      {/* Tiny 44px edge handle to restore controls from Clean View */}
      {cleanView && (
        <div className="pointer-events-none fixed inset-x-0 bottom-0 z-30 flex justify-center pb-safe">
          <button
            type="button"
            onClick={toggleCleanView}
            aria-label="Show camera controls"
            className="hud-glass pointer-events-auto inline-flex min-h-[44px] min-w-[44px] items-center justify-center rounded-full border border-[#F8FAFC]/15 px-4 text-[#F8FAFC] opacity-80 shadow-lg active:opacity-100"
          >
            <ChevronUp className="h-5 w-5" aria-hidden="true" />
          </button>
        </div>
      )}

      <CompareSheet
        open={activeDrawer === 'compare'}
        runs={loop.runs}
        onClose={() => setActiveDrawer('none')}
        onAddReference={loop.addReferenceRun}
        onDeleteRun={loop.deleteRun}
        onClearRuns={loop.clearRuns}
      />

      <LogDrawer
        open={activeDrawer === 'logs'}
        logs={loop.logs}
        onClose={() => setActiveDrawer('none')}
        onClear={loop.clearLogs}
      />

      <SettingsDrawer
        open={activeDrawer === 'settings'}
        settings={loop.settings}
        model={loop.model}
        manifestModels={loop.manifestModels}
        modelLoading={loop.modelLoading}
        capabilities={loop.capabilities}
        onClose={() => setActiveDrawer('none')}
        onUpdateSettings={loop.updateSettings}
        onSelectManifest={loop.selectManifestModel}
        onUploadFile={loop.uploadModelFile}
        onLoadUrl={loop.loadModelFromUrl}
        onClearCache={loop.clearOpfsCache}
      />
    </main>
  );
}
