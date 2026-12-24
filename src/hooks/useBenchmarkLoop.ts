import { useCallback, useEffect, useRef, useState } from 'react';
import {
  clearCachedProfile,
  getFallbackChain,
  loadCachedProfile,
  runAutoTuneProbe,
} from '../engine/autoSelector';
import { detectCapabilities } from '../engine/capabilities';
import {
  cacheModelBytes,
  clearModelCache,
  loadCachedModelBytes,
} from '../engine/opfsCache';
import { BACKEND_MODE_META, createRunner } from '../engine/runnerFactory';
import type {
  BackendMode,
  BenchmarkRunSummary,
  BenchSettings,
  Detection,
  DeviceCapabilities,
  FrameMetrics,
  InferenceRunner,
  InputResolution,
  LogEntry,
  LogLevel,
  ModelDescriptor,
  PrecisionKind,
} from '../types/benchmark';

const RUNS_STORAGE_KEY = 'ar-y-yolo-runs-v1';
const MAX_LOG_ENTRIES = 400;

interface FrameSample {
  timeMs: number;
  preMs: number;
  inferMs: number;
  postMs: number;
  e2eMs: number;
  aiFps: number;
  uiFps: number;
}

export interface BenchRunState {
  active: boolean;
  elapsedSec: number;
  totalSec: number;
  frames: number;
}

export type RunnerStatus = 'initializing' | 'ready' | 'error';

function getDefaultEdgeWsUrl(): string {
  if (typeof window === 'undefined' || !window.location?.host) {
    return 'ws://127.0.0.1:8765/ws-edge';
  }
  const proto = window.location.protocol === 'https:' ? 'wss://' : 'ws://';
  return `${proto}${window.location.host}/ws-edge`;
}

function inferPrecisionFromName(name: string): PrecisionKind {
  const lower = name.toLowerCase();
  if (lower.includes('int8') || lower.includes('q8') || lower.includes('uint8')) {
    return 'int8';
  }
  if (lower.includes('fp16') || lower.includes('f16')) {
    return 'fp16';
  }
  return 'fp32';
}

function percentile(sorted: number[], p: number): number {
  if (sorted.length === 0) return 0;
  const idx = Math.min(
    sorted.length - 1,
    Math.max(0, Math.ceil((p / 100) * sorted.length) - 1)
  );
  return sorted[idx];
}

function mean(values: number[]): number {
  if (values.length === 0) return 0;
  let sum = 0;
  for (let i = 0; i < values.length; i += 1) {
    sum += values[i];
  }
  return sum / values.length;
}

function loadStoredRuns(): BenchmarkRunSummary[] {
  try {
    const raw = localStorage.getItem(RUNS_STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function persistRuns(runs: BenchmarkRunSummary[]): void {
  try {
    localStorage.setItem(RUNS_STORAGE_KEY, JSON.stringify(runs));
  } catch {
    // Ignore storage quota errors in restricted WebViews
  }
}

function createDefaultYolo26nDescriptor(): ModelDescriptor {
  const defaultUrl = `${import.meta.env.BASE_URL}models/yolo26n-fp32.onnx`;
  return {
    id: 'manifest:yolo26n-fp32:/models/yolo26n-fp32.onnx',
    name: 'YOLO26n (FP32 · Real COCO)',
    kind: 'manifest',
    precision: 'fp32',
    inputSize: 640,
    url: defaultUrl,
    bytes: undefined,
    isSynthetic: false,
  };
}

export function useBenchmarkLoop() {
  const [mode, setModeState] = useState<BackendMode>('webgpu-canvas');
  const [settings, setSettings] = useState<BenchSettings>(() => ({
    inputSize: 640,
    smoothOverlay: true,
    graphCapture: true,
    pacingFps: 0,
    confThreshold: 0.35,
    iouThreshold: 0.45,
    cameraSource: 'rear',
    edgeWsUrl: getDefaultEdgeWsUrl(),
    benchDurationSec: 60,
  }));

  const [model, setModel] = useState<ModelDescriptor>(() =>
    createDefaultYolo26nDescriptor()
  );
  const [manifestModels, setManifestModels] = useState<ModelDescriptor[]>([]);
  const [capabilities, setCapabilities] = useState<DeviceCapabilities | null>(null);
  const [runnerStatus, setRunnerStatus] = useState<RunnerStatus>('initializing');
  const [runnerError, setRunnerError] = useState<string | null>(null);
  const [activeEp, setActiveEp] = useState<string>('initializing');
  const [thermalDriftPct, setThermalDriftPct] = useState<number | null>(null);
  const [modelLoading, setModelLoading] = useState<boolean>(false);
  const [autoTuning, setAutoTuning] = useState<boolean>(false);
  const [autoTuneMessage, setAutoTuneMessage] = useState<string | null>(null);
  const [runnerReinitTick, setRunnerReinitTick] = useState<number>(0);
  const [cameraFallbackNotice, setCameraFallbackNotice] = useState<string | null>(null);
  const [slowdownNotice, setSlowdownNotice] = useState<string | null>(null);

  const [metrics, setMetrics] = useState<FrameMetrics>({
    mode: 'webgpu-canvas',
    timestamp: 0,
    preMs: 0,
    inferMs: 0,
    postMs: 0,
    e2eMs: 0,
    aiFps: 0,
    uiFps: 0,
    detectionsCount: 0,
  });

  const [runs, setRuns] = useState<BenchmarkRunSummary[]>(() => loadStoredRuns());
  const [logs, setLogs] = useState<LogEntry[]>([]);
  const [benchState, setBenchState] = useState<BenchRunState>({
    active: false,
    elapsedSec: 0,
    totalSec: 60,
    frames: 0,
  });

  // High-frequency mutable refs for 60 FPS overlay & zero-overhead inference loop
  const latestDetectionsRef = useRef<Detection[]>([]);
  const detectionsVersionRef = useRef<number>(0);
  const uiFpsRef = useRef<number>(60);

  const runnerRef = useRef<InferenceRunner | null>(null);
  const runnerStatusRef = useRef<RunnerStatus>('initializing');
  const isInferringRef = useRef<boolean>(false);
  const lastDispatchMsRef = useRef<number>(0);
  const lastMetricsEmitMsRef = useRef<number>(0);
  const userSelectedModeRef = useRef<boolean>(false);
  const userSelectedModelRef = useRef<boolean>(false);
  const autoTuningRef = useRef<boolean>(false);
  const capabilitiesRef = useRef<DeviceCapabilities | null>(null);
  const manifestModelsRef = useRef<ModelDescriptor[]>([]);
  const failedModesRef = useRef<Set<BackendMode>>(new Set());
  const consecutiveErrorsRef = useRef<number>(0);
  const slowWarnedRef = useRef<boolean>(false);

  const activeSourceRef = useRef<HTMLVideoElement | HTMLCanvasElement | null>(null);
  const sourceDimsRef = useRef<{ width: number; height: number }>({ width: 1280, height: 720 });
  const settingsRef = useRef(settings);
  const modeRef = useRef(mode);
  const modelRef = useRef(model);

  capabilitiesRef.current = capabilities;
  manifestModelsRef.current = manifestModels;
  settingsRef.current = settings;
  modeRef.current = mode;
  modelRef.current = model;

  // Rolling FPS & thermal drift buffers
  const aiTimestampsRef = useRef<number[]>([]);
  const rollingSamplesRef = useRef<FrameSample[]>([]);
  const warmupCounterRef = useRef<number>(0);
  const baselineStartMsRef = useRef<number>(0);
  const baselineSamplesRef = useRef<number[]>([]);
  const baselineE2eMsRef = useRef<number | null>(null);
  const thermalDriftRef = useRef<number | null>(null);

  // Active benchmark recording state
  const benchActiveRef = useRef<boolean>(false);
  const benchStartMsRef = useRef<number>(0);
  const benchSamplesRef = useRef<FrameSample[]>([]);
  const benchDurationRef = useRef<15 | 60 | 180>(60);

  // Serialized runner switch chain
  const initEpochRef = useRef<number>(0);
  const initChainRef = useRef<Promise<void>>(Promise.resolve());

  const addLog = useCallback((level: LogLevel, source: string, message: string) => {
    const entry: LogEntry = {
      id: `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
      time: Date.now(),
      level,
      source,
      message,
    };
    setLogs((prev) => {
      const next = [...prev, entry];
      return next.length > MAX_LOG_ENTRIES ? next.slice(next.length - MAX_LOG_ENTRIES) : next;
    });
  }, []);

  const clearLogs = useCallback(() => {
    setLogs([]);
  }, []);

  const setMode = useCallback(
    (nextMode: BackendMode) => {
      userSelectedModeRef.current = true;
      failedModesRef.current.clear();
      consecutiveErrorsRef.current = 0;
      clearCachedProfile();
      addLog('INFO', 'autotune', `Manual override -> ${nextMode}; cleared cached Auto-Tune profile.`);
      setModeState(nextMode);
    },
    [addLog]
  );

  const pickNextFallbackMode = useCallback((failedMode: BackendMode): BackendMode | null => {
    failedModesRef.current.add(failedMode);
    const chain = getFallbackChain(capabilitiesRef.current);
    return chain.find((candidate) => !failedModesRef.current.has(candidate)) ?? null;
  }, []);

  const updateSettings = useCallback((patch: Partial<BenchSettings>) => {
    setSettings((prev) => {
      const next = { ...prev, ...patch };
      if (patch.cameraSource && (patch.cameraSource === 'rear' || patch.cameraSource === 'front')) {
        setCameraFallbackNotice(null);
      }
      if (patch.pacingFps !== undefined && patch.pacingFps > 0) {
        setSlowdownNotice(null);
      }
      return next;
    });
  }, []);

  const handleCameraFallback = useCallback((reason: string) => {
    setCameraFallbackNotice(reason);
    setSettings((prev) =>
      prev.cameraSource === 'sample' ? prev : { ...prev, cameraSource: 'sample' }
    );
  }, []);

  const dismissCameraFallbackNotice = useCallback(() => {
    setCameraFallbackNotice(null);
  }, []);

  const dismissSlowdownNotice = useCallback(() => {
    setSlowdownNotice(null);
  }, []);

  const dismissAutoTuneMessage = useCallback(() => {
    setAutoTuneMessage(null);
  }, []);

  const dismissRunnerError = useCallback(() => {
    setRunnerError(null);
  }, []);

  const reportUiFps = useCallback((fps: number) => {
    uiFpsRef.current = fps;
  }, []);

  const loadRemoteModelBytes = useCallback(
    async (
      cacheKey: string,
      url: string,
      name: string,
      precision: PrecisionKind,
      kind: 'manifest' | 'url',
      inputSize: InputResolution
    ) => {
      setModelLoading(true);
      try {
        let bytes = await loadCachedModelBytes(cacheKey);
        if (bytes) {
          addLog('INFO', 'opfs', `Loaded ${name} from OPFS cache (${(bytes.byteLength / 1024).toFixed(1)} KB).`);
        } else {
          addLog('INFO', 'models', `Fetching model from ${url}...`);
          const res = await fetch(url);
          if (!res.ok) {
            throw new Error(`HTTP ${res.status} ${res.statusText}`);
          }
          const buf = await res.arrayBuffer();
          bytes = new Uint8Array(buf);
          const cached = await cacheModelBytes(cacheKey, bytes);
          addLog(
            'INFO',
            'models',
            `Downloaded ${name} (${(bytes.byteLength / 1024).toFixed(1)} KB)${cached ? ' & cached in OPFS' : ''}.`
          );
        }

        setSettings((prev) => (prev.inputSize === inputSize ? prev : { ...prev, inputSize }));
        setModel({
          id: cacheKey,
          name,
          kind,
          precision,
          inputSize,
          url,
          bytes,
          isSynthetic: false,
        });
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        addLog('ERROR', 'models', `Failed to load model ${name}: ${msg}`);
        throw err;
      } finally {
        setModelLoading(false);
      }
    },
    [addLog]
  );

  // Detect capabilities and load public/models/manifest.json on mount
  useEffect(() => {
    let cancelled = false;

    detectCapabilities()
      .then((caps) => {
        if (cancelled) return;
        capabilitiesRef.current = caps;
        setCapabilities(caps);
        addLog(
          'INFO',
          'caps',
          `WebGPU=${caps.hasWebGPU} (f16=${caps.hasShaderF16}), WebGL2=${caps.hasWebGL2}, COI=${caps.crossOriginIsolated}, Threads=${caps.hasWasmThreads}, OPFS=${caps.hasOPFS}, iOS=${caps.isIOS ? caps.iosVersion ?? 'yes' : 'no'}`
        );
        const cached = loadCachedProfile(caps);
        if (cached && !userSelectedModeRef.current) {
          addLog('INFO', 'autotune', `Applied cached Auto-Tune profile: ${cached.winner}`);
          setModeState(cached.winner);
        } else if (!caps.hasWebGPU && !userSelectedModeRef.current && modeRef.current === 'webgpu-canvas') {
          addLog(
            'WARN',
            'runner',
            'WebGPU unsupported in this browser — switching default mode to WASM.'
          );
          setModeState('wasm');
        }
      })
      .catch((err) => {
        if (cancelled) return;
        addLog('ERROR', 'caps', `Capability detection failed: ${String(err)}`);
      });

    fetch(`${import.meta.env.BASE_URL}models/manifest.json`)
      .then(async (res) => {
        if (!res.ok) return;
        const json = await res.json();
        if (cancelled || !Array.isArray(json)) return;
        const items: ModelDescriptor[] = json
          .filter(
            (item) =>
              item &&
              typeof item.name === 'string' &&
              (typeof item.url === 'string' || typeof item.file === 'string')
          )
          .map((item, idx) => {
            const resolvedUrl =
              typeof item.url === 'string'
                ? item.url
                : item.file.startsWith('/')
                  ? `${import.meta.env.BASE_URL}${item.file.slice(1)}`
                  : `${import.meta.env.BASE_URL}models/${item.file}`;
            return {
              id: typeof item.id === 'string' ? item.id : `manifest-${idx}`,
              name: item.name,
              kind: 'manifest' as const,
              precision:
                item.precision === 'fp16' || item.precision === 'int8' || item.precision === 'fp32'
                  ? item.precision
                  : inferPrecisionFromName(item.name),
              inputSize:
                item.inputSize === 320 ||
                item.inputSize === 416 ||
                item.inputSize === 480 ||
                item.inputSize === 640
                  ? item.inputSize
                  : 640,
              url: resolvedUrl,
              isSynthetic: false,
            };
          });
        setManifestModels(items);
        if (items.length > 0) {
          addLog('INFO', 'models', `Loaded ${items.length} model(s) from manifest.json.`);
          if (!userSelectedModelRef.current) {
            const defaultModel = items.find((m) => m.id === 'yolo26n-fp32') ?? items[0];
            const cacheKey = `manifest:${defaultModel.id}:${defaultModel.url}`;
            void loadRemoteModelBytes(
              cacheKey,
              defaultModel.url!,
              defaultModel.name,
              defaultModel.precision,
              'manifest',
              defaultModel.inputSize
            ).catch((err) => {
              const msg = err instanceof Error ? err.message : String(err);
              setRunnerStatus('error');
              runnerStatusRef.current = 'error';
              setRunnerError(`Failed to load ${defaultModel.name}: ${msg}`);
              setActiveEp('error');
            });
          }
        }
      })
      .catch(() => {
        if (!cancelled && !userSelectedModelRef.current) {
          void loadRemoteModelBytes(
            'manifest:yolo26n-fp32:/models/yolo26n-fp32.onnx',
            `${import.meta.env.BASE_URL}models/yolo26n-fp32.onnx`,
            'YOLO26n (FP32 · Real COCO)',
            'fp32',
            'manifest',
            640
          ).catch((err) => {
            const msg = err instanceof Error ? err.message : String(err);
            setRunnerStatus('error');
            runnerStatusRef.current = 'error';
            setRunnerError(`Failed to load YOLO26n (FP32 · Real COCO): ${msg}`);
            setActiveEp('error');
          });
        }
      });

    return () => {
      cancelled = true;
    };
  }, [addLog, loadRemoteModelBytes]);

  // Model switching helpers

  const selectManifestModel = useCallback(
    async (desc: ModelDescriptor) => {
      if (!desc.url) return;
      userSelectedModelRef.current = true;
      const cacheKey = `manifest:${desc.id}:${desc.url}`;
      await loadRemoteModelBytes(
        cacheKey,
        desc.url,
        desc.name,
        desc.precision,
        'manifest',
        desc.inputSize
      );
    },
    [loadRemoteModelBytes]
  );

  const uploadModelFile = useCallback(
    async (file: File) => {
      userSelectedModelRef.current = true;
      setModelLoading(true);
      try {
        const buf = await file.arrayBuffer();
        const bytes = new Uint8Array(buf);
        const cacheKey = `uploaded:${file.name}:${file.size}`;
        const cached = await cacheModelBytes(cacheKey, bytes);
        const precision = inferPrecisionFromName(file.name);
        addLog(
          'INFO',
          'models',
          `Loaded uploaded ONNX "${file.name}" (${(bytes.byteLength / (1024 * 1024)).toFixed(2)} MB, ${precision})${cached ? ' [OPFS cached]' : ''}.`
        );
        setModel({
          id: cacheKey,
          name: file.name,
          kind: 'uploaded',
          precision,
          inputSize: settingsRef.current.inputSize,
          bytes,
          isSynthetic: false,
        });
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        addLog('ERROR', 'models', `Upload failed: ${msg}`);
      } finally {
        setModelLoading(false);
      }
    },
    [addLog]
  );

  const loadModelFromUrl = useCallback(
    async (url: string) => {
      const trimmed = url.trim();
      if (!trimmed) return;
      userSelectedModelRef.current = true;
      const fileName = trimmed.split('/').pop()?.split('?')[0] || 'remote-model.onnx';
      const precision = inferPrecisionFromName(fileName);
      await loadRemoteModelBytes(
        `url:${trimmed}`,
        trimmed,
        fileName,
        precision,
        'url',
        settingsRef.current.inputSize
      );
    },
    [loadRemoteModelBytes]
  );

  const clearOpfsCache = useCallback(async () => {
    try {
      await clearModelCache();
      addLog('INFO', 'opfs', 'Cleared OPFS model cache.');
    } catch (err) {
      addLog('WARN', 'opfs', `Failed to clear OPFS cache: ${String(err)}`);
    }
  }, [addLog]);

  // Runner lifecycle: dispose old runner cleanly BEFORE initializing new runner
  useEffect(() => {
    const epoch = ++initEpochRef.current;
    const targetMode = mode;
    const targetModel = model;
    const targetInputSize = settings.inputSize;
    const targetConf = settings.confThreshold;
    const targetIou = settings.iouThreshold;
    const targetGraphCapture = settings.graphCapture;
    const targetEdgeWsUrl = settings.edgeWsUrl;

    // Reset thermal baseline & detections on runner/model switch
    warmupCounterRef.current = 0;
    baselineStartMsRef.current = 0;
    baselineSamplesRef.current = [];
    baselineE2eMsRef.current = null;
    thermalDriftRef.current = null;
    slowWarnedRef.current = false;
    setSlowdownNotice(null);
    setThermalDriftPct(null);
    aiTimestampsRef.current = [];
    rollingSamplesRef.current = [];
    latestDetectionsRef.current = [];
    detectionsVersionRef.current += 1;

    setRunnerStatus('initializing');
    runnerStatusRef.current = 'initializing';
    setRunnerError(null);
    setActiveEp(targetMode !== 'edge-ws' && !targetModel.bytes ? 'loading model' : 'initializing');

    const debounceTimer = window.setTimeout(() => {
      initChainRef.current = initChainRef.current.then(async () => {
        if (initEpochRef.current !== epoch || autoTuningRef.current) return;

        // Always dispose previous runner first
        if (runnerRef.current) {
          try {
            await runnerRef.current.dispose();
          } catch (disposeErr) {
            addLog('WARN', 'runner', `Dispose warning: ${String(disposeErr)}`);
          }
          runnerRef.current = null;
        }

        if (initEpochRef.current !== epoch || autoTuningRef.current) return;

        // Wait until real YOLO26n model bytes finish loading (except Edge WS which runs remotely)
        if (targetMode !== 'edge-ws' && !targetModel.bytes) {
          return;
        }

        const nextRunner = createRunner(targetMode);
        addLog(
          'INFO',
          'runner',
          `Initializing ${nextRunner.label} (${targetModel.name}, ${targetInputSize}x${targetInputSize})...`
        );

        try {
          const modelBytes = targetModel.bytes ?? new Uint8Array(0);

          await nextRunner.init({
            modelBytes,
            modelName: targetModel.name,
            inputSize: targetInputSize,
            confThreshold: targetConf,
            iouThreshold: targetIou,
            graphCapture: targetGraphCapture,
            edgeWsUrl: targetEdgeWsUrl,
            onLog: (level, msg) => addLog(level, targetMode, msg),
          });

          if (initEpochRef.current !== epoch || autoTuningRef.current) {
            await nextRunner.dispose().catch(() => {});
            return;
          }

          runnerRef.current = nextRunner;
          runnerStatusRef.current = 'ready';
          consecutiveErrorsRef.current = 0;
          setRunnerStatus('ready');
          setRunnerError(null);
          setActiveEp(nextRunner.activeEp);
          addLog('INFO', 'runner', `Ready: ${nextRunner.label} [EP: ${nextRunner.activeEp}]`);
        } catch (err) {
          await nextRunner.dispose().catch(() => {});
          if (initEpochRef.current !== epoch || autoTuningRef.current) return;

          const msg = err instanceof Error ? err.message : String(err);
          runnerStatusRef.current = 'error';
          setRunnerStatus('error');
          setRunnerError(msg);
          setActiveEp('error');
          addLog('ERROR', targetMode, `Init failed: ${msg}`);

          if (targetMode !== 'edge-ws') {
            const fallbackMode = pickNextFallbackMode(targetMode);
            if (fallbackMode) {
              addLog(
                'WARN',
                'watchdog',
                `Auto-Fallback Watchdog: demoting ${targetMode} -> ${fallbackMode}`
              );
              setModeState(fallbackMode);
            }
          }
        }
      });
    }, 80);

    return () => {
      window.clearTimeout(debounceTimer);
    };
  }, [
    mode,
    model,
    settings.inputSize,
    settings.confThreshold,
    settings.iouThreshold,
    settings.graphCapture,
    settings.edgeWsUrl,
    runnerReinitTick,
    pickNextFallbackMode,
    addLog,
  ]);

  // Dispose active runner on unmount
  useEffect(() => {
    return () => {
      initEpochRef.current += 1;
      const r = runnerRef.current;
      runnerRef.current = null;
      if (r) {
        void r.dispose().catch(() => {});
      }
    };
  }, []);

  // Finalize and store a benchmark run summary
  const buildRunSummary = useCallback(
    (samples: FrameSample[], durationSec: number, notes: string): BenchmarkRunSummary | null => {
      if (samples.length === 0) return null;
      const e2eList = samples.map((s) => s.e2eMs).sort((a, b) => a - b);
      const currentMode = modeRef.current;
      const currentModel = modelRef.current;
      const currentSettings = settingsRef.current;

      const avgE2e = mean(samples.map((s) => s.e2eMs));
      const avgAiFps =
        mean(samples.map((s) => s.aiFps)) || (avgE2e > 0 ? 1000 / avgE2e : 0);

      return {
        id: `run-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
        mode: currentMode,
        modeLabel: BACKEND_MODE_META[currentMode].shortLabel,
        modelName: currentModel.name,
        precision: currentModel.precision,
        inputSize: currentSettings.inputSize,
        durationSec: Math.round(durationSec * 10) / 10,
        totalFrames: samples.length,
        avgAiFps: Math.round(avgAiFps * 10) / 10,
        avgUiFps: Math.round(mean(samples.map((s) => s.uiFps)) * 10) / 10,
        avgPreMs: Math.round(mean(samples.map((s) => s.preMs)) * 100) / 100,
        avgInferMs: Math.round(mean(samples.map((s) => s.inferMs)) * 100) / 100,
        avgPostMs: Math.round(mean(samples.map((s) => s.postMs)) * 100) / 100,
        avgE2eMs: Math.round(avgE2e * 100) / 100,
        p50E2eMs: Math.round(percentile(e2eList, 50) * 100) / 100,
        p95E2eMs: Math.round(percentile(e2eList, 95) * 100) / 100,
        thermalDriftPct:
          thermalDriftRef.current !== null
            ? Math.round(thermalDriftRef.current * 10) / 10
            : null,
        notes,
        isReference: false,
        createdAt: Date.now(),
      };
    },
    []
  );

  const appendRun = useCallback((summary: BenchmarkRunSummary) => {
    setRuns((prev) => {
      const next = [summary, ...prev];
      persistRuns(next);
      return next;
    });
  }, []);

  const stopBenchmark = useCallback(
    (savePartial = true) => {
      if (!benchActiveRef.current) return;
      benchActiveRef.current = false;
      const elapsedSec = Math.max(0.1, (performance.now() - benchStartMsRef.current) / 1000);
      const samples = benchSamplesRef.current;
      benchSamplesRef.current = [];
      setBenchState({
        active: false,
        elapsedSec: 0,
        totalSec: benchDurationRef.current,
        frames: 0,
      });

      if (savePartial && samples.length > 0) {
        const summary = buildRunSummary(
          samples,
          elapsedSec,
          `Timed ${benchDurationRef.current}s bench (${elapsedSec.toFixed(1)}s captured)`
        );
        if (summary) {
          appendRun(summary);
          addLog(
            'PERF',
            'bench',
            `Saved run [${summary.modeLabel}] ${summary.avgAiFps.toFixed(1)} AI FPS, P50=${summary.p50E2eMs.toFixed(1)}ms, P95=${summary.p95E2eMs.toFixed(1)}ms (${summary.totalFrames} frames).`
          );
        }
      }
    },
    [addLog, appendRun, buildRunSummary]
  );

  const startBenchmark = useCallback(() => {
    if (benchActiveRef.current) {
      stopBenchmark(true);
      return;
    }
    const dur = settingsRef.current.benchDurationSec;
    benchDurationRef.current = dur;
    benchStartMsRef.current = performance.now();
    benchSamplesRef.current = [];
    benchActiveRef.current = true;
    setBenchState({ active: true, elapsedSec: 0, totalSec: dur, frames: 0 });
    addLog('PERF', 'bench', `Started ${dur}s benchmark on ${BACKEND_MODE_META[modeRef.current].label}...`);
  }, [addLog, stopBenchmark]);

  const saveSnapshot = useCallback(() => {
    const samples =
      rollingSamplesRef.current.length > 0
        ? [...rollingSamplesRef.current]
        : [...benchSamplesRef.current];
    if (samples.length === 0) {
      addLog('WARN', 'bench', 'No inference frames recorded yet for snapshot.');
      return;
    }
    const spanSec =
      samples.length > 1
        ? Math.max(0.5, (samples[samples.length - 1].timeMs - samples[0].timeMs) / 1000)
        : 1;
    const summary = buildRunSummary(samples, spanSec, 'Instant 5s window snapshot');
    if (summary) {
      appendRun(summary);
      addLog(
        'PERF',
        'bench',
        `Snapshot saved [${summary.modeLabel}] ${summary.avgAiFps.toFixed(1)} AI FPS, E2E=${summary.avgE2eMs.toFixed(1)}ms.`
      );
    }
  }, [addLog, appendRun, buildRunSummary]);

  const addReferenceRun = useCallback(
    (refRun: Omit<BenchmarkRunSummary, 'id' | 'createdAt' | 'isReference'>) => {
      const full: BenchmarkRunSummary = {
        ...refRun,
        id: `ref-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
        isReference: true,
        createdAt: Date.now(),
      };
      appendRun(full);
      addLog('INFO', 'bench', `Added reference entry: ${full.modeLabel} (${full.avgE2eMs}ms).`);
    },
    [addLog, appendRun]
  );

  const deleteRun = useCallback((id: string) => {
    setRuns((prev) => {
      const next = prev.filter((r) => r.id !== id);
      persistRuns(next);
      return next;
    });
  }, []);

  const clearRuns = useCallback(() => {
    setRuns([]);
    persistRuns([]);
  }, []);

  // Benchmark countdown tick
  useEffect(() => {
    if (!benchState.active) return;
    const timer = window.setInterval(() => {
      if (!benchActiveRef.current) return;
      const elapsedSec = (performance.now() - benchStartMsRef.current) / 1000;
      const totalSec = benchDurationRef.current;
      if (elapsedSec >= totalSec) {
        stopBenchmark(true);
        return;
      }
      setBenchState({
        active: true,
        elapsedSec,
        totalSec,
        frames: benchSamplesRef.current.length,
      });
    }, 200);
    return () => window.clearInterval(timer);
  }, [benchState.active, stopBenchmark]);

  // Decoupled async frame listener registered via attachCamera
  const frameHandlerRef = useRef<(() => void) | null>(null);

  useEffect(() => {
    const onFrame = () => {
      const runner = runnerRef.current;
      const source = activeSourceRef.current;
      if (
        autoTuningRef.current ||
        !runner ||
        runnerStatusRef.current !== 'ready' ||
        !source ||
        isInferringRef.current
      ) {
        return;
      }

      if (source instanceof HTMLVideoElement) {
        if (source.readyState < 2 || source.videoWidth === 0 || source.videoHeight === 0) {
          return;
        }
      } else if (source.width === 0 || source.height === 0) {
        return;
      }

      const now = performance.now();
      const pacing = settingsRef.current.pacingFps;
      if (pacing > 0 && now - lastDispatchMsRef.current < 1000 / pacing) {
        return;
      }

      const width =
        source instanceof HTMLVideoElement ? source.videoWidth : source.width || sourceDimsRef.current.width;
      const height =
        source instanceof HTMLVideoElement ? source.videoHeight : source.height || sourceDimsRef.current.height;

      isInferringRef.current = true;
      lastDispatchMsRef.current = now;

      runner
        .runFrame({
          source,
          width,
          height,
          ptsMs: now,
        })
        .then((res) => {
          consecutiveErrorsRef.current = 0;
          const doneMs = performance.now();
          const e2eMs = res.preMs + res.inferMs + res.postMs;

          // Update shared detection ref for 60 FPS overlay canvas
          latestDetectionsRef.current = res.detections;
          detectionsVersionRef.current += 1;

          // Rolling 2s AI FPS
          const timestamps = aiTimestampsRef.current;
          timestamps.push(doneMs);
          while (timestamps.length > 1 && doneMs - timestamps[0] > 2000) {
            timestamps.shift();
          }
          const span = timestamps.length > 1 ? doneMs - timestamps[0] : 0;
          const aiFps =
            timestamps.length > 1 && span > 50
              ? ((timestamps.length - 1) * 1000) / span
              : e2eMs > 0
                ? 1000 / e2eMs
                : 0;

          const sample: FrameSample = {
            timeMs: doneMs,
            preMs: res.preMs,
            inferMs: res.inferMs,
            postMs: res.postMs,
            e2eMs,
            aiFps,
            uiFps: uiFpsRef.current,
          };

          const rolling = rollingSamplesRef.current;
          rolling.push(sample);
          while (rolling.length > 1 && doneMs - rolling[0].timeMs > 5000) {
            rolling.shift();
          }

          // Thermal drift calculation: skip 3 warmup frames, establish 5-10s baseline, compare vs rolling 5s
          warmupCounterRef.current += 1;
          if (warmupCounterRef.current > 3) {
            if (baselineStartMsRef.current === 0) {
              baselineStartMsRef.current = doneMs;
            }
            const sinceWarmup = doneMs - baselineStartMsRef.current;
            if (sinceWarmup <= 8000) {
              baselineSamplesRef.current.push(e2eMs);
              if (baselineSamplesRef.current.length >= 8 && sinceWarmup >= 4000) {
                baselineE2eMsRef.current = mean(baselineSamplesRef.current);
              }
            } else {
              if (baselineE2eMsRef.current === null && baselineSamplesRef.current.length >= 5) {
                baselineE2eMsRef.current = mean(baselineSamplesRef.current);
              }
              if (baselineE2eMsRef.current && baselineE2eMsRef.current > 0 && rolling.length >= 5) {
                const current5sAvg = mean(rolling.map((s) => s.e2eMs));
                const drift = ((current5sAvg - baselineE2eMsRef.current) / baselineE2eMsRef.current) * 100;
                thermalDriftRef.current = drift;
              }
            }

            if (
              sinceWarmup > 10000 &&
              rolling.length >= 10 &&
              settingsRef.current.pacingFps === 0 &&
              !slowWarnedRef.current &&
              mean(rolling.map((s) => s.e2eMs)) > 250
            ) {
              slowWarnedRef.current = true;
              const warnMsg =
                'Slow (>250ms): tap Auto to re-tune, cap FPS at 15, or switch to Edge.';
              setSlowdownNotice(warnMsg);
              addLog(
                'WARN',
                'watchdog',
                'Sustained latency >250ms detected; tap Auto-Tune to re-probe, enable 15 FPS Pacing Cap, or try Edge WS mode.'
              );
            }
          }

          if (benchActiveRef.current) {
            benchSamplesRef.current.push(sample);
          }

          // Throttle React HUD metrics updates to ~10 Hz and keep activeEp live
          if (doneMs - lastMetricsEmitMsRef.current >= 100) {
            lastMetricsEmitMsRef.current = doneMs;
            const liveEp = runnerRef.current?.activeEp;
            if (liveEp) {
              setActiveEp((prev) => (prev === liveEp ? prev : liveEp));
            }
            setThermalDriftPct(thermalDriftRef.current);
            setMetrics({
              mode: modeRef.current,
              timestamp: doneMs,
              preMs: res.preMs,
              inferMs: res.inferMs,
              postMs: res.postMs,
              e2eMs,
              rttMs: res.rttMs,
              aiFps,
              uiFps: uiFpsRef.current,
              detectionsCount: res.detections.length,
            });
          }
        })
        .catch((err) => {
          const msg = err instanceof Error ? err.message : String(err);
          const currentMode = modeRef.current;
          consecutiveErrorsRef.current += 1;
          addLog('ERROR', currentMode, `Frame inference failed: ${msg}`);
          runnerStatusRef.current = 'error';
          setRunnerStatus('error');
          setRunnerError(msg);

          if (currentMode !== 'edge-ws' && consecutiveErrorsRef.current >= 2) {
            const fallbackMode = pickNextFallbackMode(currentMode);
            if (fallbackMode) {
              addLog(
                'WARN',
                'watchdog',
                `Auto-Fallback Watchdog: demoting ${currentMode} -> ${fallbackMode}`
              );
              consecutiveErrorsRef.current = 0;
              setModeState(fallbackMode);
            }
          }
        })
        .finally(() => {
          isInferringRef.current = false;
        });
    };

    frameHandlerRef.current = onFrame;
    return () => {
      frameHandlerRef.current = null;
    };
  }, [addLog, pickNextFallbackMode]);

  const runAutoTune = useCallback(async () => {
    if (autoTuningRef.current) return;
    autoTuningRef.current = true;
    setAutoTuning(true);
    setAutoTuneMessage('Preparing Auto-Tune probe...');
    addLog('INFO', 'autotune', 'Starting Auto-Tune backend probe...');

    const task = initChainRef.current.then(async () => {
      try {
        // Wait for any in-flight frame to finish cleanly
        const waitStart = performance.now();
        while (isInferringRef.current && performance.now() - waitStart < 2500) {
          await new Promise((resolve) => window.setTimeout(resolve, 10));
        }

        if (runnerRef.current) {
          try {
            await runnerRef.current.dispose();
          } catch (disposeErr) {
            addLog('WARN', 'autotune', `Dispose warning: ${String(disposeErr)}`);
          }
          runnerRef.current = null;
        }

        runnerStatusRef.current = 'initializing';
        setRunnerStatus('initializing');
        setRunnerError(null);
        setActiveEp('auto-tuning');

        const caps = capabilitiesRef.current ?? (await detectCapabilities());
        capabilitiesRef.current = caps;
        setCapabilities(caps);

        let modelBytes = modelRef.current.bytes;
        const currentModel = modelRef.current;
        if (!modelBytes) {
          const url = currentModel.url ?? `${import.meta.env.BASE_URL}models/yolo26n-fp32.onnx`;
          const cacheKey = currentModel.id;
          let cachedBytes = await loadCachedModelBytes(cacheKey);
          if (!cachedBytes) {
            const res = await fetch(url);
            if (!res.ok) {
              throw new Error(`HTTP ${res.status} fetching ${url}`);
            }
            cachedBytes = new Uint8Array(await res.arrayBuffer());
            await cacheModelBytes(cacheKey, cachedBytes);
          }
          modelBytes = cachedBytes;
        }

        let probeSource: HTMLVideoElement | HTMLCanvasElement | null = activeSourceRef.current;
        let width = sourceDimsRef.current.width;
        let height = sourceDimsRef.current.height;

        const isVideoReady =
          probeSource instanceof HTMLVideoElement &&
          probeSource.readyState >= 2 &&
          probeSource.videoWidth > 0 &&
          probeSource.videoHeight > 0;
        const isCanvasReady =
          probeSource instanceof HTMLCanvasElement &&
          probeSource.width > 0 &&
          probeSource.height > 0;

        if (isVideoReady && probeSource instanceof HTMLVideoElement) {
          width = probeSource.videoWidth;
          height = probeSource.videoHeight;
        } else if (isCanvasReady && probeSource instanceof HTMLCanvasElement) {
          width = probeSource.width;
          height = probeSource.height;
        } else {
          const offscreen = document.createElement('canvas');
          offscreen.width = 640;
          offscreen.height = 640;
          const octx = offscreen.getContext('2d');
          if (octx) {
            const grad = octx.createLinearGradient(0, 0, 640, 640);
            grad.addColorStop(0, '#0F172A');
            grad.addColorStop(1, '#22C55E');
            octx.fillStyle = grad;
            octx.fillRect(0, 0, 640, 640);
            octx.fillStyle = '#F8FAFC';
            octx.fillRect(180, 180, 220, 220);
          }
          probeSource = offscreen;
          width = 640;
          height = 640;
        }

        const report = await runAutoTuneProbe({
          caps,
          modelBytes,
          modelName: currentModel.name,
          inputSize: settingsRef.current.inputSize,
          confThreshold: settingsRef.current.confThreshold,
          iouThreshold: settingsRef.current.iouThreshold,
          source: probeSource,
          width,
          height,
          onProgress: (msg) => setAutoTuneMessage(msg),
          onLog: (level, msg) => addLog(level, 'autotune', msg),
        });

        for (const c of report.candidates) {
          if (c.ok) {
            addLog(
              'PERF',
              'autotune',
              `Candidate ${c.mode}: E2E=${c.avgE2eMs.toFixed(1)}ms (Pre=${c.avgPreMs.toFixed(1)}ms, Infer=${c.avgInferMs.toFixed(1)}ms)`
            );
          } else {
            addLog('WARN', 'autotune', `Candidate ${c.mode} failed: ${c.error ?? 'rejected'}`);
          }
        }

        failedModesRef.current.clear();
        consecutiveErrorsRef.current = 0;
        userSelectedModeRef.current = true;
        setModeState(report.winner);

        if (currentModel.kind === 'manifest') {
          const targetId = `yolo26n-${report.recommendedPrecision}`;
          const matched = manifestModelsRef.current.find((m) => m.id === targetId);
          if (matched && matched.url && `manifest:${matched.id}:${matched.url}` !== currentModel.id) {
            await loadRemoteModelBytes(
              `manifest:${matched.id}:${matched.url}`,
              matched.url,
              matched.name,
              matched.precision,
              'manifest',
              matched.inputSize
            ).catch((err) => {
              addLog('WARN', 'autotune', `Could not switch manifest precision: ${String(err)}`);
            });
          }
        }

        const summaryText = `Winner: ${BACKEND_MODE_META[report.winner].shortLabel} (${report.recommendedPrecision.toUpperCase()})`;
        setAutoTuneMessage(summaryText);
        addLog('INFO', 'autotune', `Auto-Tune complete — ${summaryText}`);
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        setAutoTuneMessage(`Auto-Tune failed: ${msg}`);
        addLog('ERROR', 'autotune', `Auto-Tune failed: ${msg}`);
      } finally {
        autoTuningRef.current = false;
        setAutoTuning(false);
        setRunnerReinitTick((tick) => tick + 1);
      }
    });

    initChainRef.current = task;
    await task;
  }, [addLog, loadRemoteModelBytes]);

  const attachCamera = useCallback(
    (
      source: HTMLVideoElement | HTMLCanvasElement | null,
      dims: { width: number; height: number },
      registerListener: (listener: ((ptsMs: number) => void) | null) => void
    ) => {
      activeSourceRef.current = source;
      sourceDimsRef.current = dims;
      registerListener(() => {
        frameHandlerRef.current?.();
      });
      return () => {
        registerListener(null);
      };
    },
    []
  );

  return {
    mode,
    setMode,
    model,
    manifestModels,
    modelLoading,
    settings,
    updateSettings,
    capabilities,
    runnerStatus,
    runnerError,
    activeEp,
    metrics,
    thermalDriftPct,
    latestDetectionsRef,
    detectionsVersionRef,
    reportUiFps,
    runs,
    benchState,
    startBenchmark,
    stopBenchmark,
    saveSnapshot,
    addReferenceRun,
    deleteRun,
    clearRuns,
    logs,
    addLog,
    clearLogs,
    selectManifestModel,
    uploadModelFile,
    loadModelFromUrl,
    clearOpfsCache,
    cameraFallbackNotice,
    handleCameraFallback,
    dismissCameraFallbackNotice,
    slowdownNotice,
    dismissSlowdownNotice,
    dismissAutoTuneMessage,
    dismissRunnerError,
    attachCamera,
    autoTuning,
    autoTuneMessage,
    runAutoTune,
  };
}
