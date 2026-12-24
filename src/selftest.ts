import { createRunner } from './engine/runnerFactory';
import type { BackendMode, Detection, LogLevel } from './types/benchmark';

interface SelftestRunResult {
  mode: BackendMode;
  sourceKind: 'canvas' | 'video';
  activeEp: string;
  detectionsCount: number;
  topLabels: Array<{ label: string; score: number }>;
  preMs: number;
  inferMs: number;
  postMs: number;
  e2eMs: number;
  preprocessPath: string;
  error: string | null;
  logs: string[];
}

interface SelftestReport {
  done: boolean;
  adapter: {
    vendor: string;
    architecture: string;
    hasF16: boolean;
    available: boolean;
  };
  results: SelftestRunResult[];
}

declare global {
  interface Window {
    __selftest?: SelftestReport;
  }
}

function drawCover(
  ctx: CanvasRenderingContext2D,
  img: HTMLImageElement,
  w: number,
  h: number
): void {
  const scale = Math.max(w / img.naturalWidth, h / img.naturalHeight);
  const dw = img.naturalWidth * scale;
  const dh = img.naturalHeight * scale;
  const dx = (w - dw) / 2;
  const dy = (h - dh) / 2;
  ctx.fillStyle = '#000';
  ctx.fillRect(0, 0, w, h);
  ctx.drawImage(img, dx, dy, dw, dh);
}

async function runSingleCase(params: {
  mode: BackendMode;
  sourceKind: 'canvas' | 'video';
  source: HTMLCanvasElement | HTMLVideoElement;
  width: number;
  height: number;
  modelBytes: Uint8Array;
}): Promise<SelftestRunResult> {
  const { mode, sourceKind, source, width, height, modelBytes } = params;
  const logs: string[] = [];
  let preprocessPath = sourceKind === 'canvas' ? 'canvas-2d' : 'video';

  const onLog = (level: LogLevel, msg: string) => {
    const line = `[${level}] ${msg}`;
    logs.push(line);
    if (msg.includes('WGSL preprocess path active:')) {
      preprocessPath = msg.split('WGSL preprocess path active:')[1]?.replace('.', '').trim() || preprocessPath;
    }
  };

  const runner = createRunner(mode);
  try {
    await runner.init({
      modelBytes,
      modelName: 'yolo26n-fp32.onnx',
      inputSize: 640,
      confThreshold: 0.35,
      iouThreshold: 0.45,
      graphCapture: false,
      edgeWsUrl: '',
      onLog,
    });

    // 1 warmup frame
    await runner.runFrame({
      source,
      width,
      height,
      ptsMs: performance.now(),
    });

    let sumPre = 0;
    let sumInfer = 0;
    let sumPost = 0;
    let lastDetections: Detection[] = [];

    for (let i = 0; i < 3; i++) {
      const res = await runner.runFrame({
        source,
        width,
        height,
        ptsMs: performance.now(),
      });
      sumPre += res.preMs;
      sumInfer += res.inferMs;
      sumPost += res.postMs;
      lastDetections = res.detections;
    }

    const preMs = sumPre / 3;
    const inferMs = sumInfer / 3;
    const postMs = sumPost / 3;
    const topLabels = lastDetections
      .slice()
      .sort((a, b) => b.score - a.score)
      .slice(0, 6)
      .map((d) => ({ label: d.label, score: Number(d.score.toFixed(3)) }));

    const bracketMatch = runner.activeEp.match(/\[([^\]]+)\]/);
    if (bracketMatch?.[1]) {
      preprocessPath = bracketMatch[1];
    }

    return {
      mode,
      sourceKind,
      activeEp: runner.activeEp,
      detectionsCount: lastDetections.length,
      topLabels,
      preMs: Number(preMs.toFixed(2)),
      inferMs: Number(inferMs.toFixed(2)),
      postMs: Number(postMs.toFixed(2)),
      e2eMs: Number((preMs + inferMs + postMs).toFixed(2)),
      preprocessPath,
      error: null,
      logs: logs.slice(-20),
    };
  } catch (err) {
    const bracketMatch = runner.activeEp.match(/\[([^\]]+)\]/);
    if (bracketMatch?.[1]) {
      preprocessPath = bracketMatch[1];
    }

    return {
      mode,
      sourceKind,
      activeEp: runner.activeEp,
      detectionsCount: 0,
      topLabels: [],
      preMs: 0,
      inferMs: 0,
      postMs: 0,
      e2eMs: 0,
      preprocessPath,
      error: err instanceof Error ? err.message : String(err),
      logs: logs.slice(-20),
    };
  } finally {
    await runner.dispose().catch(() => {});
  }
}

async function main(): Promise<void> {
  const outEl = document.getElementById('output');

  const adapterInfo = {
    vendor: '',
    architecture: '',
    hasF16: false,
    available: false,
  };

  if (typeof navigator !== 'undefined' && navigator.gpu) {
    try {
      const adapter = await navigator.gpu.requestAdapter({
        powerPreference: 'high-performance',
      });
      if (adapter) {
        adapterInfo.available = true;
        adapterInfo.hasF16 = adapter.features?.has('shader-f16') ?? false;
        const info = (adapter as GPUAdapter & { info?: GPUAdapterInfo }).info;
        adapterInfo.vendor = info?.vendor ?? '';
        adapterInfo.architecture = info?.architecture ?? '';
      }
    } catch {
      adapterInfo.available = false;
    }
  }

  const img = new Image();
  img.src = `${import.meta.env.BASE_URL}samples/bus.jpg`;
  await new Promise<void>((resolve, reject) => {
    img.onload = () => resolve();
    img.onerror = () => reject(new Error('Failed to load /samples/bus.jpg'));
  });
  if (typeof img.decode === 'function') {
    await img.decode().catch(() => {});
  }

  const W = 1280;
  const H = 720;
  const canvas = document.createElement('canvas');
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext('2d');
  if (!ctx) {
    throw new Error('2D canvas context unavailable.');
  }
  drawCover(ctx, img, W, H);

  // Continuously redraw canvas so captureStream(30) feeds live frames to <video>
  let rafId = 0;
  let running = true;
  const tickDraw = () => {
    if (!running) return;
    drawCover(ctx, img, W, H);
    rafId = requestAnimationFrame(tickDraw);
  };
  rafId = requestAnimationFrame(tickDraw);

  const stream = canvas.captureStream(30);
  const video = document.createElement('video');
  video.muted = true;
  video.playsInline = true;
  video.autoplay = true;
  video.width = W;
  video.height = H;
  video.srcObject = stream;
  await video.play().catch(() => {});

  const waitStart = performance.now();
  while (
    (video.readyState < 2 || video.videoWidth === 0 || video.videoHeight === 0) &&
    performance.now() - waitStart < 5000
  ) {
    await new Promise((r) => setTimeout(r, 50));
  }

  const modelResp = await fetch(`${import.meta.env.BASE_URL}models/yolo26n-fp32.onnx`);
  if (!modelResp.ok) {
    throw new Error(`Failed to fetch /models/yolo26n-fp32.onnx (${modelResp.status})`);
  }
  const modelBytes = new Uint8Array(await modelResp.arrayBuffer());

  const results: SelftestRunResult[] = [];
  try {
    results.push(
      await runSingleCase({
        mode: 'webgpu-canvas',
        sourceKind: 'canvas',
        source: canvas,
        width: W,
        height: H,
        modelBytes,
      })
    );

    results.push(
      await runSingleCase({
        mode: 'webgpu-zerocopy',
        sourceKind: 'canvas',
        source: canvas,
        width: W,
        height: H,
        modelBytes,
      })
    );

    results.push(
      await runSingleCase({
        mode: 'webgpu-zerocopy',
        sourceKind: 'video',
        source: video,
        width: video.videoWidth || W,
        height: video.videoHeight || H,
        modelBytes,
      })
    );

    results.push(
      await runSingleCase({
        mode: 'wasm',
        sourceKind: 'canvas',
        source: canvas,
        width: W,
        height: H,
        modelBytes,
      })
    );
  } finally {
    running = false;
    cancelAnimationFrame(rafId);
    for (const track of stream.getTracks()) {
      track.stop();
    }
    video.srcObject = null;
  }

  const report: SelftestReport = {
    done: true,
    adapter: adapterInfo,
    results,
  };
  window.__selftest = report;
  if (outEl) {
    outEl.textContent = JSON.stringify(report, null, 2);
  }
}

main().catch((err) => {
  const report: SelftestReport = {
    done: true,
    adapter: { vendor: '', architecture: '', hasF16: false, available: false },
    results: [
      {
        mode: 'webgpu-canvas',
        sourceKind: 'canvas',
        activeEp: 'fatal',
        detectionsCount: 0,
        topLabels: [],
        preMs: 0,
        inferMs: 0,
        postMs: 0,
        e2eMs: 0,
        preprocessPath: 'none',
        error: err instanceof Error ? err.message : String(err),
        logs: [],
      },
    ],
  };
  window.__selftest = report;
  const outEl = document.getElementById('output');
  if (outEl) {
    outEl.textContent = JSON.stringify(report, null, 2);
  }
});
