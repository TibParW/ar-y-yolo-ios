import type {
  BackendMode,
  Detection,
  FrameInferenceResult,
  InferenceRunner,
  RunnerInitOptions,
  VideoFrameInput,
} from '../../types/benchmark';

interface EdgeServerResponse {
  type?: string;
  ptsMs?: number;
  serverInferMs?: number;
  backend?: string;
  detections?: Detection[];
}

const HEADER_BYTES = 16;
const CONNECT_TIMEOUT_MS = 5000;
const FRAME_TIMEOUT_MS = 5000;

/**
 * Mode 5: Hybrid Edge Offload runner sending JPEG-compressed frames over WebSocket
 * to a local Mac/PC GPU/ANE server (`server/edge_server.mjs` or `server/yolo_edge_server.py`).
 */
export class EdgeWsRunner implements InferenceRunner {
  readonly mode: BackendMode = 'edge-ws';
  readonly label = 'Edge WS';

  private ws: WebSocket | null = null;
  private opts: RunnerInitOptions | null = null;
  private canvas: HTMLCanvasElement | null = null;
  private ctx: CanvasRenderingContext2D | null = null;
  private _activeEp = 'edge-ws';

  private pendingResolve: ((res: EdgeServerResponse) => void) | null = null;
  private pendingReject: ((err: Error) => void) | null = null;
  private pendingTimer: ReturnType<typeof setTimeout> | null = null;

  get activeEp(): string {
    return this._activeEp;
  }

  async init(opts: RunnerInitOptions): Promise<void> {
    this.opts = opts;
    this.canvas = document.createElement('canvas');
    this.ctx = this.canvas.getContext('2d');
    if (!this.ctx) {
      throw new Error('2D canvas context unavailable for JPEG encoding.');
    }

    await new Promise<void>((resolve, reject) => {
      const ws = new WebSocket(opts.edgeWsUrl);
      let settled = false;

      const timer = setTimeout(() => {
        if (settled) return;
        settled = true;
        try {
          ws.close();
        } catch {
          // ignore
        }
        reject(new Error(`Edge WebSocket timed out connecting to ${opts.edgeWsUrl}.`));
      }, CONNECT_TIMEOUT_MS);

      ws.onopen = () => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        this.ws = ws;
        this._activeEp = 'edge-ws (connected)';
        opts.onLog('INFO', `Edge WebSocket connected to ${opts.edgeWsUrl}.`);
        resolve();
      };

      ws.onerror = () => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        reject(
          new Error(
            `Failed to connect Edge WebSocket at ${opts.edgeWsUrl}. Start server/edge_server.mjs or server/yolo_edge_server.py.`
          )
        );
      };

      ws.onclose = () => {
        if (this.pendingReject) {
          const reject = this.pendingReject;
          this.clearPending();
          reject(new Error('Edge WebSocket closed while awaiting frame result.'));
        }
      };

      ws.onmessage = (event) => {
        if (typeof event.data !== 'string') return;
        try {
          const parsed = JSON.parse(event.data) as EdgeServerResponse;
          if (parsed.type === 'pong') return;
          if (this.pendingResolve) {
            const fn = this.pendingResolve;
            this.clearPending();
            fn(parsed);
          }
        } catch {
          // Ignore malformed messages
        }
      };
    });
  }

  async runFrame(input: VideoFrameInput): Promise<FrameInferenceResult> {
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN || !this.opts || !this.canvas || !this.ctx) {
      throw new Error('EdgeWsRunner is not connected.');
    }

    const t0 = performance.now();
    const maxDim = this.opts.inputSize;
    const scale = Math.min(1, maxDim / Math.max(1, input.width, input.height));
    const targetW = Math.max(1, Math.round(input.width * scale));
    const targetH = Math.max(1, Math.round(input.height * scale));

    if (this.canvas.width !== targetW || this.canvas.height !== targetH) {
      this.canvas.width = targetW;
      this.canvas.height = targetH;
    }

    this.ctx.drawImage(input.source, 0, 0, targetW, targetH);

    const blob = await new Promise<Blob>((resolve, reject) => {
      this.canvas?.toBlob(
        (b) => (b ? resolve(b) : reject(new Error('Canvas JPEG encoding returned null.'))),
        'image/jpeg',
        0.72
      );
    });

    const jpegBytes = new Uint8Array(await blob.arrayBuffer());
    const packet = new ArrayBuffer(HEADER_BYTES + jpegBytes.byteLength);
    const view = new DataView(packet);
    view.setFloat64(0, input.ptsMs, true);
    view.setUint32(8, this.opts.inputSize, true);
    view.setFloat32(12, this.opts.confThreshold, true);
    new Uint8Array(packet, HEADER_BYTES).set(jpegBytes);

    const t1 = performance.now();

    const response = await new Promise<EdgeServerResponse>((resolve, reject) => {
      if (!this.ws || this.ws.readyState !== WebSocket.OPEN) {
        reject(new Error('Edge WebSocket disconnected.'));
        return;
      }

      this.pendingResolve = resolve;
      this.pendingReject = reject;
      this.pendingTimer = setTimeout(() => {
        this.clearPending();
        reject(new Error('Edge WebSocket inference response timed out.'));
      }, FRAME_TIMEOUT_MS);

      this.ws.send(packet);
    });

    const t2 = performance.now();
    const rttMs = t2 - t1;
    const inferMs = typeof response.serverInferMs === 'number' ? response.serverInferMs : rttMs;
    if (response.backend) {
      this._activeEp = `edge:${response.backend}`;
    }

    const detections = Array.isArray(response.detections) ? response.detections : [];
    const t3 = performance.now();

    return {
      detections,
      preMs: t1 - t0,
      inferMs,
      postMs: t3 - t2,
      rttMs,
    };
  }

  async dispose(): Promise<void> {
    if (this.pendingReject) {
      const reject = this.pendingReject;
      this.clearPending();
      reject(new Error('EdgeWsRunner disposed.'));
    }

    const ws = this.ws;
    this.ws = null;
    this.canvas = null;
    this.ctx = null;
    this.opts = null;

    if (ws && (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING)) {
      ws.close();
    }
  }

  private clearPending(): void {
    if (this.pendingTimer !== null) {
      clearTimeout(this.pendingTimer);
      this.pendingTimer = null;
    }
    this.pendingResolve = null;
    this.pendingReject = null;
  }
}
