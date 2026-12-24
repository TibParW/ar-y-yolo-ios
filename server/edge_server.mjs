#!/usr/bin/env node
/**
 * AR-y YOLO Lab — Node.js Edge Offload WebSocket Server
 *
 * Binary protocol (matches src/engine/runners/edgeWsRunner.ts):
 *   Incoming binary frame:
 *     [0..7]   Float64LE  ptsMs
 *     [8..11]  Uint32LE   inputSize (e.g. 320, 416, 480, 640)
 *     [12..15] Float32LE  confThreshold (0..1)
 *     [16..]   Uint8[]    raw JPEG bytes
 *
 *   Incoming text JSON:
 *     { "type": "ping", "t": number }  ->  { "type": "pong", "t": number }
 *
 *   Outgoing text JSON (per binary frame):
 *     {
 *       "ptsMs": number,
 *       "serverInferMs": number,
 *       "backend": "node-demo" | "onnxruntime-node",
 *       "detections": [{ "x1": number, "y1": number, "x2": number, "y2": number, "score": number, "classId": number, "label": string }]
 *     }
 *
 * Usage:
 *   node server/edge_server.mjs                 # Zero-setup deterministic demo mode on 0.0.0.0:8765
 *   node server/edge_server.mjs --port 8765     # Custom port (or PORT env var)
 *   node server/edge_server.mjs --model public/models/yolo26n-480-fp32.onnx
 */

import fs from 'node:fs';
import path from 'node:path';
import { performance } from 'node:perf_hooks';
import { WebSocketServer, WebSocket } from 'ws';

const COCO_CLASSES = [
  'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck',
  'boat', 'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench',
  'bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra',
  'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee',
  'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove',
  'skateboard', 'surfboard', 'tennis racket', 'bottle', 'wine glass', 'cup',
  'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange',
  'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
  'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse',
  'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink',
  'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear',
  'hair drier', 'toothbrush',
];

function parseArgs(argv) {
  const opts = {
    host: process.env.HOST || '0.0.0.0',
    port: Number(process.env.PORT) || 8765,
    model: null,
    demo: false,
    verbose: false,
    help: false,
  };

  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === '--help' || arg === '-h') {
      opts.help = true;
    } else if (arg === '--demo') {
      opts.demo = true;
    } else if (arg === '--verbose' || arg === '-v') {
      opts.verbose = true;
    } else if (arg === '--port' || arg === '-p') {
      opts.port = Number(argv[++i]);
    } else if (arg.startsWith('--port=')) {
      opts.port = Number(arg.slice('--port='.length));
    } else if (arg === '--host') {
      opts.host = argv[++i];
    } else if (arg.startsWith('--host=')) {
      opts.host = arg.slice('--host='.length);
    } else if (arg === '--model' || arg === '-m') {
      opts.model = argv[++i];
    } else if (arg.startsWith('--model=')) {
      opts.model = arg.slice('--model='.length);
    }
  }

  if (!Number.isInteger(opts.port) || opts.port <= 0 || opts.port > 65535) {
    throw new Error(`Invalid --port value: ${opts.port}`);
  }
  return opts;
}

function printHelp() {
  console.log(`AR-y YOLO Lab — Node.js Edge WebSocket Server

Usage:
  node server/edge_server.mjs [options]

Options:
  -p, --port <number>   Port to listen on (default: 8765 or PORT env)
      --host <addr>     Bind host (default: 0.0.0.0)
      --demo            Force zero-setup deterministic demo mode (default if no --model)
  -m, --model <path>    Optional ONNX model path (requires onnxruntime-node + sharp)
  -v, --verbose         Log per-frame inference timing
  -h, --help            Show this help message
`);
}

/**
 * Lightweight JPEG SOF marker parser to extract image dimensions without external deps.
 * Gracefully falls back when fed synthetic/dummy bytes during smoke tests.
 */
function parseJpegInfo(jpegBytes, fallbackSize) {
  let width = fallbackSize || 640;
  let height = fallbackSize || 480;
  let validJpeg = false;

  if (jpegBytes.byteLength >= 4 && jpegBytes[0] === 0xff && jpegBytes[1] === 0xd8) {
    validJpeg = true;
    let offset = 2;
    while (offset + 4 < jpegBytes.byteLength) {
      if (jpegBytes[offset] !== 0xff) {
        offset += 1;
        continue;
      }
      while (offset < jpegBytes.byteLength && jpegBytes[offset] === 0xff) {
        offset += 1;
      }
      if (offset >= jpegBytes.byteLength) break;
      const marker = jpegBytes[offset];
      offset += 1;

      if (marker === 0xd9 || marker === 0xda) break; // EOI or SOS
      if (marker === 0x00 || (marker >= 0xd0 && marker <= 0xd7)) continue;

      if (offset + 2 > jpegBytes.byteLength) break;
      const segmentLength = jpegBytes.readUInt16BE(offset);
      if (segmentLength < 2 || offset + segmentLength > jpegBytes.byteLength) break;

      const isSof =
        (marker >= 0xc0 && marker <= 0xc3) ||
        (marker >= 0xc5 && marker <= 0xc7) ||
        (marker >= 0xc9 && marker <= 0xcb) ||
        (marker >= 0xcd && marker <= 0xcf);

      if (isSof && segmentLength >= 7) {
        height = jpegBytes.readUInt16BE(offset + 3);
        width = jpegBytes.readUInt16BE(offset + 5);
        break;
      }
      offset += segmentLength;
    }
  }

  // Fast FNV-1a hash over up to 96 sampled bytes for deterministic frame variation
  let hash = 0x811c9dc5;
  const len = jpegBytes.byteLength;
  const step = Math.max(1, Math.floor(len / 96));
  for (let i = 0; i < len; i += step) {
    hash ^= jpegBytes[i];
    hash = Math.imul(hash, 0x01000193) >>> 0;
  }

  return { validJpeg, width, height, byteLength: len, hash };
}

function clamp01(v) {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

/**
 * Generates smooth, deterministic normalized [0..1] detections driven by ptsMs and frame hash.
 */
function runDemoInference(ptsMs, inputSize, confThreshold, jpegBytes) {
  const t0 = performance.now();
  const info = parseJpegInfo(jpegBytes, inputSize);
  const tSec = (Number.isFinite(ptsMs) ? ptsMs : Date.now()) / 1000;
  const hashOffset = (info.hash % 360) * (Math.PI / 180) * 0.05;

  const candidates = [
    {
      classId: 0,
      label: COCO_CLASSES[0],
      cx: 0.32 + 0.16 * Math.sin(tSec * 1.15 + hashOffset),
      cy: 0.48 + 0.12 * Math.cos(tSec * 0.9),
      w: 0.22,
      h: 0.44,
      score: 0.91 - 0.04 * Math.abs(Math.sin(tSec * 0.6)),
    },
    {
      classId: 63,
      label: COCO_CLASSES[63],
      cx: 0.68 + 0.14 * Math.cos(tSec * 0.85 + 1.2),
      cy: 0.56 + 0.10 * Math.sin(tSec * 1.35 + 0.5),
      w: 0.26,
      h: 0.22,
      score: 0.86 - 0.05 * Math.abs(Math.cos(tSec * 0.5)),
    },
    {
      classId: 41,
      label: COCO_CLASSES[41],
      cx: 0.50 + 0.22 * Math.sin(tSec * 1.65 + 2.4),
      cy: 0.72 + 0.08 * Math.cos(tSec * 1.1),
      w: 0.11,
      h: 0.16,
      score: 0.78 - 0.06 * Math.abs(Math.sin(tSec * 0.9)),
    },
    {
      classId: 67,
      label: COCO_CLASSES[67],
      cx: 0.22 + 0.10 * Math.cos(tSec * 1.9 + 0.8),
      cy: 0.28 + 0.09 * Math.sin(tSec * 1.4),
      w: 0.10,
      h: 0.17,
      score: 0.62 + 0.08 * Math.sin(tSec * 0.7),
    },
  ];

  const threshold = Number.isFinite(confThreshold) ? confThreshold : 0.25;
  const detections = [];
  for (const item of candidates) {
    if (item.score < threshold) continue;
    const x1 = clamp01(item.cx - item.w / 2);
    const y1 = clamp01(item.cy - item.h / 2);
    const x2 = clamp01(item.cx + item.w / 2);
    const y2 = clamp01(item.cy + item.h / 2);
    if (x2 <= x1 || y2 <= y1) continue;
    detections.push({
      x1: Number(x1.toFixed(4)),
      y1: Number(y1.toFixed(4)),
      x2: Number(x2.toFixed(4)),
      y2: Number(y2.toFixed(4)),
      score: Number(item.score.toFixed(4)),
      classId: item.classId,
      label: item.label,
    });
  }

  const serverInferMs = Number((performance.now() - t0).toFixed(3));
  return {
    ptsMs,
    serverInferMs,
    backend: 'node-demo',
    detections,
  };
}

function iou(a, b) {
  const ix1 = Math.max(a.x1, b.x1);
  const iy1 = Math.max(a.y1, b.y1);
  const ix2 = Math.min(a.x2, b.x2);
  const iy2 = Math.min(a.y2, b.y2);
  const inter = Math.max(0, ix2 - ix1) * Math.max(0, iy2 - iy1);
  if (inter <= 0) return 0;
  const areaA = Math.max(0, a.x2 - a.x1) * Math.max(0, a.y2 - a.y1);
  const areaB = Math.max(0, b.x2 - b.x1) * Math.max(0, b.y2 - b.y1);
  return inter / (areaA + areaB - inter + 1e-6);
}

function nms(boxes, iouThreshold = 0.45, maxDet = 100) {
  boxes.sort((a, b) => b.score - a.score);
  const kept = [];
  for (const box of boxes) {
    let suppressed = false;
    for (const prev of kept) {
      if (prev.classId === box.classId && iou(prev, box) > iouThreshold) {
        suppressed = true;
        break;
      }
    }
    if (!suppressed) {
      kept.push(box);
      if (kept.length >= maxDet) break;
    }
  }
  return kept;
}

function decodeYoloOnnxOutput(data, dims, letterbox, confThreshold) {
  const { scale, padX, padY, srcW, srcH, dstSize } = letterbox;
  const unmap = (val, pad, srcDim) => {
    const px = val <= 2.0 ? val * dstSize : val;
    return clamp01((px - pad) / scale / srcDim);
  };

  // Format A: [1, N, 6] end-to-end NMS-free (YOLO26n / YOLOv10n)
  if (dims.length === 3 && dims[2] === 6) {
    const n = dims[1];
    const results = [];
    for (let i = 0; i < n; i += 1) {
      const base = i * 6;
      const score = data[base + 4];
      if (!Number.isFinite(score) || score < confThreshold || score > 1.0001) continue;
      const classId = Math.round(data[base + 5]);
      const x1 = unmap(data[base], padX, srcW);
      const y1 = unmap(data[base + 1], padY, srcH);
      const x2 = unmap(data[base + 2], padX, srcW);
      const y2 = unmap(data[base + 3], padY, srcH);
      if (x2 <= x1 || y2 <= y1) continue;
      results.push({
        x1: Number(x1.toFixed(4)),
        y1: Number(y1.toFixed(4)),
        x2: Number(x2.toFixed(4)),
        y2: Number(y2.toFixed(4)),
        score: Number(score.toFixed(4)),
        classId,
        label: COCO_CLASSES[classId] || `cls_${classId}`,
      });
    }
    return results;
  }

  // Format B: [1, 4+C, N] (YOLOv8 / YOLO11)
  if (dims.length === 3 && dims[1] >= 5 && dims[1] < dims[2]) {
    const ch = dims[1];
    const n = dims[2];
    const numClasses = ch - 4;
    const raw = [];
    for (let i = 0; i < n; i += 1) {
      let bestScore = -1;
      let bestClass = 0;
      for (let c = 0; c < numClasses; c += 1) {
        const s = data[(4 + c) * n + i];
        if (s > bestScore) {
          bestScore = s;
          bestClass = c;
        }
      }
      if (!Number.isFinite(bestScore) || bestScore < confThreshold) continue;
      const cx = data[0 * n + i];
      const cy = data[1 * n + i];
      const w = data[2 * n + i];
      const h = data[3 * n + i];
      const x1 = unmap(cx - w / 2, padX, srcW);
      const y1 = unmap(cy - h / 2, padY, srcH);
      const x2 = unmap(cx + w / 2, padX, srcW);
      const y2 = unmap(cy + h / 2, padY, srcH);
      if (x2 <= x1 || y2 <= y1) continue;
      raw.push({
        x1: Number(x1.toFixed(4)),
        y1: Number(y1.toFixed(4)),
        x2: Number(x2.toFixed(4)),
        y2: Number(y2.toFixed(4)),
        score: Number(bestScore.toFixed(4)),
        classId: bestClass,
        label: COCO_CLASSES[bestClass] || `cls_${bestClass}`,
      });
    }
    return nms(raw);
  }

  return [];
}

async function createOnnxRunner(modelPath) {
  const resolved = path.resolve(modelPath);
  if (!fs.existsSync(resolved)) {
    throw new Error(`ONNX model file not found: ${resolved}`);
  }

  let ort;
  try {
    ort = await import('onnxruntime-node');
  } catch (err) {
    throw new Error(
      `Optional dependency "onnxruntime-node" is not installed (${err.message}).\n` +
        `Either:\n` +
        `  1) Run in zero-setup demo mode:  node server/edge_server.mjs --demo\n` +
        `  2) Use the Python GPU/CPU server: python server/yolo_edge_server.py --model "${modelPath}"\n` +
        `  3) Or install Node native deps:   npm install onnxruntime-node sharp`
    );
  }

  let sharpModule;
  try {
    sharpModule = (await import('sharp')).default;
  } catch (err) {
    throw new Error(
      `"onnxruntime-node" is installed, but JPEG decoding requires "sharp" (${err.message}).\n` +
        `Run "npm install sharp" or use "python server/yolo_edge_server.py --model ${modelPath}".`
    );
  }

  const session = await ort.InferenceSession.create(resolved);
  const inputName = session.inputNames[0];
  const outputName = session.outputNames[0];

  return async function runOnnx(ptsMs, inputSize, confThreshold, jpegBytes) {
    const t0 = performance.now();
    const meta = await sharpModule(jpegBytes).metadata();
    const srcW = meta.width || inputSize;
    const srcH = meta.height || inputSize;
    const scale = Math.min(inputSize / srcW, inputSize / srcH);
    const newW = Math.max(1, Math.round(srcW * scale));
    const newH = Math.max(1, Math.round(srcH * scale));
    const padX = Math.floor((inputSize - newW) / 2);
    const padY = Math.floor((inputSize - newH) / 2);

    const { data: rgbBuf } = await sharpModule(jpegBytes)
      .resize(newW, newH, { fit: 'fill' })
      .extend({
        top: padY,
        bottom: inputSize - newH - padY,
        left: padX,
        right: inputSize - newW - padX,
        background: { r: 114, g: 114, b: 114 },
      })
      .removeAlpha()
      .raw()
      .toBuffer({ resolveWithObject: true });

    const plane = inputSize * inputSize;
    const floatInput = new Float32Array(3 * plane);
    for (let i = 0; i < plane; i += 1) {
      floatInput[i] = rgbBuf[i * 3] / 255.0;
      floatInput[plane + i] = rgbBuf[i * 3 + 1] / 255.0;
      floatInput[2 * plane + i] = rgbBuf[i * 3 + 2] / 255.0;
    }

    const tensor = new ort.Tensor('float32', floatInput, [1, 3, inputSize, inputSize]);
    const outputs = await session.run({ [inputName]: tensor });
    const outTensor = outputs[outputName];
    const detections = decodeYoloOnnxOutput(
      outTensor.data,
      outTensor.dims,
      { scale, padX, padY, srcW, srcH, dstSize: inputSize },
      confThreshold
    );

    return {
      ptsMs,
      serverInferMs: Number((performance.now() - t0).toFixed(3)),
      backend: 'onnxruntime-node',
      detections,
    };
  };
}

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  if (opts.help) {
    printHelp();
    return;
  }

  let inferFrame = runDemoInference;
  let modeLabel = 'node-demo (zero-setup deterministic test detections)';

  if (opts.model && !opts.demo) {
    inferFrame = await createOnnxRunner(opts.model);
    modeLabel = `onnxruntime-node (${opts.model})`;
  }

  const wss = new WebSocketServer({ host: opts.host, port: opts.port });

  wss.on('listening', () => {
    console.log(`[edge_server] Listening on ws://${opts.host}:${opts.port} (paths: /, /ws, /ws-edge)`);
    console.log(`[edge_server] Backend: ${modeLabel}`);
  });

  wss.on('connection', (ws, req) => {
    const remote = req.socket.remoteAddress || 'unknown';
    const reqPath = req.url || '/';
    console.log(`[edge_server] Client connected: ${remote} ${reqPath}`);

    ws.on('message', async (raw, isBinary) => {
      if (ws.readyState !== WebSocket.OPEN) return;

      if (!isBinary) {
        try {
          const text = raw.toString('utf8');
          const msg = JSON.parse(text);
          if (msg && msg.type === 'ping') {
            ws.send(JSON.stringify({ type: 'pong', t: msg.t ?? Date.now() }));
          }
        } catch (err) {
          ws.send(JSON.stringify({ error: `Invalid JSON text message: ${err.message}` }));
        }
        return;
      }

      const buf = Buffer.isBuffer(raw) ? raw : Buffer.from(raw);
      if (buf.byteLength < 16) {
        ws.send(
          JSON.stringify({
            error: `Binary header too short (${buf.byteLength} bytes, expected >= 16 bytes)`,
          })
        );
        return;
      }

      const ptsMs = buf.readDoubleLE(0);
      const inputSize = buf.readUInt32LE(8) || 480;
      const confThreshold = buf.readFloatLE(12);
      const jpegBytes = buf.subarray(16);

      try {
        const result = await inferFrame(ptsMs, inputSize, confThreshold, jpegBytes);
        if (opts.verbose) {
          console.log(
            `[edge_server] pts=${ptsMs.toFixed(1)}ms size=${inputSize} bytes=${jpegBytes.byteLength} infer=${result.serverInferMs}ms dets=${result.detections.length}`
          );
        }
        if (ws.readyState === WebSocket.OPEN) {
          ws.send(JSON.stringify(result));
        }
      } catch (err) {
        if (ws.readyState === WebSocket.OPEN) {
          ws.send(JSON.stringify({ ptsMs, error: err.message, detections: [] }));
        }
      }
    });

    ws.on('close', () => {
      console.log(`[edge_server] Client disconnected: ${remote}`);
    });

    ws.on('error', (err) => {
      console.error(`[edge_server] Socket error (${remote}):`, err.message);
    });
  });

  const shutdown = () => {
    console.log('\n[edge_server] Shutting down...');
    wss.close(() => process.exit(0));
    setTimeout(() => process.exit(0), 1000).unref();
  };
  process.on('SIGINT', shutdown);
  process.on('SIGTERM', shutdown);
}

main().catch((err) => {
  console.error(`[edge_server] Fatal error: ${err.message}`);
  process.exit(1);
});
