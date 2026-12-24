# AR-y YOLO Lab

Real-time Mobile Web YOLO Benchmark & Edge Offload Lab for **iPhone Safari (iOS PWA)** and desktop browsers.  
แล็บทดสอบประสิทธิภาพ **YOLO Object Detection บนเว็บเบราว์เซอร์ (iPhone Safari / WebGPU / WASM / Edge Offload)** เพื่อเทียบ Latency, FPS, Overhead การเตรียมภาพ และ **Thermal Drift** แบบเป็นระบบ

---

## 1. Quick Start & iPhone Safari Setup / เริ่มต้นใช้งานบนคอมพิวเตอร์และ iPhone

```powershell
npm install
npm run dev
```

Vite starts an **HTTPS** dev server on port `5173` (`@vitejs/plugin-basic-ssl`) with `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp` headers enabled (required for `SharedArrayBuffer` / multi-threaded WASM) plus a `/ws-edge` WebSocket proxy.

### เชื่อมต่อจาก iPhone Safari (Connect over LAN HTTPS + Add to Home Screen)

1. Connect your PC/Mac and iPhone to the same Wi-Fi network, then open **`https://<YOUR-LAN-IP>:5173`** in iPhone Safari.  
   เปิด Safari บน iPhone แล้วเข้าไปที่ **`https://<LAN-IP>:5173`** (ใช้ Wi-Fi วงเดียวกัน)
2. Accept the self-signed dev certificate once: tap **Show Details → Visit this Website** (**แสดงรายละเอียด → ไปยังเว็บไซต์นี้**).  
   กดยอมรับใบรับรอง HTTPS ชั่วคราว 1 ครั้ง (จำเป็นสำหรับการใช้กล้อง, `SharedArrayBuffer` และ `WSS`)
3. **(Recommended / แนะนำ)** Tap **Share → Add to Home Screen** (**แชร์ → เพิ่มไปยังหน้าจอโฮม**) and launch from the Home Screen icon.  
   การเปิดแบบ **PWA (Standalone)** จะได้หน้าจอเต็ม `viewport-fit=cover`, Safe Area, `Wake Lock` กันหน้าจอดับ และความเสถียรของ WebGPU/กล้องที่ดีกว่าแท็บปกติ
4. You can also test immediately on desktop without a camera or external `.onnx` file — the app includes a built-in **Synthetic YOLO ONNX** generator and **60 FPS Synthetic Test Scene**.

---

## 2. The 5 Benchmark Modes / โหมดทดสอบทั้ง 5 แบบ

| Mode ID | Label | What It Tests / สิ่งที่ใช้วัดผล |
| :--- | :--- | :--- |
| `webgpu-canvas` | **1 WebGPU (Canvas)** | ORT WebGPU EP + classic `<canvas>` `drawImage` & `getImageData` CPU pixel loop → `Float32Array`. Measures GPU inference alongside CPU readback overhead. |
| `webgpu-zerocopy` | **2 Zero-Copy** | ORT WebGPU EP sharing one `GPUDevice` (`ort.env.webgpu.device`), **WGSL compute shader** letterbox/normalize (`importExternalTexture` / `copyExternalImageToTexture` → `GPUBuffer`) + `ort.Tensor.fromGpuBuffer`. Eliminates CPU image readback and supports `shader-f16` & Graph Capture. |
| `webgl` | **3 WebGL2** | ORT WebGL2 execution provider fallback for older browsers or devices without WebGPU. |
| `wasm` | **4 WASM** | ORT WebAssembly CPU baseline (`SIMD` + multi-threaded `SharedArrayBuffer` enabled via COOP/COEP). |
| `edge-ws` | **5 Edge WS** | Hybrid Edge Offload: encodes JPEG frames, streams `[Float64 ptsMs \| Uint32 inputSize \| Float32 confThreshold \| JPEG]` over WebSocket, and measures network `rttMs` + `serverInferMs`. |

---

## 3. Edge Offload Server / รันเซิร์ฟเวอร์ประมวลผลบนคอมพิวเตอร์ (`edge-ws`)

Vite proxies `/ws-edge` → `ws://127.0.0.1:8765`, so iPhone Safari over `https://<LAN-IP>:5173` connects seamlessly to **`wss://<LAN-IP>:5173/ws-edge`** with zero mixed-content errors.

### Option A: Zero-setup Node.js Demo Server (ทดสอบระบบทันที ไม่ต้องลง Python)

```powershell
node server/edge_server.mjs
```

- Listens on `0.0.0.0:8765` (`--port` or `PORT` env configurable).
- Parses the binary frame header + JPEG bytes and returns smooth deterministic test detections (`backend: "node-demo"`).

### Option B: Real GPU/CPU Ultralytics YOLO Server (รันโมเดล YOLO จริงบน GPU/CPU)

```powershell
pip install ultralytics fastapi uvicorn opencv-python websockets
python server/yolo_edge_server.py --model yolo26n.pt --port 8765
```

- Auto-selects **`cuda` → `mps` → `cpu`** (override with `--device cuda|mps|cpu`, add `--half` for CUDA FP16).
- Accepts `/ws`, `/`, and `/ws-edge` with the exact same binary protocol and returns normalized `[0..1]` detections + `serverInferMs`.

---

## 4. Exporting Real YOLO `.onnx` Models / ส่งออกโมเดลจริง (`yolo26n`, `yolo11n`, `yolov8n`)

Install Python export tools:

```powershell
pip install ultralytics onnx onnxslim onnxconverter_common onnxruntime
```

Export models into `public/models/` and automatically update `public/models/manifest.json`:

```powershell
# Default: yolo26n @ 480px (FP32 + FP16)
python scripts/export_models.py

# Full matrix: multiple models, input sizes, and precisions
python scripts/export_models.py --model yolo26n yolo11n yolov8n --imgsz 320 480 640 --formats fp32 fp16 int8
```

- **Why `keep_io_types=True` for FP16?** `scripts/export_models.py` converts internal layers using `onnxconverter_common.float16.convert_float_to_float16(model, keep_io_types=True)` so model inputs/outputs stay `float32` (`Float32Array` / `GPUBuffer`) while WebGPU executes internal ops in FP16 (`shader-f16`).
- **INT8 note:** Dynamic `QUInt8` quantization targets CPU/WASM (`wasm` mode); WebGPU EP generally performs best with `FP16` or `FP32`.
- **Direct Upload:** You can also upload any `.onnx` model straight from your phone or PC inside the in-app **Settings** drawer (cached locally in browser **OPFS**).

---

## 5. Thermal Drift Comparison & Report Export / ทดสอบ Thermal Drift 60s–3 นาที และ Export ตาราง

1. Open **Settings** (ฟันเฟือง) and select:
   - **Benchmark Duration:** `60s` or `180s` (3 min) to capture iPhone thermal throttling over sustained load (`15s` for quick sanity checks).
   - **Input Size:** `320`, `416`, `480`, or `640`.
   - **Model:** Built-in Synthetic (`Light` / `Heavy`), `manifest.json` model, or uploaded `.onnx`.
2. Tap **Run Bench** for each mode (`webgpu-zerocopy`, `webgpu-canvas`, `wasm`, `edge-ws`) without moving the scene/phone stand.
3. Open **Compare** to inspect:
   - **Avg AI FPS**, **Avg UI FPS** (60 FPS decoupled HUD overlay), **Pre / Infer / Post ms**, **P50 & P95 E2E ms**, and **Thermal Drift %** (late-window latency change vs initial baseline).
   - Click **Add Native CoreML Reference** to insert a native iOS CoreML/ANE reference row for direct comparison.
   - Click **Export CSV**, **Export JSON**, or **Copy Markdown** to paste ready-made benchmark tables into reports or papers.
