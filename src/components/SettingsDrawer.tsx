import { useEffect, useId, useRef, useState } from 'react';
import {
  Camera,
  ChevronDown,
  Cpu,
  Gauge,
  Link,
  Loader2,
  SlidersHorizontal,
  Trash2,
  Upload,
} from 'lucide-react';
import type {
  BenchSettings,
  DeviceCapabilities,
  InputResolution,
  ModelDescriptor,
  VideoSourceKind,
} from '../types/benchmark';
import { BottomSheet } from './BottomSheet';

export interface SettingsDrawerProps {
  open: boolean;
  settings: BenchSettings;
  model: ModelDescriptor;
  manifestModels: ModelDescriptor[];
  modelLoading: boolean;
  capabilities: DeviceCapabilities | null;
  onClose: () => void;
  onUpdateSettings: (patch: Partial<BenchSettings>) => void;
  onSelectManifest: (desc: ModelDescriptor) => Promise<void>;
  onUploadFile: (file: File) => Promise<void>;
  onLoadUrl: (url: string) => Promise<void>;
  onClearCache: () => Promise<void>;
}

const INPUT_RESOLUTIONS: InputResolution[] = [320, 416, 480, 640];
const DURATION_OPTIONS: Array<15 | 60 | 180> = [15, 60, 180];

const CAMERA_SELECT_OPTIONS: Array<{ value: VideoSourceKind; label: string }> = [
  { value: 'rear', label: 'Rear camera (กล้องหลัง)' },
  { value: 'front', label: 'Front camera (กล้องหน้า)' },
  { value: 'sample', label: 'Sample photo (bus.jpg) - test detection without a camera' },
  { value: 'synthetic', label: 'Moving test scene (ฉากทดสอบเคลื่อนไหว)' },
];

const PACING_SELECT_OPTIONS: Array<{ value: 0 | 10 | 15 | 20; label: string }> = [
  { value: 0, label: 'Unlimited (ไม่จำกัด)' },
  { value: 20, label: '20 FPS' },
  { value: 15, label: '15 FPS' },
  { value: 10, label: '10 FPS' },
];

function formatManifestOption(m: ModelDescriptor): string {
  const prec = m.precision.toUpperCase();
  if (m.precision === 'fp16') return `YOLO26n ${prec} - fastest on WebGPU`;
  if (m.precision === 'int8') return `YOLO26n ${prec} - fastest on WASM / older phones`;
  if (m.precision === 'fp32') return `YOLO26n ${prec} - most compatible`;
  return `${m.name} (${prec})`;
}

function getModelHint(model: ModelDescriptor, customMode: 'none' | 'file' | 'url'): string {
  if (customMode === 'file') {
    return 'อัปโหลดไฟล์ .onnx จากเครื่อง (เก็บลงแคช OPFS อัตโนมัติ) / Upload a local .onnx model.';
  }
  if (customMode === 'url') {
    return 'โหลดโมเดล .onnx จากลิงก์ HTTPS / Load an .onnx model from a direct URL.';
  }
  if (model.kind === 'uploaded' || model.kind === 'url') {
    return `Custom model: ${model.name} (${model.precision.toUpperCase()}, ${model.inputSize}px)`;
  }
  if (model.precision === 'fp16') {
    return 'FP16: best for WebGPU phones — เร็วและเหมาะกับ iPhone / WebGPU ที่สุด';
  }
  if (model.precision === 'int8') {
    return 'INT8: best for WASM/older phones — ขนาดเล็ก เบาสุดสำหรับ CPU';
  }
  return 'FP32: most compatible — เสถียรที่สุด ใช้ได้ทุกโหมด';
}

function SwitchRow({
  label,
  helper,
  checked,
  onToggle,
}: {
  label: string;
  helper: string;
  checked: boolean;
  onToggle: () => void;
}) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      onClick={onToggle}
      className="flex min-h-[44px] w-full items-center justify-between gap-3 rounded-xl border border-[#334155] bg-[#1E293B] px-3.5 py-2.5 text-left transition-colors active:bg-[#334155]"
    >
      <div className="min-w-0">
        <div className="text-sm font-medium text-[#F8FAFC]">{label}</div>
        <div className="text-xs text-[#94A3B8]">{helper}</div>
      </div>
      <span
        aria-hidden="true"
        className={`relative inline-flex h-7 w-12 shrink-0 items-center rounded-full border transition-colors ${
          checked
            ? 'border-[#22C55E] bg-[#22C55E]'
            : 'border-[#475569] bg-[#0F172A]'
        }`}
      >
        <span
          className={`inline-block h-5 w-5 rounded-full bg-[#F8FAFC] shadow transition-transform ${
            checked ? 'translate-x-6' : 'translate-x-1'
          }`}
        />
      </span>
    </button>
  );
}

function CapChip({ label, ok }: { label: string; ok: boolean }) {
  return (
    <div className="flex min-h-[44px] items-center justify-between gap-2 rounded-xl border border-[#334155] bg-[#0F172A]/80 px-2.5 py-2 text-xs">
      <span className="min-w-0 truncate text-[#F8FAFC]">{label}</span>
      <span
        className={`font-mono-tabular shrink-0 rounded-md px-1.5 py-0.5 text-[11px] font-semibold ${
          ok ? 'bg-[#22C55E]/20 text-[#22C55E]' : 'bg-[#334155] text-[#94A3B8]'
        }`}
      >
        {ok ? 'YES' : 'NO'}
      </span>
    </div>
  );
}

export function SettingsDrawer({
  open,
  settings,
  model,
  manifestModels,
  modelLoading,
  capabilities,
  onClose,
  onUpdateSettings,
  onSelectManifest,
  onUploadFile,
  onLoadUrl,
  onClearCache,
}: SettingsDrawerProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [customMode, setCustomMode] = useState<'none' | 'file' | 'url'>('none');
  const [urlInput, setUrlInput] = useState('');
  const [urlError, setUrlError] = useState<string | null>(null);

  const modelSelectId = useId();
  const cameraSelectId = useId();
  const pacingSelectId = useId();
  const wsInputId = useId();

  useEffect(() => {
    if (!open) return;
    if (model.kind === 'uploaded') setCustomMode('file');
    else if (model.kind === 'url') setCustomMode('url');
    else setCustomMode('none');
  }, [open, model.kind]);

  const matchedManifest = manifestModels.find(
    (m) => model.id === `manifest:${m.id}:${m.url}`
  );

  let selectValue = '';
  if (customMode === 'file') {
    selectValue = '__custom_file__';
  } else if (customMode === 'url') {
    selectValue = '__custom_url__';
  } else if (matchedManifest) {
    selectValue = matchedManifest.id;
  } else if (model.kind === 'uploaded') {
    selectValue = '__custom_file__';
  } else if (model.kind === 'url') {
    selectValue = '__custom_url__';
  } else if (manifestModels[0]) {
    selectValue = manifestModels[0].id;
  }

  const handleModelSelectChange = (e: React.ChangeEvent<HTMLSelectElement>) => {
    const val = e.target.value;
    setUrlError(null);
    if (val === '__custom_file__') {
      setCustomMode('file');
      return;
    }
    if (val === '__custom_url__') {
      setCustomMode('url');
      return;
    }
    setCustomMode('none');
    const chosen = manifestModels.find((m) => m.id === val);
    if (chosen) {
      void onSelectManifest(chosen);
    }
  };

  const handleFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    await onUploadFile(file);
  };

  const handleUrlSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setUrlError(null);
    if (!urlInput.trim()) return;
    try {
      await onLoadUrl(urlInput);
    } catch (err) {
      setUrlError(err instanceof Error ? err.message : String(err));
    }
  };

  const defaultWsUrl =
    typeof window !== 'undefined' && window.location?.host
      ? `${window.location.protocol === 'https:' ? 'wss://' : 'ws://'}${window.location.host}/ws-edge`
      : 'ws://127.0.0.1:8765/ws-edge';

  return (
    <BottomSheet
      open={open}
      onClose={onClose}
      title="Settings"
      subtitle={model.name}
    >
      <div className="divide-y divide-[#334155] px-4 py-2">
        {/* Model Group */}
        <section className="space-y-3 py-4 first:pt-2">
          <div className="flex items-center justify-between gap-2">
            <label htmlFor={modelSelectId} className="text-sm font-semibold text-[#F8FAFC]">
              Model
            </label>
            {modelLoading && (
              <span className="inline-flex items-center gap-1.5 text-xs text-[#22C55E]">
                <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
                Loading model...
              </span>
            )}
          </div>

          <div className="relative">
            <select
              id={modelSelectId}
              value={selectValue}
              onChange={handleModelSelectChange}
              disabled={modelLoading}
              className="min-h-[44px] w-full appearance-none rounded-xl border border-[#475569] bg-[#0F172A] pl-3.5 pr-10 text-sm text-[#F8FAFC] disabled:opacity-60"
            >
              {manifestModels.length === 0 && (
                <option value="" disabled>
                  Loading YOLO26n models...
                </option>
              )}
              {manifestModels.map((m) => (
                <option key={m.id} value={m.id}>
                  {formatManifestOption(m)}
                </option>
              ))}
              <option value="__custom_file__">Custom: upload .onnx file...</option>
              <option value="__custom_url__">Custom: load from URL...</option>
            </select>
            <ChevronDown
              className="pointer-events-none absolute right-3 top-1/2 h-4 w-4 -translate-y-1/2 text-[#94A3B8]"
              aria-hidden="true"
            />
          </div>

          <p className="text-xs text-[#94A3B8]">{getModelHint(model, customMode)}</p>

          {customMode === 'file' && (
            <div className="pt-1">
              <input
                ref={fileInputRef}
                type="file"
                accept=".onnx"
                onChange={handleFileChange}
                className="hidden"
              />
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                disabled={modelLoading}
                className="inline-flex min-h-[44px] w-full items-center justify-center gap-2 rounded-xl border border-[#475569] bg-[#1E293B] px-4 text-sm font-medium text-[#F8FAFC] active:bg-[#334155] disabled:opacity-50"
              >
                <Upload className="h-4 w-4 text-[#22C55E]" aria-hidden="true" />
                <span>Choose .onnx file</span>
              </button>
            </div>
          )}

          {customMode === 'url' && (
            <form onSubmit={handleUrlSubmit} className="space-y-2 pt-1">
              <div className="flex flex-col gap-2 sm:flex-row">
                <div className="relative flex-1">
                  <Link
                    className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-[#94A3B8]"
                    aria-hidden="true"
                  />
                  <input
                    type="url"
                    placeholder="https://.../yolo26n.onnx"
                    value={urlInput}
                    onChange={(e) => setUrlInput(e.target.value)}
                    aria-label="ONNX model URL"
                    className="min-h-[44px] w-full rounded-xl border border-[#475569] bg-[#0F172A] pl-9 pr-3 text-sm text-[#F8FAFC] placeholder:text-[#94A3B8]/60"
                  />
                </div>
                <button
                  type="submit"
                  disabled={!urlInput.trim() || modelLoading}
                  className="min-h-[44px] rounded-xl bg-[#22C55E] px-4 text-sm font-semibold text-[#0F172A] disabled:opacity-40"
                >
                  Load URL
                </button>
              </div>
              {urlError && <p className="text-xs text-[#EF4444]">{urlError}</p>}
            </form>
          )}
        </section>

        {/* Input Size Group */}
        <section className="space-y-2.5 py-4">
          <div className="flex items-baseline justify-between gap-2">
            <span className="text-sm font-semibold text-[#F8FAFC]">Input size</span>
            <span className="font-mono-tabular text-xs text-[#94A3B8]">
              {settings.inputSize}x{settings.inputSize} px
            </span>
          </div>
          <div className="grid grid-cols-4 gap-2">
            {INPUT_RESOLUTIONS.map((res) => {
              const isDisabled = model.kind === 'manifest' && res !== 640;
              const active = settings.inputSize === res;
              return (
                <button
                  key={res}
                  type="button"
                  disabled={isDisabled}
                  onClick={() => onUpdateSettings({ inputSize: res })}
                  className={`font-mono-tabular min-h-[44px] rounded-xl border text-sm font-semibold transition-colors ${
                    active
                      ? 'border-[#22C55E] bg-[#22C55E]/20 text-[#22C55E]'
                      : 'border-[#475569] bg-[#1E293B] text-[#F8FAFC]'
                  } disabled:cursor-not-allowed disabled:opacity-40`}
                >
                  {res}
                </button>
              );
            })}
          </div>
          <p className="text-xs text-[#94A3B8]">
            {model.kind === 'manifest'
              ? 'Bundled YOLO26n is fixed at 640x640 — โมเดลที่มากับแอปใช้ขนาด 640x640 เท่านั้น (อัปโหลดโมเดลเองเพื่อลองขนาดอื่น)'
              : 'Smaller size runs faster; 640 sees small objects better / ขนาดเล็กลงทำงานไวขึ้น'}
          </p>
        </section>

        {/* Camera Group */}
        <section className="space-y-2.5 py-4">
          <label
            htmlFor={cameraSelectId}
            className="flex items-center gap-2 text-sm font-semibold text-[#F8FAFC]"
          >
            <Camera className="h-4 w-4 text-[#22C55E]" aria-hidden="true" />
            <span>Camera</span>
          </label>
          <div className="relative">
            <select
              id={cameraSelectId}
              value={settings.cameraSource}
              onChange={(e) =>
                onUpdateSettings({ cameraSource: e.target.value as VideoSourceKind })
              }
              className="min-h-[44px] w-full appearance-none rounded-xl border border-[#475569] bg-[#0F172A] pl-3.5 pr-10 text-sm text-[#F8FAFC]"
            >
              {CAMERA_SELECT_OPTIONS.map((opt) => (
                <option key={opt.value} value={opt.value}>
                  {opt.label}
                </option>
              ))}
            </select>
            <ChevronDown
              className="pointer-events-none absolute right-3 top-1/2 h-4 w-4 -translate-y-1/2 text-[#94A3B8]"
              aria-hidden="true"
            />
          </div>
          <p className="text-xs text-[#94A3B8]">
            เลือกกล้อง หรือใช้ภาพตัวอย่าง (bus.jpg) ทดสอบได้ทันทีไม่ต้องเปิดกล้อง
          </p>
        </section>

        {/* Performance Group */}
        <section className="space-y-3.5 py-4">
          <div className="flex items-center gap-2 text-sm font-semibold text-[#F8FAFC]">
            <Gauge className="h-4 w-4 text-[#22C55E]" aria-hidden="true" />
            <span>Performance</span>
          </div>

          <div className="space-y-1.5">
            <label htmlFor={pacingSelectId} className="block text-xs font-medium text-[#F8FAFC]">
              FPS cap (ลดความร้อนและประหยัดแบต)
            </label>
            <div className="relative">
              <select
                id={pacingSelectId}
                value={settings.pacingFps}
                onChange={(e) =>
                  onUpdateSettings({
                    pacingFps: Number(e.target.value) as 0 | 10 | 15 | 20,
                  })
                }
                className="min-h-[44px] w-full appearance-none rounded-xl border border-[#475569] bg-[#0F172A] pl-3.5 pr-10 text-sm text-[#F8FAFC]"
              >
                {PACING_SELECT_OPTIONS.map((opt) => (
                  <option key={opt.value} value={opt.value}>
                    {opt.label}
                  </option>
                ))}
              </select>
              <ChevronDown
                className="pointer-events-none absolute right-3 top-1/2 h-4 w-4 -translate-y-1/2 text-[#94A3B8]"
                aria-hidden="true"
              />
            </div>
          </div>

          <SwitchRow
            label="Smooth 60 FPS overlay"
            helper="ทำให้กรอบตรวจจับขยับลื่นขึ้นระหว่างเฟรม AI / Interpolates boxes at 60 FPS"
            checked={settings.smoothOverlay}
            onToggle={() => onUpdateSettings({ smoothOverlay: !settings.smoothOverlay })}
          />

          <label className="block space-y-1.5">
            <div className="flex items-center justify-between gap-2 text-xs">
              <span className="font-medium text-[#F8FAFC]">
                Confidence threshold (ความมั่นใจขั้นต่ำ)
              </span>
              <span className="font-mono-tabular font-semibold text-[#22C55E]">
                {settings.confThreshold.toFixed(2)}
              </span>
            </div>
            <input
              type="range"
              min={0.1}
              max={0.9}
              step={0.05}
              value={settings.confThreshold}
              onChange={(e) =>
                onUpdateSettings({ confThreshold: Number.parseFloat(e.target.value) })
              }
              className="min-h-[44px] w-full accent-[#22C55E]"
            />
            <p className="text-xs text-[#94A3B8]">
              ค่าสูงขึ้นช่วยตัดกรอบที่เดาผิดออก / Higher hides uncertain detections
            </p>
          </label>
        </section>

        {/* Advanced (collapsed by default) */}
        <section className="py-4">
          <details className="group rounded-2xl border border-[#334155] bg-[#0F172A]/60">
            <summary className="flex min-h-[44px] cursor-pointer list-none items-center justify-between gap-2 px-3.5 py-2.5 text-sm font-semibold text-[#F8FAFC] [&::-webkit-details-marker]:hidden">
              <span className="inline-flex items-center gap-2">
                <SlidersHorizontal className="h-4 w-4 text-[#94A3B8]" aria-hidden="true" />
                <span>Advanced</span>
              </span>
              <ChevronDown
                className="h-4 w-4 text-[#94A3B8] transition-transform group-open:rotate-180"
                aria-hidden="true"
              />
            </summary>

            <div className="space-y-4 border-t border-[#334155] px-3.5 py-3.5">
              <label className="block space-y-1.5">
                <div className="flex items-center justify-between gap-2 text-xs">
                  <span className="font-medium text-[#F8FAFC]">
                    NMS IoU threshold (รวมกรอบซ้อนทับ)
                  </span>
                  <span className="font-mono-tabular font-semibold text-[#F8FAFC]">
                    {settings.iouThreshold.toFixed(2)}
                  </span>
                </div>
                <input
                  type="range"
                  min={0.2}
                  max={0.8}
                  step={0.05}
                  value={settings.iouThreshold}
                  onChange={(e) =>
                    onUpdateSettings({ iouThreshold: Number.parseFloat(e.target.value) })
                  }
                  className="min-h-[44px] w-full accent-[#22C55E]"
                />
              </label>

              <SwitchRow
                label="WebGPU Graph Capture"
                helper="ORT enableGraphCapture — ลดภาระ CPU บน WebGPU"
                checked={settings.graphCapture}
                onToggle={() => onUpdateSettings({ graphCapture: !settings.graphCapture })}
              />

              <div className="space-y-1.5">
                <div className="text-xs font-medium text-[#F8FAFC]">
                  Benchmark duration (ระยะเวลาวัดผล)
                </div>
                <div className="grid grid-cols-3 gap-2">
                  {DURATION_OPTIONS.map((sec) => (
                    <button
                      key={sec}
                      type="button"
                      onClick={() => onUpdateSettings({ benchDurationSec: sec })}
                      className={`font-mono-tabular min-h-[44px] rounded-xl border text-xs font-semibold ${
                        settings.benchDurationSec === sec
                          ? 'border-[#22C55E] bg-[#22C55E]/20 text-[#22C55E]'
                          : 'border-[#475569] bg-[#1E293B] text-[#F8FAFC]'
                      }`}
                    >
                      {sec}s
                    </button>
                  ))}
                </div>
              </div>

              <div className="space-y-1.5">
                <div className="flex items-center justify-between gap-2">
                  <label htmlFor={wsInputId} className="text-xs font-medium text-[#F8FAFC]">
                    Edge WebSocket URL
                  </label>
                  <button
                    type="button"
                    onClick={() => onUpdateSettings({ edgeWsUrl: defaultWsUrl })}
                    className="inline-flex min-h-[44px] items-center px-2 text-xs font-medium text-[#22C55E]"
                  >
                    Reset
                  </button>
                </div>
                <input
                  id={wsInputId}
                  type="text"
                  value={settings.edgeWsUrl}
                  onChange={(e) => onUpdateSettings({ edgeWsUrl: e.target.value })}
                  className="font-mono-tabular min-h-[44px] w-full rounded-xl border border-[#475569] bg-[#0F172A] px-3 text-xs text-[#F8FAFC]"
                />
              </div>

              <button
                type="button"
                onClick={() => void onClearCache()}
                className="inline-flex min-h-[44px] w-full items-center justify-center gap-2 rounded-xl border border-[#475569] bg-[#1E293B] px-3 text-xs font-medium text-[#F8FAFC] active:bg-[#334155]"
              >
                <Trash2 className="h-4 w-4 text-[#94A3B8]" aria-hidden="true" />
                <span>Clear model cache (ล้างแคชโมเดล OPFS)</span>
              </button>
            </div>
          </details>
        </section>

        {/* Device Info (collapsed by default) */}
        <section className="py-4">
          <details className="group rounded-2xl border border-[#334155] bg-[#0F172A]/60">
            <summary className="flex min-h-[44px] cursor-pointer list-none items-center justify-between gap-2 px-3.5 py-2.5 text-sm font-semibold text-[#F8FAFC] [&::-webkit-details-marker]:hidden">
              <span className="inline-flex items-center gap-2">
                <Cpu className="h-4 w-4 text-[#94A3B8]" aria-hidden="true" />
                <span>Device info</span>
              </span>
              <span className="inline-flex items-center gap-2">
                {capabilities && (
                  <span className="font-mono-tabular text-xs font-normal text-[#94A3B8]">
                    {capabilities.isIOS ? `iOS ${capabilities.iosVersion ?? ''}`.trim() : 'Browser'}
                  </span>
                )}
                <ChevronDown
                  className="h-4 w-4 text-[#94A3B8] transition-transform group-open:rotate-180"
                  aria-hidden="true"
                />
              </span>
            </summary>

            <div className="space-y-3 border-t border-[#334155] px-3.5 py-3.5">
              {!capabilities ? (
                <div className="text-xs text-[#94A3B8]">Detecting device capabilities...</div>
              ) : (
                <>
                  <div className="grid grid-cols-2 gap-2">
                    <CapChip label="WebGPU" ok={capabilities.hasWebGPU} />
                    <CapChip label="Shader FP16" ok={capabilities.hasShaderF16} />
                    <CapChip label="WebGL2" ok={capabilities.hasWebGL2} />
                    <CapChip label="WASM SIMD" ok={capabilities.hasWasmSimd} />
                    <CapChip label="WASM Threads" ok={capabilities.hasWasmThreads} />
                    <CapChip label="COOP / COEP" ok={capabilities.crossOriginIsolated} />
                    <CapChip label="OPFS Cache" ok={capabilities.hasOPFS} />
                    <CapChip label="VideoFrameCB" ok={capabilities.hasRVFC} />
                    <CapChip
                      label="Worker GPU"
                      ok={capabilities.hasOffscreenCanvas && capabilities.hasWebGPUWorker}
                    />
                    <CapChip label="Wake Lock" ok={capabilities.hasWakeLock} />
                  </div>
                  {(capabilities.adapterVendor || capabilities.adapterArchitecture) && (
                    <div className="font-mono-tabular rounded-xl border border-[#334155] bg-[#0F172A] px-3 py-2 text-xs text-[#94A3B8]">
                      GPU: {`${capabilities.adapterVendor} ${capabilities.adapterArchitecture}`.trim()}
                    </div>
                  )}
                  <div className="font-mono-tabular break-all rounded-xl border border-[#334155] bg-[#0F172A] px-3 py-2 text-[11px] leading-relaxed text-[#94A3B8]">
                    {capabilities.userAgent}
                  </div>
                </>
              )}
            </div>
          </details>
        </section>
      </div>
    </BottomSheet>
  );
}
