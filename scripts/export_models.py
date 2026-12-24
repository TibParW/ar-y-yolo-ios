"""
AR-y YOLO Lab — Export YOLO ONNX Models (FP32 / FP16 / INT8) for Browser & Edge

Install dependencies:
    pip install ultralytics onnx onnxslim onnxconverter_common onnxruntime

Examples:
    # Default: export yolo26n at 480px in FP32 and FP16
    python scripts/export_models.py

    # Export full benchmark matrix into public/models/ and update manifest.json
    python scripts/export_models.py --model yolo26n yolo11n yolov8n --imgsz 320 480 640 --formats fp32 fp16 int8

Notes on Browser WebGPU Precision:
    - FP16 uses `onnxconverter_common.float16.convert_float_to_float16(model, keep_io_types=True)`
      so model inputs/outputs stay `float32` (`Float32Array` / `GPUBuffer`) while internal ops run
      in FP16 when WebGPU `shader-f16` is available on iPhone Safari / desktop GPUs.
    - INT8 dynamic quantization (`QUInt8`) targets CPU/WASM EP (`numThreads` + SIMD). On WebGPU EP,
      INT8 weights typically lack packed int8 kernels and may fall back or dequantize.
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any


SUPPORTED_FORMATS = ("fp32", "fp16", "int8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export YOLO models to ONNX (FP32/FP16/INT8) and update public/models/manifest.json"
    )
    parser.add_argument(
        "--model",
        "--models",
        dest="models",
        nargs="+",
        default=["yolo26n"],
        help="Model names or .pt paths (default: yolo26n; e.g. yolo26n yolo11n yolov8n)",
    )
    parser.add_argument(
        "--imgsz",
        nargs="+",
        type=int,
        default=[480],
        help="Square input resolutions to export (default: 480; e.g. 320 480 640)",
    )
    parser.add_argument(
        "--formats",
        nargs="+",
        choices=SUPPORTED_FORMATS,
        default=["fp32", "fp16"],
        help="Precision formats to produce (default: fp32 fp16)",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=17,
        help="ONNX opset version (default: 17, recommended for ORT Web WebGPU)",
    )
    parser.add_argument(
        "--output-dir",
        default="public/models",
        help="Destination folder for exported .onnx files and manifest.json (default: public/models)",
    )
    parser.add_argument(
        "--no-simplify",
        action="store_true",
        help="Skip onnxslim graph simplification pass",
    )
    return parser.parse_args()


def normalize_model_stem(model_arg: str) -> str:
    return Path(model_arg).stem.lower()


def display_model_name(stem: str, imgsz: int, precision: str) -> str:
    pretty_stem = stem.upper() if stem.startswith("yolo") else stem
    return f"{pretty_stem} {imgsz}px {precision.upper()}"


def load_manifest(manifest_path: Path) -> list[dict[str, Any]]:
    if not manifest_path.exists():
        return []
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return [item for item in data if isinstance(item, dict) and "id" in item]
    except Exception as exc:
        print(f"[export_models] Warning: failed to read existing {manifest_path}: {exc}")
    return []


def upsert_manifest_entries(
    manifest_path: Path, new_entries: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    existing = load_manifest(manifest_path)
    by_id: dict[str, dict[str, Any]] = {str(entry["id"]): entry for entry in existing}
    for entry in new_entries:
        by_id[str(entry["id"])] = entry

    ordered = sorted(
        by_id.values(),
        key=lambda e: (str(e.get("id", "")), int(e.get("inputSize", 0))),
    )
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(ordered, indent=2) + "\n", encoding="utf-8")
    return ordered


def export_base_fp32(
    model_arg: str,
    imgsz: int,
    opset: int,
    simplify: bool,
    tmp_dir: Path,
) -> Path:
    from ultralytics import YOLO
    import onnx

    weights_ref = model_arg if model_arg.endswith(".pt") else f"{model_arg}.pt"
    yolo = YOLO(weights_ref)

    exported_path_str = yolo.export(
        format="onnx",
        imgsz=imgsz,
        opset=opset,
        simplify=False,
        dynamic=False,
    )
    exported_path = Path(exported_path_str)
    staged_fp32 = tmp_dir / f"{normalize_model_stem(model_arg)}-{imgsz}-base.onnx"
    shutil.move(str(exported_path), str(staged_fp32))

    if simplify:
        try:
            import onnxslim

            model = onnx.load(str(staged_fp32))
            slimmed = onnxslim.slim(model)
            onnx.save(slimmed, str(staged_fp32))
        except ImportError:
            print("[export_models] Note: onnxslim not installed, skipping graph slimming.")
        except Exception as exc:
            print(f"[export_models] Warning: onnxslim failed ({exc}), keeping un-slimmed FP32 ONNX.")

    return staged_fp32


def convert_fp16(fp32_path: Path, dest_path: Path) -> None:
    import onnx
    from onnxconverter_common import float16

    model = onnx.load(str(fp32_path))
    # keep_io_types=True keeps inputs/outputs as float32 so browser JS Float32Array/GPUBuffer
    # works seamlessly while internal Conv/MatMul tensors execute in FP16 (shader-f16).
    fp16_model = float16.convert_float_to_float16(model, keep_io_types=True)
    onnx.save(fp16_model, str(dest_path))


def convert_int8(fp32_path: Path, dest_path: Path) -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(dest_path),
        weight_type=QuantType.QUInt8,
    )


def main() -> None:
    args = parse_args()

    try:
        import onnx  # noqa: F401
        from ultralytics import YOLO  # noqa: F401
    except ImportError as exc:
        raise SystemExit(
            f"Missing required export dependency: {exc}\n"
            "Install with: pip install ultralytics onnx onnxslim onnxconverter_common onnxruntime"
        ) from exc

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.json"
    new_entries: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="ary_export_") as tmp:
        tmp_dir = Path(tmp)
        for model_arg in args.models:
            stem = normalize_model_stem(model_arg)
            for imgsz in args.imgsz:
                print(f"\n[export_models] Exporting base FP32: {model_arg} @ {imgsz}x{imgsz} (opset {args.opset})")
                base_fp32 = export_base_fp32(
                    model_arg=model_arg,
                    imgsz=imgsz,
                    opset=args.opset,
                    simplify=not args.no_simplify,
                    tmp_dir=tmp_dir,
                )

                for fmt in args.formats:
                    entry_id = f"{stem}-{imgsz}-{fmt}"
                    filename = f"{entry_id}.onnx"
                    dest_path = out_dir / filename

                    if fmt == "fp32":
                        shutil.copy2(str(base_fp32), str(dest_path))
                    elif fmt == "fp16":
                        convert_fp16(base_fp32, dest_path)
                    elif fmt == "int8":
                        print(
                            "[export_models] Note: INT8 dynamic quantization targets WASM CPU EP; "
                            "WebGPU EP generally prefers FP16/FP32."
                        )
                        convert_int8(base_fp32, dest_path)

                    size_mb = dest_path.stat().st_size / (1024 * 1024)
                    print(f"[export_models] Wrote {dest_path} ({size_mb:.2f} MB)")

                    new_entries.append(
                        {
                            "id": entry_id,
                            "name": display_model_name(stem, imgsz, fmt),
                            "file": filename,
                            "precision": fmt,
                            "inputSize": int(imgsz),
                        }
                    )

    manifest = upsert_manifest_entries(manifest_path, new_entries)
    print(f"\n[export_models] Updated {manifest_path} ({len(manifest)} total entries).")


if __name__ == "__main__":
    main()
