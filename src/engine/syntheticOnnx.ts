import type { InputResolution } from '../types/benchmark';

/**
 * Minimal hand-crafted ONNX protobuf serializer (wire format v3) generating valid
 * IR v8 / opset 17 YOLO-shaped Conv2D compute graphs with zero external dependencies.
 */
class ProtoWriter {
  private chunks: Uint8Array[] = [];
  private totalBytes = 0;

  writeByte(b: number): void {
    this.chunks.push(new Uint8Array([b & 0xff]));
    this.totalBytes += 1;
  }

  writeBytes(bytes: Uint8Array): void {
    if (bytes.byteLength === 0) return;
    this.chunks.push(bytes);
    this.totalBytes += bytes.byteLength;
  }

  writeVarint(value: number | bigint): void {
    let v = typeof value === 'bigint' ? value : BigInt(Math.trunc(value));
    if (v < 0n) {
      // 64-bit two's complement for negative int64
      v = BigInt.asUintN(64, v);
    }
    const out: number[] = [];
    while (v >= 0x80n) {
      out.push(Number((v & 0x7fn) | 0x80n));
      v >>= 7n;
    }
    out.push(Number(v));
    this.writeBytes(new Uint8Array(out));
  }

  writeTag(fieldNumber: number, wireType: 0 | 2): void {
    this.writeVarint((fieldNumber << 3) | wireType);
  }

  writeInt64Field(fieldNumber: number, value: number | bigint): void {
    this.writeTag(fieldNumber, 0);
    this.writeVarint(value);
  }

  writeStringField(fieldNumber: number, value: string): void {
    const encoded = new TextEncoder().encode(value);
    this.writeTag(fieldNumber, 2);
    this.writeVarint(encoded.byteLength);
    this.writeBytes(encoded);
  }

  writeBytesField(fieldNumber: number, bytes: Uint8Array): void {
    this.writeTag(fieldNumber, 2);
    this.writeVarint(bytes.byteLength);
    this.writeBytes(bytes);
  }

  writeMessageField(fieldNumber: number, fn: (w: ProtoWriter) => void): void {
    const sub = new ProtoWriter();
    fn(sub);
    const bytes = sub.toUint8Array();
    this.writeBytesField(fieldNumber, bytes);
  }

  writePackedInt64Field(fieldNumber: number, values: readonly number[]): void {
    const sub = new ProtoWriter();
    for (let i = 0; i < values.length; i++) {
      sub.writeVarint(values[i]);
    }
    this.writeBytesField(fieldNumber, sub.toUint8Array());
  }

  toUint8Array(): Uint8Array {
    const out = new Uint8Array(this.totalBytes);
    let offset = 0;
    for (let i = 0; i < this.chunks.length; i++) {
      const chunk = this.chunks[i];
      out.set(chunk, offset);
      offset += chunk.byteLength;
    }
    return out;
  }
}

const ONNX_FLOAT = 1;
const ONNX_INT64 = 7;
const ATTR_INT = 2;
const ATTR_INTS = 7;

function writeTensorValueInfo(
  w: ProtoWriter,
  fieldNumber: number,
  name: string,
  elemType: number,
  dims: readonly number[]
): void {
  w.writeMessageField(fieldNumber, (vi) => {
    vi.writeStringField(1, name);
    vi.writeMessageField(2, (tp) => {
      tp.writeMessageField(1, (tensorType) => {
        tensorType.writeInt64Field(1, elemType);
        tensorType.writeMessageField(2, (shape) => {
          for (let i = 0; i < dims.length; i++) {
            shape.writeMessageField(1, (dim) => {
              dim.writeInt64Field(1, dims[i]);
            });
          }
        });
      });
    });
  });
}

function writeFloatInitializer(
  w: ProtoWriter,
  name: string,
  dims: readonly number[],
  data: Float32Array
): void {
  const raw = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
  w.writeMessageField(5, (tp) => {
    tp.writePackedInt64Field(1, dims);
    tp.writeInt64Field(2, ONNX_FLOAT);
    tp.writeStringField(8, name);
    tp.writeBytesField(9, raw);
  });
}

function writeInt64Initializer(
  w: ProtoWriter,
  name: string,
  dims: readonly number[],
  values: readonly number[]
): void {
  const buf = new ArrayBuffer(values.length * 8);
  const view = new DataView(buf);
  for (let i = 0; i < values.length; i++) {
    view.setBigInt64(i * 8, BigInt(values[i]), true);
  }
  w.writeMessageField(5, (tp) => {
    tp.writePackedInt64Field(1, dims);
    tp.writeInt64Field(2, ONNX_INT64);
    tp.writeStringField(8, name);
    tp.writeBytesField(9, new Uint8Array(buf));
  });
}

function writeAttrInts(w: ProtoWriter, name: string, ints: readonly number[]): void {
  w.writeMessageField(5, (attr) => {
    attr.writeStringField(1, name);
    attr.writePackedInt64Field(8, ints);
    attr.writeInt64Field(20, ATTR_INTS);
  });
}

function writeAttrInt(w: ProtoWriter, name: string, value: number): void {
  w.writeMessageField(5, (attr) => {
    attr.writeStringField(1, name);
    attr.writeInt64Field(3, value);
    attr.writeInt64Field(20, ATTR_INT);
  });
}

function writeNode(
  w: ProtoWriter,
  opType: string,
  name: string,
  inputs: readonly string[],
  outputs: readonly string[],
  attrs?: (nodeWriter: ProtoWriter) => void
): void {
  w.writeMessageField(1, (node) => {
    for (let i = 0; i < inputs.length; i++) {
      node.writeStringField(1, inputs[i]);
    }
    for (let i = 0; i < outputs.length; i++) {
      node.writeStringField(2, outputs[i]);
    }
    node.writeStringField(3, name);
    node.writeStringField(4, opType);
    attrs?.(node);
  });
}

function deterministicWeights(count: number, seed: number, scale: number): Float32Array {
  const arr = new Float32Array(count);
  let s = seed >>> 0;
  for (let i = 0; i < count; i++) {
    s = (Math.imul(1664525, s) + 1013904223) >>> 0;
    const u = (s / 0xffffffff) * 2 - 1;
    arr[i] = u * scale;
  }
  return arr;
}

interface ConvLayerSpec {
  id: string;
  inC: number;
  outC: number;
  k: number;
  stride: number;
  pad: number;
  withRelu: boolean;
}

/**
 * Generates a minimal, valid ONNX protobuf (IR v8, opset 17) containing genuine
 * Conv2D, ReLU, MaxPool, GlobalAveragePool, and Reshape operations.
 * Input: "images" float32 [1, 3, inputSize, inputSize]
 * Output: "output0" float32 [1, 300, 6]
 */
export function generateSyntheticYoloOnnx(
  inputSize: InputResolution,
  variant: 'light' | 'heavy'
): Uint8Array {
  const convLayers: ConvLayerSpec[] =
    variant === 'light'
      ? [
          { id: 'c1', inC: 3, outC: 16, k: 3, stride: 2, pad: 1, withRelu: true },
          { id: 'c2', inC: 16, outC: 32, k: 3, stride: 2, pad: 1, withRelu: true },
          { id: 'c3', inC: 32, outC: 64, k: 3, stride: 2, pad: 1, withRelu: true },
        ]
      : [
          { id: 'c1', inC: 3, outC: 32, k: 3, stride: 2, pad: 1, withRelu: true },
          { id: 'c2', inC: 32, outC: 64, k: 3, stride: 2, pad: 1, withRelu: true },
          { id: 'c3', inC: 64, outC: 64, k: 3, stride: 1, pad: 1, withRelu: true },
          { id: 'c4', inC: 64, outC: 128, k: 3, stride: 2, pad: 1, withRelu: true },
          { id: 'c5', inC: 128, outC: 128, k: 3, stride: 1, pad: 1, withRelu: true },
          { id: 'c6', inC: 128, outC: 128, k: 3, stride: 2, pad: 1, withRelu: true },
        ];

  const model = new ProtoWriter();
  model.writeInt64Field(1, 8); // ir_version = 8
  model.writeStringField(2, 'ar-y-yolo-lab');
  model.writeInt64Field(5, 1); // model_version = 1

  model.writeMessageField(7, (graph) => {
    graph.writeStringField(2, `synthetic_yolo_${variant}_${inputSize}`);

    let currentTensor = 'images';
    let layerIndex = 0;

    for (let i = 0; i < convLayers.length; i++) {
      const layer = convLayers[i];
      const wName = `${layer.id}_w`;
      const bName = `${layer.id}_b`;
      const convOut = `${layer.id}_conv`;

      const weightCount = layer.outC * layer.inC * layer.k * layer.k;
      const weights = deterministicWeights(
        weightCount,
        1337 + i * 97 + inputSize,
        Math.sqrt(2 / (layer.inC * layer.k * layer.k))
      );
      const bias = new Float32Array(layer.outC);

      writeFloatInitializer(graph, wName, [layer.outC, layer.inC, layer.k, layer.k], weights);
      writeFloatInitializer(graph, bName, [layer.outC], bias);

      writeNode(graph, 'Conv', `Conv_${layer.id}`, [currentTensor, wName, bName], [convOut], (n) => {
        writeAttrInts(n, 'dilations', [1, 1]);
        writeAttrInt(n, 'group', 1);
        writeAttrInts(n, 'kernel_shape', [layer.k, layer.k]);
        writeAttrInts(n, 'pads', [layer.pad, layer.pad, layer.pad, layer.pad]);
        writeAttrInts(n, 'strides', [layer.stride, layer.stride]);
      });

      currentTensor = convOut;
      if (layer.withRelu) {
        const reluOut = `${layer.id}_relu`;
        writeNode(graph, 'Relu', `Relu_${layer.id}`, [currentTensor], [reluOut]);
        currentTensor = reluOut;
      }

      if (i === 1) {
        const poolOut = `${layer.id}_pool`;
        writeNode(graph, 'MaxPool', `MaxPool_${layer.id}`, [currentTensor], [poolOut], (n) => {
          writeAttrInts(n, 'kernel_shape', [2, 2]);
          writeAttrInts(n, 'pads', [0, 0, 0, 0]);
          writeAttrInts(n, 'strides', [2, 2]);
        });
        currentTensor = poolOut;
      }

      layerIndex += 1;
    }

    const gapOut = 'gap_out';
    writeNode(graph, 'GlobalAveragePool', 'GlobalAveragePool_head', [currentTensor], [gapOut]);

    // Project pooled channels -> 1800 channels = 300 * 6 detections
    const lastOutC = convLayers[convLayers.length - 1].outC;
    const headChannels = 300 * 6;
    const headWeights = deterministicWeights(headChannels * lastOutC, 9001 + layerIndex, 0.01);
    const headBias = new Float32Array(headChannels);
    // Bias confidence column (index 4 mod 6) negative so synthetic garbage boxes are <= 0
    for (let detIdx = 0; detIdx < 300; detIdx++) {
      headBias[detIdx * 6 + 4] = -2.0;
    }

    writeFloatInitializer(graph, 'head_w', [headChannels, lastOutC, 1, 1], headWeights);
    writeFloatInitializer(graph, 'head_b', [headChannels], headBias);

    const headConvOut = 'head_conv_out';
    writeNode(graph, 'Conv', 'Conv_head', [gapOut, 'head_w', 'head_b'], [headConvOut], (n) => {
      writeAttrInts(n, 'dilations', [1, 1]);
      writeAttrInt(n, 'group', 1);
      writeAttrInts(n, 'kernel_shape', [1, 1]);
      writeAttrInts(n, 'pads', [0, 0, 0, 0]);
      writeAttrInts(n, 'strides', [1, 1]);
    });

    writeInt64Initializer(graph, 'output_shape', [3], [1, 300, 6]);
    writeNode(graph, 'Reshape', 'Reshape_output', [headConvOut, 'output_shape'], ['output0']);

    writeTensorValueInfo(graph, 11, 'images', ONNX_FLOAT, [1, 3, inputSize, inputSize]);
    writeTensorValueInfo(graph, 12, 'output0', ONNX_FLOAT, [1, 300, 6]);
  });

  model.writeMessageField(8, (opset) => {
    opset.writeStringField(1, '');
    opset.writeInt64Field(2, 17);
  });

  return model.toUint8Array();
}
