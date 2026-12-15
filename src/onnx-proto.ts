/**
 * onnx-proto.ts — minimal reader for ONNX model files (protobuf wire format):
 * the graph's nodes, attributes, initializers, inputs and outputs. Used by
 * onnx-runtime.ts to run small bundled models without an ONNX Runtime package.
 *
 * Field numbers from onnx/onnx.proto (ModelProto, GraphProto, NodeProto,
 * AttributeProto, TensorProto, ValueInfoProto). int64 values are read as
 * two's-complement (protobuf encodes negative int64 as 10-byte varints).
 */

export interface OnnxTensor {
  name: string;
  dims: number[];
  /** TensorProto.DataType: 1 float, 6 int32, 7 int64, 10 float16, 11 double. */
  dataType: number;
  data: Float32Array | Int32Array | BigInt64Array | Float64Array;
}

export interface OnnxAttribute {
  name: string;
  f?: number;
  i?: bigint;
  s?: string;
  t?: OnnxTensor;
  floats?: number[];
  ints?: bigint[];
  strings?: string[];
}

export interface OnnxNode {
  name: string;
  opType: string;
  domain: string;
  inputs: string[];
  outputs: string[];
  attributes: OnnxAttribute[];
}

export interface OnnxGraph {
  nodes: OnnxNode[];
  initializers: Map<string, OnnxTensor>;
  inputs: string[];
  outputs: string[];
  opsets: { domain: string; version: bigint }[];
}

class Reader {
  pos = 0;
  readonly buf: Uint8Array;
  constructor(buf: Uint8Array) {
    this.buf = buf;
  }
  get done(): boolean {
    return this.pos >= this.buf.length;
  }
  varint(): bigint {
    let r = 0n;
    let shift = 0n;
    for (;;) {
      const b = this.buf[this.pos++];
      r |= BigInt(b & 0x7f) << shift;
      if (!(b & 0x80)) return r;
      shift += 7n;
    }
  }
  tag(): { field: number; wire: number } {
    const t = Number(this.varint());
    return { field: t >>> 3, wire: t & 7 };
  }
  bytes(): Uint8Array {
    const n = Number(this.varint());
    const b = this.buf.subarray(this.pos, this.pos + n);
    this.pos += n;
    return b;
  }
  string(): string {
    return new TextDecoder().decode(this.bytes());
  }
  f32(): number {
    const v = new DataView(this.buf.buffer, this.buf.byteOffset + this.pos, 4).getFloat32(0, true);
    this.pos += 4;
    return v;
  }
  skip(wire: number): void {
    if (wire === 0) this.varint();
    else if (wire === 1) this.pos += 8;
    else if (wire === 2) {
      // Read the length first: `this.pos += …` would add it to the pos from before the length prefix.
      const n = Number(this.varint());
      this.pos += n;
    }
    else if (wire === 5) this.pos += 4;
    else throw new Error(`unsupported wire type ${wire} at byte ${this.pos} of ${this.buf.length}`);
  }
}

/** Packed or repeated int64 varints. */
function readInts(r: Reader, wire: number, out: bigint[]): void {
  if (wire === 2) {
    const sub = new Reader(r.bytes());
    while (!sub.done) out.push(BigInt.asIntN(64, sub.varint()));
  } else out.push(BigInt.asIntN(64, r.varint()));
}

function readTensor(buf: Uint8Array): OnnxTensor {
  const r = new Reader(buf);
  const dims: bigint[] = [];
  let dataType = 0;
  let name = '';
  let raw: Uint8Array | null = null;
  const floats: number[] = [];
  const ints: bigint[] = [];
  while (!r.done) {
    const { field, wire } = r.tag();
    if (field === 1) readInts(r, wire, dims);
    else if (field === 2) dataType = Number(r.varint());
    else if (field === 4) {
      if (wire === 2) {
        const sub = new Reader(r.bytes());
        while (!sub.done) floats.push(sub.f32());
      } else floats.push(r.f32());
    } else if (field === 5 || field === 7) readInts(r, wire, ints);
    else if (field === 8) name = r.string();
    else if (field === 9) raw = r.bytes();
    else r.skip(wire);
  }
  const n = dims.reduce((a, d) => a * Number(d), 1);
  let data: OnnxTensor['data'];
  if (raw) {
    const size: Record<number, number> = { 1: 4, 6: 4, 7: 8, 10: 2, 11: 8 };
    if (raw.length !== n * (size[dataType] ?? 0)) {
      throw new Error(`tensor ${name}: type ${dataType}, dims [${dims.join(',')}], ${raw.length} raw bytes`);
    }
    // A Node Buffer's slice() is a view into a shared pool, so copy explicitly.
    const copy = new Uint8Array(raw).buffer;
    if (dataType === 1) data = new Float32Array(copy);
    else if (dataType === 6) data = new Int32Array(copy);
    else if (dataType === 7) data = new BigInt64Array(copy);
    else if (dataType === 11) data = new Float64Array(copy);
    else if (dataType === 10) {
      const h = new Uint16Array(copy);
      data = Float32Array.from(h, halfToFloat);
    } else throw new Error(`tensor ${name}: unsupported data type ${dataType}`);
  } else if (dataType === 1) data = Float32Array.from(floats);
  else if (dataType === 7) data = BigInt64Array.from(ints);
  else if (dataType === 6) data = Int32Array.from(ints, Number);
  else data = new Float32Array(n);
  return { name, dims: dims.map(Number), dataType, data };
}

function halfToFloat(h: number): number {
  const s = h & 0x8000 ? -1 : 1;
  const e = (h >> 10) & 0x1f;
  const m = h & 0x3ff;
  if (e === 0) return s * m * 2 ** -24;
  if (e === 31) return m ? NaN : s * Infinity;
  return s * (1 + m / 1024) * 2 ** (e - 15);
}

function readAttribute(buf: Uint8Array): OnnxAttribute {
  const r = new Reader(buf);
  const a: OnnxAttribute = { name: '' };
  while (!r.done) {
    const { field, wire } = r.tag();
    if (field === 1) a.name = r.string();
    else if (field === 2) a.f = r.f32();
    else if (field === 3) a.i = BigInt.asIntN(64, r.varint());
    else if (field === 4) a.s = r.string();
    else if (field === 5) a.t = readTensor(r.bytes());
    else if (field === 7) {
      a.floats ??= [];
      if (wire === 2) {
        const sub = new Reader(r.bytes());
        while (!sub.done) a.floats.push(sub.f32());
      } else a.floats.push(r.f32());
    } else if (field === 8) readInts(r, wire, (a.ints ??= []));
    else if (field === 9) (a.strings ??= []).push(r.string());
    else r.skip(wire);
  }
  return a;
}

function readNode(buf: Uint8Array): OnnxNode {
  const r = new Reader(buf);
  const n: OnnxNode = { name: '', opType: '', domain: '', inputs: [], outputs: [], attributes: [] };
  while (!r.done) {
    const { field, wire } = r.tag();
    if (field === 1) n.inputs.push(r.string());
    else if (field === 2) n.outputs.push(r.string());
    else if (field === 3) n.name = r.string();
    else if (field === 4) n.opType = r.string();
    else if (field === 5) n.attributes.push(readAttribute(r.bytes()));
    else if (field === 7) n.domain = r.string();
    else r.skip(wire);
  }
  return n;
}

function valueInfoName(buf: Uint8Array): string {
  const r = new Reader(buf);
  while (!r.done) {
    const { field, wire } = r.tag();
    if (field === 1) return r.string();
    r.skip(wire);
  }
  return '';
}

export function readOnnx(bytes: Uint8Array): OnnxGraph {
  const g: OnnxGraph = { nodes: [], initializers: new Map(), inputs: [], outputs: [], opsets: [] };
  const r = new Reader(bytes);
  while (!r.done) {
    const { field, wire } = r.tag();
    if (field === 7) {
      const gr = new Reader(r.bytes());
      while (!gr.done) {
        const t = gr.tag();
        if (t.field === 1) g.nodes.push(readNode(gr.bytes()));
        else if (t.field === 5) {
          const tensor = readTensor(gr.bytes());
          g.initializers.set(tensor.name, tensor);
        } else if (t.field === 11) g.inputs.push(valueInfoName(gr.bytes()));
        else if (t.field === 12) g.outputs.push(valueInfoName(gr.bytes()));
        else gr.skip(t.wire);
      }
    } else if (field === 8) {
      const or = new Reader(r.bytes());
      const op = { domain: '', version: 0n };
      while (!or.done) {
        const t = or.tag();
        if (t.field === 1) op.domain = or.string();
        else if (t.field === 2) op.version = or.varint();
        else or.skip(t.wire);
      }
      g.opsets.push(op);
    } else r.skip(wire);
  }
  return g;
}
