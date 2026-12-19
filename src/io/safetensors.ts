/**
 * Minimal reader and writer for the safetensors format:
 *   8 bytes  little-endian u64, length N of the header
 *   N bytes  JSON header: { name: { dtype, shape, data_offsets: [begin, end] }, __metadata__?: {…} }
 *   rest     raw little-endian tensor bytes, offsets relative to the end of the header
 */

export type TensorData = Float32Array | BigInt64Array;

export interface TensorEntry {
  name: string;
  dtype: 'F32' | 'I64';
  shape: number[];
  data: TensorData;
}

export interface SafetensorsFile {
  tensors: TensorEntry[];
  metadata: Record<string, string>;
}

const BYTES: Record<string, number> = { F64: 8, F32: 4, F16: 2, I64: 8, I32: 4, I16: 2, I8: 1, U8: 1, BOOL: 1 };

export function encodeSafetensors(tensors: TensorEntry[], metadata: Record<string, string> = {}): Uint8Array {
  const header: Record<string, unknown> = {};
  if (Object.keys(metadata).length) header.__metadata__ = metadata;
  let offset = 0;
  for (const t of tensors) {
    const size = t.data.byteLength;
    header[t.name] = { dtype: t.dtype, shape: t.shape, data_offsets: [offset, offset + size] };
    offset += size;
  }
  let headerBytes = new TextEncoder().encode(JSON.stringify(header));
  // Pad with spaces so the tensor data starts on an 8-byte boundary.
  const padded = Math.ceil((8 + headerBytes.length) / 8) * 8 - 8;
  if (padded !== headerBytes.length) {
    const grown = new Uint8Array(padded).fill(0x20);
    grown.set(headerBytes);
    headerBytes = grown;
  }
  const out = new Uint8Array(8 + headerBytes.length + offset);
  new DataView(out.buffer).setBigUint64(0, BigInt(headerBytes.length), true);
  out.set(headerBytes, 8);
  let cursor = 8 + headerBytes.length;
  for (const t of tensors) {
    out.set(new Uint8Array(t.data.buffer, t.data.byteOffset, t.data.byteLength), cursor);
    cursor += t.data.byteLength;
  }
  return out;
}

export function decodeSafetensors(input: ArrayBuffer | Uint8Array): SafetensorsFile {
  // Re-wrap so that slice() below always copies (Node's Buffer.slice returns a view instead).
  const bytes = input instanceof Uint8Array ? new Uint8Array(input.buffer, input.byteOffset, input.byteLength) : new Uint8Array(input);
  if (bytes.length < 8) throw new Error('This file is too small to be a safetensors file.');
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const headerLength = Number(view.getBigUint64(0, true));
  if (headerLength <= 0 || 8 + headerLength > bytes.length || headerLength > 100_000_000) {
    throw new Error('This doesn’t look like a safetensors file.');
  }
  let header: Record<string, any>;
  try {
    header = JSON.parse(new TextDecoder().decode(bytes.subarray(8, 8 + headerLength)));
  } catch {
    throw new Error('This doesn’t look like a safetensors file (its header isn’t readable).');
  }
  const base = 8 + headerLength;
  const tensors: TensorEntry[] = [];
  const metadata: Record<string, string> = header.__metadata__ ?? {};

  for (const [name, info] of Object.entries(header)) {
    if (name === '__metadata__') continue;
    const { dtype, shape, data_offsets: offsets } = info as { dtype: string; shape: number[]; data_offsets: [number, number] };
    const [begin, end] = offsets;
    const count = shape.reduce((a, b) => a * b, 1);
    const width = BYTES[dtype];
    if (!width || end - begin !== count * width || base + end > bytes.length) {
      throw new Error(`The tensor “${name}” in this file is malformed.`);
    }
    // Copy out so the typed array is aligned no matter where the tensor sits in the file.
    const raw = bytes.slice(base + begin, base + end).buffer;
    if (dtype === 'F32') {
      tensors.push({ name, dtype: 'F32', shape, data: new Float32Array(raw) });
    } else if (dtype === 'F64') {
      tensors.push({ name, dtype: 'F32', shape, data: Float32Array.from(new Float64Array(raw)) });
    } else if (dtype === 'F16') {
      tensors.push({ name, dtype: 'F32', shape, data: halfToFloat(new Uint16Array(raw)) });
    } else if (dtype === 'I64') {
      tensors.push({ name, dtype: 'I64', shape, data: new BigInt64Array(raw) });
    }
    // Other integer tensors carry nothing a model here can use, so they are skipped.
  }
  return { tensors, metadata };
}

function halfToFloat(halves: Uint16Array): Float32Array {
  const out = new Float32Array(halves.length);
  for (let i = 0; i < halves.length; i++) {
    const h = halves[i];
    const sign = h & 0x8000 ? -1 : 1;
    const exp = (h >> 10) & 0x1f;
    const frac = h & 0x3ff;
    if (exp === 0) out[i] = sign * 2 ** -14 * (frac / 1024);
    else if (exp === 31) out[i] = frac ? NaN : sign * Infinity;
    else out[i] = sign * 2 ** (exp - 15) * (1 + frac / 1024);
  }
  return out;
}
