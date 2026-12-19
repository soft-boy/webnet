import * as tf from '@tensorflow/tfjs';
import type { Compiled } from '../core/graph';
import type { Graph, GraphNode } from '../core/types';
import type { BuiltModel } from '../engine/buildModel';
import type { TensorEntry } from './safetensors';

/**
 * Converts weights between the engine's layout and a PyTorch state_dict:
 *   Linear  kernel [in,out]          <-> weight [out,in]
 *   Conv2d  kernel [kh,kw,in,out]    <-> weight [out,in,kh,kw]
 *   Norms   gamma/beta/moving_*      <-> weight/bias/running_*
 * Names follow the generated module attributes (fc1.weight, conv1.bias, bn1.running_mean …).
 */

/** Reorder the axes of a dense tensor. The result's axis i is the source's axis perm[i]. */
export function permute(data: Float32Array, shape: number[], perm: number[]): Float32Array {
  const rank = shape.length;
  const outShape = perm.map((p) => shape[p]);
  const srcStride = new Array<number>(rank).fill(1);
  for (let i = rank - 2; i >= 0; i--) srcStride[i] = srcStride[i + 1] * shape[i + 1];
  const out = new Float32Array(data.length);
  const index = new Array<number>(rank).fill(0);
  for (let o = 0; o < out.length; o++) {
    let src = 0;
    for (let i = 0; i < rank; i++) src += index[i] * srcStride[perm[i]];
    out[o] = data[src];
    for (let i = rank - 1; i >= 0; i--) {
      if (++index[i] < outShape[i]) break;
      index[i] = 0;
    }
  }
  return out;
}

interface WeightSlot {
  /** state_dict key suffix */
  key: string;
  /** engine shape -> torch shape */
  toTorch?: number[];
}

function slotsFor(node: GraphNode): WeightSlot[] {
  switch (node.kind) {
    case 'linear':
      return [{ key: 'weight', toTorch: [1, 0] }, ...(node.params.bias ? [{ key: 'bias' }] : [])];
    case 'conv2d':
      return [{ key: 'weight', toTorch: [3, 2, 0, 1] }, ...(node.params.bias ? [{ key: 'bias' }] : [])];
    case 'batchnorm':
      return [{ key: 'weight' }, { key: 'bias' }, { key: 'running_mean' }, { key: 'running_var' }];
    case 'layernorm':
      return [{ key: 'weight' }, { key: 'bias' }];
    default:
      return [];
  }
}

function inverse(perm: number[]): number[] {
  const inv = new Array<number>(perm.length);
  perm.forEach((p, i) => (inv[p] = i));
  return inv;
}

/** Every state_dict key the model defines, with its torch shape. */
export function expectedKeys(graph: Graph, c: Compiled, built: BuiltModel): { name: string; shape: number[] }[] {
  const byId = new Map(graph.nodes.map((n) => [n.id, n]));
  const out: { name: string; shape: number[] }[] = [];
  for (const id of c.order) {
    const layer = built.paramLayers[id];
    if (!layer) continue;
    const node = byId.get(id)!;
    const weights = layer.getWeights();
    slotsFor(node).forEach((slot, i) => {
      const shape = weights[i].shape as number[];
      out.push({ name: `${c.names[id]}.${slot.key}`, shape: slot.toTorch ? slot.toTorch.map((p) => shape[p]) : shape });
    });
  }
  return out;
}

export async function modelToStateDict(graph: Graph, c: Compiled, built: BuiltModel): Promise<TensorEntry[]> {
  const byId = new Map(graph.nodes.map((n) => [n.id, n]));
  const entries: TensorEntry[] = [];
  for (const id of c.order) {
    const layer = built.paramLayers[id];
    if (!layer) continue;
    const node = byId.get(id)!;
    const name = c.names[id];
    const weights = layer.getWeights();
    const slots = slotsFor(node);
    for (let i = 0; i < slots.length; i++) {
      const slot = slots[i];
      const shape = weights[i].shape as number[];
      const data = (await weights[i].data()) as Float32Array;
      if (slot.toTorch) {
        entries.push({
          name: `${name}.${slot.key}`,
          dtype: 'F32',
          shape: slot.toTorch.map((p) => shape[p]),
          data: permute(data, shape, slot.toTorch),
        });
      } else {
        entries.push({ name: `${name}.${slot.key}`, dtype: 'F32', shape, data: Float32Array.from(data) });
      }
    }
    if (node.kind === 'batchnorm') {
      entries.push({ name: `${name}.num_batches_tracked`, dtype: 'I64', shape: [], data: new BigInt64Array([0n]) });
    }
  }
  return entries;
}

export interface LoadReport {
  loaded: number;
  /** Keys the model needs that the file doesn't have, or has in the wrong shape. */
  problems: string[];
  /** Keys in the file the model has no use for. */
  unused: string[];
}

/** Check a state_dict against the model without touching the model. */
export function checkStateDict(graph: Graph, c: Compiled, built: BuiltModel, tensors: TensorEntry[]): LoadReport {
  const byName = new Map(tensors.map((t) => [t.name, t]));
  const expected = expectedKeys(graph, c, built);
  const problems: string[] = [];
  for (const want of expected) {
    const got = byName.get(want.name);
    if (!got) problems.push(`${want.name} is missing`);
    else if (got.dtype !== 'F32') problems.push(`${want.name} isn’t a float tensor`);
    else if (got.shape.join('×') !== want.shape.join('×')) {
      problems.push(`${want.name} is ${got.shape.join('×') || 'a scalar'}, but this model needs ${want.shape.join('×')}`);
    }
  }
  const wanted = new Set(expected.map((e) => e.name));
  const unused = tensors.map((t) => t.name).filter((n) => !wanted.has(n) && !n.endsWith('.num_batches_tracked'));
  return { loaded: expected.length - problems.length, problems, unused };
}

/** Copy a PyTorch state_dict into the model. Throws if anything the model needs is missing or misshapen. */
export function loadStateDict(graph: Graph, c: Compiled, built: BuiltModel, tensors: TensorEntry[]): LoadReport {
  const report = checkStateDict(graph, c, built, tensors);
  if (report.problems.length) {
    const shown = report.problems.slice(0, 4).join('; ');
    const more = report.problems.length > 4 ? `; and ${report.problems.length - 4} more` : '';
    throw new Error(`These weights don’t fit this network: ${shown}${more}.`);
  }
  const byName = new Map(tensors.map((t) => [t.name, t]));
  const byId = new Map(graph.nodes.map((n) => [n.id, n]));
  for (const id of c.order) {
    const layer = built.paramLayers[id];
    if (!layer) continue;
    const node = byId.get(id)!;
    const current = layer.getWeights();
    const next = slotsFor(node).map((slot, i) => {
      const entry = byName.get(`${c.names[id]}.${slot.key}`)!;
      const engineShape = current[i].shape as number[];
      const data = entry.data as Float32Array;
      return tf.tensor(slot.toTorch ? permute(data, entry.shape, inverse(slot.toTorch)) : data, engineShape, 'float32');
    });
    layer.setWeights(next);
    tf.dispose(next);
  }
  return report;
}
