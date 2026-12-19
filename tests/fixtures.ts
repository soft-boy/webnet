import type { DataSpec, Graph, GraphNode, LayerKind, Params } from '../src/core/types';
import { defaultParams } from '../src/core/layers';

export function node(id: string, kind: LayerKind, params: Params = {}): GraphNode {
  return { id, kind, params: { ...defaultParams(kind), ...params } };
}

export function graphOf(nodes: GraphNode[], links: [string, string][]): Graph {
  return { nodes, edges: links.map(([source, target], i) => ({ id: `e${i}`, source, target })) };
}

/** A straight chain: Input, the given layers, Output. */
export function chain(layers: [LayerKind, Params?][]): Graph {
  const nodes = [node('in', 'input'), ...layers.map(([kind, params], i) => node(`n${i}`, kind, params)), node('out', 'output')];
  const links: [string, string][] = [];
  for (let i = 0; i + 1 < nodes.length; i++) links.push([nodes[i].id, nodes[i + 1].id]);
  return graphOf(nodes, links);
}

export const imageSpec: DataSpec = { inputShape: [3, 12, 10], task: 'classification', outDim: 5 };

/**
 * Touches every layer kind, with a non-square multi-channel image so that any
 * mix-up of height, width or channel order shows up as a numeric mismatch.
 */
export function kitchenSink(): Graph {
  const nodes = [
    node('in', 'input'),
    node('conv1', 'conv2d', { out_channels: 8, kernel_size: 3, stride: 1, padding: 1 }),
    node('bn1', 'batchnorm'),
    node('relu1', 'relu'),
    node('conv2', 'conv2d', { out_channels: 8, kernel_size: 3, stride: 1, padding: 1 }),
    node('bn2', 'batchnorm', { momentum: 0.2, eps: 0.001 }),
    node('leaky', 'leakyrelu', { negative_slope: 0.1 }),
    node('add', 'add'),
    node('pool', 'maxpool2d', { kernel_size: 2, stride: 2 }),
    node('conv3', 'conv2d', { out_channels: 12, kernel_size: 3, stride: 2, padding: 0, bias: false }),
    node('gelu', 'gelu'),
    node('conv4', 'conv2d', { out_channels: 4, kernel_size: 1, stride: 1, padding: 0 }),
    node('tanh', 'tanh'),
    node('silu', 'silu'),
    node('cat1', 'concat'),
    node('avg', 'avgpool2d', { kernel_size: 2, stride: 1 }),
    node('gap', 'globalavgpool'),
    node('flat', 'flatten'),
    node('fc1', 'linear', { out_features: 16 }),
    node('bn3', 'batchnorm'),
    node('ln', 'layernorm'),
    node('sig', 'sigmoid'),
    node('drop', 'dropout', { p: 0.3 }),
    node('cat2', 'concat'),
    node('fc2', 'linear', { out_features: 5, bias: false }),
    node('out', 'output'),
  ];
  return graphOf(nodes, [
    ['in', 'conv1'],
    ['conv1', 'bn1'],
    ['bn1', 'relu1'],
    ['relu1', 'conv2'],
    ['conv2', 'bn2'],
    ['bn2', 'leaky'],
    ['leaky', 'add'],
    ['relu1', 'add'],
    ['add', 'pool'],
    ['pool', 'conv3'],
    ['conv3', 'gelu'],
    ['gelu', 'conv4'],
    ['conv4', 'tanh'],
    ['gelu', 'silu'],
    ['silu', 'cat1'],
    ['tanh', 'cat1'],
    ['cat1', 'avg'],
    ['avg', 'gap'],
    ['cat1', 'flat'],
    ['flat', 'fc1'],
    ['fc1', 'bn3'],
    ['bn3', 'ln'],
    ['ln', 'sig'],
    ['sig', 'drop'],
    ['gap', 'cat2'],
    ['drop', 'cat2'],
    ['cat2', 'fc2'],
    ['fc2', 'out'],
  ]);
}
