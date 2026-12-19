import { defaultParams } from './core/layers';
import type { Graph, GraphNode, LayerKind, Params } from './core/types';
import type { DatasetConfig } from './data';
import { DEFAULT_DATASET } from './data';
import type { Hyper } from './engine/trainer';

export interface Template {
  id: string;
  name: string;
  blurb: string;
  dataset: DatasetConfig;
  hyper: Partial<Hyper>;
  build: () => Graph;
}

let counter = 0;
export function uid(prefix = 'n'): string {
  counter++;
  return `${prefix}_${Date.now().toString(36)}${counter.toString(36)}${Math.floor(Math.random() * 1296).toString(36)}`;
}

function make(kind: LayerKind, params: Params = {}): GraphNode {
  return { id: uid(), kind, params: { ...defaultParams(kind), ...params } };
}

function link(edges: Graph['edges'], a: GraphNode, b: GraphNode): void {
  edges.push({ id: uid('e'), source: a.id, target: b.id });
}

/** Input, the given layers in a row, Output. */
function sequential(layers: [LayerKind, Params?][]): Graph {
  const nodes = [make('input'), ...layers.map(([k, p]) => make(k, p)), make('output')];
  const edges: Graph['edges'] = [];
  for (let i = 0; i + 1 < nodes.length; i++) link(edges, nodes[i], nodes[i + 1]);
  return { nodes, edges };
}

function residualNet(): Graph {
  const input = make('input');
  const stem = make('conv2d', { out_channels: 16, kernel_size: 3, padding: 1 });
  const stemBn = make('batchnorm');
  const stemRelu = make('relu');
  const stemPool = make('maxpool2d');
  const c1 = make('conv2d', { out_channels: 16, kernel_size: 3, padding: 1 });
  const b1 = make('batchnorm');
  const r1 = make('relu');
  const c2 = make('conv2d', { out_channels: 16, kernel_size: 3, padding: 1 });
  const b2 = make('batchnorm');
  const add = make('add');
  const r2 = make('relu');
  const pool = make('maxpool2d');
  const flat = make('flatten');
  const fc = make('linear', { out_features: 10 });
  const output = make('output');
  const main = [input, stem, stemBn, stemRelu, stemPool, c1, b1, r1, c2, b2, add, r2, pool, flat, fc, output];
  const edges: Graph['edges'] = [];
  for (let i = 0; i + 1 < main.length; i++) link(edges, main[i], main[i + 1]);
  link(edges, stemPool, add); // the skip connection
  return { nodes: main, edges };
}

export const TEMPLATES: Template[] = [
  {
    id: 'spiral-mlp',
    name: 'Spiral classifier',
    blurb: 'A small MLP on a 2-D toy problem. Trains in seconds and shows the decision boundary live.',
    dataset: { ...DEFAULT_DATASET, kind: 'spiral', samples: 500, noise: 0.15, classes: 2 },
    hyper: { epochs: 120, batchSize: 32, learningRate: 0.01, optimizer: 'adam' },
    build: () =>
      sequential([
        ['linear', { out_features: 32 }],
        ['tanh'],
        ['linear', { out_features: 32 }],
        ['tanh'],
        ['linear', { out_features: 2 }],
      ]),
  },
  {
    id: 'mnist-cnn',
    name: 'MNIST convnet',
    blurb: 'Two conv blocks and a dense head. Around 98% on handwritten digits after a few epochs.',
    dataset: { ...DEFAULT_DATASET, kind: 'mnist', samples: 20000 },
    hyper: { epochs: 3, batchSize: 64, learningRate: 0.001, optimizer: 'adam' },
    build: () =>
      sequential([
        ['conv2d', { out_channels: 32, kernel_size: 3, padding: 1 }],
        ['relu'],
        ['maxpool2d'],
        ['conv2d', { out_channels: 64, kernel_size: 3, padding: 1 }],
        ['relu'],
        ['maxpool2d'],
        ['flatten'],
        ['linear', { out_features: 128 }],
        ['relu'],
        ['dropout', { p: 0.25 }],
        ['linear', { out_features: 10 }],
      ]),
  },
  {
    id: 'mnist-mlp',
    name: 'MNIST MLP',
    blurb: 'The simplest digit classifier: flatten, one hidden layer, done.',
    dataset: { ...DEFAULT_DATASET, kind: 'mnist', samples: 20000 },
    hyper: { epochs: 5, batchSize: 64, learningRate: 0.001, optimizer: 'adam' },
    build: () => sequential([['flatten'], ['linear', { out_features: 128 }], ['relu'], ['linear', { out_features: 10 }]]),
  },
  {
    id: 'mnist-resnet',
    name: 'MNIST residual block',
    blurb: 'BatchNorm and a skip connection, the building block of ResNets.',
    dataset: { ...DEFAULT_DATASET, kind: 'mnist', samples: 20000 },
    hyper: { epochs: 3, batchSize: 64, learningRate: 0.002, optimizer: 'adam' },
    build: residualNet,
  },
  {
    id: 'sine-regression',
    name: 'Curve fitting',
    blurb: 'Regression with MSELoss: fit a noisy sine wave and watch the curve take shape.',
    dataset: { ...DEFAULT_DATASET, kind: 'sine', samples: 400, noise: 0.15 },
    hyper: { epochs: 150, batchSize: 32, learningRate: 0.005, optimizer: 'adam' },
    build: () =>
      sequential([
        ['linear', { out_features: 64 }],
        ['tanh'],
        ['linear', { out_features: 64 }],
        ['tanh'],
        ['linear', { out_features: 1 }],
      ]),
  },
];
