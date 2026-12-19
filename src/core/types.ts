/**
 * Shapes follow the PyTorch convention and never include the batch dimension:
 * a flat vector is [features], an image is [channels, height, width].
 */
export type Shape = number[];

export type ParamValue = number | string | boolean;
export type Params = Record<string, ParamValue>;

export type LayerKind =
  | 'input'
  | 'linear'
  | 'conv2d'
  | 'maxpool2d'
  | 'avgpool2d'
  | 'globalavgpool'
  | 'flatten'
  | 'dropout'
  | 'batchnorm'
  | 'layernorm'
  | 'relu'
  | 'leakyrelu'
  | 'gelu'
  | 'silu'
  | 'sigmoid'
  | 'tanh'
  | 'add'
  | 'concat'
  | 'output';

export interface GraphNode {
  id: string;
  kind: LayerKind;
  params: Params;
}

export interface GraphEdge {
  id: string;
  source: string;
  target: string;
}

export interface Graph {
  nodes: GraphNode[];
  edges: GraphEdge[];
}

export type Task = 'classification' | 'regression';

/** What the model has to consume and produce for the chosen dataset. */
export interface DataSpec {
  inputShape: Shape;
  task: Task;
  /** Number of classes for classification, number of targets for regression. */
  outDim: number;
  classNames?: string[];
  featureNames?: string[];
  targetName?: string;
}

export type LossKind = 'cross_entropy' | 'mse' | 'l1' | 'huber';

export function formatShape(shape: Shape | undefined): string {
  if (!shape) return '—';
  return shape.join('×');
}

export function shapeSize(shape: Shape): number {
  return shape.reduce((a, b) => a * b, 1);
}

export function sameShape(a: Shape, b: Shape): boolean {
  return a.length === b.length && a.every((v, i) => v === b[i]);
}

export function formatCount(n: number): string {
  if (n < 10_000) return n.toLocaleString('en-US');
  if (n < 1_000_000) return `${(n / 1_000).toFixed(n < 100_000 ? 1 : 0)}K`;
  return `${(n / 1_000_000).toFixed(2)}M`;
}
