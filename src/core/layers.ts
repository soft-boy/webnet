import type { LayerKind, Params, ParamValue, Shape } from './types';
import { formatShape, sameShape, shapeSize } from './types';

export type Category = 'io' | 'layer' | 'norm' | 'act' | 'merge';

export interface ParamSpec {
  key: string;
  label: string;
  type: 'int' | 'float' | 'bool' | 'select';
  default: ParamValue;
  min?: number;
  max?: number;
  step?: number;
  options?: { value: string; label: string }[];
  help?: string;
}

export interface LayerDef {
  kind: LayerKind;
  label: string;
  /** The torch.nn class (or function) this node maps to. */
  torch: string;
  category: Category;
  blurb: string;
  params: ParamSpec[];
  /** How many inputs the node takes. */
  arity: 0 | 1 | 'many';
  hasOutput: boolean;
  /** Output shape for the given input shapes. Throws an Error with a user-facing message. */
  infer: (inputs: Shape[], p: Params) => Shape;
  /** Trainable parameter count. */
  paramCount: (inputs: Shape[], p: Params) => number;
  /** One short phrase shown on the node. */
  summary: (p: Params, inputs: Shape[]) => string;
}

export const CATEGORY_LABEL: Record<Category, string> = {
  io: 'Input / output',
  layer: 'Layers',
  norm: 'Normalize & regularize',
  act: 'Activations',
  merge: 'Merge',
};

const num = (p: Params, key: string): number => Number(p[key]);
const flag = (p: Params, key: string): boolean => Boolean(p[key]);

function needImage(name: string, s: Shape): void {
  if (s.length !== 3) {
    throw new Error(
      `${name} needs an image-shaped input (C×H×W), but got ${formatShape(s)}.`,
    );
  }
}

function needFlat(name: string, s: Shape): void {
  if (s.length !== 1) {
    throw new Error(`${name} needs a flat input, but got ${formatShape(s)}. Add a Flatten before it.`);
  }
}

function windowOut(size: number, kernel: number, stride: number, pad: number, name: string): number {
  const out = Math.floor((size + 2 * pad - kernel) / stride) + 1;
  if (size + 2 * pad < kernel || out < 1) {
    throw new Error(`${name}: kernel ${kernel} is larger than the ${size}px input${pad ? ' plus padding' : ''}.`);
  }
  return out;
}

const identity = (inputs: Shape[]): Shape => inputs[0];
const noParams = (): number => 0;

function activation(kind: LayerKind, label: string, torch: string, blurb: string, extra: Partial<LayerDef> = {}): LayerDef {
  return {
    kind,
    label,
    torch,
    category: 'act',
    blurb,
    params: [],
    arity: 1,
    hasOutput: true,
    infer: identity,
    paramCount: noParams,
    summary: () => '',
    ...extra,
  };
}

const pool = (kind: 'maxpool2d' | 'avgpool2d', label: string, torch: string, blurb: string): LayerDef => ({
  kind,
  label,
  torch,
  category: 'layer',
  blurb,
  params: [
    { key: 'kernel_size', label: 'Kernel size', type: 'int', default: 2, min: 1, max: 16 },
    { key: 'stride', label: 'Stride', type: 'int', default: 2, min: 1, max: 16 },
  ],
  arity: 1,
  hasOutput: true,
  infer: ([s], p) => {
    needImage(label, s);
    const k = num(p, 'kernel_size');
    const st = num(p, 'stride');
    return [s[0], windowOut(s[1], k, st, 0, label), windowOut(s[2], k, st, 0, label)];
  },
  paramCount: noParams,
  summary: (p) => `${num(p, 'kernel_size')}×${num(p, 'kernel_size')}, stride ${num(p, 'stride')}`,
});

const DEFS: LayerDef[] = [
  {
    kind: 'input',
    label: 'Input',
    torch: 'x',
    category: 'io',
    blurb: 'One sample from the dataset. Its shape follows the dataset you pick in the Data tab.',
    params: [],
    arity: 0,
    hasOutput: true,
    infer: () => {
      throw new Error('Input shape comes from the dataset.');
    },
    paramCount: noParams,
    summary: () => '',
  },
  {
    kind: 'linear',
    label: 'Linear',
    torch: 'nn.Linear',
    category: 'layer',
    blurb: 'Fully connected layer: every input feature connects to every output feature.',
    params: [
      { key: 'out_features', label: 'Out features', type: 'int', default: 64, min: 1, max: 8192 },
      { key: 'bias', label: 'Bias', type: 'bool', default: true },
    ],
    arity: 1,
    hasOutput: true,
    infer: ([s], p) => {
      needFlat('Linear', s);
      return [num(p, 'out_features')];
    },
    paramCount: ([s], p) => s[0] * num(p, 'out_features') + (flag(p, 'bias') ? num(p, 'out_features') : 0),
    summary: (p) => `${num(p, 'out_features')} units`,
  },
  {
    kind: 'conv2d',
    label: 'Conv2d',
    torch: 'nn.Conv2d',
    category: 'layer',
    blurb: 'Slides learned filters over an image to pick up local patterns.',
    params: [
      { key: 'out_channels', label: 'Out channels', type: 'int', default: 16, min: 1, max: 1024 },
      { key: 'kernel_size', label: 'Kernel size', type: 'int', default: 3, min: 1, max: 15 },
      { key: 'stride', label: 'Stride', type: 'int', default: 1, min: 1, max: 8 },
      { key: 'padding', label: 'Padding', type: 'int', default: 1, min: 0, max: 7, help: 'Zero pixels added to every side. (kernel − 1) / 2 keeps the size at stride 1.' },
      { key: 'bias', label: 'Bias', type: 'bool', default: true },
    ],
    arity: 1,
    hasOutput: true,
    infer: ([s], p) => {
      needImage('Conv2d', s);
      const k = num(p, 'kernel_size');
      const st = num(p, 'stride');
      const pad = num(p, 'padding');
      return [num(p, 'out_channels'), windowOut(s[1], k, st, pad, 'Conv2d'), windowOut(s[2], k, st, pad, 'Conv2d')];
    },
    paramCount: ([s], p) => {
      const k = num(p, 'kernel_size');
      const o = num(p, 'out_channels');
      return k * k * s[0] * o + (flag(p, 'bias') ? o : 0);
    },
    summary: (p) => `${num(p, 'out_channels')} filters, ${num(p, 'kernel_size')}×${num(p, 'kernel_size')}`,
  },
  pool('maxpool2d', 'MaxPool2d', 'nn.MaxPool2d', 'Shrinks an image by keeping the largest value in each window.'),
  pool('avgpool2d', 'AvgPool2d', 'nn.AvgPool2d', 'Shrinks an image by averaging each window.'),
  {
    kind: 'globalavgpool',
    label: 'GlobalAvgPool',
    torch: 'nn.AdaptiveAvgPool2d(1)',
    category: 'layer',
    blurb: 'Averages each channel down to one number, turning C×H×W into a flat vector of C.',
    params: [],
    arity: 1,
    hasOutput: true,
    infer: ([s]) => {
      needImage('GlobalAvgPool', s);
      return [s[0]];
    },
    paramCount: noParams,
    summary: () => 'C×H×W → C',
  },
  {
    kind: 'flatten',
    label: 'Flatten',
    torch: 'nn.Flatten',
    category: 'layer',
    blurb: 'Unrolls an image into a flat vector so Linear layers can read it.',
    params: [],
    arity: 1,
    hasOutput: true,
    infer: ([s]) => [shapeSize(s)],
    paramCount: noParams,
    summary: () => '',
  },
  {
    kind: 'batchnorm',
    label: 'BatchNorm',
    torch: 'nn.BatchNorm1d / 2d',
    category: 'norm',
    blurb: 'Normalizes each feature over the batch. Becomes BatchNorm2d after a conv, BatchNorm1d after a Linear.',
    params: [
      { key: 'momentum', label: 'Momentum', type: 'float', default: 0.1, min: 0.001, max: 1, step: 0.01 },
      { key: 'eps', label: 'Epsilon', type: 'float', default: 1e-5, min: 1e-8, max: 1e-2, step: 1e-5 },
    ],
    arity: 1,
    hasOutput: true,
    infer: ([s]) => {
      if (s.length !== 1 && s.length !== 3) throw new Error(`BatchNorm can't handle a ${formatShape(s)} input.`);
      return s;
    },
    paramCount: ([s]) => 2 * s[0],
    summary: (_p, [s]) => (s ? (s.length === 3 ? '2d' : '1d') : ''),
  },
  {
    kind: 'layernorm',
    label: 'LayerNorm',
    torch: 'nn.LayerNorm',
    category: 'norm',
    blurb: 'Normalizes the features of each sample on its own. Works on flat inputs.',
    params: [{ key: 'eps', label: 'Epsilon', type: 'float', default: 1e-5, min: 1e-8, max: 1e-2, step: 1e-5 }],
    arity: 1,
    hasOutput: true,
    infer: ([s]) => {
      needFlat('LayerNorm', s);
      return s;
    },
    paramCount: ([s]) => 2 * s[0],
    summary: () => '',
  },
  {
    kind: 'dropout',
    label: 'Dropout',
    torch: 'nn.Dropout',
    category: 'norm',
    blurb: 'Randomly zeroes activations while training to reduce overfitting. Does nothing at inference.',
    params: [{ key: 'p', label: 'Drop probability', type: 'float', default: 0.25, min: 0, max: 0.95, step: 0.05 }],
    arity: 1,
    hasOutput: true,
    infer: identity,
    paramCount: noParams,
    summary: (p) => `p = ${num(p, 'p')}`,
  },
  activation('relu', 'ReLU', 'nn.ReLU', 'max(0, x). The default choice.'),
  activation('leakyrelu', 'LeakyReLU', 'nn.LeakyReLU', 'Like ReLU, but lets a small slope through for negative inputs.', {
    params: [{ key: 'negative_slope', label: 'Negative slope', type: 'float', default: 0.01, min: 0, max: 1, step: 0.01 }],
    summary: (p) => `slope ${num(p, 'negative_slope')}`,
  }),
  activation('gelu', 'GELU', 'nn.GELU', 'Smooth ReLU-like curve used in transformers.'),
  activation('silu', 'SiLU', 'nn.SiLU', 'x · sigmoid(x), also known as Swish.'),
  activation('sigmoid', 'Sigmoid', 'nn.Sigmoid', 'Squashes values into 0…1.'),
  activation('tanh', 'Tanh', 'nn.Tanh', 'Squashes values into −1…1.'),
  {
    kind: 'add',
    label: 'Add',
    torch: 'torch.add',
    category: 'merge',
    blurb: 'Adds its inputs element by element. Use it for skip (residual) connections.',
    params: [],
    arity: 'many',
    hasOutput: true,
    infer: (inputs) => {
      if (inputs.length < 2) throw new Error('Add needs at least two inputs.');
      const first = inputs[0];
      for (const s of inputs) {
        if (!sameShape(s, first)) {
          throw new Error(`Add needs matching shapes, but got ${inputs.map(formatShape).join(' and ')}.`);
        }
      }
      return first;
    },
    paramCount: noParams,
    summary: (_p, inputs) => (inputs.length ? `${inputs.length} inputs` : ''),
  },
  {
    kind: 'concat',
    label: 'Concat',
    torch: 'torch.cat',
    category: 'merge',
    blurb: 'Joins its inputs along the channel (or feature) dimension.',
    params: [],
    arity: 'many',
    hasOutput: true,
    infer: (inputs) => {
      if (inputs.length < 2) throw new Error('Concat needs at least two inputs.');
      const first = inputs[0];
      for (const s of inputs) {
        const sameRest = s.length === first.length && s.slice(1).every((v, i) => v === first[i + 1]);
        if (!sameRest) {
          throw new Error(`Concat needs inputs that match except in channels, but got ${inputs.map(formatShape).join(' and ')}.`);
        }
      }
      return [inputs.reduce((a, s) => a + s[0], 0), ...first.slice(1)];
    },
    paramCount: noParams,
    summary: (_p, inputs) => (inputs.length ? `${inputs.length} inputs` : ''),
  },
  {
    kind: 'output',
    label: 'Output',
    torch: 'loss',
    category: 'io',
    blurb: 'The model’s prediction. The loss compares it with the dataset’s target while training.',
    params: [
      {
        key: 'loss',
        label: 'Loss',
        type: 'select',
        default: 'auto',
        options: [
          { value: 'auto', label: 'Auto (match the dataset)' },
          { value: 'cross_entropy', label: 'CrossEntropyLoss' },
          { value: 'mse', label: 'MSELoss' },
          { value: 'l1', label: 'L1Loss' },
          { value: 'huber', label: 'HuberLoss' },
        ],
      },
    ],
    arity: 1,
    hasOutput: false,
    infer: identity,
    paramCount: noParams,
    summary: () => '',
  },
];

export const LAYERS: Record<LayerKind, LayerDef> = Object.fromEntries(DEFS.map((d) => [d.kind, d])) as Record<
  LayerKind,
  LayerDef
>;

/** Layer kinds offered in the palette, in display order. */
export const PALETTE: { category: Category; kinds: LayerKind[] }[] = [
  { category: 'layer', kinds: ['linear', 'conv2d', 'maxpool2d', 'avgpool2d', 'globalavgpool', 'flatten'] },
  { category: 'norm', kinds: ['batchnorm', 'layernorm', 'dropout'] },
  { category: 'act', kinds: ['relu', 'leakyrelu', 'gelu', 'silu', 'sigmoid', 'tanh'] },
  { category: 'merge', kinds: ['add', 'concat'] },
];

export function defaultParams(kind: LayerKind): Params {
  const out: Params = {};
  for (const spec of LAYERS[kind].params) out[spec.key] = spec.default;
  return out;
}

/** Clamp and coerce a raw value to what the param spec allows. */
export function coerceParam(spec: ParamSpec, raw: ParamValue): ParamValue {
  if (spec.type === 'bool') return Boolean(raw);
  if (spec.type === 'select') return String(raw);
  let v = Number(raw);
  if (!Number.isFinite(v)) v = Number(spec.default);
  if (spec.type === 'int') v = Math.round(v);
  if (spec.min !== undefined) v = Math.max(spec.min, v);
  if (spec.max !== undefined) v = Math.min(spec.max, v);
  return v;
}
