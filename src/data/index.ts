import type { DataSpec } from '../core/types';
import { shapeSize } from '../core/types';
import type { CsvTable } from './csv';
import { buildTabular, planTabular } from './csv';
import { loadMnist } from './mnist';
import type { SyntheticKind } from './synthetic';
import { makeSynthetic } from './synthetic';

export type DatasetKind = SyntheticKind | 'mnist' | 'csv';

export interface DatasetConfig {
  kind: DatasetKind;
  /** Total samples for the toy datasets; training images for MNIST. */
  samples: number;
  noise: number;
  /** Number of spiral arms (2 or 3). */
  classes: number;
  valSplit: number;
  seed: number;
  csvTarget?: string;
}

export interface DatasetInfo {
  kind: DatasetKind;
  label: string;
  blurb: string;
  group: 'toy' | 'images' | 'yours';
}

export const DATASETS: DatasetInfo[] = [
  { kind: 'spiral', label: 'Spiral', blurb: 'Interleaved arms. Needs a few hidden layers.', group: 'toy' },
  { kind: 'moons', label: 'Moons', blurb: 'Two interlocking half circles.', group: 'toy' },
  { kind: 'circles', label: 'Circles', blurb: 'A ring around a blob.', group: 'toy' },
  { kind: 'xor', label: 'XOR', blurb: 'Opposite corners share a class.', group: 'toy' },
  { kind: 'blobs', label: 'Blobs', blurb: 'Three clusters. Easy.', group: 'toy' },
  { kind: 'sine', label: 'Sine curve', blurb: 'Regression: fit a noisy wave.', group: 'toy' },
  { kind: 'mnist', label: 'MNIST digits', blurb: '28×28 handwritten digits, 10 classes. Downloads 10 MB once.', group: 'images' },
  { kind: 'csv', label: 'Your CSV', blurb: 'Any table with a header row. Pick the column to predict.', group: 'yours' },
];

export const DEFAULT_DATASET: DatasetConfig = { kind: 'spiral', samples: 500, noise: 0.15, classes: 2, valSplit: 0.2, seed: 1 };

export const MNIST_VAL = 2000;

export interface LoadedData {
  key: string;
  spec: DataSpec;
  /** Row-major features in engine layout (images as H×W×C). */
  xTrain: Float32Array;
  /** One-hot rows for classification, target values for regression. */
  yTrain: Float32Array;
  nTrain: number;
  xVal: Float32Array;
  yVal: Float32Array;
  nVal: number;
  norm?: { mean: number[]; std: number[]; yMean: number; yStd: number };
  notes: string[];
}

/** Identifies the data a config produces, so it is only rebuilt when something relevant changes. */
export function dataKey(config: DatasetConfig, csvName?: string): string {
  switch (config.kind) {
    case 'mnist':
      return `mnist:${config.samples}`;
    case 'csv':
      return `csv:${csvName}:${config.csvTarget}:${config.valSplit}:${config.seed}`;
    default:
      return `${config.kind}:${config.samples}:${config.noise}:${config.classes}:${config.valSplit}:${config.seed}`;
  }
}

/** What the model has to consume and produce. Synchronous, so the editor can check shapes as you type. */
export function specFor(config: DatasetConfig, csv?: CsvTable | null): DataSpec {
  switch (config.kind) {
    case 'mnist':
      return { inputShape: [1, 28, 28], task: 'classification', outDim: 10, classNames: ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9'] };
    case 'sine':
      return { inputShape: [1], task: 'regression', outDim: 1, featureNames: ['x'], targetName: 'y' };
    case 'csv': {
      if (!csv) return { inputShape: [1], task: 'regression', outDim: 1 };
      try {
        const plan = planTabular(csv, config.csvTarget ?? csv.headers[csv.headers.length - 1]);
        return {
          inputShape: [plan.featureNames.length],
          task: plan.task,
          outDim: plan.outDim,
          classNames: plan.classNames,
          featureNames: plan.featureNames,
          targetName: csv.headers[plan.targetColumn],
        };
      } catch {
        return { inputShape: [1], task: 'regression', outDim: 1 };
      }
    }
    default: {
      const k = config.kind === 'blobs' ? 3 : config.kind === 'spiral' ? Math.max(2, Math.min(3, config.classes)) : 2;
      return {
        inputShape: [2],
        task: 'classification',
        outDim: k,
        classNames: ['A', 'B', 'C'].slice(0, k),
        featureNames: ['x₁', 'x₂'],
      };
    }
  }
}

function oneHot(labels: ArrayLike<number>, n: number, classes: number): Float32Array {
  const out = new Float32Array(n * classes);
  for (let i = 0; i < n; i++) out[i * classes + labels[i]] = 1;
  return out;
}

export async function loadData(
  config: DatasetConfig,
  csv: { name: string; table: CsvTable } | null,
  onProgress: (fraction: number, label: string) => void = () => {},
): Promise<LoadedData> {
  const key = dataKey(config, csv?.name);

  if (config.kind === 'mnist') {
    const spec = specFor(config);
    const { train, val } = await loadMnist(config.samples, MNIST_VAL, onProgress);
    return {
      key,
      spec,
      xTrain: train.images,
      yTrain: oneHot(train.labels, train.count, 10),
      nTrain: train.count,
      xVal: val.images,
      yVal: oneHot(val.labels, val.count, 10),
      nVal: val.count,
      notes: [],
    };
  }

  if (config.kind === 'csv') {
    if (!csv) throw new Error('Choose a CSV file first.');
    const target = config.csvTarget ?? csv.table.headers[csv.table.headers.length - 1];
    const t = buildTabular(csv.table, target, config.valSplit, config.seed);
    return {
      key,
      spec: specFor(config, csv.table),
      xTrain: t.xTrain,
      yTrain: t.yTrain,
      nTrain: t.nTrain,
      xVal: t.xVal,
      yVal: t.yVal,
      nVal: t.nVal,
      norm: t.norm,
      notes: t.notes,
    };
  }

  const spec = specFor(config);
  const n = Math.max(20, Math.round(config.samples));
  const made = makeSynthetic(config.kind, n, config.noise, config.classes, config.seed);
  const nVal = Math.max(1, Math.round(n * config.valSplit));
  const nTrain = n - nVal;
  const d = shapeSize(spec.inputShape);
  const y = spec.task === 'classification' ? oneHot(made.y, n, spec.outDim) : made.y;
  const yWidth = spec.task === 'classification' ? spec.outDim : 1;
  return {
    key,
    spec,
    xTrain: made.x.slice(0, nTrain * d),
    yTrain: y.slice(0, nTrain * yWidth),
    nTrain,
    xVal: made.x.slice(nTrain * d),
    yVal: y.slice(nTrain * yWidth),
    nVal,
    notes: [],
  };
}

/** Class index of row i in a one-hot matrix. */
export function labelOf(y: Float32Array, i: number, classes: number): number {
  for (let c = 0; c < classes; c++) if (y[i * classes + c] > 0.5) return c;
  return 0;
}
