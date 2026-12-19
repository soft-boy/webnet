import * as tf from '@tensorflow/tfjs';
import type { LossKind, Task } from '../core/types';

export type OptimizerKind = 'adam' | 'sgd' | 'rmsprop';
export type ScheduleKind = 'constant' | 'cosine';

export interface Hyper {
  epochs: number;
  batchSize: number;
  optimizer: OptimizerKind;
  learningRate: number;
  /** SGD and RMSprop only. */
  momentum: number;
  /** Decoupled weight decay (AdamW-style), applied to weights but not biases or norms. */
  weightDecay: number;
  schedule: ScheduleKind;
  seed: number;
}

export const DEFAULT_HYPER: Hyper = {
  epochs: 20,
  batchSize: 32,
  optimizer: 'adam',
  learningRate: 0.001,
  momentum: 0.9,
  weightDecay: 0,
  schedule: 'constant',
  seed: 1,
};

export interface TrainTensors {
  xTrain: tf.Tensor;
  yTrain: tf.Tensor;
  nTrain: number;
  xVal: tf.Tensor;
  yVal: tf.Tensor;
  nVal: number;
}

export interface BatchUpdate {
  epoch: number;
  batch: number;
  batches: number;
  loss: number;
  /** This batch's accuracy (0…1) or mean absolute error. */
  metric: number;
  lr: number;
  samplesPerSec: number;
}

export interface EpochResult {
  epoch: number;
  trainLoss: number;
  /** Accuracy (0…1) for classification, mean absolute error for regression. */
  trainMetric: number;
  valLoss: number;
  valMetric: number;
  seconds: number;
}

export interface TrainCallbacks {
  onBatch?: (u: BatchUpdate) => void;
  onEpoch?: (r: EpochResult) => void | Promise<void>;
}

export type TrainOutcome = 'finished' | 'stopped';

/** Deterministic PRNG so a seed reproduces the same shuffles. */
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// A macrotask that isn't throttled in background tabs the way timers and animation frames are.
const channel = typeof MessageChannel !== 'undefined' ? new MessageChannel() : null;
const waiting: (() => void)[] = [];
if (channel) channel.port1.onmessage = () => waiting.shift()?.();
export function yieldToUI(): Promise<void> {
  return new Promise((resolve) => {
    if (!channel) {
      setTimeout(resolve, 0);
      return;
    }
    waiting.push(resolve);
    channel.port2.postMessage(0);
  });
}

export function lossFn(kind: LossKind): (y: tf.Tensor, pred: tf.Tensor) => tf.Scalar {
  switch (kind) {
    case 'cross_entropy':
      return (y, pred) => tf.losses.softmaxCrossEntropy(y, pred) as tf.Scalar;
    case 'mse':
      return (y, pred) => tf.losses.meanSquaredError(y, pred) as tf.Scalar;
    case 'l1':
      return (y, pred) => tf.losses.absoluteDifference(y, pred) as tf.Scalar;
    case 'huber':
      return (y, pred) => tf.losses.huberLoss(y, pred) as tf.Scalar;
  }
}

/** Summed over the batch: number of correct predictions, or total absolute error. */
function metricSum(task: Task, y: tf.Tensor, pred: tf.Tensor): tf.Scalar {
  if (task === 'classification') {
    return tf.sum(tf.cast(tf.equal(tf.argMax(pred, -1), tf.argMax(y, -1)), 'float32'));
  }
  return tf.sum(tf.abs(tf.sub(pred, y)));
}

export function makeOptimizer(h: Hyper): tf.Optimizer {
  switch (h.optimizer) {
    case 'sgd':
      return h.momentum > 0 ? tf.train.momentum(h.learningRate, h.momentum) : tf.train.sgd(h.learningRate);
    case 'rmsprop':
      // torch's RMSprop defaults: alpha (decay) 0.99, eps 1e-8.
      return tf.train.rmsprop(h.learningRate, 0.99, h.momentum, 1e-8);
    case 'adam':
    default:
      return tf.train.adam(h.learningRate, 0.9, 0.999, 1e-8);
  }
}

function setLearningRate(opt: tf.Optimizer, lr: number): void {
  const o = opt as unknown as { setLearningRate?: (lr: number) => void; learningRate: number };
  if (typeof o.setLearningRate === 'function') o.setLearningRate(lr);
  else o.learningRate = lr;
}

export class Trainer {
  private stopRequested = false;
  private paused = false;
  private resume: (() => void) | null = null;
  /** Optimizer steps taken so far, across continued runs. */
  step = 0;
  epochsDone = 0;

  constructor(
    private model: tf.LayersModel,
    private optimizer: tf.Optimizer,
    private task: Task,
    private loss: LossKind,
  ) {}

  stop(): void {
    this.stopRequested = true;
    this.setPaused(false);
  }

  setPaused(paused: boolean): void {
    this.paused = paused;
    if (!paused && this.resume) {
      this.resume();
      this.resume = null;
    }
  }

  get isPaused(): boolean {
    return this.paused;
  }

  private waitWhilePaused(): Promise<void> {
    if (!this.paused) return Promise.resolve();
    return new Promise((resolve) => (this.resume = resolve));
  }

  /** Loss and metric over a whole split, in inference mode. */
  async evaluate(x: tf.Tensor, y: tf.Tensor, n: number, batchSize = 256): Promise<{ loss: number; metric: number }> {
    if (n === 0) return { loss: NaN, metric: NaN };
    const loss = lossFn(this.loss);
    let lossSum = 0;
    let metricTotal = 0;
    for (let start = 0; start < n; start += batchSize) {
      const size = Math.min(batchSize, n - start);
      const [l, m] = tf.tidy(() => {
        const xb = x.slice(start, size);
        const yb = y.slice(start, size);
        const pred = this.model.apply(xb, { training: false }) as tf.Tensor;
        return [loss(yb, pred), metricSum(this.task, yb, pred)];
      });
      const [lv, mv] = await Promise.all([l.data(), m.data()]);
      tf.dispose([l, m]);
      lossSum += lv[0] * size;
      metricTotal += mv[0];
    }
    const outDim = y.shape[1] ?? 1;
    return { loss: lossSum / n, metric: metricTotal / (this.task === 'classification' ? n : n * outDim) };
  }

  async fit(data: TrainTensors, h: Hyper, cb: TrainCallbacks = {}): Promise<TrainOutcome> {
    this.stopRequested = false;
    const { xTrain, yTrain, nTrain } = data;
    const batchSize = Math.max(1, Math.min(h.batchSize, nTrain));
    const batches = Math.ceil(nTrain / batchSize);
    const totalSteps = h.epochs * batches;
    const firstStep = this.step;
    const loss = lossFn(this.loss);
    const variables = this.model.trainableWeights.map((w) => w.read() as tf.Variable);
    const decayed = h.weightDecay > 0 ? variables.filter((v) => v.rank >= 2) : [];
    const outDim = yTrain.shape[1] ?? 1;
    const random = mulberry32(h.seed * 7919 + this.epochsDone);
    const order = new Int32Array(nTrain);
    for (let i = 0; i < nTrain; i++) order[i] = i;

    let lastYield = performance.now();
    for (let e = 0; e < h.epochs; e++) {
      const epochStart = performance.now();
      for (let i = nTrain - 1; i > 0; i--) {
        const j = Math.floor(random() * (i + 1));
        const t = order[i];
        order[i] = order[j];
        order[j] = t;
      }
      let lossSum = 0;
      let metricTotal = 0;
      let seen = 0;

      for (let b = 0; b < batches; b++) {
        await this.waitWhilePaused();
        if (this.stopRequested) return 'stopped';

        const progress = (this.step - firstStep) / Math.max(1, totalSteps - 1);
        const lr = h.schedule === 'cosine' ? h.learningRate * 0.5 * (1 + Math.cos(Math.PI * Math.min(1, progress))) : h.learningRate;
        setLearningRate(this.optimizer, lr);

        const ids = order.subarray(b * batchSize, Math.min(nTrain, (b + 1) * batchSize));
        const size = ids.length;
        const index = tf.tensor1d(ids, 'int32');
        const xb = tf.gather(xTrain, index);
        const yb = tf.gather(yTrain, index);
        let metric: tf.Scalar | undefined;
        const cost = this.optimizer.minimize(
          () => {
            const pred = this.model.apply(xb, { training: true }) as tf.Tensor;
            metric = tf.keep(metricSum(this.task, yb, pred));
            return loss(yb, pred);
          },
          true,
          variables,
        )!;
        if (decayed.length) {
          tf.tidy(() => {
            const keep = 1 - lr * h.weightDecay;
            for (const v of decayed) v.assign(tf.mul(v, keep));
          });
        }
        const [lossValue, metricValue] = await Promise.all([cost.data(), metric!.data()]);
        tf.dispose([index, xb, yb, cost, metric!]);
        this.step++;

        if (!Number.isFinite(lossValue[0])) {
          throw new Error('The loss blew up to infinity or NaN. Try a lower learning rate.');
        }
        lossSum += lossValue[0] * size;
        metricTotal += metricValue[0];
        seen += size;

        const now = performance.now();
        cb.onBatch?.({
          epoch: this.epochsDone,
          batch: b + 1,
          batches,
          loss: lossValue[0],
          metric: metricValue[0] / (this.task === 'classification' ? size : size * outDim),
          lr,
          samplesPerSec: seen / Math.max(0.001, (now - epochStart) / 1000),
        });
        if (now - lastYield > 14) {
          await yieldToUI();
          lastYield = performance.now();
        }
      }

      const val = await this.evaluate(data.xVal, data.yVal, data.nVal);
      this.epochsDone++;
      await cb.onEpoch?.({
        epoch: this.epochsDone,
        trainLoss: lossSum / seen,
        trainMetric: metricTotal / (this.task === 'classification' ? seen : seen * outDim),
        valLoss: val.loss,
        valMetric: val.metric,
        seconds: (performance.now() - epochStart) / 1000,
      });
      await yieldToUI();
      lastYield = performance.now();
    }
    return 'finished';
  }
}
