/**
 * PyTorch interop, checked numerically in both directions.
 *
 *   1. `vitest run tests/interop.test.ts` trains the kitchen-sink network for a few steps
 *      and writes model.safetensors, model.py and a reference input/output to tests/.out.
 *   2. `python3 tests/verify_pytorch.py` loads those into real PyTorch and asserts the outputs
 *      match, then saves a state_dict of its own (torch_made.safetensors).
 *   3. Running this file again loads the PyTorch-made weights and asserts the engine
 *      reproduces PyTorch's outputs.
 *
 * `npm run test:interop` runs all three.
 */
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import * as tf from '@tensorflow/tfjs';
import { beforeAll, describe, expect, it } from 'vitest';
import { compileGraph } from '../src/core/graph';
import { buildModel, toEngineShape } from '../src/engine/buildModel';
import { DEFAULT_HYPER, Trainer, makeOptimizer, mulberry32 } from '../src/engine/trainer';
import { decodeSafetensors, encodeSafetensors } from '../src/io/safetensors';
import { loadStateDict, modelToStateDict, permute } from '../src/io/stateDict';
import { generatePyTorch } from '../src/io/torch';
import { imageSpec, kitchenSink } from './fixtures';

const OUT = join(dirname(fileURLToPath(import.meta.url)), '.out');
const N = 6;

function randomTensor(shape: number[], seed: number): Float32Array {
  const rand = mulberry32(seed);
  const out = new Float32Array(shape.reduce((a, b) => a * b, 1));
  for (let i = 0; i < out.length; i++) out[i] = rand() * 2 - 1;
  return out;
}

async function predict(model: tf.LayersModel, x: tf.Tensor): Promise<number[]> {
  const y = tf.tidy(() => model.apply(x, { training: false }) as tf.Tensor);
  const data = Array.from(await y.data());
  y.dispose();
  return data;
}

function maxDiff(a: number[], b: number[]): number {
  return a.reduce((m, v, i) => Math.max(m, Math.abs(v - b[i])), 0);
}

describe('PyTorch interop', () => {
  const graph = kitchenSink();
  const compiled = compileGraph(graph, imageSpec);
  const engineShape = toEngineShape(imageSpec.inputShape); // [H, W, C]
  const xData = randomTensor([N, ...engineShape], 11);

  beforeAll(async () => {
    await tf.setBackend('cpu');
    mkdirSync(OUT, { recursive: true });
  });

  it('exports trained weights and code for PyTorch to check', async () => {
    const built = buildModel(graph, compiled, 3);
    const x = tf.tensor(xData, [N, ...engineShape]);

    // A few real optimizer steps so weights and BatchNorm running statistics move off their defaults.
    const nTrain = 48;
    const labels = new Float32Array(nTrain * imageSpec.outDim);
    for (let i = 0; i < nTrain; i++) labels[i * imageSpec.outDim + (i % imageSpec.outDim)] = 1;
    const data = {
      xTrain: tf.tensor(randomTensor([nTrain, ...engineShape], 5), [nTrain, ...engineShape]),
      yTrain: tf.tensor2d(labels, [nTrain, imageSpec.outDim]),
      nTrain,
      xVal: x,
      yVal: tf.tensor2d(labels.slice(0, N * imageSpec.outDim), [N, imageSpec.outDim]),
      nVal: N,
    };
    const hyper = { ...DEFAULT_HYPER, epochs: 3, batchSize: 16, learningRate: 0.01, weightDecay: 0.01 };
    const trainer = new Trainer(built.model, makeOptimizer(hyper), 'classification', compiled.loss);
    const losses: number[] = [];
    const outcome = await trainer.fit(data, hyper, { onEpoch: (r) => void losses.push(r.trainLoss) });
    expect(outcome).toBe('finished');
    expect(losses).toHaveLength(3);
    expect(losses.every(Number.isFinite)).toBe(true);
    expect(losses[2]).toBeLessThan(losses[0]);

    const output = await predict(built.model, x);
    const entries = await modelToStateDict(graph, compiled, built);
    const bytes = encodeSafetensors(entries, { format: 'pt' });
    writeFileSync(join(OUT, 'model.safetensors'), bytes);
    writeFileSync(join(OUT, 'model.py'), generatePyTorch(graph, compiled, imageSpec));
    writeFileSync(
      join(OUT, 'reference.json'),
      JSON.stringify({
        // torch wants (N, C, H, W)
        inputShape: [N, ...imageSpec.inputShape],
        input: Array.from(permute(xData, [N, ...engineShape], [0, 3, 1, 2])),
        outputShape: [N, imageSpec.outDim],
        output,
      }),
    );

    // Loading the same file into a differently initialized copy must reproduce the outputs exactly.
    const copy = buildModel(graph, compiled, 99);
    expect(maxDiff(await predict(copy.model, x), output)).toBeGreaterThan(1e-3);
    const report = loadStateDict(graph, compiled, copy, decodeSafetensors(bytes).tensors);
    expect(report.problems).toEqual([]);
    expect(maxDiff(await predict(copy.model, x), output)).toBeLessThan(1e-6);
  });

  it('refuses weights that do not fit', async () => {
    const built = buildModel(graph, compiled, 3);
    const entries = await modelToStateDict(graph, compiled, built);
    const broken = entries.filter((e) => e.name !== 'fc1.weight');
    expect(() => loadStateDict(graph, compiled, built, broken)).toThrow(/fc1\.weight is missing/);
  });

  const torchMade = join(OUT, 'torch_made.safetensors');
  it.skipIf(!existsSync(torchMade))('loads weights saved by PyTorch and reproduces its outputs', async () => {
    const built = buildModel(graph, compiled, 7);
    const file = decodeSafetensors(readFileSync(torchMade));
    const report = loadStateDict(graph, compiled, built, file.tensors);
    expect(report.problems).toEqual([]);
    expect(report.unused).toEqual([]);
    const expected = JSON.parse(readFileSync(join(OUT, 'torch_made.json'), 'utf8')) as { output: number[] };
    const x = tf.tensor(xData, [N, ...engineShape]);
    expect(maxDiff(await predict(built.model, x), expected.output)).toBeLessThan(1e-4);
  });
});
