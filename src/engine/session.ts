/**
 * Everything that isn't plain data lives here: the loaded dataset, its GPU tensors,
 * the live model and the training loop. The store only holds what the UI draws.
 */
import * as tf from '@tensorflow/tfjs';
import type { Compiled } from '../core/graph';
import { compileGraph, firstProblem, graphFingerprint } from '../core/graph';
import { autoLayout } from '../core/layout';
import type { DataSpec, Graph } from '../core/types';
import { sameShape } from '../core/types';
import type { DatasetConfig, LoadedData } from '../data';
import { dataKey, loadData } from '../data';
import { decodeSafetensors, encodeSafetensors } from '../io/safetensors';
import { loadStateDict, modelToStateDict } from '../io/stateDict';
import { generatePyTorch } from '../io/torch';
import type { CurvePoint } from '../store';
import { toGraph, useStore } from '../store';
import { initBackend } from './backend';
import type { BuiltModel } from './buildModel';
import { buildModel, toEngineShape } from './buildModel';
import type { Hyper, TrainTensors } from './trainer';
import { Trainer, makeOptimizer } from './trainer';

interface Live {
  built: BuiltModel;
  graph: Graph;
  compiled: Compiled;
  spec: DataSpec;
  fingerprint: string;
  trainer: Trainer;
  optimizer: tf.Optimizer;
  optimizerKey: string;
  norm?: LoadedData['norm'];
  datasetLabel: string;
}

let live: Live | null = null;
let data: LoadedData | null = null;
let tensors: (TrainTensors & { key: string }) | null = null;
let loading: { key: string; promise: Promise<LoadedData> } | null = null;
let busy = false;
let version = 0;

const store = useStore;

export async function startBackend(): Promise<void> {
  try {
    store.setState({ backend: await initBackend(), backendFailed: false });
  } catch (err) {
    console.error(err);
    store.setState({ backendFailed: true });
  }
}

export function getData(): LoadedData | null {
  const { dataset, csv } = store.getState();
  return data && data.key === dataKey(dataset, csv?.name) ? data : null;
}

export function getLiveSpec(): DataSpec | null {
  return live?.spec ?? null;
}

export function getLiveNorm(): LoadedData['norm'] | undefined {
  return live?.norm;
}

function sameSpec(a: DataSpec, b: DataSpec): boolean {
  return a.task === b.task && a.outDim === b.outDim && sameShape(a.inputShape, b.inputShape);
}

/** Can the live model be run on the data that is currently loaded? */
export function modelFitsData(): boolean {
  const d = getData();
  return Boolean(live && d && sameSpec(live.spec, d.spec));
}

/** Load (or reuse) the data for the dataset currently chosen. */
export function ensureData(): Promise<LoadedData> {
  const { dataset, csv } = store.getState();
  const key = dataKey(dataset, csv?.name);
  if (data?.key === key) return Promise.resolve(data);
  if (loading?.key === key) return loading.promise;

  store.setState({ dataStatus: { state: 'loading', key, progress: 0, message: 'Preparing data' } });
  const promise = loadData(dataset, csv, (progress, message) => {
    if (loading?.key === key) store.setState({ dataStatus: { state: 'loading', key, progress, message } });
  })
    .then((loaded) => {
      if (loading?.key !== key) return loaded; // the user moved on to another dataset meanwhile
      loading = null;
      data = loaded;
      store.setState({ dataStatus: { state: 'ready', key, nTrain: loaded.nTrain, nVal: loaded.nVal, notes: loaded.notes } });
      return loaded;
    })
    .catch((err: Error) => {
      if (loading?.key === key) {
        loading = null;
        store.setState({ dataStatus: { state: 'error', key, message: err.message } });
      }
      throw err;
    });
  loading = { key, promise };
  return promise;
}

function tensorsFor(d: LoadedData): TrainTensors {
  if (tensors?.key === d.key) return tensors;
  if (tensors) tf.dispose([tensors.xTrain, tensors.yTrain, tensors.xVal, tensors.yVal]);
  const shape = toEngineShape(d.spec.inputShape);
  const yWidth = d.spec.task === 'classification' ? d.spec.outDim : 1;
  tensors = {
    key: d.key,
    xTrain: tf.tensor(d.xTrain, [d.nTrain, ...shape]),
    yTrain: tf.tensor2d(d.yTrain, [d.nTrain, yWidth]),
    nTrain: d.nTrain,
    xVal: tf.tensor(d.xVal, [d.nVal, ...shape]),
    yVal: tf.tensor2d(d.yVal, [d.nVal, yWidth]),
    nVal: d.nVal,
  };
  return tensors;
}

function disposeLive(): void {
  if (!live) return;
  live.built.model.dispose();
  live.optimizer.dispose();
  live = null;
}

function optimizerKey(h: Hyper): string {
  return `${h.optimizer}:${h.optimizer === 'adam' ? '' : h.momentum}`;
}

function datasetLabel(config: DatasetConfig, csvName?: string): string {
  return config.kind === 'csv' ? (csvName ?? 'CSV') : config.kind;
}

function publishModel(source: 'trained' | 'imported'): void {
  if (!live) return;
  store.setState({
    model: {
      fingerprint: live.fingerprint,
      params: live.compiled.totalParams,
      epochs: live.trainer.epochsDone,
      source,
      version: ++version,
    },
  });
}

/** What pressing Train would do right now. */
export function trainIntent(): 'fresh' | 'continue' | 'rebuild' {
  const s = store.getState();
  if (!live) return 'fresh';
  if (!s.compiled.valid) return 'rebuild';
  return graphFingerprint(toGraph(s.nodes, s.edges), s.compiled, s.spec) === live.fingerprint ? 'continue' : 'rebuild';
}

export function isBusy(): boolean {
  return busy;
}

export async function train(): Promise<void> {
  if (busy) return;
  const s = store.getState();
  const graph = toGraph(s.nodes, s.edges);
  const spec = s.spec;
  const compiled = compileGraph(graph, spec);
  if (!compiled.valid) {
    s.notify('error', firstProblem(graph, compiled) ?? 'The graph has problems that need fixing first.');
    return;
  }
  if (!s.backend) {
    s.notify('error', 'The compute backend is still starting. Try again in a moment.');
    return;
  }

  busy = true;
  const hyper = { ...s.hyper };
  store.setState({ tab: 'train', run: { ...s.run, status: 'preparing', message: undefined, batch: 0, batches: 0 } });
  try {
    const d = await ensureData();
    const t = tensorsFor(d);
    const fingerprint = graphFingerprint(graph, compiled, spec);

    if (!live || live.fingerprint !== fingerprint) {
      disposeLive();
      const built = buildModel(graph, compiled, hyper.seed);
      const optimizer = makeOptimizer(hyper);
      live = {
        built,
        graph,
        compiled,
        spec,
        fingerprint,
        optimizer,
        optimizerKey: optimizerKey(hyper),
        trainer: new Trainer(built.model, optimizer, spec.task, compiled.loss),
        norm: d.norm,
        datasetLabel: datasetLabel(s.dataset, s.csv?.name),
      };
      store.setState({ curve: [], epochs: [] });
    } else {
      // Same network: keep the weights, pick up any change of loss or optimizer.
      if (live.optimizerKey !== optimizerKey(hyper)) {
        live.optimizer.dispose();
        live.optimizer = makeOptimizer(hyper);
        live.optimizerKey = optimizerKey(hyper);
      }
      const previous = live.trainer;
      live.trainer = new Trainer(live.built.model, live.optimizer, spec.task, compiled.loss);
      live.trainer.step = previous.step;
      live.trainer.epochsDone = previous.epochsDone;
      live.compiled = { ...live.compiled, loss: compiled.loss };
      live.norm = d.norm;
      live.datasetLabel = datasetLabel(s.dataset, s.csv?.name);
    }
    const run = live;
    const startEpoch = run.trainer.epochsDone;
    store.setState({
      run: { status: 'running', epoch: startEpoch, startEpoch, targetEpochs: startEpoch + hyper.epochs, batch: 0, batches: 0 },
    });
    publishModel('trained');

    // Long epochs get several points on the curve; short ones get one, so the line isn't just batch noise.
    let chunkLoss = 0;
    let chunkMetric = 0;
    let chunkCount = 0;
    let lastPaint = 0;
    const outcome = await run.trainer.fit(t, hyper, {
      onBatch: (u) => {
        const chunk = u.batches < 16 ? u.batches : Math.ceil(u.batches / 16);
        chunkLoss += u.loss;
        chunkMetric += u.metric;
        chunkCount++;
        const patch: Partial<ReturnType<typeof store.getState>> = {};
        if (u.batch % chunk === 0 || u.batch === u.batches) {
          const point: CurvePoint = { x: u.epoch + u.batch / u.batches, loss: chunkLoss / chunkCount, metric: chunkMetric / chunkCount };
          patch.curve = [...store.getState().curve, point];
          chunkLoss = chunkMetric = chunkCount = 0;
        }
        const now = performance.now();
        if (now - lastPaint > 90 || u.batch === u.batches) {
          lastPaint = now;
          const current = store.getState().run;
          patch.run = {
            ...current,
            status: current.status === 'paused' ? 'paused' : 'running',
            epoch: u.epoch,
            batch: u.batch,
            batches: u.batches,
            loss: u.loss,
            lr: u.lr,
            samplesPerSec: u.samplesPerSec,
          };
        }
        if (patch.curve || patch.run) store.setState(patch);
      },
      onEpoch: (r) => {
        store.setState({ epochs: [...store.getState().epochs, r], run: { ...store.getState().run, epoch: r.epoch } });
        publishModel('trained');
      },
    });
    store.setState({ run: { ...store.getState().run, status: outcome === 'finished' ? 'finished' : 'stopped', epoch: run.trainer.epochsDone } });
    publishModel('trained');
  } catch (err) {
    console.error(err);
    store.setState({ run: { ...store.getState().run, status: 'error', message: (err as Error).message } });
    if (live) publishModel('trained');
  } finally {
    busy = false;
  }
}

export function pauseTraining(): void {
  if (!live || !busy) return;
  live.trainer.setPaused(true);
  store.setState({ run: { ...store.getState().run, status: 'paused' } });
}

export function resumeTraining(): void {
  if (!live || !busy) return;
  live.trainer.setPaused(false);
  store.setState({ run: { ...store.getState().run, status: 'running' } });
}

export function stopTraining(): void {
  live?.trainer.stop();
}

/** Throw the weights away. The next Train starts from a fresh initialization. */
export function resetModel(): void {
  if (busy) return;
  disposeLive();
  store.setState({ model: null, curve: [], epochs: [], run: { status: 'idle', epoch: 0, targetEpochs: 0, batch: 0, batches: 0 } });
}

/** Run the live model on n samples laid out row-major in engine order. Returns raw outputs (logits or values). */
export async function predict(x: Float32Array, n: number): Promise<Float32Array> {
  if (!live) throw new Error('There is no trained model yet.');
  const shape = toEngineShape(live.spec.inputShape);
  const model = live.built.model;
  const out = tf.tidy(() => model.apply(tf.tensor(x, [n, ...shape]), { training: false }) as tf.Tensor);
  const values = (await out.data()) as Float32Array;
  out.dispose();
  return values;
}

export function softmax(logits: ArrayLike<number>, offset: number, count: number): number[] {
  let max = -Infinity;
  for (let i = 0; i < count; i++) max = Math.max(max, logits[offset + i]);
  const exps: number[] = [];
  let sum = 0;
  for (let i = 0; i < count; i++) {
    const e = Math.exp(logits[offset + i] - max);
    exps.push(e);
    sum += e;
  }
  return exps.map((e) => e / sum);
}

interface EmbeddedProject {
  version: 1;
  name: string;
  graph: Graph;
  spec: DataSpec;
  dataset: DatasetConfig;
  datasetLabel: string;
  norm?: LoadedData['norm'];
  epochs: number;
}

function safeName(name: string): string {
  return (
    name
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, '_')
      .replace(/^_+|_+$/g, '')
      .replace(/^(\d)/, 'net_$1') || 'model'
  );
}

function download(filename: string, content: BlobPart, type: string): void {
  const url = URL.createObjectURL(new Blob([content], { type }));
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}

export function exportFileNames(): { weights: string; code: string; project: string } {
  const base = safeName(store.getState().projectName);
  return { weights: `${base}.safetensors`, code: `${base}.py`, project: `${base}.webnet.json` };
}

/** The trained weights as a PyTorch state_dict, with the network itself stored in the file's metadata. */
export async function weightsFile(): Promise<Uint8Array> {
  if (!live) throw new Error('Train or import a model first.');
  const entries = await modelToStateDict(live.graph, live.compiled, live.built);
  const project: EmbeddedProject = {
    version: 1,
    name: store.getState().projectName,
    graph: live.graph,
    spec: live.spec,
    dataset: store.getState().dataset,
    datasetLabel: live.datasetLabel,
    norm: live.norm,
    epochs: live.trainer.epochsDone,
  };
  return encodeSafetensors(entries, { format: 'pt', webnet: JSON.stringify(project) });
}

export async function exportWeights(): Promise<void> {
  const bytes = await weightsFile();
  download(exportFileNames().weights, bytes as BlobPart, 'application/octet-stream');
}

/** PyTorch source for the trained model, or for the graph on screen when nothing is trained yet. */
export function pytorchCode(): string {
  const s = store.getState();
  const names = exportFileNames();
  const useLive = live && (trainIntent() === 'continue' || !s.compiled.valid);
  const graph = useLive ? live!.graph : toGraph(s.nodes, s.edges);
  const compiled = useLive ? live!.compiled : s.compiled;
  const spec = useLive ? live!.spec : s.spec;
  if (!compiled.valid) throw new Error(firstProblem(graph, compiled) ?? 'The graph has problems that need fixing first.');
  const norm = useLive ? live!.norm : getData()?.norm;
  const notes: string[] = [];
  if (s.dataset.kind === 'mnist') notes.push('Expects grayscale digits scaled to 0..1 (white digit on black), as in torchvision MNIST + ToTensor().');
  if (norm && spec.task === 'regression' && (norm.yMean !== 0 || norm.yStd !== 1)) {
    notes.push(`The target was standardized for training. Turn an output back into real units with: y = out * ${norm.yStd} + ${norm.yMean}`);
  }
  return generatePyTorch(graph, compiled, spec, {
    title: s.projectName,
    weightsFile: names.weights,
    norm: norm && spec.inputShape.length === 1 && s.dataset.kind === 'csv' ? { mean: norm.mean, std: norm.std } : undefined,
    preprocessingNote: notes.join('\n') || undefined,
  });
}

export function exportCode(): void {
  download(exportFileNames().code, pytorchCode(), 'text/x-python');
}

export function exportProject(): void {
  download(exportFileNames().project, JSON.stringify(store.getState().toProject(), null, 2), 'application/json');
}

/**
 * Load a .safetensors file. A file exported from here carries its network along and
 * replaces the graph; any other file (say, one saved from PyTorch) has to fit the graph on screen.
 */
export async function importWeights(name: string, bytes: ArrayBuffer): Promise<void> {
  if (busy) throw new Error('Stop training before importing weights.');
  const file = decodeSafetensors(bytes);
  if (!file.tensors.length) throw new Error('This file has no tensors in it.');
  const s = store.getState();

  let graph: Graph;
  let spec: DataSpec;
  let embedded: EmbeddedProject | null = null;
  if (file.metadata.webnet) {
    try {
      embedded = JSON.parse(file.metadata.webnet) as EmbeddedProject;
    } catch {
      embedded = null;
    }
  }
  if (embedded?.graph && embedded.spec) {
    graph = embedded.graph;
    spec = embedded.spec;
  } else {
    graph = toGraph(s.nodes, s.edges);
    spec = s.spec;
  }
  const compiled = compileGraph(graph, spec);
  if (!compiled.valid) {
    throw new Error(
      embedded
        ? 'The network stored in this file can’t be rebuilt.'
        : `Build the matching network first: ${firstProblem(graph, compiled) ?? 'the graph has problems.'}`,
    );
  }

  const built = buildModel(graph, compiled, s.hyper.seed);
  try {
    loadStateDict(graph, compiled, built, file.tensors);
  } catch (err) {
    built.model.dispose();
    throw err;
  }

  disposeLive();
  const optimizer = makeOptimizer(s.hyper);
  const trainer = new Trainer(built.model, optimizer, spec.task, compiled.loss);
  trainer.epochsDone = embedded?.epochs ?? 0;
  live = {
    built,
    graph,
    compiled,
    spec,
    fingerprint: graphFingerprint(graph, compiled, spec),
    optimizer,
    optimizerKey: optimizerKey(s.hyper),
    trainer,
    norm: embedded?.norm,
    datasetLabel: embedded?.datasetLabel ?? name,
  };

  if (embedded) {
    s.loadGraph(graph, autoLayout(graph));
    if (embedded.name) s.setProjectName(embedded.name);
    // Switch to the dataset it was trained on when that is one of the built-in ones.
    if (embedded.dataset && embedded.dataset.kind !== 'csv') s.setDataset(embedded.dataset);
  }
  store.setState({ curve: [], epochs: [], run: { status: 'idle', epoch: trainer.epochsDone, targetEpochs: 0, batch: 0, batches: 0 }, tab: 'test' });
  publishModel('imported');

  const after = store.getState();
  if (!sameSpec(after.spec, spec)) {
    after.notify(
      'info',
      `Weights loaded. This model was trained on “${live.datasetLabel}”. Load that data in the Data tab to test it or keep training.`,
    );
  } else {
    after.notify('success', `Loaded ${file.tensors.length} tensors from ${name}.`);
  }
}
