import type { Connection, Edge, EdgeChangeset, Node, NodeChangeset } from '@xyflow/react';
import { create } from 'zustand';
import type { Compiled } from './core/graph';
import { compileGraph, wouldCycle } from './core/graph';
import { LAYERS, coerceParam, defaultParams } from './core/layers';
import { ROW_HEIGHT, autoLayout } from './core/layout';
import type { DataSpec, Graph, GraphNode, LayerKind, ParamValue, Params } from './core/types';
import type { DatasetConfig } from './data';
import { DEFAULT_DATASET, specFor } from './data';
import type { CsvColumn, CsvTable } from './data/csv';
import { describeColumns, parseCsv } from './data/csv';
import type { BackendInfo } from './engine/backend';
import type { EpochResult, Hyper } from './engine/trainer';
import { DEFAULT_HYPER } from './engine/trainer';
import type { Template } from './templates';
import { TEMPLATES, uid } from './templates';

export type LayerData = { kind: LayerKind; params: Params };
export type FlowNode = Node<LayerData, 'layer'>;
export type FlowEdge = Edge;

export type Tab = 'layer' | 'data' | 'train' | 'test';

export interface CsvFile {
  name: string;
  table: CsvTable;
  columns: CsvColumn[];
}

export interface DataStatus {
  state: 'idle' | 'loading' | 'ready' | 'error';
  key?: string;
  progress?: number;
  message?: string;
  nTrain?: number;
  nVal?: number;
  notes?: string[];
}

export type RunStatus = 'idle' | 'preparing' | 'running' | 'paused' | 'finished' | 'stopped' | 'error';

export interface RunState {
  status: RunStatus;
  message?: string;
  /** Epochs completed, counting earlier runs on the same weights. */
  epoch: number;
  /** Epoch count this run is heading for. */
  targetEpochs: number;
  /** Epochs already done when this run began. */
  startEpoch?: number;
  batch: number;
  batches: number;
  loss?: number;
  lr?: number;
  samplesPerSec?: number;
}

/** A point on the training curves. x is in epochs and can be fractional. */
export interface CurvePoint {
  x: number;
  loss: number;
  metric: number;
}

export interface ModelInfo {
  fingerprint: string;
  params: number;
  epochs: number;
  source: 'trained' | 'imported';
  /** Bumps whenever the weights change, so views that draw predictions know to refresh. */
  version: number;
}

export interface Toast {
  kind: 'info' | 'error' | 'success';
  text: string;
  id: number;
}

export interface ProjectFile {
  app: 'webnet';
  version: 1;
  name: string;
  nodes: { id: string; kind: LayerKind; params: Params; x: number; y: number }[];
  edges: { source: string; target: string }[];
  dataset: DatasetConfig;
  hyper: Hyper;
}

interface AppState {
  projectName: string;
  nodes: FlowNode[];
  edges: FlowEdge[];
  spec: DataSpec;
  compiled: Compiled;
  dataset: DatasetConfig;
  csv: CsvFile | null;
  dataStatus: DataStatus;
  hyper: Hyper;
  run: RunState;
  curve: CurvePoint[];
  epochs: EpochResult[];
  model: ModelInfo | null;
  backend: BackendInfo | null;
  backendFailed: boolean;
  tab: Tab;
  toast: Toast | null;
  /** Bumped when the canvas should re-fit its view (new template, tidy, import). */
  fitNonce: number;

  onNodesChange: (changes: NodeChangeset<FlowNode>) => void;
  onEdgesChange: (changes: EdgeChangeset<FlowEdge>) => void;
  connect: (c: Connection) => void;
  canConnect: (c: { source: string | null; target: string | null }) => boolean;
  addLayer: (kind: LayerKind, position?: { x: number; y: number }) => string;
  updateParam: (id: string, key: string, value: ParamValue) => void;
  removeNode: (id: string) => void;
  removeElements: (nodeIds: string[], edgeIds: string[]) => void;
  select: (id: string | null) => void;
  tidy: () => void;
  setDataset: (patch: Partial<DatasetConfig>) => void;
  loadCsv: (name: string, text: string) => void;
  setHyper: (patch: Partial<Hyper>) => void;
  setTab: (tab: Tab) => void;
  setProjectName: (name: string) => void;
  loadTemplate: (id: string) => void;
  loadGraph: (graph: Graph, positions?: Record<string, { x: number; y: number }>) => void;
  loadProject: (file: ProjectFile) => void;
  toProject: () => ProjectFile;
  notify: (kind: Toast['kind'], text: string) => void;
  dismissToast: () => void;
}

export function toGraph(nodes: FlowNode[], edges: FlowEdge[]): Graph {
  return {
    nodes: nodes.map((n) => ({ id: n.id, kind: n.data.kind, params: n.data.params })),
    edges: edges.map((e) => ({ id: e.id, source: e.source, target: e.target })),
  };
}

function flowNode(n: GraphNode, position: { x: number; y: number }, selected = false): FlowNode {
  return {
    id: n.id,
    type: 'layer',
    position,
    selected,
    data: { kind: n.kind, params: n.params },
    deletable: n.kind !== 'input' && n.kind !== 'output',
  };
}

function flowEdge(source: string, target: string): FlowEdge {
  return { id: uid('e'), source, target };
}

function fromGraph(graph: Graph, positions?: Record<string, { x: number; y: number }>): { nodes: FlowNode[]; edges: FlowEdge[] } {
  const pos = positions ?? autoLayout(graph);
  return {
    nodes: graph.nodes.map((n) => flowNode(n, pos[n.id] ?? { x: 0, y: 0 })),
    edges: graph.edges.map((e) => flowEdge(e.source, e.target)),
  };
}

const STORAGE_KEY = 'webnet:project:v1';

function readSaved(): ProjectFile | null {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return null;
    const file = JSON.parse(raw) as ProjectFile;
    return file?.app === 'webnet' && Array.isArray(file.nodes) ? file : null;
  } catch {
    return null;
  }
}

function projectToFlow(file: ProjectFile): { nodes: FlowNode[]; edges: FlowEdge[] } {
  const known = file.nodes.filter((n) => n.kind in LAYERS);
  const ids = new Set(known.map((n) => n.id));
  return {
    nodes: known.map((n) => flowNode({ id: n.id, kind: n.kind, params: { ...defaultParams(n.kind), ...n.params } }, { x: n.x, y: n.y })),
    edges: file.edges.filter((e) => ids.has(e.source) && ids.has(e.target)).map((e) => flowEdge(e.source, e.target)),
  };
}

function initial(): Pick<AppState, 'projectName' | 'nodes' | 'edges' | 'dataset' | 'hyper'> {
  const saved = typeof localStorage !== 'undefined' ? readSaved() : null;
  if (saved) {
    // An uploaded CSV isn't kept between visits, so fall back to a built-in dataset.
    const dataset = saved.dataset.kind === 'csv' ? DEFAULT_DATASET : { ...DEFAULT_DATASET, ...saved.dataset };
    return { projectName: saved.name, ...projectToFlow(saved), dataset, hyper: { ...DEFAULT_HYPER, ...saved.hyper } };
  }
  const t = TEMPLATES[0];
  return { projectName: t.name, ...fromGraph(t.build()), dataset: t.dataset, hyper: { ...DEFAULT_HYPER, ...t.hyper } };
}

let toastId = 0;

export const useStore = create<AppState>((set, get) => {
  const start = initial();
  const startSpec = specFor(start.dataset, null);

  /** Re-derive the dataset spec and re-check the graph. Call after anything structural changes. */
  const recompile = (patch: Partial<AppState> = {}) => {
    const next = { ...get(), ...patch };
    const spec = specFor(next.dataset, next.csv?.table);
    set({ ...patch, spec, compiled: compileGraph(toGraph(next.nodes, next.edges), spec) });
  };

  return {
    ...start,
    spec: startSpec,
    compiled: compileGraph(toGraph(start.nodes, start.edges), startSpec),
    csv: null,
    dataStatus: { state: 'idle' },
    run: { status: 'idle', epoch: 0, targetEpochs: 0, batch: 0, batches: 0 },
    curve: [],
    epochs: [],
    model: null,
    backend: null,
    backendFailed: false,
    tab: 'train',
    toast: null,
    fitNonce: 0,

    onNodesChange: (changes) => {
      const nodes = changes.applyTo(get().nodes);
      const structural = changes.toArray().some((c) => c.type === 'add' || c.type === 'remove' || c.type === 'replace');
      if (structural) recompile({ nodes });
      else set({ nodes });
    },

    onEdgesChange: (changes) => {
      const edges = changes.applyTo(get().edges);
      const structural = changes.toArray().some((c) => c.type !== 'select');
      if (structural) recompile({ edges });
      else set({ edges });
    },

    canConnect: ({ source, target }) => {
      if (!source || !target || source === target) return false;
      const { nodes, edges } = get();
      const s = nodes.find((n) => n.id === source);
      const t = nodes.find((n) => n.id === target);
      if (!s || !t) return false;
      if (!LAYERS[s.data.kind].hasOutput || LAYERS[t.data.kind].arity === 0) return false;
      if (edges.some((e) => e.source === source && e.target === target)) return false;
      return !wouldCycle(toGraph(nodes, edges), source, target);
    },

    connect: (c) => {
      if (!get().canConnect(c)) return;
      const { nodes, edges } = get();
      const target = nodes.find((n) => n.id === c.target)!;
      // A single-input layer keeps only its newest connection.
      const kept = LAYERS[target.data.kind].arity === 1 ? edges.filter((e) => e.target !== c.target) : edges;
      recompile({ edges: [...kept, flowEdge(c.source!, c.target!)] });
    },

    addLayer: (kind, position) => {
      const { nodes, edges } = get();
      const node: GraphNode = { id: uid(), kind, params: defaultParams(kind) };
      const clear = nodes.map((n) => (n.selected ? { ...n, selected: false } : n));

      if (position) {
        recompile({ nodes: [...clear, flowNode(node, position, true)], tab: 'layer' });
        return node.id;
      }

      // No drop position: put it after the selected layer, or at the end of the chain into Output.
      const output = nodes.find((n) => n.data.kind === 'output');
      const selected = nodes.find((n) => n.selected && LAYERS[n.data.kind].hasOutput);
      const intoOutput = output ? edges.filter((e) => e.target === output.id).map((e) => nodes.find((n) => n.id === e.source)) : [];
      const anchor = selected ?? intoOutput[0] ?? nodes.find((n) => n.data.kind === 'input');
      if (!anchor) {
        recompile({ nodes: [...clear, flowNode(node, { x: 0, y: 0 }, true)], tab: 'layer' });
        return node.id;
      }
      const out = edges.filter((e) => e.source === anchor.id);
      const y = anchor.position.y + ROW_HEIGHT;
      let nextEdges = edges;
      let nextNodes = clear;
      let x = anchor.position.x;
      if (out.length <= 1) {
        // Splice into the line: push everything below down one row to make room.
        nextNodes = clear.map((n) => (n.id !== anchor.id && n.position.y >= y - 8 ? { ...n, position: { x: n.position.x, y: n.position.y + ROW_HEIGHT } } : n));
        nextEdges = [...edges.filter((e) => e !== out[0]), flowEdge(anchor.id, node.id)];
        if (out[0]) nextEdges.push(flowEdge(node.id, out[0].target));
        else if (output && !edges.some((e) => e.target === output.id)) nextEdges.push(flowEdge(node.id, output.id));
      } else {
        x += 260;
        nextEdges = [...edges, flowEdge(anchor.id, node.id)];
      }
      // The chain just grew by a row, so bring all of it back into view.
      recompile({ nodes: [...nextNodes, flowNode(node, { x, y }, true)], edges: nextEdges, tab: 'layer', fitNonce: get().fitNonce + 1 });
      return node.id;
    },

    updateParam: (id, key, value) => {
      const nodes = get().nodes.map((n) => {
        if (n.id !== id) return n;
        const spec = LAYERS[n.data.kind].params.find((p) => p.key === key);
        if (!spec) return n;
        return { ...n, data: { ...n.data, params: { ...n.data.params, [key]: coerceParam(spec, value) } } };
      });
      recompile({ nodes });
    },

    removeNode: (id) => get().removeElements([id], []),

    removeElements: (nodeIds, edgeIds) => {
      let { nodes, edges } = get();
      edges = edges.filter((e) => !edgeIds.includes(e.id));
      for (const id of nodeIds) {
        const node = nodes.find((n) => n.id === id);
        if (!node || node.deletable === false) continue;
        // Removing a layer from the middle of a line stitches the line back together.
        const ins = edges.filter((e) => e.target === id);
        const outs = edges.filter((e) => e.source === id);
        const rest = edges.filter((e) => e.source !== id && e.target !== id);
        if (ins.length === 1 && !nodeIds.includes(ins[0].source)) {
          for (const o of outs) {
            if (!rest.some((e) => e.source === ins[0].source && e.target === o.target)) rest.push(flowEdge(ins[0].source, o.target));
          }
        }
        edges = rest;
        nodes = nodes.filter((n) => n.id !== id);
      }
      recompile({ nodes, edges });
    },

    select: (id) => set({ nodes: get().nodes.map((n) => (n.selected !== (n.id === id) ? { ...n, selected: n.id === id } : n)) }),

    tidy: () => {
      const { nodes, edges } = get();
      const pos = autoLayout(toGraph(nodes, edges));
      set({ nodes: nodes.map((n) => ({ ...n, position: pos[n.id] ?? n.position })), fitNonce: get().fitNonce + 1 });
    },

    setDataset: (patch) => recompile({ dataset: { ...get().dataset, ...patch } }),

    loadCsv: (name, text) => {
      const table = parseCsv(text);
      const csv: CsvFile = { name, table, columns: describeColumns(table) };
      recompile({ csv, dataset: { ...get().dataset, kind: 'csv', csvTarget: table.headers[table.headers.length - 1] } });
    },

    setHyper: (patch) => set({ hyper: { ...get().hyper, ...patch } }),
    setTab: (tab) => set({ tab }),
    setProjectName: (projectName) => set({ projectName }),

    loadTemplate: (id) => {
      const t: Template | undefined = TEMPLATES.find((x) => x.id === id);
      if (!t) return;
      recompile({
        ...fromGraph(t.build()),
        projectName: t.name,
        dataset: t.dataset,
        hyper: { ...DEFAULT_HYPER, ...t.hyper },
        fitNonce: get().fitNonce + 1,
      });
    },

    loadGraph: (graph, positions) => recompile({ ...fromGraph(graph, positions), fitNonce: get().fitNonce + 1 }),

    loadProject: (file) => {
      const keepCsv = file.dataset.kind === 'csv' && get().csv;
      recompile({
        ...projectToFlow(file),
        projectName: file.name,
        dataset: file.dataset.kind === 'csv' && !keepCsv ? get().dataset : { ...DEFAULT_DATASET, ...file.dataset },
        hyper: { ...DEFAULT_HYPER, ...file.hyper },
        fitNonce: get().fitNonce + 1,
      });
    },

    toProject: () => {
      const { nodes, edges, projectName, dataset, hyper } = get();
      return {
        app: 'webnet',
        version: 1,
        name: projectName,
        nodes: nodes.map((n) => ({ id: n.id, kind: n.data.kind, params: n.data.params, x: Math.round(n.position.x), y: Math.round(n.position.y) })),
        edges: edges.map((e) => ({ source: e.source, target: e.target })),
        dataset,
        hyper,
      };
    },

    notify: (kind, text) => set({ toast: { kind, text, id: ++toastId } }),
    dismissToast: () => set({ toast: null }),
  };
});

// Keep the work-in-progress graph across reloads.
let saveTimer: ReturnType<typeof setTimeout> | undefined;
useStore.subscribe((state, prev) => {
  if (state.nodes === prev.nodes && state.edges === prev.edges && state.dataset === prev.dataset && state.hyper === prev.hyper && state.projectName === prev.projectName) {
    return;
  }
  clearTimeout(saveTimer);
  saveTimer = setTimeout(() => {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(useStore.getState().toProject()));
    } catch {
      // storage full or unavailable; the project still lives in memory
    }
  }, 400);
});
