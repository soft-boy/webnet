import { LAYERS } from './layers';
import type { DataSpec, Graph, GraphNode, LossKind, Shape } from './types';
import { formatShape, sameShape } from './types';

export interface Compiled {
  /** Topological order of the nodes that make up the model (ancestors of Output, Output included). */
  order: string[];
  /** Source node ids per node, in connection order. */
  inputs: Record<string, string[]>;
  inShapes: Record<string, Shape[]>;
  /** Output shape of every node whose shape could be worked out. */
  shapes: Record<string, Shape>;
  /** Problems that stop training, keyed by node. */
  errors: Record<string, string>;
  /** Things worth knowing that don't stop training, keyed by node. */
  notes: Record<string, string>;
  /** Problems that aren't about one particular node. */
  problems: string[];
  paramCounts: Record<string, number>;
  totalParams: number;
  /** torch attribute names (fc1, conv2, bn1 …) for nodes that hold state. */
  names: Record<string, string>;
  loss: LossKind;
  inputId?: string;
  outputId?: string;
  /** True when the graph can be built and trained as it stands. */
  valid: boolean;
}

const NAME_PREFIX: Partial<Record<GraphNode['kind'], string>> = {
  linear: 'fc',
  conv2d: 'conv',
  batchnorm: 'bn',
  layernorm: 'ln',
  dropout: 'drop',
};

export function resolveLoss(requested: unknown, spec: DataSpec): LossKind {
  if (requested === 'cross_entropy' || requested === 'mse' || requested === 'l1' || requested === 'huber') {
    return requested;
  }
  return spec.task === 'classification' ? 'cross_entropy' : 'mse';
}

export const LOSS_LABEL: Record<LossKind, string> = {
  cross_entropy: 'CrossEntropyLoss',
  mse: 'MSELoss',
  l1: 'L1Loss',
  huber: 'HuberLoss',
};

/** Would adding source→target close a loop? */
export function wouldCycle(graph: Graph, source: string, target: string): boolean {
  if (source === target) return true;
  const next = new Map<string, string[]>();
  for (const e of graph.edges) {
    if (!next.has(e.source)) next.set(e.source, []);
    next.get(e.source)!.push(e.target);
  }
  const stack = [target];
  const seen = new Set<string>();
  while (stack.length) {
    const id = stack.pop()!;
    if (id === source) return true;
    if (seen.has(id)) continue;
    seen.add(id);
    for (const n of next.get(id) ?? []) stack.push(n);
  }
  return false;
}

export function compileGraph(graph: Graph, spec: DataSpec): Compiled {
  const byId = new Map(graph.nodes.map((n) => [n.id, n]));
  const out: Compiled = {
    order: [],
    inputs: {},
    inShapes: {},
    shapes: {},
    errors: {},
    notes: {},
    problems: [],
    paramCounts: {},
    totalParams: 0,
    names: {},
    loss: resolveLoss(undefined, spec),
    valid: false,
  };

  const incoming = new Map<string, string[]>();
  const outgoing = new Map<string, string[]>();
  for (const n of graph.nodes) {
    incoming.set(n.id, []);
    outgoing.set(n.id, []);
  }
  for (const e of graph.edges) {
    if (!byId.has(e.source) || !byId.has(e.target)) continue;
    incoming.get(e.target)!.push(e.source);
    outgoing.get(e.source)!.push(e.target);
  }
  for (const n of graph.nodes) out.inputs[n.id] = incoming.get(n.id)!;

  const inputNodes = graph.nodes.filter((n) => n.kind === 'input');
  const outputNodes = graph.nodes.filter((n) => n.kind === 'output');
  if (inputNodes.length !== 1) out.problems.push('The graph needs exactly one Input node.');
  if (outputNodes.length !== 1) out.problems.push('The graph needs exactly one Output node.');
  out.inputId = inputNodes[0]?.id;
  out.outputId = outputNodes[0]?.id;

  // Topological order over every node (Kahn). Whatever is left over sits on a cycle.
  const indegree = new Map(graph.nodes.map((n) => [n.id, incoming.get(n.id)!.length]));
  const queue = graph.nodes.filter((n) => indegree.get(n.id) === 0).map((n) => n.id);
  const topo: string[] = [];
  while (queue.length) {
    const id = queue.shift()!;
    topo.push(id);
    for (const t of outgoing.get(id)!) {
      indegree.set(t, indegree.get(t)! - 1);
      if (indegree.get(t) === 0) queue.push(t);
    }
  }
  if (topo.length < graph.nodes.length) {
    const inTopo = new Set(topo);
    for (const n of graph.nodes) {
      if (!inTopo.has(n.id)) out.errors[n.id] = 'This node is part of a loop. Networks here must flow one way.';
    }
    out.problems.push('The graph contains a loop.');
  }

  // Shape inference for everything reachable from Input.
  for (const id of topo) {
    const node = byId.get(id)!;
    const def = LAYERS[node.kind];
    const sources = incoming.get(id)!;

    if (node.kind === 'input') {
      out.shapes[id] = spec.inputShape;
      out.inShapes[id] = [];
      out.paramCounts[id] = 0;
      continue;
    }
    if (sources.length === 0) continue; // not wired up yet
    if (def.arity === 1 && sources.length > 1) {
      out.errors[id] = `${def.label} takes one input, but ${sources.length} are connected. Use Add or Concat to merge them.`;
      continue;
    }
    const inShapes: Shape[] = [];
    let ready = true;
    for (const s of sources) {
      const shape = out.shapes[s];
      if (!shape) {
        ready = false;
        break;
      }
      inShapes.push(shape);
    }
    if (!ready) continue; // something upstream is unresolved
    out.inShapes[id] = inShapes;
    try {
      out.shapes[id] = def.infer(inShapes, node.params);
      out.paramCounts[id] = def.paramCount(inShapes, node.params);
    } catch (err) {
      out.errors[id] = (err as Error).message;
    }
  }

  // The model is the set of nodes Output depends on.
  const inModel = new Set<string>();
  if (out.outputId) {
    const stack = [out.outputId];
    while (stack.length) {
      const id = stack.pop()!;
      if (inModel.has(id)) continue;
      inModel.add(id);
      for (const s of incoming.get(id) ?? []) stack.push(s);
    }
  }
  out.order = topo.filter((id) => inModel.has(id));

  let modelOk = out.problems.length === 0;
  for (const id of out.order) {
    const node = byId.get(id)!;
    if (out.errors[id]) {
      modelOk = false;
      continue;
    }
    if (node.kind !== 'input' && !out.shapes[id]) {
      modelOk = false;
      if (incoming.get(id)!.length === 0) out.errors[id] = 'Nothing is connected to this node’s input.';
    }
  }
  for (const n of graph.nodes) {
    if (inModel.has(n.id) || n.kind === 'input' || n.kind === 'output') continue;
    if (!out.errors[n.id]) out.notes[n.id] = 'Not connected to Output yet, so it isn’t part of the model.';
  }

  // Output has to line up with what the dataset asks for.
  const outputNode = out.outputId ? byId.get(out.outputId) : undefined;
  if (outputNode) {
    out.loss = resolveLoss(outputNode.params.loss, spec);
    const got = out.shapes[outputNode.id];
    const want: Shape = [spec.outDim];
    const isClass = spec.task === 'classification';
    if (incoming.get(outputNode.id)!.length === 0) {
      out.errors[outputNode.id] = 'Connect the last layer to Output.';
      modelOk = false;
    } else if (got && !sameShape(got, want)) {
      const need = isClass ? `${spec.outDim} values, one per class` : `${spec.outDim} value${spec.outDim === 1 ? '' : 's'}`;
      const hint = got.length === 1 ? `End with a Linear layer that has ${spec.outDim} out features.` : 'Flatten it, then end with a Linear layer.';
      out.errors[outputNode.id] = `This dataset needs ${need}, but the model produces ${formatShape(got)}. ${hint}`;
      modelOk = false;
    } else if (isClass && out.loss !== 'cross_entropy') {
      out.errors[outputNode.id] = 'This is a classification dataset, so the loss has to be CrossEntropyLoss.';
      modelOk = false;
    } else if (!isClass && out.loss === 'cross_entropy') {
      out.errors[outputNode.id] = 'CrossEntropyLoss only works for classification. Pick MSELoss, L1Loss or HuberLoss.';
      modelOk = false;
    }
  }

  // Names and totals, over the model only.
  const counters: Record<string, number> = {};
  for (const id of out.order) {
    const node = byId.get(id)!;
    const prefix = NAME_PREFIX[node.kind];
    if (prefix) {
      counters[prefix] = (counters[prefix] ?? 0) + 1;
      out.names[id] = `${prefix}${counters[prefix]}`;
    }
    out.totalParams += out.paramCounts[id] ?? 0;
  }
  if (modelOk && out.totalParams === 0) {
    out.problems.push('The model has nothing to learn yet. Add a Linear or Conv2d layer.');
    modelOk = false;
  }

  out.valid = modelOk;
  return out;
}

/** First thing the user should fix, in plain words. */
export function firstProblem(graph: Graph, c: Compiled): string | undefined {
  if (c.problems.length) return c.problems[0];
  for (const id of c.order) {
    if (c.errors[id]) {
      const node = graph.nodes.find((n) => n.id === id);
      return node ? `${LAYERS[node.kind].label}: ${c.errors[id]}` : c.errors[id];
    }
  }
  const any = Object.entries(c.errors)[0];
  return any?.[1];
}

/** A stable fingerprint of the parts of a graph that change the model. */
export function graphFingerprint(graph: Graph, c: Compiled, spec: DataSpec): string {
  const byId = new Map(graph.nodes.map((n) => [n.id, n]));
  const index = new Map(c.order.map((id, i) => [id, i]));
  const parts = c.order.map((id) => {
    const n = byId.get(id)!;
    const params = n.kind === 'output' ? {} : n.params;
    const keys = Object.keys(params).sort();
    return [n.kind, keys.map((k) => `${k}=${params[k]}`).join(','), c.inputs[id].map((s) => index.get(s)).join('+')].join('|');
  });
  return JSON.stringify([spec.inputShape, spec.outDim, spec.task, parts]);
}
