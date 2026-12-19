import type { Graph } from './types';

export const NODE_WIDTH = 216;
export const ROW_HEIGHT = 96;
const COLUMN = NODE_WIDTH + 40;

/**
 * Top-to-bottom layered layout: a node sits one row below its deepest parent, and
 * nodes sharing a row spread out sideways, each as close as possible to its parents.
 */
export function autoLayout(graph: Graph): Record<string, { x: number; y: number }> {
  const incoming = new Map<string, string[]>(graph.nodes.map((n) => [n.id, []]));
  const outgoing = new Map<string, string[]>(graph.nodes.map((n) => [n.id, []]));
  for (const e of graph.edges) {
    if (!incoming.has(e.target) || !outgoing.has(e.source)) continue;
    incoming.get(e.target)!.push(e.source);
    outgoing.get(e.source)!.push(e.target);
  }

  const depth = new Map<string, number>();
  const indegree = new Map(graph.nodes.map((n) => [n.id, incoming.get(n.id)!.length]));
  const queue = graph.nodes.filter((n) => indegree.get(n.id) === 0).map((n) => n.id);
  for (const id of queue) depth.set(id, 0);
  const order: string[] = [];
  while (queue.length) {
    const id = queue.shift()!;
    order.push(id);
    for (const t of outgoing.get(id)!) {
      depth.set(t, Math.max(depth.get(t) ?? 0, depth.get(id)! + 1));
      indegree.set(t, indegree.get(t)! - 1);
      if (indegree.get(t) === 0) queue.push(t);
    }
  }
  // Anything on a loop never reaches indegree 0; park it below the rest.
  let deepest = Math.max(0, ...depth.values());
  for (const n of graph.nodes) if (!depth.has(n.id)) depth.set(n.id, ++deepest);

  // Unconnected layers (other than Input) go in a column off to the side instead of on row 0.
  const loose = graph.nodes.filter((n) => n.kind !== 'input' && incoming.get(n.id)!.length === 0 && outgoing.get(n.id)!.length === 0);
  const looseIds = new Set(loose.map((n) => n.id));

  const rows = new Map<number, string[]>();
  for (const id of order.length ? [...order, ...graph.nodes.map((n) => n.id).filter((i) => !order.includes(i))] : []) {
    if (looseIds.has(id)) continue;
    const d = depth.get(id)!;
    if (!rows.has(d)) rows.set(d, []);
    rows.get(d)!.push(id);
  }

  const x = new Map<string, number>();
  const positions: Record<string, { x: number; y: number }> = {};
  for (const d of [...rows.keys()].sort((a, b) => a - b)) {
    const ids = rows.get(d)!;
    const wanted = ids.map((id) => {
      const parents = incoming.get(id)!.filter((p) => x.has(p));
      return parents.length ? parents.reduce((a, p) => a + x.get(p)!, 0) / parents.length : 0;
    });
    const sorted = ids.map((id, i) => ({ id, want: wanted[i] })).sort((a, b) => a.want - b.want);
    const placed: number[] = [];
    sorted.forEach((s, i) => placed.push(i === 0 ? s.want : Math.max(s.want, placed[i - 1] + COLUMN)));
    const shift = sorted.reduce((a, s) => a + s.want, 0) / sorted.length - placed.reduce((a, v) => a + v, 0) / placed.length;
    sorted.forEach((s, i) => {
      x.set(s.id, placed[i] + shift);
      positions[s.id] = { x: Math.round(placed[i] + shift - NODE_WIDTH / 2), y: d * ROW_HEIGHT };
    });
  }
  loose.forEach((n, i) => {
    positions[n.id] = { x: Math.round(COLUMN * 1.4 - NODE_WIDTH / 2), y: i * ROW_HEIGHT };
  });
  return positions;
}
