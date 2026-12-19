import type { Compiled } from '../core/graph';
import { LOSS_LABEL } from '../core/graph';
import type { DataSpec, Graph, GraphNode, Shape } from '../core/types';

/** Python literal for a float: short, but always a valid float token. */
function py(n: number): string {
  return Number.isInteger(n) ? `${n}.0` : String(n);
}

/** The nn.Module constructor for a node that holds state, or null when the node is a plain function. */
export function moduleExpr(node: GraphNode, inShapes: Shape[]): string | null {
  const p = node.params;
  const s = inShapes[0];
  if (!s) return null;
  switch (node.kind) {
    case 'linear':
      return `nn.Linear(${s[0]}, ${p.out_features}${p.bias ? '' : ', bias=False'})`;
    case 'conv2d': {
      const parts = [`${s[0]}`, `${p.out_channels}`, `kernel_size=${p.kernel_size}`];
      if (Number(p.stride) !== 1) parts.push(`stride=${p.stride}`);
      if (Number(p.padding) !== 0) parts.push(`padding=${p.padding}`);
      if (!p.bias) parts.push('bias=False');
      return `nn.Conv2d(${parts.join(', ')})`;
    }
    case 'batchnorm': {
      const parts = [`${s[0]}`];
      if (Number(p.eps) !== 1e-5) parts.push(`eps=${py(Number(p.eps))}`);
      if (Number(p.momentum) !== 0.1) parts.push(`momentum=${py(Number(p.momentum))}`);
      return `nn.BatchNorm${s.length === 3 ? '2d' : '1d'}(${parts.join(', ')})`;
    }
    case 'layernorm':
      return `nn.LayerNorm(${s[0]}${Number(p.eps) !== 1e-5 ? `, eps=${py(Number(p.eps))}` : ''})`;
    case 'dropout':
      return `nn.Dropout(p=${py(Number(p.p))})`;
    default:
      return null;
  }
}

/** The expression a node contributes to forward(), given the names of its inputs. */
function forwardExpr(node: GraphNode, name: string | undefined, args: string[]): string {
  const p = node.params;
  const x = args[0];
  switch (node.kind) {
    case 'linear':
    case 'conv2d':
    case 'batchnorm':
    case 'layernorm':
    case 'dropout':
      return `self.${name}(${x})`;
    case 'maxpool2d':
      return `F.max_pool2d(${x}, kernel_size=${p.kernel_size}, stride=${p.stride})`;
    case 'avgpool2d':
      return `F.avg_pool2d(${x}, kernel_size=${p.kernel_size}, stride=${p.stride})`;
    case 'globalavgpool':
      return `F.adaptive_avg_pool2d(${x}, 1).flatten(1)`;
    case 'flatten':
      return `torch.flatten(${x}, 1)`;
    case 'relu':
      return `F.relu(${x})`;
    case 'leakyrelu':
      return `F.leaky_relu(${x}, negative_slope=${py(Number(p.negative_slope))})`;
    case 'gelu':
      return `F.gelu(${x})`;
    case 'silu':
      return `F.silu(${x})`;
    case 'sigmoid':
      return `torch.sigmoid(${x})`;
    case 'tanh':
      return `torch.tanh(${x})`;
    case 'add':
      return args.join(' + ');
    case 'concat':
      return `torch.cat([${args.join(', ')}], dim=1)`;
    default:
      return x;
  }
}

/** A one-line torch signature for the inspector, e.g. "nn.Conv2d(1, 32, kernel_size=3, padding=1)". */
export function signature(node: GraphNode, inShapes: Shape[]): string {
  if (node.kind === 'input') return 'x';
  if (node.kind === 'output') return 'return x';
  const mod = moduleExpr(node, inShapes);
  if (mod) return mod;
  return forwardExpr(node, undefined, node.kind === 'add' || node.kind === 'concat' ? inShapes.map((_s, i) => `x${i + 1}`) : ['x']);
}

export interface CodegenOptions {
  className?: string;
  weightsFile?: string;
  title?: string;
  /** Per-feature standardization the model was trained with (tabular data). */
  norm?: { mean: number[]; std: number[] };
  preprocessingNote?: string;
}

function pyList(values: (number | string)[], perLine = 8): string {
  const items = values.map((v) => (typeof v === 'number' ? String(Number(v.toPrecision(7))) : JSON.stringify(v)));
  if (items.length <= perLine || items.join(', ').length <= 84) return `[${items.join(', ')}]`;
  const lines: string[] = [];
  for (let i = 0; i < items.length; i += perLine) lines.push(`    ${items.slice(i, i + perLine).join(', ')},`);
  return `[\n${lines.join('\n')}\n]`;
}

export function generatePyTorch(graph: Graph, c: Compiled, spec: DataSpec, opts: CodegenOptions = {}): string {
  const className = opts.className ?? 'Net';
  const weightsFile = opts.weightsFile ?? 'model.safetensors';
  const byId = new Map(graph.nodes.map((n) => [n.id, n]));

  // A plain chain can reuse `x`; anything with branches gets one variable per node.
  const consumers = new Map<string, number>();
  for (const id of c.order) for (const s of c.inputs[id]) consumers.set(s, (consumers.get(s) ?? 0) + 1);
  const isChain = c.order.every((id) => c.inputs[id].length <= 1 && (consumers.get(id) ?? 0) <= 1);

  const init: string[] = [];
  const forward: string[] = [];
  const varOf = new Map<string, string>();
  let usesF = false;
  let counter = 0;
  let result = 'x';

  for (const id of c.order) {
    const node = byId.get(id)!;
    if (node.kind === 'input') {
      varOf.set(id, 'x');
      continue;
    }
    const args = c.inputs[id].map((s) => varOf.get(s)!);
    if (node.kind === 'output') {
      result = args[0];
      continue;
    }
    const mod = moduleExpr(node, c.inShapes[id]);
    if (mod) init.push(`self.${c.names[id]} = ${mod}`);
    const expr = forwardExpr(node, c.names[id], args);
    if (expr.includes('F.')) usesF = true;
    const name = isChain ? 'x' : `h${++counter}`;
    varOf.set(id, name);
    forward.push(`${name} = ${expr}`);
  }

  const inDims = ['batch', ...spec.inputShape].join(', ');
  const outKind = spec.task === 'classification' ? 'logits' : 'predictions';
  const lines: string[] = [];
  lines.push(`"""${opts.title ?? className} - exported from WebNet.`);
  lines.push('');
  lines.push(`Input:  (${inDims})`);
  lines.push(`Output: (batch, ${spec.outDim}) ${outKind}, trained with nn.${LOSS_LABEL[c.loss]}`);
  lines.push(`Parameters: ${c.totalParams.toLocaleString('en-US')}`);
  if (opts.preprocessingNote) {
    lines.push('');
    lines.push(opts.preprocessingNote);
  }
  lines.push('"""');
  lines.push('');
  lines.push('import torch');
  lines.push('import torch.nn as nn');
  if (usesF) lines.push('import torch.nn.functional as F');
  lines.push('');
  if (spec.classNames?.length) {
    lines.push(`CLASSES = ${pyList(spec.classNames)}`);
    lines.push('');
  }
  if (opts.norm) {
    lines.push('# Standardize inputs the same way the training data was: (x - MEAN) / STD');
    if (spec.featureNames?.length) lines.push(`FEATURES = ${pyList(spec.featureNames, 4)}`);
    lines.push(`MEAN = torch.tensor(${pyList(opts.norm.mean)})`);
    lines.push(`STD = torch.tensor(${pyList(opts.norm.std)})`);
    lines.push('');
  }
  lines.push('');
  lines.push(`class ${className}(nn.Module):`);
  lines.push('    def __init__(self):');
  lines.push('        super().__init__()');
  for (const l of init) lines.push(`        ${l}`);
  lines.push('');
  lines.push('    def forward(self, x):');
  for (const l of forward) lines.push(`        ${l}`);
  lines.push(`        return ${result}`);
  lines.push('');
  lines.push('');
  lines.push('if __name__ == "__main__":');
  lines.push('    from safetensors.torch import load_file');
  lines.push('');
  lines.push('    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")');
  lines.push(`    model = ${className}()`);
  lines.push(`    model.load_state_dict(load_file("${weightsFile}"))`);
  lines.push('    model.to(device).eval()');
  lines.push('');
  if (opts.norm) {
    lines.push(`    row = torch.zeros(1, ${spec.inputShape.join(', ')})  # replace with real rows, columns in FEATURES order`);
    lines.push('    x = ((row - MEAN) / STD).to(device)');
  } else {
    lines.push(`    x = torch.randn(1, ${spec.inputShape.join(', ')}, device=device)  # replace with real data`);
  }
  lines.push('    with torch.no_grad():');
  lines.push('        out = model(x)');
  if (spec.task === 'classification') {
    lines.push('    probs = out.softmax(dim=1)[0]');
    lines.push(spec.classNames?.length ? '    print(CLASSES[int(probs.argmax())], probs.max().item())' : '    print(int(probs.argmax()), probs.max().item())');
  } else {
    lines.push('    print(out)');
  }
  lines.push('');
  return lines.join('\n');
}
