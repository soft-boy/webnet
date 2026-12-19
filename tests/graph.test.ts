import { describe, expect, it } from 'vitest';
import { compileGraph, wouldCycle } from '../src/core/graph';
import type { DataSpec } from '../src/core/types';
import { decodeSafetensors, encodeSafetensors } from '../src/io/safetensors';
import { permute } from '../src/io/stateDict';
import { generatePyTorch } from '../src/io/torch';
import { chain, graphOf, imageSpec, kitchenSink, node } from './fixtures';

const mnist: DataSpec = { inputShape: [1, 28, 28], task: 'classification', outDim: 10 };

describe('compileGraph', () => {
  it('infers shapes and parameter counts for a small CNN', () => {
    const g = chain([
      ['conv2d', { out_channels: 32, kernel_size: 3, padding: 1 }],
      ['relu'],
      ['maxpool2d'],
      ['conv2d', { out_channels: 64, kernel_size: 3, padding: 1 }],
      ['relu'],
      ['maxpool2d'],
      ['flatten'],
      ['linear', { out_features: 128 }],
      ['relu'],
      ['linear', { out_features: 10 }],
    ]);
    const c = compileGraph(g, mnist);
    expect(c.valid).toBe(true);
    expect(c.shapes.n0).toEqual([32, 28, 28]);
    expect(c.shapes.n2).toEqual([32, 14, 14]);
    expect(c.shapes.n5).toEqual([64, 7, 7]);
    expect(c.shapes.n6).toEqual([3136]);
    expect(c.shapes.n9).toEqual([10]);
    // Same count torchsummary reports for this network.
    expect(c.totalParams).toBe(320 + 18496 + 401536 + 1290);
    expect(c.names).toMatchObject({ n0: 'conv1', n3: 'conv2', n7: 'fc1', n9: 'fc2' });
    expect(c.loss).toBe('cross_entropy');
  });

  it('explains a Linear fed with an image', () => {
    const c = compileGraph(chain([['linear', { out_features: 10 }]]), mnist);
    expect(c.valid).toBe(false);
    expect(c.errors.n0).toMatch(/Flatten/);
  });

  it('flags an output that does not match the dataset', () => {
    const c = compileGraph(chain([['flatten'], ['linear', { out_features: 7 }]]), mnist);
    expect(c.valid).toBe(false);
    expect(c.errors.out).toMatch(/10 values/);
  });

  it('rejects a kernel larger than its input', () => {
    const c = compileGraph(chain([['conv2d', { kernel_size: 9, padding: 0 }], ['maxpool2d', { kernel_size: 2 }]]), {
      ...mnist,
      inputShape: [1, 6, 6],
    });
    expect(c.errors.n0).toMatch(/larger/);
  });

  it('keeps unconnected nodes out of the model without failing it', () => {
    const g = chain([['flatten'], ['linear', { out_features: 10 }]]);
    g.nodes.push(node('stray', 'relu'));
    const c = compileGraph(g, mnist);
    expect(c.valid).toBe(true);
    expect(c.order).not.toContain('stray');
    expect(c.notes.stray).toBeTruthy();
  });

  it('requires matching shapes for Add', () => {
    const g = graphOf(
      [node('in', 'input'), node('a', 'linear', { out_features: 8 }), node('b', 'linear', { out_features: 9 }), node('add', 'add'), node('out', 'output')],
      [
        ['in', 'a'],
        ['in', 'b'],
        ['a', 'add'],
        ['b', 'add'],
        ['add', 'out'],
      ],
    );
    const c = compileGraph(g, { inputShape: [4], task: 'regression', outDim: 8 });
    expect(c.errors.add).toMatch(/matching shapes/);
  });

  it('compiles the kitchen-sink graph', () => {
    const c = compileGraph(kitchenSink(), imageSpec);
    expect(c.errors).toEqual({});
    expect(c.valid).toBe(true);
    expect(c.shapes.pool).toEqual([8, 6, 5]);
    expect(c.shapes.conv3).toEqual([12, 2, 2]);
    expect(c.shapes.cat1).toEqual([16, 2, 2]);
    expect(c.shapes.avg).toEqual([16, 1, 1]);
    expect(c.shapes.cat2).toEqual([32]);
  });

  it('detects loops before they are made', () => {
    const g = chain([['relu'], ['tanh']]);
    expect(wouldCycle(g, 'n1', 'n0')).toBe(true);
    expect(wouldCycle(g, 'n0', 'n1')).toBe(false);
  });
});

describe('safetensors', () => {
  it('round-trips tensors and metadata', () => {
    const bytes = encodeSafetensors(
      [
        { name: 'fc1.weight', dtype: 'F32', shape: [2, 3], data: new Float32Array([1, 2, 3, 4, 5, 6]) },
        { name: 'bn1.num_batches_tracked', dtype: 'I64', shape: [], data: new BigInt64Array([7n]) },
      ],
      { format: 'pt', note: 'héllo' },
    );
    const file = decodeSafetensors(bytes);
    expect(file.metadata).toEqual({ format: 'pt', note: 'héllo' });
    expect(Array.from(file.tensors[0].data as Float32Array)).toEqual([1, 2, 3, 4, 5, 6]);
    expect(file.tensors[1].data[0]).toBe(7n);
    expect((bytes.length - 8) % 8).toBe(0);
  });

  it('rejects files that are not safetensors', () => {
    expect(() => decodeSafetensors(new TextEncoder().encode('PK\u0003\u0004 not a tensor file at all'))).toThrow();
  });
});

describe('permute', () => {
  it('matches a hand-computed transpose', () => {
    // [[1,2,3],[4,5,6]] transposed is [[1,4],[2,5],[3,6]]
    expect(Array.from(permute(new Float32Array([1, 2, 3, 4, 5, 6]), [2, 3], [1, 0]))).toEqual([1, 4, 2, 5, 3, 6]);
  });
});

describe('generatePyTorch', () => {
  it('writes a chain with a single reused variable', () => {
    const g = chain([['flatten'], ['linear', { out_features: 32 }], ['relu'], ['linear', { out_features: 10 }]]);
    const code = generatePyTorch(g, compileGraph(g, mnist), mnist);
    expect(code).toContain('self.fc1 = nn.Linear(784, 32)');
    expect(code).toContain('x = F.relu(x)');
    expect(code).toContain('return x');
  });

  it('names every intermediate when the graph branches', () => {
    const code = generatePyTorch(kitchenSink(), compileGraph(kitchenSink(), imageSpec), imageSpec);
    expect(code).toContain('nn.Conv2d(8, 12, kernel_size=3, stride=2, bias=False)');
    expect(code).toContain('nn.BatchNorm2d(8, eps=0.001, momentum=0.2)');
    expect(code).toContain('nn.BatchNorm1d(16)');
    expect(code).toMatch(/h\d+ = h\d+ \+ h\d+/);
    expect(code).toMatch(/torch\.cat\(\[h\d+, h\d+\], dim=1\)/);
  });
});
