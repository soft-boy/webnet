import { mulberry32 } from '../engine/trainer';

export type SyntheticKind = 'spiral' | 'moons' | 'circles' | 'xor' | 'blobs' | 'sine';

export interface SyntheticData {
  /** n × dims, row-major */
  x: Float32Array;
  /** Class index per sample (classification) or target value (regression). */
  y: Float32Array;
  dims: number;
  classes: number;
}

function gaussian(rand: () => number): number {
  let u = 0;
  while (u === 0) u = rand();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rand());
}

/** Small 2-D toy problems (all roughly inside −1…1) and a 1-D curve to fit. */
export function makeSynthetic(kind: SyntheticKind, n: number, noise: number, classes: number, seed: number): SyntheticData {
  const rand = mulberry32(seed * 104729 + 17);
  const g = () => gaussian(rand);

  if (kind === 'sine') {
    const x = new Float32Array(n);
    const y = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const v = rand() * 2 - 1;
      x[i] = v;
      y[i] = 0.8 * Math.sin(2 * Math.PI * v) + noise * 0.6 * g();
    }
    return { x, y, dims: 1, classes: 0 };
  }

  const x = new Float32Array(n * 2);
  const y = new Float32Array(n);
  const k = kind === 'spiral' ? Math.max(2, Math.min(3, classes)) : kind === 'blobs' ? 3 : 2;
  for (let i = 0; i < n; i++) {
    const c = i % k;
    let px = 0;
    let py = 0;
    switch (kind) {
      case 'spiral': {
        const r = 0.08 + 0.92 * rand();
        const t = (c * 2 * Math.PI) / k + r * (k === 2 ? 7.6 : 4.6) + noise * 0.6 * g();
        px = r * Math.sin(t);
        py = r * Math.cos(t);
        break;
      }
      case 'moons': {
        const t = Math.PI * rand();
        const mx = c === 0 ? Math.cos(t) : 1 - Math.cos(t);
        const my = c === 0 ? Math.sin(t) : 0.5 - Math.sin(t);
        px = (mx - 0.5) / 1.5 + noise * 0.35 * g();
        py = (my - 0.25) / 1.5 + noise * 0.35 * g();
        break;
      }
      case 'circles': {
        const t = 2 * Math.PI * rand();
        const r = (c === 0 ? 0.3 : 0.8) + noise * 0.3 * g();
        px = r * Math.cos(t);
        py = r * Math.sin(t);
        break;
      }
      case 'xor': {
        const sx = rand() < 0.5 ? -1 : 1;
        const sy = c === 0 ? sx : -sx;
        px = sx * (0.12 + 0.8 * rand()) + noise * 0.3 * g();
        py = sy * (0.12 + 0.8 * rand()) + noise * 0.3 * g();
        break;
      }
      case 'blobs': {
        const t = (c * 2 * Math.PI) / 3 + 0.5;
        px = 0.55 * Math.cos(t) + (0.12 + noise * 0.5) * g();
        py = 0.55 * Math.sin(t) + (0.12 + noise * 0.5) * g();
        break;
      }
    }
    x[i * 2] = px;
    x[i * 2 + 1] = py;
    y[i] = c;
  }
  return { x, y, dims: 2, classes: k };
}
