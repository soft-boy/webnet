import { useEffect, useRef, useState } from 'react';
import type { LoadedData } from '../../data';
import { labelOf } from '../../data';
import { modelFitsData, predict, softmax } from '../../engine/session';
import { useStore } from '../../store';
import { SERIES_VARS, cssRgb, useDarkMode, useSize } from '../hooks';

const GRID = 56;
const EXTENT = 1.3;

interface Hit {
  px: number;
  py: number;
  x1: number;
  x2: number;
  label: number;
  split: 'training' | 'validation';
}

/**
 * The 2-D toy datasets, drawn as dots, over a wash showing which class the model
 * would predict at every position. Redraws whenever the weights change.
 */
export function Boundary({ data, maxSize = 340 }: { data: LoadedData; maxSize?: number }) {
  const wrap = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const { width } = useSize(wrap);
  const dark = useDarkMode();
  const version = useStore((s) => s.model?.version ?? 0);
  const [field, setField] = useState<{ probs: Float32Array; version: number } | null>(null);
  const [hit, setHit] = useState<Hit | null>(null);
  const pending = useRef(false);
  const latest = useRef(version);
  const [retry, setRetry] = useState(0);
  latest.current = version;
  const classes = data.spec.outDim;
  const size = Math.min(maxSize, Math.floor(width));

  // Ask the model for its prediction over a grid of positions.
  useEffect(() => {
    if (!version || !modelFitsData()) {
      setField(null);
      return;
    }
    if (pending.current) return;
    pending.current = true;
    const grid = new Float32Array(GRID * GRID * 2);
    for (let j = 0; j < GRID; j++) {
      for (let i = 0; i < GRID; i++) {
        grid[(j * GRID + i) * 2] = -EXTENT + (2 * EXTENT * (i + 0.5)) / GRID;
        grid[(j * GRID + i) * 2 + 1] = EXTENT - (2 * EXTENT * (j + 0.5)) / GRID;
      }
    }
    predict(grid, GRID * GRID)
      .then((logits) => {
        const probs = new Float32Array(GRID * GRID * classes);
        for (let k = 0; k < GRID * GRID; k++) probs.set(softmax(logits, k * classes, classes), k * classes);
        setField({ probs, version });
      })
      .catch(() => setField(null))
      .finally(() => {
        pending.current = false;
        // Weights moved on while this was computing: go again so the last update is never dropped.
        if (latest.current !== version) setRetry((r) => r + 1);
      });
  }, [version, classes, data.key, retry]);

  useEffect(() => {
    const el = canvas.current;
    if (!el || size <= 0) return;
    const dpr = window.devicePixelRatio || 1;
    el.width = size * dpr;
    el.height = size * dpr;
    const ctx = el.getContext('2d')!;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const surface = cssRgb('--surface-1');
    const colors = SERIES_VARS.map((v) => cssRgb(v));
    ctx.fillStyle = `rgb(${surface.join(',')})`;
    ctx.fillRect(0, 0, size, size);

    if (field && field.probs.length === GRID * GRID * classes) {
      // Regions are a light wash of the class color; uncertain areas fade toward the surface.
      const img = new ImageData(GRID, GRID);
      for (let k = 0; k < GRID * GRID; k++) {
        let r = 0;
        let g = 0;
        let b = 0;
        let top = 0;
        for (let c = 0; c < classes; c++) {
          const p = field.probs[k * classes + c];
          r += p * colors[c][0];
          g += p * colors[c][1];
          b += p * colors[c][2];
          top = Math.max(top, p);
        }
        const strength = 0.1 + 0.24 * Math.max(0, (top - 1 / classes) / (1 - 1 / classes));
        img.data[k * 4] = surface[0] + (r - surface[0]) * strength;
        img.data[k * 4 + 1] = surface[1] + (g - surface[1]) * strength;
        img.data[k * 4 + 2] = surface[2] + (b - surface[2]) * strength;
        img.data[k * 4 + 3] = 255;
      }
      const small = document.createElement('canvas');
      small.width = small.height = GRID;
      small.getContext('2d')!.putImageData(img, 0, 0);
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = 'high';
      ctx.drawImage(small, 0, 0, size, size);
    }

    const toPx = (v: number) => ((v + EXTENT) / (2 * EXTENT)) * size;
    const grid = cssRgb('--grid');
    ctx.strokeStyle = `rgb(${grid.join(',')})`;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(toPx(0) + 0.5, 0);
    ctx.lineTo(toPx(0) + 0.5, size);
    ctx.moveTo(0, toPx(0) + 0.5);
    ctx.lineTo(size, toPx(0) + 0.5);
    ctx.stroke();

    const dots = (x: Float32Array, y: Float32Array, n: number) => {
      for (let i = 0; i < n; i++) {
        const c = colors[labelOf(y, i, classes)];
        ctx.beginPath();
        ctx.arc(toPx(x[i * 2]), size - toPx(x[i * 2 + 1]), 4, 0, Math.PI * 2);
        ctx.fillStyle = `rgb(${c.join(',')})`;
        ctx.fill();
        ctx.lineWidth = 1.5;
        ctx.strokeStyle = `rgb(${surface.join(',')})`;
        ctx.stroke();
      }
    };
    dots(data.xTrain, data.yTrain, data.nTrain);
    dots(data.xVal, data.yVal, data.nVal);
  }, [data, field, size, dark, classes]);

  const onMove = (e: React.PointerEvent) => {
    const rect = canvas.current!.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    const toPx = (v: number) => ((v + EXTENT) / (2 * EXTENT)) * size;
    let best: Hit | null = null;
    let bestD = 16 * 16; // the pointer only has to be near a dot, not on it
    const scan = (x: Float32Array, y: Float32Array, n: number, split: Hit['split']) => {
      for (let i = 0; i < n; i++) {
        const px = toPx(x[i * 2]);
        const py = size - toPx(x[i * 2 + 1]);
        const d = (px - mx) ** 2 + (py - my) ** 2;
        if (d < bestD) {
          bestD = d;
          best = { px, py, x1: x[i * 2], x2: x[i * 2 + 1], label: labelOf(y, i, classes), split };
        }
      }
    };
    scan(data.xTrain, data.yTrain, data.nTrain, 'training');
    scan(data.xVal, data.yVal, data.nVal, 'validation');
    setHit(best);
  };

  const names = data.spec.classNames ?? [];
  return (
    <div className="chart">
      <div className="chart-head">
        <span className="chart-title">{field ? 'Decision regions' : 'Data'}</span>
        <span className="legend">
          {names.map((n, c) => (
            <span key={n}>
              <i className="swatch" style={{ ['--key' as string]: `var(${SERIES_VARS[c]})` }} />
              Class {n}
            </span>
          ))}
        </span>
      </div>
      <div ref={wrap} style={{ position: 'relative' }}>
        <canvas
          ref={canvas}
          className="plot-canvas"
          style={{ width: size || '100%', height: size || 200 }}
          role="img"
          aria-label={`Scatter plot of ${data.nTrain + data.nVal} points in ${classes} classes${field ? ', shaded by the class the model predicts in each region' : ''}.`}
          onPointerMove={onMove}
          onPointerLeave={() => setHit(null)}
        />
        {hit && (
          <div className="tooltip" style={hit.px > size * 0.6 ? { right: Math.max(0, width - hit.px + 10), top: hit.py - 14 } : { left: hit.px + 12, top: hit.py - 14 }}>
            <div className="tt-row">
              <i style={{ ['--key' as string]: `var(${SERIES_VARS[hit.label]})` }} />
              <b>Class {names[hit.label]}</b>
              <span>{hit.split}</span>
            </div>
            <div className="tt-head">
              x₁ {hit.x1.toFixed(2)} · x₂ {hit.x2.toFixed(2)}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
