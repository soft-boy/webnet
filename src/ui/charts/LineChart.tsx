import { useMemo, useRef, useState } from 'react';
import { useSize } from '../hooks';

export interface Series {
  name: string;
  /** A CSS color, normally one of the --series-N variables. */
  color: string;
  points: { x: number; y: number }[];
}

interface Props {
  title: string;
  series: Series[];
  /** Fixed y range. Left out, the axis runs from zero to a round number above the data. */
  yDomain?: [number, number];
  format: (v: number) => string;
  xName?: string;
  height?: number;
  emptyText?: string;
}

const M = { left: 40, right: 12, top: 8, bottom: 22 };

function niceCeil(v: number): number {
  if (v <= 0) return 1;
  const pow = 10 ** Math.floor(Math.log10(v));
  const f = v / pow;
  // Every candidate splits into four clean intervals.
  const step = [1, 1.2, 1.6, 2, 2.4, 3, 4, 5, 6, 8, 10].find((c) => f <= c + 1e-9) ?? 10;
  return Number((step * pow).toPrecision(6));
}

function ticks(min: number, max: number, count: number): number[] {
  const out: number[] = [];
  for (let i = 0; i <= count; i++) out.push(min + ((max - min) * i) / count);
  return out;
}

function xTicks(max: number): number[] {
  const step = max <= 6 ? 1 : max <= 12 ? 2 : max <= 30 ? 5 : max <= 60 ? 10 : max <= 150 ? 25 : max <= 300 ? 50 : niceCeil(max / 5);
  const out: number[] = [];
  for (let v = 0; v <= max + 1e-9; v += step) out.push(v);
  return out;
}

function nearest(points: { x: number; y: number }[], x: number): { x: number; y: number } | undefined {
  let best: { x: number; y: number } | undefined;
  let bestD = Infinity;
  for (const p of points) {
    const d = Math.abs(p.x - x);
    if (d < bestD) {
      bestD = d;
      best = p;
    }
  }
  return best;
}

/** A small multi-series line chart over epochs, with a crosshair that reads out every series. */
export function LineChart({ title, series, yDomain, format, xName = 'Epoch', height = 150, emptyText = 'No data yet' }: Props) {
  const wrap = useRef<HTMLDivElement>(null);
  const { width } = useSize(wrap);
  const [hover, setHover] = useState<number | null>(null);

  const xs = useMemo(() => [...new Set(series.flatMap((s) => s.points.map((p) => p.x)))].sort((a, b) => a - b), [series]);
  const hasData = xs.length > 0;
  const xMax = Math.max(1, xs[xs.length - 1] ?? 1);
  const dataMax = Math.max(0, ...series.flatMap((s) => s.points.map((p) => p.y)).filter(Number.isFinite));
  const [y0, y1] = yDomain ?? [0, niceCeil(dataMax)];

  const plotW = Math.max(10, width - M.left - M.right);
  const plotH = height - M.top - M.bottom;
  const sx = (x: number) => M.left + (x / xMax) * plotW;
  const sy = (y: number) => M.top + plotH - ((Math.min(Math.max(y, y0), y1) - y0) / (y1 - y0)) * plotH;

  const hoverX = hover !== null && hasData ? xs[Math.min(hover, xs.length - 1)] : null;
  const readout = hoverX === null ? [] : series.map((s) => ({ s, p: nearest(s.points, hoverX) })).filter((r) => r.p);

  const pick = (clientX: number) => {
    const rect = wrap.current!.getBoundingClientRect();
    const x = ((clientX - rect.left - M.left) / plotW) * xMax;
    let best = 0;
    for (let i = 1; i < xs.length; i++) if (Math.abs(xs[i] - x) < Math.abs(xs[best] - x)) best = i;
    setHover(best);
  };

  return (
    <div className="chart">
      <div className="chart-head">
        <span className="chart-title">{title}</span>
        {series.length > 1 && (
          <span className="legend">
            {series.map((s) => (
              <span key={s.name}>
                <i style={{ ['--key' as string]: s.color }} />
                {s.name}
              </span>
            ))}
          </span>
        )}
      </div>
      <div
        ref={wrap}
        style={{ height }}
        tabIndex={hasData ? 0 : -1}
        role="img"
        aria-label={`${title} by ${xName.toLowerCase()}. ${series
          .map((s) => (s.points.length ? `${s.name}: latest ${format(s.points[s.points.length - 1].y)}` : `${s.name}: no data`))
          .join('. ')}.`}
        onPointerMove={(e) => hasData && pick(e.clientX)}
        onPointerLeave={() => setHover(null)}
        onFocus={() => hasData && setHover(xs.length - 1)}
        onBlur={() => setHover(null)}
        onKeyDown={(e) => {
          if (!hasData) return;
          if (e.key === 'ArrowLeft') setHover((h) => Math.max(0, (h ?? xs.length - 1) - 1));
          if (e.key === 'ArrowRight') setHover((h) => Math.min(xs.length - 1, (h ?? 0) + 1));
        }}
      >
        {!hasData ? (
          <div className="chart-empty" style={{ height }}>
            {emptyText}
          </div>
        ) : (
          width > 0 && (
            <svg width={width} height={height} aria-hidden="true">
              {ticks(y0, y1, 4).map((t) => (
                <g key={t}>
                  <line x1={M.left} x2={M.left + plotW} y1={sy(t)} y2={sy(t)} stroke={t === y0 ? 'var(--axis)' : 'var(--grid)'} strokeWidth="1" />
                  <text x={M.left - 6} y={sy(t)} textAnchor="end" dominantBaseline="middle">
                    {format(t)}
                  </text>
                </g>
              ))}
              {xTicks(xMax).map((t) => (
                <text key={t} x={sx(t)} y={height - 5} textAnchor="middle">
                  {t}
                </text>
              ))}
              {hoverX !== null && <line x1={sx(hoverX)} x2={sx(hoverX)} y1={M.top} y2={M.top + plotH} stroke="var(--axis)" strokeWidth="1" />}
              {series.map((s) => {
                if (!s.points.length) return null;
                const d = s.points.map((p, i) => `${i ? 'L' : 'M'}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join('');
                const last = s.points[s.points.length - 1];
                const mark = readout.find((r) => r.s === s)?.p ?? last;
                return (
                  <g key={s.name}>
                    <path d={d} fill="none" stroke={s.color} strokeWidth="2" strokeLinejoin="round" strokeLinecap="round" />
                    <circle cx={sx(mark.x)} cy={sy(mark.y)} r="4" fill={s.color} stroke="var(--surface-1)" strokeWidth="2" />
                  </g>
                );
              })}
            </svg>
          )
        )}
        {hoverX !== null && readout.length > 0 && (
          <div
            className="tooltip"
            style={sx(hoverX) > width * 0.6 ? { right: width - sx(hoverX) + 10, top: M.top } : { left: sx(hoverX) + 10, top: M.top }}
          >
            <div className="tt-head">
              {xName} {Number(hoverX.toFixed(2))}
            </div>
            {readout.map(({ s, p }) => (
              <div className="tt-row" key={s.name}>
                <i style={{ ['--key' as string]: s.color }} />
                <b>{format(p!.y)}</b>
                <span>{s.name}</span>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
