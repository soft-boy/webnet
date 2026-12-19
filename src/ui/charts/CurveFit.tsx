import { useEffect, useRef, useState } from 'react';
import type { LoadedData } from '../../data';
import { modelFitsData, predict } from '../../engine/session';
import { useStore } from '../../store';
import { useSize } from '../hooks';

const STEPS = 120;
const M = { left: 36, right: 10, top: 8, bottom: 22 };
const X0 = -1;
const X1 = 1;
const Y0 = -1.5;
const Y1 = 1.5;

/** The 1-D regression toy: held-out points as dots, the model's fitted curve as a line. */
export function CurveFit({ data, height = 220 }: { data: LoadedData; height?: number }) {
  const wrap = useRef<HTMLDivElement>(null);
  const { width } = useSize(wrap);
  const version = useStore((s) => s.model?.version ?? 0);
  const [curve, setCurve] = useState<Float32Array | null>(null);
  const [hover, setHover] = useState<number | null>(null);
  const pending = useRef(false);
  const latest = useRef(version);
  const [retry, setRetry] = useState(0);
  latest.current = version;

  useEffect(() => {
    if (!version || !modelFitsData()) {
      setCurve(null);
      return;
    }
    if (pending.current) return;
    pending.current = true;
    const xs = new Float32Array(STEPS + 1);
    for (let i = 0; i <= STEPS; i++) xs[i] = X0 + ((X1 - X0) * i) / STEPS;
    predict(xs, STEPS + 1)
      .then((ys) => setCurve(Float32Array.from(ys)))
      .catch(() => setCurve(null))
      .finally(() => {
        pending.current = false;
        if (latest.current !== version) setRetry((r) => r + 1);
      });
  }, [version, data.key, retry]);

  const plotW = Math.max(10, width - M.left - M.right);
  const plotH = height - M.top - M.bottom;
  const sx = (x: number) => M.left + ((x - X0) / (X1 - X0)) * plotW;
  const sy = (y: number) => M.top + plotH - ((Math.min(Math.max(y, Y0), Y1) - Y0) / (Y1 - Y0)) * plotH;
  const xAt = (i: number) => X0 + ((X1 - X0) * i) / STEPS;

  return (
    <div className="chart">
      <div className="chart-head">
        <span className="chart-title">{curve ? 'Model fit' : 'Data'}</span>
        <span className="legend">
          <span>
            <i className="swatch" style={{ ['--key' as string]: 'var(--series-1)' }} />
            Validation data
          </span>
          {curve && (
            <span>
              <i style={{ ['--key' as string]: 'var(--series-2)' }} />
              Model
            </span>
          )}
        </span>
      </div>
      <div
        ref={wrap}
        style={{ height, position: 'relative' }}
        role="img"
        aria-label={`${data.nVal} validation points of a noisy sine wave${curve ? ' with the model’s fitted curve' : ''}.`}
        onPointerMove={(e) => {
          const rect = wrap.current!.getBoundingClientRect();
          const i = Math.round(((e.clientX - rect.left - M.left) / plotW) * STEPS);
          setHover(Math.min(STEPS, Math.max(0, i)));
        }}
        onPointerLeave={() => setHover(null)}
      >
        {width > 0 && (
          <svg width={width} height={height} aria-hidden="true">
            {[-1, 0, 1].map((t) => (
              <g key={t}>
                <line x1={M.left} x2={M.left + plotW} y1={sy(t)} y2={sy(t)} stroke={t === 0 ? 'var(--axis)' : 'var(--grid)'} strokeWidth="1" />
                <text x={M.left - 6} y={sy(t)} textAnchor="end" dominantBaseline="middle">
                  {t}
                </text>
              </g>
            ))}
            {[-1, -0.5, 0, 0.5, 1].map((t) => (
              <text key={t} x={sx(t)} y={height - 5} textAnchor="middle">
                {t}
              </text>
            ))}
            {hover !== null && curve && <line x1={sx(xAt(hover))} x2={sx(xAt(hover))} y1={M.top} y2={M.top + plotH} stroke="var(--axis)" strokeWidth="1" />}
            {Array.from({ length: data.nVal }, (_v, i) => (
              <circle key={i} cx={sx(data.xVal[i])} cy={sy(data.yVal[i])} r="4" fill="var(--series-1)" stroke="var(--surface-1)" strokeWidth="1.5" />
            ))}
            {curve && (
              <path
                d={Array.from(curve, (y, i) => `${i ? 'L' : 'M'}${sx(xAt(i)).toFixed(1)},${sy(y).toFixed(1)}`).join('')}
                fill="none"
                stroke="var(--series-2)"
                strokeWidth="2"
                strokeLinejoin="round"
                strokeLinecap="round"
              />
            )}
            {hover !== null && curve && (
              <circle cx={sx(xAt(hover))} cy={sy(curve[hover])} r="4" fill="var(--series-2)" stroke="var(--surface-1)" strokeWidth="2" />
            )}
          </svg>
        )}
        {hover !== null && curve && (
          <div className="tooltip" style={sx(xAt(hover)) > width * 0.6 ? { right: width - sx(xAt(hover)) + 10, top: M.top } : { left: sx(xAt(hover)) + 10, top: M.top }}>
            <div className="tt-head">x {xAt(hover).toFixed(2)}</div>
            <div className="tt-row">
              <i style={{ ['--key' as string]: 'var(--series-2)' }} />
              <b>{curve[hover].toFixed(3)}</b>
              <span>Model</span>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
