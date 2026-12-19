import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { LoadedData } from '../data';
import { labelOf } from '../data';
import { exportFileNames, getLiveNorm, modelFitsData, predict, softmax, trainIntent } from '../engine/session';
import { mulberry32 } from '../engine/trainer';
import { useStore } from '../store';
import { importWeightsFromDisk, saveCode, saveWeights, useLoadedData } from './actions';
import { Boundary } from './charts/Boundary';
import { CurveFit } from './charts/CurveFit';
import { Digit } from './DataTab';
import { Section } from './Fields';

const pct = (v: number) => `${(v * 100).toFixed(1)}%`;

/** Model outputs for the whole validation split, refreshed when the weights settle. */
function useValOutputs(data: LoadedData | null): Float32Array | null {
  const version = useStore((s) => s.model?.version ?? 0);
  const running = useStore((s) => s.run.status === 'running');
  const [out, setOut] = useState<{ values: Float32Array; key: string } | null>(null);
  const key = data ? `${data.key}@${version}` : '';

  useEffect(() => {
    // Skip the per-epoch refreshes of a big validation set; it catches up when training pauses or ends.
    if (!data || !version || !modelFitsData() || (running && data.nVal > 600)) return;
    let cancelled = false;
    const d = data.xVal.length / data.nVal;
    (async () => {
      const parts: Float32Array[] = [];
      for (let start = 0; start < data.nVal; start += 1000) {
        const n = Math.min(1000, data.nVal - start);
        parts.push(await predict(data.xVal.subarray(start * d, (start + n) * d), n));
        if (cancelled) return;
      }
      const values = new Float32Array(parts.reduce((a, p) => a + p.length, 0));
      let o = 0;
      for (const p of parts) {
        values.set(p, o);
        o += p.length;
      }
      setOut({ values, key });
    })().catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [data, version, running, key]);

  return out && data && out.key.startsWith(`${data.key}@`) && modelFitsData() ? out.values : null;
}

function ValidationScore({ data, outputs }: { data: LoadedData; outputs: Float32Array | null }) {
  const norm = getLiveNorm();
  if (!outputs) return <p className="muted small">Scoring the validation set…</p>;
  if (data.spec.task === 'classification') {
    const k = data.spec.outDim;
    let correct = 0;
    for (let i = 0; i < data.nVal; i++) {
      let best = 0;
      for (let c = 1; c < k; c++) if (outputs[i * k + c] > outputs[i * k + best]) best = c;
      if (best === labelOf(data.yVal, i, k)) correct++;
    }
    return (
      <div className="tile">
        <div className="label">Validation accuracy</div>
        <div className="value">{pct(correct / data.nVal)}</div>
        <div className="sub">
          {correct.toLocaleString('en-US')} of {data.nVal.toLocaleString('en-US')} held-out samples correct
        </div>
      </div>
    );
  }
  let abs = 0;
  for (let i = 0; i < data.nVal; i++) abs += Math.abs(outputs[i] - data.yVal[i]);
  const mae = (abs / data.nVal) * (norm?.yStd ?? 1);
  return (
    <div className="tile">
      <div className="label">Validation mean absolute error</div>
      <div className="value">{mae >= 100 ? mae.toFixed(0) : mae.toPrecision(3)}</div>
      <div className="sub">Average distance between prediction and truth on {data.nVal.toLocaleString('en-US')} held-out samples</div>
    </div>
  );
}

function ProbabilityTable({ probs, names }: { probs: number[] | null; names: string[] }) {
  const top = probs ? probs.indexOf(Math.max(...probs)) : -1;
  return (
    <table className="prob-table" aria-label="Predicted probability per class">
      <tbody>
        {names.map((name, c) => (
          <tr key={name} className={c === top ? 'top' : undefined}>
            <td className="name">{name}</td>
            <td>
              <div className="bar-track">{probs && <div className="bar" style={{ width: `${Math.max(0.5, probs[c] * 100)}%` }} />}</div>
            </td>
            <td className="pct">{probs ? pct(probs[c]) : '—'}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

/** Turn a freehand drawing into the centered 28×28 format MNIST digits come in. */
function toMnist(source: HTMLCanvasElement): Float32Array | null {
  const size = source.width;
  const src = source.getContext('2d')!.getImageData(0, 0, size, size).data;
  let x0 = size;
  let y0 = size;
  let x1 = -1;
  let y1 = -1;
  let mass = 0;
  let mx = 0;
  let my = 0;
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const v = src[(y * size + x) * 4];
      if (v > 40) {
        if (x < x0) x0 = x;
        if (x > x1) x1 = x;
        if (y < y0) y0 = y;
        if (y > y1) y1 = y;
        mass += v;
        mx += v * x;
        my += v * y;
      }
    }
  }
  if (x1 < 0) return null;
  // MNIST digits are scaled to fit a 20×20 box, then placed so their center of mass sits mid-frame.
  const w = x1 - x0 + 1;
  const h = y1 - y0 + 1;
  const scale = 20 / Math.max(w, h);
  const clamp = (v: number, hi: number) => Math.min(Math.max(v, 0), hi);
  const dx = clamp(14 - (mx / mass - x0) * scale, 28 - w * scale);
  const dy = clamp(14 - (my / mass - y0) * scale, 28 - h * scale);
  const small = document.createElement('canvas');
  small.width = small.height = 28;
  const ctx = small.getContext('2d', { willReadFrequently: true })!;
  ctx.fillStyle = '#000';
  ctx.fillRect(0, 0, 28, 28);
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(source, x0, y0, w, h, dx, dy, w * scale, h * scale);
  const px = ctx.getImageData(0, 0, 28, 28).data;
  const out = new Float32Array(784);
  for (let i = 0; i < 784; i++) out[i] = px[i * 4] / 255;
  return out;
}

function DigitPad() {
  const canvas = useRef<HTMLCanvasElement>(null);
  const drawing = useRef(false);
  const last = useRef<{ x: number; y: number } | null>(null);
  const version = useStore((s) => s.model?.version ?? 0);
  const [probs, setProbs] = useState<number[] | null>(null);
  const [seen, setSeen] = useState<Float32Array | null>(null);
  const [hasInk, setHasInk] = useState(false);
  const names = useMemo(() => Array.from({ length: 10 }, (_v, i) => String(i)), []);

  const classify = useCallback(async () => {
    const el = canvas.current;
    if (!el) return;
    const input = toMnist(el);
    setSeen(input);
    if (!input) {
      setProbs(null);
      return;
    }
    try {
      const logits = await predict(input, 1);
      setProbs(softmax(logits, 0, 10));
    } catch {
      setProbs(null);
    }
  }, []);

  const clear = useCallback(() => {
    const el = canvas.current;
    if (!el) return;
    const ctx = el.getContext('2d')!;
    ctx.fillStyle = '#000';
    ctx.fillRect(0, 0, el.width, el.height);
    setProbs(null);
    setSeen(null);
    setHasInk(false);
  }, []);

  useEffect(clear, [clear]);
  useEffect(() => {
    if (hasInk) void classify();
    // Re-score the same drawing when the weights change.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [version]);

  const point = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    return { x: ((e.clientX - rect.left) / rect.width) * e.currentTarget.width, y: ((e.clientY - rect.top) / rect.height) * e.currentTarget.height };
  };
  const stroke = (from: { x: number; y: number }, to: { x: number; y: number }) => {
    const ctx = canvas.current!.getContext('2d')!;
    ctx.strokeStyle = '#fff';
    ctx.lineWidth = 26; // about 3px once scaled down, like MNIST's pen
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.beginPath();
    ctx.moveTo(from.x, from.y);
    ctx.lineTo(to.x, to.y);
    ctx.stroke();
  };

  const top = probs ? probs.indexOf(Math.max(...probs)) : -1;
  return (
    <div className="stack">
      <div className="digit-pad">
        <div className="stack">
          <canvas
            ref={canvas}
            width={280}
            height={280}
            aria-label="Drawing pad. Draw a digit here."
            onPointerDown={(e) => {
              e.currentTarget.setPointerCapture(e.pointerId);
              drawing.current = true;
              last.current = point(e);
              stroke(last.current, last.current);
              setHasInk(true);
            }}
            onPointerMove={(e) => {
              if (!drawing.current || !last.current) return;
              const p = point(e);
              stroke(last.current, p);
              last.current = p;
            }}
            onPointerUp={() => {
              drawing.current = false;
              void classify();
            }}
            onPointerCancel={() => (drawing.current = false)}
          />
          <button className="btn small block" onClick={clear} disabled={!hasInk}>
            Clear
          </button>
        </div>
        <div>
          <p className="small muted" style={{ marginBottom: 6 }}>
            {top >= 0 ? (
              <>
                Looks like a <b style={{ color: 'var(--text)' }}>{top}</b> ({pct(probs![top])} sure)
              </>
            ) : (
              'Draw a digit to see what the model thinks.'
            )}
          </p>
          <ProbabilityTable probs={probs} names={names} />
          {seen && (
            <div className="row small muted" style={{ marginTop: 8 }}>
              <div className="thumb" style={{ width: 34, flex: 'none' }}>
                <Digit pixels={seen} />
              </div>
              What the model receives: your drawing, centered and shrunk to 28×28.
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

function DigitSamples({ data, outputs }: { data: LoadedData; outputs: Float32Array | null }) {
  const [seed, setSeed] = useState(1);
  const [onlyWrong, setOnlyWrong] = useState(false);
  const picks = useMemo(() => {
    const predicted = (i: number) => {
      let best = 0;
      for (let c = 1; c < 10; c++) if (outputs![i * 10 + c] > outputs![i * 10 + best]) best = c;
      return best;
    };
    const rand = mulberry32(seed);
    const pool: number[] = [];
    for (let i = 0; i < data.nVal; i++) {
      if (!onlyWrong || (outputs && predicted(i) !== labelOf(data.yVal, i, 10))) pool.push(i);
    }
    const chosen: { i: number; truth: number; guess: number | null }[] = [];
    for (let k = 0; k < 16 && pool.length; k++) {
      const i = pool.splice(Math.floor(rand() * pool.length), 1)[0];
      chosen.push({ i, truth: labelOf(data.yVal, i, 10), guess: outputs ? predicted(i) : null });
    }
    return chosen;
  }, [data, outputs, seed, onlyWrong]);

  return (
    <div className="stack">
      <div className="row">
        <button className="btn small" onClick={() => setSeed((s) => s + 1)}>
          Show others
        </button>
        <label className="toggle small">
          <input type="checkbox" checked={onlyWrong} onChange={(e) => setOnlyWrong(e.target.checked)} />
          Only mistakes
        </label>
      </div>
      {picks.length === 0 ? (
        <p className="muted small">No mistakes on the validation set.</p>
      ) : (
        <div className="thumbs">
          {picks.map(({ i, truth, guess }) => {
            const wrong = guess !== null && guess !== truth;
            return (
              <div key={i} className={`thumb${wrong ? ' wrong' : ''}`} title={guess === null ? `A ${truth}` : wrong ? `Predicted ${guess}, actually ${truth}` : `Predicted ${guess}, correct`}>
                <Digit pixels={data.xVal} offset={i * 784} />
                {guess !== null && <span>{wrong ? `${guess}≠${truth}` : guess}</span>}
              </div>
            );
          })}
        </div>
      )}
      <p className="muted small">Each tile shows the model’s answer. Mistakes are outlined and read “predicted ≠ actual”.</p>
    </div>
  );
}

function RowPredictions({ data, outputs }: { data: LoadedData; outputs: Float32Array | null }) {
  const norm = getLiveNorm();
  const isClass = data.spec.task === 'classification';
  const k = data.spec.outDim;
  const names = data.spec.classNames ?? [];
  if (!outputs) return null;
  const rows = Array.from({ length: Math.min(12, data.nVal) }, (_v, i) => i);
  const real = (v: number) => v * (norm?.yStd ?? 1) + (norm?.yMean ?? 0);
  const fmt = (v: number) => (Math.abs(v) >= 100 ? v.toFixed(1) : v.toPrecision(4));
  return (
    <table className="table">
      <thead>
        <tr>
          <th>Row</th>
          <th>Actual</th>
          <th>Predicted</th>
          <th className="num">{isClass ? 'Confidence' : 'Error'}</th>
        </tr>
      </thead>
      <tbody>
        {rows.map((i) => {
          if (isClass) {
            const probs = softmax(outputs, i * k, k);
            const guess = probs.indexOf(Math.max(...probs));
            const truth = labelOf(data.yVal, i, k);
            return (
              <tr key={i}>
                <td>{i + 1}</td>
                <td>{names[truth] ?? truth}</td>
                <td>
                  <span className={`verdict${guess === truth ? '' : ' wrong'}`}>
                    {guess === truth ? '✓' : '✗'} {names[guess] ?? guess}
                  </span>
                </td>
                <td className="num">{pct(probs[guess])}</td>
              </tr>
            );
          }
          const actual = real(data.yVal[i]);
          const guess = real(outputs[i]);
          return (
            <tr key={i}>
              <td>{i + 1}</td>
              <td>{fmt(actual)}</td>
              <td>{fmt(guess)}</td>
              <td className="num">{fmt(guess - actual)}</td>
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}

function ExportSection() {
  const names = exportFileNames();
  return (
    <Section title="Use it in PyTorch">
      <div className="stack">
        <div className="row wrap">
          <button className="btn small" onClick={() => void saveWeights()}>
            Export weights
          </button>
          <button className="btn small" onClick={saveCode}>
            Export model code
          </button>
        </div>
        <pre className="code-block">{`from safetensors.torch import load_file
from ${names.code.replace(/\.py$/, '')} import Net  # ${names.code}

model = Net()
model.load_state_dict(load_file("${names.weights}"))
model.to("mps").eval()`}</pre>
        <p className="muted small">
          The weights are a standard PyTorch state_dict in safetensors format. The file also remembers this network, so importing it here restores the graph too.
        </p>
      </div>
    </Section>
  );
}

export function TestTab() {
  const model = useStore((s) => s.model);
  const datasetKind = useStore((s) => s.dataset.kind);
  const status = useStore((s) => s.run.status);
  useStore((s) => s.compiled);
  const data = useLoadedData();
  const fits = Boolean(model && data && modelFitsData());
  const outputs = useValOutputs(fits ? data : null);

  if (!model) {
    return (
      <div className="tab-body">
        <Section title="Nothing to test yet">
          <div className="stack">
            <p className="muted">Train the network, or import weights you trained earlier here or in PyTorch.</p>
            <button className="btn small" onClick={() => void importWeightsFromDisk()}>
              Import weights (.safetensors)
            </button>
          </div>
        </Section>
      </div>
    );
  }

  const stale = trainIntent() === 'rebuild';
  return (
    <div className="tab-body">
      <Section title="Model" aside={`${model.params.toLocaleString('en-US')} parameters`}>
        <p className="muted">
          {model.source === 'imported' ? 'Imported weights' : 'Trained here'}
          {model.epochs > 0 ? `, ${model.epochs} epoch${model.epochs === 1 ? '' : 's'}` : ''}
          {status === 'running' ? '. Still training, so results below keep moving.' : '.'}
        </p>
        {stale && (
          <div className="callout" style={{ marginTop: 8 }}>
            The graph has changed since these weights were trained. Testing and export still use the trained version.
          </div>
        )}
      </Section>

      {!fits && (
        <Section title="Data needed">
          <div className="callout">
            {data ? 'The dataset selected in the Data tab doesn’t match what this model takes in.' : 'Load the dataset in the Data tab to try the model on it.'}
          </div>
        </Section>
      )}

      {fits && data && (
        <>
          <Section title="Held-out performance">
            <ValidationScore data={data} outputs={outputs} />
          </Section>

          {datasetKind === 'mnist' && (
            <>
              <Section title="Draw a digit">
                <DigitPad />
              </Section>
              <Section title="Validation digits">
                <DigitSamples data={data} outputs={outputs} />
              </Section>
            </>
          )}
          {data.spec.inputShape.length === 1 && data.spec.inputShape[0] === 2 && datasetKind !== 'csv' && (
            <Section title="Decision regions">
              <Boundary data={data} />
            </Section>
          )}
          {datasetKind === 'sine' && (
            <Section title="Fitted curve">
              <CurveFit data={data} />
            </Section>
          )}
          {(datasetKind === 'csv' || datasetKind === 'sine') && (
            <Section title="Predictions on validation rows">
              <RowPredictions data={data} outputs={outputs} />
            </Section>
          )}
        </>
      )}

      <ExportSection />
    </div>
  );
}
