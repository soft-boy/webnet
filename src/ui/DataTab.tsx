import { useEffect, useRef } from 'react';
import { formatShape } from '../core/types';
import type { DatasetKind } from '../data';
import { DATASETS, MNIST_VAL } from '../data';
import { ensureData } from '../engine/session';
import { useStore } from '../store';
import { loadCsvFromDisk, useLoadedData } from './actions';
import { Boundary } from './charts/Boundary';
import { CurveFit } from './charts/CurveFit';
import { NumberField, Section, SelectField } from './Fields';

const TOY: DatasetKind[] = ['spiral', 'moons', 'circles', 'xor', 'blobs', 'sine'];

/** One 28×28 grayscale image, drawn at its native size and scaled up by CSS. */
export function Digit({ pixels, offset = 0 }: { pixels: Float32Array; offset?: number }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const ctx = ref.current?.getContext('2d');
    if (!ctx) return;
    const img = ctx.createImageData(28, 28);
    for (let i = 0; i < 784; i++) {
      const v = Math.round(pixels[offset + i] * 255);
      img.data[i * 4] = img.data[i * 4 + 1] = img.data[i * 4 + 2] = v;
      img.data[i * 4 + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  }, [pixels, offset]);
  return <canvas ref={ref} width={28} height={28} />;
}

export function DataTab() {
  const dataset = useStore((s) => s.dataset);
  const setDataset = useStore((s) => s.setDataset);
  const csv = useStore((s) => s.csv);
  const status = useStore((s) => s.dataStatus);
  const spec = useStore((s) => s.spec);
  const busy = useStore((s) => ['running', 'paused', 'preparing'].includes(s.run.status));
  const data = useLoadedData();
  const isToy = TOY.includes(dataset.kind);

  const choose = (kind: DatasetKind) => {
    if (kind === 'csv') {
      if (csv) setDataset({ kind });
      else void loadCsvFromDisk();
      return;
    }
    if (kind === 'mnist') setDataset({ kind, samples: 20000 });
    else setDataset({ kind, samples: isToy ? dataset.samples : 500 });
  };

  return (
    <div className="tab-body">
      <Section title="Dataset" aside={busy ? 'locked while training' : undefined}>
        <div className="card-grid">
          {DATASETS.map((d) => (
            <button
              key={d.kind}
              className={`card${d.group !== 'toy' ? ' wide' : ''}`}
              aria-pressed={dataset.kind === d.kind}
              disabled={busy}
              onClick={() => choose(d.kind)}
              title={d.blurb}
            >
              {d.kind === 'csv' && csv ? csv.name : d.label}
              {d.group !== 'toy' && <small>{d.blurb}</small>}
            </button>
          ))}
        </div>
      </Section>

      <Section title="Options">
        {isToy && (
          <div className="grid-2">
            <NumberField label="Samples" value={dataset.samples} min={40} max={5000} integer disabled={busy} onChange={(samples) => setDataset({ samples })} />
            <NumberField label="Noise" value={dataset.noise} min={0} max={0.6} step={0.05} disabled={busy} onChange={(noise) => setDataset({ noise })} />
            {dataset.kind === 'spiral' && (
              <SelectField
                label="Arms"
                value={String(dataset.classes)}
                disabled={busy}
                options={[
                  { value: '2', label: '2 classes' },
                  { value: '3', label: '3 classes' },
                ]}
                onChange={(v) => setDataset({ classes: Number(v) })}
              />
            )}
            <NumberField
              label="Validation share"
              value={dataset.valSplit}
              min={0.05}
              max={0.5}
              step={0.05}
              disabled={busy}
              onChange={(valSplit) => setDataset({ valSplit })}
            />
            <NumberField label="Seed" value={dataset.seed} min={0} max={9999} integer disabled={busy} onChange={(seed) => setDataset({ seed })} />
          </div>
        )}
        {dataset.kind === 'mnist' && (
          <SelectField
            label="Training images"
            value={String(dataset.samples)}
            disabled={busy}
            options={[
              { value: '5000', label: '5,000 (quick experiments)' },
              { value: '20000', label: '20,000' },
              { value: '60000', label: '60,000 (best accuracy, slower epochs)' },
            ]}
            onChange={(v) => setDataset({ samples: Number(v) })}
            help={`Plus ${MNIST_VAL.toLocaleString('en-US')} separate images for validation.`}
          />
        )}
        {dataset.kind === 'csv' && csv && (
          <div className="stack">
            <SelectField
              label="Column to predict"
              value={dataset.csvTarget ?? csv.table.headers[csv.table.headers.length - 1]}
              disabled={busy}
              options={csv.columns.map((c) => ({ value: c.name, label: `${c.name} (${c.numeric ? 'number' : 'text'}, ${c.unique} values)` }))}
              onChange={(csvTarget) => setDataset({ csvTarget })}
              help={
                spec.task === 'classification'
                  ? `Treated as classification with ${spec.outDim} classes.`
                  : 'Treated as regression (predicting a number).'
              }
            />
            <div className="grid-2">
              <NumberField
                label="Validation share"
                value={dataset.valSplit}
                min={0.05}
                max={0.5}
                step={0.05}
                disabled={busy}
                onChange={(valSplit) => setDataset({ valSplit })}
              />
              <NumberField label="Shuffle seed" value={dataset.seed} min={0} max={9999} integer disabled={busy} onChange={(seed) => setDataset({ seed })} />
            </div>
            <button className="btn small" disabled={busy} onClick={() => void loadCsvFromDisk()}>
              Choose another file
            </button>
          </div>
        )}
        {dataset.kind === 'csv' && !csv && (
          <div className="stack">
            <p className="muted">Pick a CSV with a header row. Number columns become features, short text columns are one-hot encoded.</p>
            <button className="btn" onClick={() => void loadCsvFromDisk()}>
              Choose a CSV file
            </button>
          </div>
        )}
      </Section>

      <Section title="What the model sees">
        <dl className="kv">
          <dt>Input shape</dt>
          <dd className="mono">{formatShape(spec.inputShape)}</dd>
          <dt>Target</dt>
          <dd>{spec.task === 'classification' ? `${spec.outDim} classes` : `${spec.outDim} number${spec.outDim === 1 ? '' : 's'}`}</dd>
          {data && (
            <>
              <dt>Training samples</dt>
              <dd>{data.nTrain.toLocaleString('en-US')}</dd>
              <dt>Validation samples</dt>
              <dd>{data.nVal.toLocaleString('en-US')}</dd>
            </>
          )}
        </dl>
        {data?.notes.map((n) => (
          <p key={n} className="muted small" style={{ marginTop: 6 }}>
            {n}
          </p>
        ))}
      </Section>

      <Section title="Preview">
        {status.state === 'error' && (
          <div className="stack">
            <div className="callout error" role="alert">
              {status.message}
            </div>
            <button className="btn small" onClick={() => void ensureData().catch(() => {})}>
              Try again
            </button>
          </div>
        )}
        {status.state === 'loading' && (
          <div>
            <div className="progress" role="progressbar" aria-valuenow={Math.round((status.progress ?? 0) * 100)} aria-valuemin={0} aria-valuemax={100}>
              <div style={{ width: `${(status.progress ?? 0) * 100}%` }} />
            </div>
            <div className="run-line">
              <span>{status.message ?? 'Loading'}…</span>
            </div>
          </div>
        )}
        {dataset.kind === 'mnist' && !data && status.state !== 'loading' && status.state !== 'error' && (
          <div className="stack">
            <p className="muted">MNIST downloads once (10 MB) the first time you train, or you can fetch it now to have a look.</p>
            <button className="btn small" onClick={() => void ensureData().catch(() => {})}>
              Download MNIST
            </button>
          </div>
        )}
        {data && dataset.kind === 'mnist' && (
          <div className="thumbs" aria-label="A sample of training digits">
            {Array.from({ length: 24 }, (_v, i) => (
              <div className="thumb" key={i}>
                <Digit pixels={data.xTrain} offset={i * 784} />
              </div>
            ))}
          </div>
        )}
        {data && isToy && dataset.kind !== 'sine' && <Boundary data={data} />}
        {data && dataset.kind === 'sine' && <CurveFit data={data} />}
        {dataset.kind === 'csv' && csv && (
          <div className="scroll-x">
            <table className="table">
              <thead>
                <tr>
                  {csv.table.headers.map((h) => (
                    <th key={h}>{h}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {csv.table.rows.slice(0, 6).map((row, i) => (
                  <tr key={i}>
                    {row.map((v, j) => (
                      <td key={j}>{v}</td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="muted small" style={{ marginTop: 6 }}>
              First 6 of {csv.table.rows.length.toLocaleString('en-US')} rows.
            </p>
          </div>
        )}
      </Section>
    </div>
  );
}
