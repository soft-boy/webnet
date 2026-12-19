import { useEffect, useMemo, useState } from 'react';
import { pauseTraining, resetModel, resumeTraining, stopTraining, train, trainIntent } from '../engine/session';
import type { OptimizerKind, ScheduleKind } from '../engine/trainer';
import { useStore } from '../store';
import { useLoadedData } from './actions';
import { Boundary } from './charts/Boundary';
import { CurveFit } from './charts/CurveFit';
import type { Series } from './charts/LineChart';
import { LineChart } from './charts/LineChart';
import { NumberField, Section, SelectField } from './Fields';

const pct = (v: number) => `${(v * 100).toFixed(v >= 0.9995 || v === 0 ? 0 : 1)}%`;
const fixed = (v: number) => {
  const a = Math.abs(v);
  if (a === 0) return '0';
  if (a >= 100) return v.toFixed(0);
  if (a >= 10) return v.toFixed(1);
  if (a >= 1) return v.toFixed(2);
  if (a >= 0.01) return v.toFixed(3);
  return v.toExponential(1).replace('e-', 'e−');
};
const lossFmt = (v: number) => (Number.isFinite(v) ? fixed(v) : '—');

export function TrainControls({ compact }: { compact?: boolean }) {
  const status = useStore((s) => s.run.status);
  const valid = useStore((s) => s.compiled.valid);
  const backendReady = useStore((s) => Boolean(s.backend));
  // Re-read the intent whenever the graph or the model changes.
  useStore((s) => s.compiled);
  useStore((s) => s.model?.version);
  const intent = trainIntent();
  const active = status === 'running' || status === 'paused' || status === 'preparing';

  if (active) {
    return (
      <div className="row">
        {status === 'paused' ? (
          <button className="btn primary" onClick={resumeTraining}>
            Resume
          </button>
        ) : (
          <button className="btn" onClick={pauseTraining} disabled={status === 'preparing'}>
            Pause
          </button>
        )}
        <button className="btn" onClick={stopTraining} disabled={status === 'preparing'}>
          Stop
        </button>
      </div>
    );
  }
  const label = intent === 'continue' ? 'Keep training' : intent === 'rebuild' ? 'Train new model' : 'Train';
  return (
    <div className="row">
      <button
        className="btn primary"
        onClick={() => void train()}
        disabled={!backendReady}
        title={valid ? undefined : 'Fix the problem shown on the canvas first'}
      >
        <svg width="10" height="11" viewBox="0 0 10 11" aria-hidden="true">
          <path d="M1 1.2v8.6a.6.6 0 0 0 .9.5l7.2-4.3a.6.6 0 0 0 0-1L1.9.7a.6.6 0 0 0-.9.5Z" fill="currentColor" />
        </svg>
        {label}
      </button>
      {!compact && intent !== 'fresh' && (
        <button className="btn ghost" onClick={resetModel} title="Throw away the trained weights">
          Reset weights
        </button>
      )}
    </div>
  );
}

function RunStatus() {
  const run = useStore((s) => s.run);
  const dataStatus = useStore((s) => s.dataStatus);

  if (run.status === 'idle') {
    return <p className="muted small">Set the hyperparameters below, then press Train. Everything runs on this computer’s GPU, in this tab.</p>;
  }
  if (run.status === 'preparing') {
    const p = dataStatus.state === 'loading' ? (dataStatus.progress ?? 0) : 1;
    return (
      <div>
        <div className="progress" role="progressbar" aria-valuenow={Math.round(p * 100)} aria-valuemin={0} aria-valuemax={100}>
          <div style={{ width: `${p * 100}%` }} />
        </div>
        <div className="run-line">
          <span>{dataStatus.state === 'loading' ? (dataStatus.message ?? 'Loading data') : 'Building the model'}…</span>
        </div>
      </div>
    );
  }
  if (run.status === 'error') {
    return (
      <div className="callout error" role="alert">
        Training stopped: {run.message}
      </div>
    );
  }

  const start = run.startEpoch ?? 0;
  const span = Math.max(1, run.targetEpochs - start);
  const within = run.batches ? run.batch / run.batches : 0;
  const active = run.status === 'running' || run.status === 'paused';
  const done = active ? Math.min(1, (run.epoch - start + within) / span) : 1;
  const headline =
    run.status === 'finished'
      ? `Finished ${run.epoch} epoch${run.epoch === 1 ? '' : 's'}`
      : run.status === 'stopped'
        ? `Stopped after ${run.epoch} epoch${run.epoch === 1 ? '' : 's'}`
        : `${run.status === 'paused' ? 'Paused at epoch' : 'Epoch'} ${Math.min(run.epoch + 1, run.targetEpochs)} of ${run.targetEpochs}`;
  return (
    <div>
      <div className="progress" role="progressbar" aria-valuenow={Math.round(done * 100)} aria-valuemin={0} aria-valuemax={100}>
        <div style={{ width: `${done * 100}%` }} />
      </div>
      <div className="run-line">
        <span>{headline}</span>
        {active && run.batches > 0 && (
          <span>
            batch {run.batch}/{run.batches}
            {run.samplesPerSec ? ` · ${Math.round(run.samplesPerSec).toLocaleString('en-US')} samples/s` : ''}
          </span>
        )}
      </div>
    </div>
  );
}

function Tile({ label, value, sub }: { label: string; value: string; sub?: string }) {
  return (
    <div className="tile">
      <div className="label">{label}</div>
      <div className="value">{value}</div>
      {sub && <div className="sub">{sub}</div>}
    </div>
  );
}

function Hyperparameters() {
  const hyper = useStore((s) => s.hyper);
  const setHyper = useStore((s) => s.setHyper);
  const busy = useStore((s) => ['running', 'paused', 'preparing'].includes(s.run.status));
  const [open, setOpen] = useState(() => !useStore.getState().model);
  useEffect(() => {
    if (busy) setOpen(false);
  }, [busy]);
  const summary = `${hyper.epochs} epochs · batch ${hyper.batchSize} · ${hyper.optimizer === 'adam' ? (hyper.weightDecay > 0 ? 'AdamW' : 'Adam') : hyper.optimizer === 'sgd' ? 'SGD' : 'RMSprop'} · lr ${hyper.learningRate}`;
  return (
    <details className="disclosure section" open={open} onToggle={(e) => setOpen((e.target as HTMLDetailsElement).open)}>
      <summary>
        <span className="summary-title">Hyperparameters</span>
        <span className="aside">{busy ? 'locked while training' : open ? '' : summary}</span>
      </summary>
      <div className="grid-2" style={{ marginTop: 8 }}>
        <NumberField label="Epochs" value={hyper.epochs} min={1} max={10000} integer disabled={busy} onChange={(epochs) => setHyper({ epochs })} />
        <NumberField label="Batch size" value={hyper.batchSize} min={1} max={4096} integer disabled={busy} onChange={(batchSize) => setHyper({ batchSize })} />
        <SelectField<OptimizerKind>
          label="Optimizer"
          value={hyper.optimizer}
          disabled={busy}
          options={[
            { value: 'adam', label: hyper.weightDecay > 0 ? 'AdamW' : 'Adam' },
            { value: 'sgd', label: 'SGD' },
            { value: 'rmsprop', label: 'RMSprop' },
          ]}
          onChange={(optimizer) => setHyper({ optimizer })}
        />
        <NumberField
          label="Learning rate"
          value={hyper.learningRate}
          min={0.000001}
          max={10}
          step={0.001}
          disabled={busy}
          onChange={(learningRate) => setHyper({ learningRate })}
        />
        <SelectField<ScheduleKind>
          label="LR schedule"
          value={hyper.schedule}
          disabled={busy}
          options={[
            { value: 'constant', label: 'Constant' },
            { value: 'cosine', label: 'Cosine decay' },
          ]}
          onChange={(schedule) => setHyper({ schedule })}
        />
        <NumberField
          label="Weight decay"
          value={hyper.weightDecay}
          min={0}
          max={1}
          step={0.001}
          disabled={busy}
          onChange={(weightDecay) => setHyper({ weightDecay })}
        />
        {hyper.optimizer !== 'adam' && (
          <NumberField label="Momentum" value={hyper.momentum} min={0} max={0.999} step={0.05} disabled={busy} onChange={(momentum) => setHyper({ momentum })} />
        )}
        <NumberField
          label="Seed"
          value={hyper.seed}
          min={0}
          max={99999}
          integer
          disabled={busy}
          onChange={(seed) => setHyper({ seed })}
          help="Same seed, same starting weights and shuffles."
        />
      </div>
    </details>
  );
}

export function TrainTab() {
  const curve = useStore((s) => s.curve);
  const epochs = useStore((s) => s.epochs);
  const task = useStore((s) => s.spec.task);
  const datasetKind = useStore((s) => s.dataset.kind);
  const hasModel = useStore((s) => Boolean(s.model));
  const data = useLoadedData();
  const isClass = task === 'classification';
  const metricName = isClass ? 'Accuracy' : 'Mean abs. error';
  const metricFmt = isClass ? pct : lossFmt;

  const { lossSeries, metricSeries } = useMemo(() => {
    const train = 'var(--series-1)';
    const val = 'var(--series-2)';
    const lossSeries: Series[] = [
      { name: 'Training', color: train, points: curve.map((p) => ({ x: p.x, y: p.loss })) },
      { name: 'Validation', color: val, points: epochs.map((e) => ({ x: e.epoch, y: e.valLoss })) },
    ];
    const metricSeries: Series[] = [
      { name: 'Training', color: train, points: curve.map((p) => ({ x: p.x, y: p.metric })) },
      { name: 'Validation', color: val, points: epochs.map((e) => ({ x: e.epoch, y: e.valMetric })) },
    ];
    return { lossSeries, metricSeries };
  }, [curve, epochs]);

  const last = epochs[epochs.length - 1];
  const liveView =
    data && datasetKind === 'sine' ? (
      <Section title="Live view">
        <CurveFit data={data} />
      </Section>
    ) : data && data.spec.inputShape.length === 1 && data.spec.inputShape[0] === 2 && datasetKind !== 'csv' ? (
      <Section title="Live view">
        <Boundary data={data} />
      </Section>
    ) : null;
  const best = epochs.reduce<typeof last | undefined>((b, e) => (!b || (isClass ? e.valMetric > b.valMetric : e.valMetric < b.valMetric) ? e : b), undefined);

  return (
    <div className="tab-body">
      <Section title="Run">
        <div className="stack">
          <TrainControls />
          <RunStatus />
        </div>
      </Section>

      <Hyperparameters />

      {(hasModel || epochs.length > 0) && (
        <>
          <Section title="Results" aside={last ? `after epoch ${last.epoch}` : 'first epoch in progress'}>
            <div className="tiles">
              <Tile label="Training loss" value={last ? lossFmt(last.trainLoss) : '—'} />
              <Tile label="Validation loss" value={last ? lossFmt(last.valLoss) : '—'} />
              <Tile label={`Training ${metricName.toLowerCase()}`} value={last ? metricFmt(last.trainMetric) : '—'} />
              <Tile
                label={`Validation ${metricName.toLowerCase()}`}
                value={last ? metricFmt(last.valMetric) : '—'}
                sub={best && last && best.epoch !== last.epoch ? `best ${metricFmt(best.valMetric)} at epoch ${best.epoch}` : undefined}
              />
            </div>
          </Section>
          {liveView}

          <Section title="Curves">
            <div className="stack">
              <LineChart title="Loss" series={lossSeries} format={lossFmt} emptyText="The curve appears after the first batches" />
              <LineChart
                title={metricName}
                series={metricSeries}
                format={metricFmt}
                yDomain={isClass ? [0, 1] : undefined}
                emptyText="The curve appears after the first batches"
              />
              {epochs.length > 0 && (
                <details className="disclosure">
                  <summary>Show the numbers as a table</summary>
                  <div className="scroll-y">
                    <table className="table">
                      <thead>
                        <tr>
                          <th>Epoch</th>
                          <th className="num">Train loss</th>
                          <th className="num">Val loss</th>
                          <th className="num">Train {isClass ? 'acc.' : 'MAE'}</th>
                          <th className="num">Val {isClass ? 'acc.' : 'MAE'}</th>
                          <th className="num">Time</th>
                        </tr>
                      </thead>
                      <tbody>
                        {epochs.map((e) => (
                          <tr key={e.epoch}>
                            <td>{e.epoch}</td>
                            <td className="num">{lossFmt(e.trainLoss)}</td>
                            <td className="num">{lossFmt(e.valLoss)}</td>
                            <td className="num">{metricFmt(e.trainMetric)}</td>
                            <td className="num">{metricFmt(e.valMetric)}</td>
                            <td className="num">{e.seconds.toFixed(e.seconds < 10 ? 2 : 1)}s</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </details>
              )}
            </div>
          </Section>
        </>
      )}

      {!hasModel && epochs.length === 0 && liveView}
    </div>
  );
}
