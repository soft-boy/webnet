import { useMemo, useState } from 'react';
import { LOSS_LABEL } from '../core/graph';
import { CATEGORY_LABEL, LAYERS } from '../core/layers';
import { formatCount, formatShape } from '../core/types';
import { exportFileNames } from '../engine/session';
import { generatePyTorch, signature } from '../io/torch';
import { toGraph, useStore } from '../store';
import { NumberField, Section, SelectField, ToggleField } from './Fields';

function LayerInspector({ id }: { id: string }) {
  const node = useStore((s) => s.nodes.find((n) => n.id === id));
  const compiled = useStore((s) => s.compiled);
  const spec = useStore((s) => s.spec);
  const updateParam = useStore((s) => s.updateParam);
  const removeNode = useStore((s) => s.removeNode);
  const setTab = useStore((s) => s.setTab);
  if (!node) return null;

  const def = LAYERS[node.data.kind];
  const inShapes = compiled.inShapes[id] ?? [];
  const outShape = compiled.shapes[id];
  const error = compiled.errors[id];
  const note = compiled.notes[id];
  const graphNode = { id, kind: node.data.kind, params: node.data.params };
  const isIO = node.data.kind === 'input' || node.data.kind === 'output';

  return (
    <div className="tab-body">
      <Section title={def.label} aside={CATEGORY_LABEL[def.category]}>
        <p className="muted">{def.blurb}</p>
      </Section>

      {error && (
        <Section title="Problem">
          <div className="callout error" role="alert">
            {error}
          </div>
        </Section>
      )}
      {!error && note && (
        <Section title="Note">
          <div className="callout">{note}</div>
        </Section>
      )}

      {!isIO && inShapes.length > 0 && (
        <Section title="PyTorch">
          <code className="signature">{signature(graphNode, inShapes)}</code>
        </Section>
      )}

      {def.params.length > 0 && (
        <Section title="Settings">
          <div className="grid-2">
            {def.params.map((p) => {
              const value = node.data.params[p.key];
              if (p.type === 'bool') {
                return <ToggleField key={p.key} label={p.label} checked={Boolean(value)} onChange={(v) => updateParam(id, p.key, v)} />;
              }
              if (p.type === 'select') {
                return (
                  <div key={p.key} style={{ gridColumn: '1 / -1' }}>
                    <SelectField label={p.label} value={String(value)} options={p.options ?? []} onChange={(v) => updateParam(id, p.key, v)} />
                  </div>
                );
              }
              return (
                <NumberField
                  key={p.key}
                  label={p.label}
                  value={Number(value)}
                  min={p.min}
                  max={p.max}
                  step={p.step}
                  integer={p.type === 'int'}
                  help={p.help}
                  onChange={(v) => updateParam(id, p.key, v)}
                />
              );
            })}
          </div>
        </Section>
      )}

      {node.data.kind === 'input' && (
        <Section title="Dataset">
          <div className="stack">
            <p className="muted">The input shape follows the dataset, so there is nothing to set here.</p>
            <button className="btn small" onClick={() => setTab('data')}>
              Choose a dataset
            </button>
          </div>
        </Section>
      )}

      {node.data.kind === 'output' && (
        <Section title="What the dataset needs">
          <p className="muted">
            {spec.task === 'classification'
              ? `${spec.outDim} raw scores (logits), one per class. Don’t add a softmax: ${LOSS_LABEL.cross_entropy} applies it for you.`
              : `${spec.outDim} number${spec.outDim === 1 ? '' : 's'} per sample.`}
          </p>
        </Section>
      )}

      <Section title="Shapes">
        <dl className="kv">
          {node.data.kind !== 'input' && (
            <>
              <dt>Input</dt>
              <dd className="mono">{inShapes.length ? inShapes.map(formatShape).join(', ') : '—'}</dd>
            </>
          )}
          {node.data.kind !== 'output' && (
            <>
              <dt>Output</dt>
              <dd className="mono">{formatShape(outShape)}</dd>
            </>
          )}
          {!isIO && (
            <>
              <dt>Parameters</dt>
              <dd>{(compiled.paramCounts[id] ?? 0).toLocaleString('en-US')}</dd>
            </>
          )}
        </dl>
        <p className="muted small" style={{ marginTop: 8 }}>
          Shapes are per sample, PyTorch style: channels × height × width.
        </p>
      </Section>

      {node.deletable !== false && (
        <button className="btn small danger" onClick={() => removeNode(id)}>
          Delete layer
        </button>
      )}
    </div>
  );
}

function ModelSummary() {
  const nodes = useStore((s) => s.nodes);
  const edges = useStore((s) => s.edges);
  const compiled = useStore((s) => s.compiled);
  const spec = useStore((s) => s.spec);
  const select = useStore((s) => s.select);
  const projectName = useStore((s) => s.projectName);
  const [copied, setCopied] = useState(false);
  const byId = useMemo(() => new Map(nodes.map((n) => [n.id, n])), [nodes]);

  const code = useMemo(() => {
    if (!compiled.valid) return null;
    try {
      return generatePyTorch(toGraph(nodes, edges), compiled, spec, { title: projectName, weightsFile: exportFileNames().weights });
    } catch {
      return null;
    }
    // Positions change on every drag; the code only depends on what compiled.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [compiled, spec, projectName]);

  return (
    <div className="tab-body">
      <Section title="Model summary" aside={`${formatCount(compiled.totalParams)} parameters`}>
        <table className="table">
          <thead>
            <tr>
              <th>Layer</th>
              <th>Output shape</th>
              <th className="num">Parameters</th>
            </tr>
          </thead>
          <tbody>
            {compiled.order.map((id) => {
              const n = byId.get(id);
              if (!n) return null;
              return (
                <tr key={id} className="clickable" onClick={() => select(id)} title="Select this layer">
                  <td>
                    {LAYERS[n.data.kind].label}
                    {compiled.names[id] && <span className="muted mono"> {compiled.names[id]}</span>}
                  </td>
                  <td className="mono">{compiled.errors[id] ? <span className="verdict wrong">✗ problem</span> : formatShape(compiled.shapes[id])}</td>
                  <td className="num">{compiled.paramCounts[id] ? compiled.paramCounts[id].toLocaleString('en-US') : '—'}</td>
                </tr>
              );
            })}
          </tbody>
          <tfoot>
            <tr>
              <td colSpan={2}>Total</td>
              <td className="num">{compiled.totalParams.toLocaleString('en-US')}</td>
            </tr>
          </tfoot>
        </table>
        <p className="muted small" style={{ marginTop: 8 }}>
          Select a layer on the canvas to edit it.
        </p>
      </Section>

      <Section
        title="PyTorch code"
        aside={
          code ? (
            <button
              className="btn small ghost"
              onClick={() => {
                void navigator.clipboard.writeText(code).then(() => {
                  setCopied(true);
                  setTimeout(() => setCopied(false), 1500);
                });
              }}
            >
              {copied ? 'Copied' : 'Copy'}
            </button>
          ) : undefined
        }
      >
        {code ? <pre className="code-block">{code}</pre> : <p className="muted">Fix the problem on the canvas and the equivalent PyTorch module will show up here.</p>}
      </Section>
    </div>
  );
}

export function InspectorTab() {
  const selectedId = useStore((s) => s.nodes.find((n) => n.selected)?.id);
  return selectedId ? <LayerInspector key={selectedId} id={selectedId} /> : <ModelSummary />;
}
