import type { EdgeProps, NodeProps } from '@xyflow/react';
import { Background, BackgroundVariant, BaseEdge, ControlButton, Controls, Handle, Panel, Position, ReactFlow, getBezierPath, useReactFlow } from '@xyflow/react';
import { memo, useEffect } from 'react';
import { LOSS_LABEL, firstProblem } from '../core/graph';
import { LAYERS } from '../core/layers';
import { NODE_WIDTH, ROW_HEIGHT } from '../core/layout';
import { formatCount, formatShape } from '../core/types';
import { DATASETS } from '../data';
import type { FlowNode } from '../store';
import { toGraph, useStore } from '../store';

const LayerNode = memo(function LayerNode({ id, data, selected }: NodeProps<FlowNode>) {
  const def = LAYERS[data.kind];
  const shape = useStore((s) => s.compiled.shapes[id]);
  const inShapes = useStore((s) => s.compiled.inShapes[id]);
  const error = useStore((s) => s.compiled.errors[id]);
  const note = useStore((s) => s.compiled.notes[id]);
  const count = useStore((s) => s.compiled.paramCounts[id]);
  const loss = useStore((s) => s.compiled.loss);
  const datasetKind = useStore((s) => s.dataset.kind);
  const csvName = useStore((s) => s.csv?.name);

  let summary = def.summary(data.params, inShapes ?? []);
  if (data.kind === 'input') summary = datasetKind === 'csv' ? (csvName ?? 'CSV') : (DATASETS.find((d) => d.kind === datasetKind)?.label ?? '');
  if (data.kind === 'output') summary = LOSS_LABEL[loss];

  const idle = !error && !shape && data.kind !== 'input';
  const classes = ['layer-node', selected && 'selected', error && 'has-error', (idle || note) && 'idle'].filter(Boolean).join(' ');
  const stripe = `var(--${def.category === 'layer' ? 'series-1' : def.category === 'norm' ? 'series-4' : def.category === 'act' ? 'series-5' : def.category === 'merge' ? 'series-7' : 'text-2'})`;

  return (
    <div className={classes} style={{ ['--stripe' as string]: stripe }} title={error ?? note ?? def.blurb}>
      {def.arity !== 0 && <Handle type="target" position={Position.Top} />}
      <div className="node-title">
        <strong>{def.label}</strong>
        {summary && <span>{summary}</span>}
      </div>
      {error ? (
        <div className="node-error" role="alert">
          {error}
        </div>
      ) : (
        <div className="node-meta">
          <span className="shape">{shape ? formatShape(shape) : 'not connected'}</span>
          {count ? <span>{formatCount(count)} params</span> : null}
        </div>
      )}
      {def.hasOutput && <Handle type="source" position={Position.Bottom} />}
    </div>
  );
});

/**
 * Edges are plain curves, except skip connections: an edge that drops straight down past
 * other rows is routed around the side so it doesn't hide behind the layers it skips.
 */
function FlowEdgeView({ id, sourceX, sourceY, targetX, targetY, sourcePosition, targetPosition, style, markerEnd }: EdgeProps) {
  const dy = targetY - sourceY;
  const dx = targetX - sourceX;
  let path: string;
  if (dy > ROW_HEIGHT * 1.4 && Math.abs(dx) < 60) {
    const r = 10;
    const lane = Math.min(sourceX, targetX) - (NODE_WIDTH / 2 + 26);
    const y1 = sourceY + 16;
    const y2 = targetY - 16;
    path = [
      `M ${sourceX},${sourceY}`,
      `L ${sourceX},${y1 - r} Q ${sourceX},${y1} ${sourceX - r},${y1}`,
      `L ${lane + r},${y1} Q ${lane},${y1} ${lane},${y1 + r}`,
      `L ${lane},${y2 - r} Q ${lane},${y2} ${lane + r},${y2}`,
      `L ${targetX - r},${y2} Q ${targetX},${y2} ${targetX},${y2 + r}`,
      `L ${targetX},${targetY}`,
    ].join(' ');
  } else {
    [path] = getBezierPath({ sourceX, sourceY, sourcePosition, targetX, targetY, targetPosition });
  }
  return <BaseEdge id={id} path={path} style={style} markerEnd={markerEnd} />;
}

const nodeTypes = { layer: LayerNode };
const edgeTypes = { flow: FlowEdgeView };
const defaultEdgeOptions = { type: 'flow' };
// Extra room at the top keeps the first layer clear of the status banner.
const fitOptions = { padding: { top: '72px', bottom: '28px', x: '48px' }, maxZoom: 1 } as const;

export function Canvas() {
  const nodes = useStore((s) => s.nodes);
  const edges = useStore((s) => s.edges);
  const onNodesChange = useStore((s) => s.onNodesChange);
  const onEdgesChange = useStore((s) => s.onEdgesChange);
  const connect = useStore((s) => s.connect);
  const canConnect = useStore((s) => s.canConnect);
  const removeElements = useStore((s) => s.removeElements);
  const setTab = useStore((s) => s.setTab);
  const tidy = useStore((s) => s.tidy);
  const compiled = useStore((s) => s.compiled);
  const fitNonce = useStore((s) => s.fitNonce);
  const training = useStore((s) => s.run.status === 'running');
  const { fitView } = useReactFlow();

  useEffect(() => {
    if (fitNonce === 0) return;
    const t = setTimeout(() => void fitView({ ...fitOptions, duration: 250 }), 60);
    return () => clearTimeout(t);
  }, [fitNonce, fitView]);

  const problem = compiled.valid ? undefined : firstProblem(toGraph(nodes, edges), compiled);

  return (
    <div className={`canvas${training ? ' training' : ''}`} data-canvas>
      <ReactFlow<FlowNode>
        nodes={nodes}
        edges={edges}
        nodeTypes={nodeTypes}
        edgeTypes={edgeTypes}
        defaultEdgeOptions={defaultEdgeOptions}
        onNodesChange={onNodesChange}
        onEdgesChange={onEdgesChange}
        onConnect={connect}
        isValidConnection={canConnect}
        onBeforeDelete={async ({ nodes: doomed, edges: touched }) => {
          // Handled here so that deleting a layer mid-chain reconnects its neighbours.
          removeElements(
            doomed.map((n) => n.id),
            touched.filter((e) => e.selected).map((e) => e.id),
          );
          return false;
        }}
        onNodeClick={() => setTab('layer')}
        deleteKeyCode={['Backspace', 'Delete']}
        fitView
        fitViewOptions={fitOptions}
        minZoom={0.15}
        maxZoom={1.75}
      >
        <Background variant={BackgroundVariant.Dots} gap={20} size={1.4} />
        <Controls showInteractive={false}>
          <ControlButton onClick={tidy} title="Tidy up the layout" aria-label="Tidy up the layout">
            <svg viewBox="0 0 16 16" aria-hidden="true">
              <path d="M5 1.5h6v3H5zM5 6.5h6v3H5zM5 11.5h6v3H5z" fill="none" stroke="currentColor" strokeWidth="1.3" strokeLinejoin="round" />
            </svg>
          </ControlButton>
        </Controls>
        <Panel position="top-left">
          {problem ? (
            <div className="canvas-banner" role="status">
              <span className="status-icon" aria-hidden="true">
                !
              </span>
              <span>{problem}</span>
            </div>
          ) : (
            <div className="canvas-banner ok" role="status">
              <span className="status-icon good" aria-hidden="true">
                ✓
              </span>
              <span>
                Ready to train · {formatCount(compiled.totalParams)} parameters · {LOSS_LABEL[compiled.loss]}
              </span>
            </div>
          )}
        </Panel>
      </ReactFlow>
    </div>
  );
}
