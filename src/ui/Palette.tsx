import { useReactFlow } from '@xyflow/react';
import type { PointerEvent as ReactPointerEvent } from 'react';
import { useRef, useState } from 'react';
import { CATEGORY_LABEL, LAYERS, PALETTE } from '../core/layers';
import { NODE_WIDTH } from '../core/layout';
import type { LayerKind } from '../core/types';
import { useStore } from '../store';

interface Drag {
  kind: LayerKind;
  x: number;
  y: number;
}

/**
 * Layers you can add. Drag one onto the canvas to place it yourself, or click it to
 * append it after the selected layer (or at the end of the network).
 * Dragging uses pointer events rather than HTML drag-and-drop so it also works on touch screens.
 */
export function Palette() {
  const addLayer = useStore((s) => s.addLayer);
  const { screenToFlowPosition } = useReactFlow();
  const [drag, setDrag] = useState<Drag | null>(null);
  const start = useRef<{ x: number; y: number; kind: LayerKind; moved: boolean } | null>(null);
  const dragged = useRef(false);

  const overCanvas = (x: number, y: number): boolean => Boolean(document.elementFromPoint(x, y)?.closest('[data-canvas]'));
  const markCanvas = (on: boolean) => document.querySelector('[data-canvas]')?.classList.toggle('drop-target', on);

  const onPointerDown = (e: ReactPointerEvent<HTMLButtonElement>, kind: LayerKind) => {
    if (e.button !== 0) return;
    dragged.current = false;
    start.current = { x: e.clientX, y: e.clientY, kind, moved: false };
    e.currentTarget.setPointerCapture(e.pointerId);
  };

  const onPointerMove = (e: ReactPointerEvent<HTMLButtonElement>) => {
    const s = start.current;
    if (!s) return;
    if (!s.moved && Math.hypot(e.clientX - s.x, e.clientY - s.y) < 6) return;
    s.moved = true;
    setDrag({ kind: s.kind, x: e.clientX, y: e.clientY });
    markCanvas(overCanvas(e.clientX, e.clientY));
  };

  const finish = (e: ReactPointerEvent<HTMLButtonElement>, cancelled: boolean) => {
    const s = start.current;
    start.current = null;
    setDrag(null);
    markCanvas(false);
    if (!s || !s.moved) return;
    dragged.current = true; // the click that follows a drag must not add a second layer
    if (cancelled) return;
    if (overCanvas(e.clientX, e.clientY)) {
      const p = screenToFlowPosition({ x: e.clientX, y: e.clientY });
      addLayer(s.kind, { x: Math.round(p.x - NODE_WIDTH / 2), y: Math.round(p.y - 28) });
    }
  };

  return (
    <aside className="palette" aria-label="Layers">
      <p className="palette-hint">Drag a layer onto the canvas, or click to add it after the selected one.</p>
      {PALETTE.map((group) => (
        <div key={group.category}>
          <div className="group-title">{CATEGORY_LABEL[group.category]}</div>
          {group.kinds.map((kind) => {
            const def = LAYERS[kind];
            return (
              <button
                key={kind}
                className="palette-item"
                title={def.blurb}
                onPointerDown={(e) => onPointerDown(e, kind)}
                onPointerMove={onPointerMove}
                onPointerUp={(e) => finish(e, false)}
                onPointerCancel={(e) => finish(e, true)}
                onClick={() => {
                  if (dragged.current) dragged.current = false;
                  else addLayer(kind);
                }}
              >
                <span className={`cat-dot cat-${def.category}`} aria-hidden="true" />
                {def.label}
              </button>
            );
          })}
        </div>
      ))}
      {drag && (
        <div className="drag-ghost" style={{ left: drag.x, top: drag.y }}>
          <span className={`cat-dot cat-${LAYERS[drag.kind].category}`} aria-hidden="true" />
          {LAYERS[drag.kind].label}
        </div>
      )}
    </aside>
  );
}
