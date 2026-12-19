import * as tf from '@tensorflow/tfjs';
import { ReactFlowProvider } from '@xyflow/react';
import { useEffect } from 'react';
import { dataKey } from './data';
import * as session from './engine/session';
import type { Tab } from './store';
import { useStore } from './store';
import { Canvas } from './ui/Canvas';
import { DataTab } from './ui/DataTab';
import { InspectorTab } from './ui/InspectorTab';
import { Palette } from './ui/Palette';
import { TestTab } from './ui/TestTab';
import { TopBar } from './ui/TopBar';
import { TrainTab } from './ui/TrainTab';

const TABS: { id: Tab; label: string }[] = [
  { id: 'layer', label: 'Layer' },
  { id: 'data', label: 'Data' },
  { id: 'train', label: 'Train' },
  { id: 'test', label: 'Test' },
];

let backendStarted = false;

function SidePanel() {
  const tab = useStore((s) => s.tab);
  const setTab = useStore((s) => s.setTab);
  return (
    <aside className="side">
      <div className="tabs" role="tablist">
        {TABS.map((t) => (
          <button key={t.id} className="tab" role="tab" aria-selected={tab === t.id} onClick={() => setTab(t.id)}>
            {t.label}
          </button>
        ))}
      </div>
      {tab === 'layer' && <InspectorTab />}
      {tab === 'data' && <DataTab />}
      {tab === 'train' && <TrainTab />}
      {tab === 'test' && <TestTab />}
    </aside>
  );
}

function Toast() {
  const toast = useStore((s) => s.toast);
  const dismiss = useStore((s) => s.dismissToast);
  useEffect(() => {
    if (!toast || toast.kind === 'error') return;
    const t = setTimeout(dismiss, 6000);
    return () => clearTimeout(t);
  }, [toast, dismiss]);
  if (!toast) return null;
  return (
    <div className={`toast ${toast.kind}`} role={toast.kind === 'error' ? 'alert' : 'status'}>
      <span>{toast.text}</span>
      <button aria-label="Dismiss" onClick={dismiss}>
        ×
      </button>
    </div>
  );
}

export default function App() {
  const key = useStore((s) => dataKey(s.dataset, s.csv?.name));
  const kind = useStore((s) => s.dataset.kind);
  const hasCsv = useStore((s) => Boolean(s.csv));

  useEffect(() => {
    if (backendStarted) return;
    backendStarted = true;
    void session.startBackend();
  }, []);

  // The toy datasets and CSVs are instant, so keep them loaded for previews. MNIST waits until it's asked for.
  useEffect(() => {
    if (kind === 'mnist' || (kind === 'csv' && !hasCsv)) return;
    session.ensureData().catch(() => {});
  }, [key, kind, hasCsv]);

  return (
    <ReactFlowProvider>
      <div className="app">
        <TopBar />
        <div className="workspace">
          <Palette />
          <Canvas />
          <SidePanel />
        </div>
        <Toast />
      </div>
    </ReactFlowProvider>
  );
}

if (import.meta.env.DEV) {
  // Handy for poking at the engine from the browser console.
  (window as unknown as Record<string, unknown>).webnet = { session, store: useStore, tf };
}
