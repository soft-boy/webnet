import { resetModel } from '../engine/session';
import { useStore } from '../store';
import { TEMPLATES } from '../templates';
import { importWeightsFromDisk, openProject, saveCode, saveProject, saveWeights } from './actions';
import { Menu } from './Fields';
import { TrainControls } from './TrainTab';

function Logo() {
  return (
    <svg width="22" height="22" viewBox="0 0 32 32" aria-hidden="true">
      <g stroke="var(--accent)" strokeWidth="2" fill="none" strokeLinecap="round">
        <path d="M8 8 16 16 8 24M24 8 16 16 24 24" />
      </g>
      <g fill="var(--text)">
        <circle cx="8" cy="8" r="3" />
        <circle cx="8" cy="24" r="3" />
        <circle cx="24" cy="8" r="3" />
        <circle cx="24" cy="24" r="3" />
      </g>
      <circle cx="16" cy="16" r="4" fill="var(--accent)" />
    </svg>
  );
}

function BackendChip() {
  const backend = useStore((s) => s.backend);
  const failed = useStore((s) => s.backendFailed);
  if (failed) {
    return (
      <span className="chip" title="No compute backend could start in this browser.">
        <span className="dot bad" />
        <b>No backend</b>
      </span>
    );
  }
  if (!backend) {
    return (
      <span className="chip">
        <span className="dot" />
        Starting GPU…
      </span>
    );
  }
  const gpu = backend.name === 'webgpu';
  return (
    <span className="chip" title={gpu ? 'Training runs on your GPU through WebGPU. On a Mac that means Metal.' : backend.detail}>
      <span className={`dot ${gpu ? 'good' : 'warn'}`} />
      <b>{backend.label}</b>
      {gpu && backend.detail ? backend.detail : !gpu ? 'fallback' : null}
    </span>
  );
}

export function TopBar() {
  const projectName = useStore((s) => s.projectName);
  const setProjectName = useStore((s) => s.setProjectName);
  const loadTemplate = useStore((s) => s.loadTemplate);
  const hasModel = useStore((s) => Boolean(s.model));
  const valid = useStore((s) => s.compiled.valid);
  const busy = useStore((s) => ['running', 'paused', 'preparing'].includes(s.run.status));

  return (
    <header className="topbar">
      <div className="brand">
        <Logo />
        WebNet
      </div>
      <input
        className="project-name"
        aria-label="Project name"
        value={projectName}
        onChange={(e) => setProjectName(e.target.value)}
        onBlur={(e) => !e.target.value.trim() && setProjectName('Untitled network')}
        spellCheck={false}
      />
      <Menu label="Templates">
        {(close) =>
          TEMPLATES.map((t) => (
            <button
              key={t.id}
              className="menu-item"
              role="menuitem"
              disabled={busy}
              style={{ width: 300 }}
              onClick={() => {
                close();
                if (hasModel && !window.confirm(`Load “${t.name}”? This replaces the graph and discards the trained weights. Export them first if you want to keep them.`)) return;
                resetModel();
                loadTemplate(t.id);
              }}
            >
              {t.name}
              <small>{t.blurb}</small>
            </button>
          ))
        }
      </Menu>
      <Menu label="File">
        {(close) => {
          const item = (label: string, action: () => void, disabled = false, hint?: string) => (
            <button
              className="menu-item"
              role="menuitem"
              disabled={disabled}
              onClick={() => {
                close();
                action();
              }}
            >
              {label}
              {hint && <small>{hint}</small>}
            </button>
          );
          return (
            <>
              {item('Open project…', () => void openProject(), busy)}
              {item('Save project', saveProject, false, 'The graph and settings, without weights')}
              <div className="menu-sep" />
              {item('Import weights…', () => void importWeightsFromDisk(), busy, 'A .safetensors file from here or from PyTorch')}
              {item('Export weights', () => void saveWeights(), !hasModel, hasModel ? '.safetensors, loads straight into PyTorch' : 'Train or import a model first')}
              {item('Export PyTorch code', saveCode, !valid && !hasModel, 'A ready-to-run nn.Module')}
            </>
          );
        }}
      </Menu>
      <div className="spacer" />
      <BackendChip />
      <TrainControls compact />
    </header>
  );
}
