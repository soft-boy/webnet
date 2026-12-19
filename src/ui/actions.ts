import type { LoadedData } from '../data';
import { exportCode, exportProject, exportWeights, getData, importWeights } from '../engine/session';
import type { ProjectFile } from '../store';
import { useStore } from '../store';

function pickFile(accept: string): Promise<File | null> {
  return new Promise((resolve) => {
    const input = document.createElement('input');
    input.type = 'file';
    input.accept = accept;
    input.onchange = () => resolve(input.files?.[0] ?? null);
    input.addEventListener('cancel', () => resolve(null));
    input.click();
  });
}

const notify = (kind: 'info' | 'error' | 'success', text: string) => useStore.getState().notify(kind, text);

/** The loaded dataset, re-read whenever the load status changes. */
export function useLoadedData(): LoadedData | null {
  const state = useStore((s) => s.dataStatus.state);
  useStore((s) => s.dataStatus.key);
  return state === 'ready' ? getData() : null;
}

export async function openProject(): Promise<void> {
  const file = await pickFile('.json,application/json');
  if (!file) return;
  try {
    const parsed = JSON.parse(await file.text()) as ProjectFile;
    if (parsed?.app !== 'webnet' || !Array.isArray(parsed.nodes) || !Array.isArray(parsed.edges)) {
      throw new Error('not a WebNet project');
    }
    useStore.getState().loadProject(parsed);
    notify('success', `Opened ${file.name}.`);
  } catch {
    notify('error', `${file.name} isn’t a WebNet project file. Projects are saved as .webnet.json.`);
  }
}

export async function importWeightsFromDisk(): Promise<void> {
  const file = await pickFile('.safetensors');
  if (!file) return;
  try {
    await importWeights(file.name, await file.arrayBuffer());
  } catch (err) {
    notify('error', (err as Error).message);
  }
}

export async function loadCsvFromDisk(): Promise<void> {
  const file = await pickFile('.csv,.tsv,.txt,text/csv');
  if (!file) return;
  if (file.size > 40_000_000) {
    notify('error', 'That file is over 40 MB, which is more than a browser tab handles well. Try a smaller sample.');
    return;
  }
  try {
    useStore.getState().loadCsv(file.name, await file.text());
  } catch (err) {
    notify('error', (err as Error).message);
  }
}

export async function saveWeights(): Promise<void> {
  try {
    await exportWeights();
  } catch (err) {
    notify('error', (err as Error).message);
  }
}

export function saveCode(): void {
  try {
    exportCode();
  } catch (err) {
    notify('error', (err as Error).message);
  }
}

export function saveProject(): void {
  exportProject();
}
