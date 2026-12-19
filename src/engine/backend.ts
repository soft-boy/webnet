import * as tf from '@tensorflow/tfjs';
import '@tensorflow/tfjs-backend-webgpu';

export interface BackendInfo {
  name: string;
  /** Short name for the chip in the top bar. */
  label: string;
  /** Which GPU and graphics API sit underneath, when the browser says. */
  detail: string;
  accelerated: boolean;
}

function titleCase(s: string): string {
  return s.replace(/[-_]+/g, ' ').replace(/\b\w/g, (c) => c.toUpperCase());
}

async function describeAdapter(): Promise<string> {
  try {
    const gpu = (navigator as unknown as { gpu?: { requestAdapter: (o?: object) => Promise<any> } }).gpu;
    const adapter = await gpu?.requestAdapter({ powerPreference: 'high-performance' });
    const info = adapter?.info ?? (await adapter?.requestAdapterInfo?.());
    if (!info) return '';
    const parts = [info.vendor, info.architecture].filter(Boolean).map((p: string) => titleCase(p));
    return parts.join(' · ') || info.description || '';
  } catch {
    return '';
  }
}

/** Pick the fastest backend the browser offers: WebGPU, then WebGL, then plain JavaScript. */
export async function initBackend(): Promise<BackendInfo> {
  for (const name of ['webgpu', 'webgl', 'cpu']) {
    try {
      if (name === 'webgpu' && !('gpu' in navigator)) continue;
      if (await tf.setBackend(name)) {
        await tf.ready();
        break;
      }
    } catch {
      // try the next one
    }
  }
  const name = tf.getBackend();
  if (name === 'webgpu') {
    return { name, label: 'WebGPU', detail: await describeAdapter(), accelerated: true };
  }
  if (name === 'webgl') {
    return { name, label: 'WebGL', detail: 'WebGPU isn’t available in this browser, so training uses WebGL instead.', accelerated: true };
  }
  return { name, label: 'CPU', detail: 'No GPU access in this browser. Training will be slow.', accelerated: false };
}
