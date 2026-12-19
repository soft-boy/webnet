import type { RefObject } from 'react';
import { useEffect, useState, useSyncExternalStore } from 'react';

/** Width and height of an element, kept current as it resizes. */
export function useSize(ref: RefObject<HTMLElement | null>): { width: number; height: number } {
  const [size, setSize] = useState({ width: 0, height: 0 });
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const observer = new ResizeObserver(([entry]) => {
      const { width, height } = entry.contentRect;
      setSize((prev) => (Math.abs(prev.width - width) < 0.5 && Math.abs(prev.height - height) < 0.5 ? prev : { width, height }));
    });
    observer.observe(el);
    return () => observer.disconnect();
  }, [ref]);
  return size;
}

const darkQuery = typeof matchMedia !== 'undefined' ? matchMedia('(prefers-color-scheme: dark)') : null;

/** True in dark mode. Canvas drawings depend on it so they repaint when the system theme flips. */
export function useDarkMode(): boolean {
  return useSyncExternalStore(
    (notify) => {
      darkQuery?.addEventListener('change', notify);
      return () => darkQuery?.removeEventListener('change', notify);
    },
    () => darkQuery?.matches ?? false,
  );
}

let probe: HTMLSpanElement | null = null;

/**
 * Resolve a CSS custom property to a concrete [r,g,b] for canvas drawing.
 * Custom properties come back unresolved from getComputedStyle, so the value is routed through `color`.
 */
export function cssRgb(variable: string): [number, number, number] {
  if (!probe) {
    probe = document.createElement('span');
    probe.style.display = 'none';
    document.body.appendChild(probe);
  }
  probe.style.color = `var(${variable})`;
  const m = getComputedStyle(probe).color.match(/[\d.]+/g);
  return m ? [Number(m[0]), Number(m[1]), Number(m[2])] : [128, 128, 128];
}

export const SERIES_VARS = ['--series-1', '--series-2', '--series-3'] as const;
