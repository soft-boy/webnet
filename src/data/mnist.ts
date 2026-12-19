/**
 * MNIST handwritten digits, from the sprite sheet Google hosts for its TensorFlow.js
 * tutorials: one 784-pixel row per 28×28 image, 65,000 rows.
 */
const IMAGES_URL = 'https://storage.googleapis.com/learnjs-data/model-builder/mnist_images.png';
const LABELS_URL = 'https://storage.googleapis.com/learnjs-data/model-builder/mnist_labels_uint8';
const TOTAL = 65_000;
const PIXELS = 784;
const CLASSES = 10;
const IMAGES_BYTES = 10_689_542;

export interface MnistData {
  /** count × 784, values 0…1 */
  images: Float32Array;
  labels: Uint8Array;
  count: number;
}

let sprite: Promise<ImageBitmap> | null = null;
let labelBytes: Promise<Uint8Array> | null = null;

async function fetchWithProgress(url: string, expected: number, onProgress: (fraction: number) => void): Promise<Blob> {
  const res = await fetch(url);
  if (!res.ok || !res.body) throw new Error(`Couldn’t download MNIST (HTTP ${res.status}). Check your connection and try again.`);
  const total = Number(res.headers.get('content-length')) || expected;
  const reader = res.body.getReader();
  const chunks: BlobPart[] = [];
  let received = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.length;
    onProgress(Math.min(1, received / total));
  }
  return new Blob(chunks, { type: res.headers.get('content-type') ?? 'application/octet-stream' });
}

/** Read `count` images starting at row `start` out of the sprite. */
function readRows(bitmap: ImageBitmap, start: number, count: number, into: Float32Array, offset: number): void {
  const chunk = 2500;
  const canvas = document.createElement('canvas');
  canvas.width = PIXELS;
  canvas.height = chunk;
  const ctx = canvas.getContext('2d', { willReadFrequently: true })!;
  for (let done = 0; done < count; done += chunk) {
    const rows = Math.min(chunk, count - done);
    ctx.clearRect(0, 0, PIXELS, chunk);
    ctx.drawImage(bitmap, 0, start + done, PIXELS, rows, 0, 0, PIXELS, rows);
    const rgba = ctx.getImageData(0, 0, PIXELS, rows).data;
    const base = offset + done * PIXELS;
    for (let i = 0; i < rows * PIXELS; i++) into[base + i] = rgba[i * 4] / 255;
  }
}

/**
 * Loads `nTrain` images from the start of the set and `nVal` from the end (the part
 * the TensorFlow.js tutorials hold out for testing), so the two never overlap.
 */
export async function loadMnist(
  nTrain: number,
  nVal: number,
  onProgress: (fraction: number, label: string) => void,
): Promise<{ train: MnistData; val: MnistData }> {
  if (nTrain + nVal > TOTAL) throw new Error('MNIST has 65,000 images in total.');
  try {
    sprite ??= fetchWithProgress(IMAGES_URL, IMAGES_BYTES, (f) => onProgress(f * 0.85, 'Downloading MNIST (10 MB)')).then((blob) =>
      createImageBitmap(blob),
    );
    labelBytes ??= fetch(LABELS_URL).then(async (res) => {
      if (!res.ok) throw new Error(`Couldn’t download the MNIST labels (HTTP ${res.status}).`);
      return new Uint8Array(await res.arrayBuffer());
    });
    const [bitmap, oneHot] = await Promise.all([sprite, labelBytes]);
    onProgress(0.9, 'Decoding images');
    await new Promise((r) => setTimeout(r, 0));

    const take = (start: number, count: number): MnistData => {
      const images = new Float32Array(count * PIXELS);
      readRows(bitmap, start, count, images, 0);
      const labels = new Uint8Array(count);
      for (let i = 0; i < count; i++) {
        const row = (start + i) * CLASSES;
        for (let c = 0; c < CLASSES; c++) {
          if (oneHot[row + c]) {
            labels[i] = c;
            break;
          }
        }
      }
      return { images, labels, count };
    };
    const train = take(0, nTrain);
    const val = take(TOTAL - nVal, nVal);
    onProgress(1, 'Ready');
    return { train, val };
  } catch (err) {
    // Let a later attempt start the download again.
    sprite = null;
    labelBytes = null;
    throw err instanceof TypeError ? new Error('Couldn’t reach the MNIST download. Check your connection and try again.') : err;
  }
}
