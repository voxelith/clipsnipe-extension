import type { Reference } from './smart';

const SIZE = 512;

async function load(name: string): Promise<Float32Array[]> {
  const response = await fetch(browser.runtime.getURL(`/reference/${name}.bin` as any));
  const bytes = new Int8Array(await response.arrayBuffer());
  return Array.from({ length: bytes.length / SIZE }, (_, i) => {
    const values = bytes.subarray(i * SIZE, (i + 1) * SIZE);
    const length = Math.hypot(...values);
    return Float32Array.from(values, value => value / length);
  });
}

let words: Promise<Float32Array[]> | null = null;

export function loadReferenceWords() {
  words ??= load('words').catch(error => { words = null; throw error; });
  return words;
}

const references = new Map<string, Promise<Reference>>();

/** Only needed for training. Embeddings differ slightly between model variants. */
export function loadReference(variant: string | null): Promise<Reference> {
  const name = variant?.endsWith(':q8') ? 'images-q8' : 'images-fp32';
  let reference = references.get(name);
  if (!reference) {
    reference = Promise.all([load(name), loadReferenceWords()]).then(([images, words]) => ({ images, words }));
    reference.catch(() => references.delete(name));
    references.set(name, reference);
  }
  return reference;
}
