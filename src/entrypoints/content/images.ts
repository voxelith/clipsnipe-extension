/** First image URL in a computed `background-image` value, which may also hold gradients. */
export function parseBackgroundUrl(backgroundImage: string): string | null {
  const match = /url\((?:"((?:\\.|[^"\\])*)"|'((?:\\.|[^'\\])*)'|([^)]*))\)/.exec(backgroundImage);
  const url = match && (match[1] ?? match[2] ?? match[3]);
  return url ? url.replace(/\\(.)/g, '$1') : null;
}

/** URL of the image an element shows, or null if it shows none we can check. */
export function getImageUrl(el: Element): string | null {
  const url = el instanceof HTMLImageElement
    ? el.currentSrc || el.src
    : parseBackgroundUrl(getComputedStyle(el).backgroundImage);
  return url && /^(https?|data|blob):/.test(url) ? url : null;
}

/** Reads an image from inside the page, for blob: URLs and sites that refuse outside requests. */
export async function readInPage(url: string): Promise<string> {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  const blob = await response.blob();
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result as string);
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(blob);
  });
}
