import { sendMessage } from '@/utils/messaging';
import { getImageUrl, readInPage } from './images';

function showToast(text: string, durationMs?: number) {
  document.querySelector('.csnipe-toast')?.remove();
  const toast = document.createElement('div');
  toast.className = 'csnipe-toast';
  toast.textContent = text;
  document.documentElement.append(toast);
  if (durationMs !== undefined) setTimeout(() => toast.remove(), durationMs);
}

async function addExample(collectionId: string, url: string) {
  showToast('Adding image to ClipSnipe…');
  try {
    let result = url.startsWith('blob:')
      ? null
      : await sendMessage('addImageExample', { collectionId, url });
    if (result === null || result.status === 'unreadable') {
      result = await sendMessage('addImageExample', { collectionId, url, dataUrl: await readInPage(url) });
    }
    if (result.status === 'unreadable') throw new Error(result.message);
    showToast('Image added to collection', 2500);
  } catch (error) {
    showToast(`Could not add image: ${(error as Error).message}`, 6000);
  }
}

let cancelCurrent: (() => void) | null = null;

/** Lets the user click an image on the page to add it to a collection. Escape cancels. */
export function startPicker(collectionId: string) {
  cancelCurrent?.();

  const background = document.createElement('div');
  background.className = 'csnipe-picker-bg';
  const highlight = document.createElement('div');
  highlight.className = 'csnipe-picker';
  background.append(highlight);
  document.documentElement.append(background);

  const elementsBelow = (event: MouseEvent) =>
    document.elementsFromPoint(event.clientX, event.clientY).filter(el => el !== background);

  const onKeyDown = (event: KeyboardEvent) => {
    if (event.key === 'Escape') stop();
  };
  const stop = () => {
    background.remove();
    document.removeEventListener('keydown', onKeyDown, true);
    cancelCurrent = null;
  };
  cancelCurrent = stop;
  document.addEventListener('keydown', onKeyDown, true);

  background.addEventListener('mousemove', event => {
    const target = elementsBelow(event).find(el => getImageUrl(el) !== null);
    highlight.hidden = target === undefined;
    if (!target) return;
    const rect = target.getBoundingClientRect();
    Object.assign(highlight.style, {
      top: `${rect.top}px`,
      left: `${rect.left}px`,
      width: `${rect.width}px`,
      height: `${rect.height}px`,
    });
  });

  background.addEventListener('click', event => {
    const url = elementsBelow(event).map(getImageUrl).find(found => found !== null);
    stop();
    if (url) void addExample(collectionId, url);
    else showToast('No image there', 2500);
  });
}
