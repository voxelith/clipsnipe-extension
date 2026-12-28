import { sendMessage } from '@/utils/messaging';
import { getImageUrl, readInPage } from './images';

const LABEL_ATTRIBUTE = 'data-csnipe-label';

export interface PickOptions {
  collectionId: string;
  /** Start by picking images to show, rather than ones to hide. */
  allow: boolean;
}

interface Label {
  id: string;
  allow: boolean;
}

async function addExample(collectionId: string, allow: boolean, url: string): Promise<string> {
  let result = url.startsWith('blob:')
    ? null
    : await sendMessage('addImageExample', { collectionId, allow, url });
  if (result === null || result.status === 'unreadable') {
    result = await sendMessage('addImageExample', { collectionId, allow, url, dataUrl: await readInPage(url) });
  }
  if (result.status === 'unreadable') throw new Error(result.message);
  return result.id;
}

/** In a shadow root, so that the page's styles cannot reach it. */
function createToolbar(handlers: { onMode: (allow: boolean) => void, onDone: () => void }) {
  const host = document.createElement('div');
  host.className = 'csnipe-toolbar';
  const root = host.attachShadow({ mode: 'open' });
  const style = document.createElement('style');
  style.textContent = `
    :host { all: initial !important; position: fixed !important; z-index: 2147483647 !important;
      bottom: 16px !important; left: 50% !important; transform: translateX(-50%) !important; }
    div { display: flex; align-items: center; gap: 8px; padding: 8px 12px; border-radius: 8px;
      background: #1c1917; color: #d6d3d1; font: 14px/1.4 system-ui, sans-serif;
      box-shadow: 0 4px 16px rgb(0 0 0 / 40%); }
    button { padding: 6px 12px; border: 2px solid #57534e; border-radius: 6px; background: none;
      color: inherit; font: inherit; cursor: pointer; }
    button[aria-pressed="true"] { color: #1c1917; font-weight: 600; }
    #hide[aria-pressed="true"] { background: #f87171; border-color: #f87171; }
    #allow[aria-pressed="true"] { background: #34d399; border-color: #34d399; }
    span { min-width: 180px; max-width: 320px; }`;

  const button = (id: string, text: string, onClick: () => void) => {
    const el = document.createElement('button');
    el.id = id;
    el.textContent = text;
    el.addEventListener('click', onClick);
    return el;
  };
  const hide = button('hide', 'Hide', () => handlers.onMode(false));
  const allow = button('allow', 'Allow', () => handlers.onMode(true));
  const message = document.createElement('span');
  message.setAttribute('role', 'status');
  const bar = document.createElement('div');
  bar.append(hide, allow, message, button('done', 'Done', handlers.onDone));
  root.append(style, bar);

  return {
    host,
    setMode: (isAllow: boolean) => {
      hide.setAttribute('aria-pressed', String(!isAllow));
      allow.setAttribute('aria-pressed', String(isAllow));
    },
    setMessage: (text: string) => { message.textContent = text; },
  };
}

let stopCurrent: (() => void) | null = null;

/**
 * Lets the user label images on the page by clicking them, until they press
 * Done or Escape. Clicking a labelled image again removes its label.
 */
export function startPicker({ collectionId, allow: startWithAllow }: PickOptions) {
  stopCurrent?.();

  let allow = startWithAllow;
  /** Labels from this session, by image URL. */
  const labels = new Map<string, Label>();
  const busy = new Set<string>();

  const overlay = document.createElement('div');
  overlay.className = 'csnipe-picker-bg';
  const highlight = document.createElement('div');
  highlight.hidden = true;
  overlay.append(highlight);

  const setMode = (value: boolean) => {
    allow = value;
    highlight.className = `csnipe-picker ${allow ? 'csnipe-picker-allow' : 'csnipe-picker-hide'}`;
    toolbar.setMode(allow);
  };

  const stop = () => {
    overlay.remove();
    toolbar.host.remove();
    document.removeEventListener('keydown', onKeyDown, true);
    document.querySelectorAll(`[${LABEL_ATTRIBUTE}]`).forEach(el => el.removeAttribute(LABEL_ATTRIBUTE));
    stopCurrent = null;
  };

  const onKeyDown = (event: KeyboardEvent) => {
    if (event.key !== 'Escape') return;
    event.stopPropagation();
    stop();
  };

  const toolbar = createToolbar({ onMode: setMode, onDone: stop });

  const findImage = (event: MouseEvent) => {
    for (const el of document.elementsFromPoint(event.clientX, event.clientY)) {
      if (el === overlay || el === toolbar.host) continue;
      const url = getImageUrl(el);
      if (url !== null) return { el, url };
    }
    return null;
  };

  const showCounts = () => {
    const allowed = [...labels.values()].filter(label => label.allow).length;
    toolbar.setMessage(labels.size === 0
      ? 'Click images to label them'
      : `${labels.size - allowed} to hide, ${allowed} to allow`);
  };

  const toggleLabel = async (el: Element, url: string) => {
    if (busy.has(url)) return;
    busy.add(url);
    const chosen = allow;
    toolbar.setMessage('Working…');
    try {
      const label = labels.get(url);
      if (label?.allow === chosen) {
        await sendMessage('deleteExample', label.id);
        labels.delete(url);
        el.removeAttribute(LABEL_ATTRIBUTE);
      } else {
        labels.set(url, { id: await addExample(collectionId, chosen, url), allow: chosen });
        // The session may have ended in the meantime.
        if (overlay.isConnected) el.setAttribute(LABEL_ATTRIBUTE, chosen ? 'allow' : 'hide');
      }
      showCounts();
    } catch (error) {
      toolbar.setMessage(`Could not label image: ${(error as Error).message}`);
    } finally {
      busy.delete(url);
    }
  };

  overlay.addEventListener('mousemove', event => {
    const image = findImage(event);
    highlight.hidden = image === null;
    if (!image) return;
    const rect = image.el.getBoundingClientRect();
    Object.assign(highlight.style, {
      top: `${rect.top}px`,
      left: `${rect.left}px`,
      width: `${rect.width}px`,
      height: `${rect.height}px`,
    });
  });
  overlay.addEventListener('click', event => {
    const image = findImage(event);
    if (image) void toggleLabel(image.el, image.url);
    else toolbar.setMessage('No image there');
  });

  document.addEventListener('keydown', onKeyDown, true);
  document.documentElement.append(overlay, toolbar.host);
  stopCurrent = stop;
  setMode(allow);
  showCounts();
}
