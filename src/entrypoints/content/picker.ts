import { sendMessage } from '@/utils/messaging';
import { getImageUrl, readInPage } from './images';

const LABEL_ATTRIBUTE = 'data-csnipe-label';
/** Set on the image under the pointer, to show it even if it is hidden. */
const REVEAL_ATTRIBUTE = 'data-csnipe-reveal';

export interface PickOptions {
  collectionId: string;
  /** Start by picking images to show, rather than ones to hide. */
  allow: boolean;
}

interface Label {
  elements: Set<Element>;
  /** What the user chose, shown right away. Null for no label. */
  wanted: boolean | null;
  /** What is stored. Catches up with `wanted` in the background. */
  saved: { id: string, allow: boolean } | null;
  isSaving: boolean;
}

/** What the stylesheet hides, unless it is being revealed. */
const COVERED = ':is([data-csnipe="unknown"], [data-csnipe="blocked"]):not([data-csnipe-reveal])';
const INVERT_KEY = /mac/i.test(navigator.platform) ? '⌘' : 'Ctrl';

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
    span { min-width: 180px; max-width: 320px; }
    @media (max-width: 480px) {
      :host { left: 8px !important; right: 8px !important; transform: none !important; }
      div { flex-wrap: wrap; }
      span { order: -1; flex-basis: 100%; max-width: none; }
      button { flex: 1; min-height: 44px; }
    }`;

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
 * Done or Escape. Clicking a labelled image again removes its label. Holding
 * Ctrl, or Command on a Mac, swaps hiding and allowing.
 *
 * Hidden images show while the pointer is on them. Touch screens have no such
 * thing, so there the first tap shows a hidden image and the next one labels it.
 */
export function startPicker({ collectionId, allow: startWithAllow }: PickOptions) {
  stopCurrent?.();

  let allow = startWithAllow;
  let isInverted = false;
  let isTouch = matchMedia('(hover: none)').matches;
  /** Labels from this session, by image URL. */
  const labels = new Map<string, Label>();

  const overlay = document.createElement('div');
  overlay.className = 'csnipe-picker-bg';
  const highlight = document.createElement('div');
  highlight.hidden = true;
  overlay.append(highlight);

  /** What a click does now: allow, or hide. */
  const getChoice = () => allow !== isInverted;

  const showMode = () => {
    highlight.className = `csnipe-picker ${getChoice() ? 'csnipe-picker-allow' : 'csnipe-picker-hide'}`;
    toolbar.setMode(getChoice());
  };

  const showCounts = () => {
    const all = [...labels.values()];
    const allowed = all.filter(label => label.wanted === true).length;
    const hidden = all.filter(label => label.wanted === false).length;
    const isSaving = all.some(label => label.isSaving);
    toolbar.setMessage(allowed + hidden === 0 && !isSaving
      ? isTouch
        ? 'Tap images. Tap a hidden one twice: first to see it.'
        : `Click images. Hold ${INVERT_KEY} to ${allow ? 'hide' : 'allow'} instead.`
      : `${hidden} to hide, ${allowed} to allow${isSaving ? ' (saving…)' : ''}`);
  };

  const showLabel = ({ elements, wanted }: Label) => {
    // Saving may go on after the session has ended.
    if (!overlay.isConnected) return;
    for (const el of elements) {
      if (wanted === null) el.removeAttribute(LABEL_ATTRIBUTE);
      else el.setAttribute(LABEL_ATTRIBUTE, wanted ? 'allow' : 'hide');
    }
  };

  const save = async (url: string, label: Label) => {
    if (label.isSaving) return;
    label.isSaving = true;
    showCounts();
    let problem: string | null = null;
    try {
      // The user may change their mind while an earlier choice is being saved.
      while (label.wanted !== (label.saved?.allow ?? null)) {
        const { wanted, saved } = label;
        if (wanted !== null) {
          label.saved = { id: await addExample(collectionId, wanted, url), allow: wanted };
        } else if (saved) {
          await sendMessage('deleteExample', saved.id);
          label.saved = null;
        }
      }
    } catch (error) {
      problem = `Could not label image: ${(error as Error).message}`;
      label.wanted = label.saved?.allow ?? null;
      showLabel(label);
    }
    label.isSaving = false;
    if (problem) toolbar.setMessage(problem);
    else showCounts();
  };

  const toggleLabel = (el: Element, url: string, choice: boolean) => {
    const label = labels.get(url) ?? { elements: new Set(), wanted: null, saved: null, isSaving: false };
    labels.set(url, label);
    label.elements.add(el);
    label.wanted = label.wanted === choice ? null : choice;
    showLabel(label);
    showCounts();
    void save(url, label);
  };

  const setInverted = (value: boolean) => {
    if (value === isInverted) return;
    isInverted = value;
    showMode();
  };

  const onKey = (event: KeyboardEvent) => {
    if (event.key === 'Escape' && event.type === 'keydown') {
      event.stopPropagation();
      stop();
      return;
    }
    setInverted(event.ctrlKey || event.metaKey);
  };
  /** The page moved, so the frame around the image is in the wrong place. */
  const onScroll = () => { highlight.hidden = true; };
  // The key may be released while another window has focus.
  const onBlur = () => setInverted(false);

  let revealed: Element | null = null;
  const reveal = (el: Element | null) => {
    if (el === revealed) return;
    revealed?.removeAttribute(REVEAL_ATTRIBUTE);
    el?.setAttribute(REVEAL_ATTRIBUTE, '');
    revealed = el;
  };

  const stop = () => {
    reveal(null);
    overlay.remove();
    toolbar.host.remove();
    document.removeEventListener('keydown', onKey, true);
    document.removeEventListener('keyup', onKey, true);
    window.removeEventListener('blur', onBlur);
    window.removeEventListener('scroll', onScroll, true);
    document.querySelectorAll(`[${LABEL_ATTRIBUTE}]`).forEach(el => el.removeAttribute(LABEL_ATTRIBUTE));
    stopCurrent = null;
  };

  const toolbar = createToolbar({
    onMode: value => {
      allow = value;
      showMode();
      showCounts();
    },
    onDone: stop,
  });

  const findImage = (event: MouseEvent) => {
    for (const el of document.elementsFromPoint(event.clientX, event.clientY)) {
      if (el === overlay || el === toolbar.host) continue;
      const url = getImageUrl(el);
      if (url !== null) return { el, url };
    }
    return null;
  };

  const pointAt = (el: Element | null) => {
    reveal(el);
    highlight.hidden = el === null;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    Object.assign(highlight.style, {
      top: `${rect.top}px`,
      left: `${rect.left}px`,
      width: `${rect.width}px`,
      height: `${rect.height}px`,
    });
  };

  overlay.addEventListener('pointerdown', event => { isTouch = event.pointerType === 'touch'; });
  overlay.addEventListener('mousemove', event => {
    // A tap also sends this, just before the click.
    if (isTouch) return;
    setInverted(event.ctrlKey || event.metaKey);
    pointAt(findImage(event)?.el ?? null);
  });
  overlay.addEventListener('mouseleave', () => { if (!isTouch) pointAt(null); });
  overlay.addEventListener('click', event => {
    const image = findImage(event);
    if (!image) {
      toolbar.setMessage('No image there');
      return;
    }
    const isCovered = image.el.matches(COVERED);
    if (isTouch) pointAt(image.el);
    if (isTouch && isCovered) toolbar.setMessage(`Tap again to ${allow ? 'allow' : 'hide'} it`);
    else toggleLabel(image.el, image.url, allow !== (event.ctrlKey || event.metaKey));
  });

  document.addEventListener('keydown', onKey, true);
  document.addEventListener('keyup', onKey, true);
  window.addEventListener('blur', onBlur);
  window.addEventListener('scroll', onScroll, { capture: true, passive: true });
  document.documentElement.append(overlay, toolbar.host);
  stopCurrent = stop;
  showMode();
  showCounts();
}
