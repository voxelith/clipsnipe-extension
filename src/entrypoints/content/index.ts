import { onMessage, sendMessage } from "@/utils/messaging";
import type { FilterState, Verdict } from "@/utils/types";
import { getImageUrl, readInPage } from "./images";
import { startPicker } from "./picker";
import "./style.css";

const ATTRIBUTE = "data-csnipe";
/** Set on <html>. The stylesheet then outlines matches instead of hiding images. */
const PREVIEW_ATTRIBUTE = "data-csnipe-preview";
type Mark = "unknown" | "allowed" | "blocked";

const MAX_REQUESTS = 12;
const MAX_ICON_SIZE = 32;

/** Covers a slow or interrupted first model download. */
const RETRIES = 4;
const RETRY_DELAY_MS = 16_000;

export default defineContentScript({
  matches: ['http://*/*', 'https://*/*'],
  // Early, so that images are covered before they appear.
  runAt: 'document_start',
  main(ctx) {
    let filter: FilterState = { active: false, hideUnchecked: true, preview: false };
    /** The image each element shows. A new object means the image or the filter changed. */
    let targets = new WeakMap<Element, { url: string }>();
    /** One request per image, however many elements show it. */
    let marks = new Map<string, Promise<Mark>>();

    const setMark = (el: Element, mark: Mark) => el.setAttribute(ATTRIBUTE, mark);

    // --- Classification ---

    let requests = 0;
    const waiting: Array<() => void> = [];

    const askBackground = async (data: { url: string, dataUrl?: string }, retries = RETRIES): Promise<Verdict> => {
      try {
        return await sendMessage("classifyImage", data);
      } catch (error) {
        if (retries === 0 || !filter.active || ctx.isInvalid) throw error;
        await new Promise(resolve => setTimeout(resolve, RETRY_DELAY_MS));
        return askBackground(data, retries - 1);
      }
    };

    const classify = async (url: string): Promise<Verdict> => {
      if (requests >= MAX_REQUESTS) await new Promise<void>(resolve => waiting.push(resolve));
      else requests++;
      try {
        if (!url.startsWith("blob:")) {
          const verdict = await askBackground({ url });
          if (verdict.status !== "unreadable" || url.startsWith("data:")) return verdict;
        }
        return await askBackground({ url, dataUrl: await readInPage(url) });
      } catch (error) {
        return { status: "unreadable", message: String(error) };
      } finally {
        const next = waiting.shift();
        if (next) next();
        else requests--;
      }
    };

    const getMark = (url: string): Promise<Mark> => {
      let mark = marks.get(url);
      if (!mark) {
        mark = classify(url).then(verdict => {
          if (verdict.status !== "unreadable") return verdict.status;
          console.debug("ClipSnipe could not check", url, verdict.message);
          return filter.hideUnchecked ? "unknown" : "allowed";
        });
        marks.set(url, mark);
      }
      return mark;
    };

    const check = async (el: Element) => {
      const target = targets.get(el);
      if (!target) return;
      const mark = await getMark(target.url);
      if (targets.get(el) === target) setMark(el, mark);
    };

    // Only check images on or near the screen. The rest stay covered until scrolled to.
    const visibility = new IntersectionObserver(entries => {
      for (const entry of entries) {
        if (!entry.isIntersecting) continue;
        visibility.unobserve(entry.target);
        void check(entry.target);
      }
    }, { rootMargin: "600px" });

    // --- Finding images ---

    const isIcon = (el: Element) => (
      el instanceof HTMLImageElement && el.complete
      && el.naturalWidth > 0 && el.naturalWidth < MAX_ICON_SIZE && el.naturalHeight < MAX_ICON_SIZE
    );

    const track = (el: Element) => {
      if (!filter.active) return;
      const url = getImageUrl(el);
      const previous = targets.get(el);
      if (previous?.url === url) return;

      visibility.unobserve(el);
      if (url === null) {
        if (previous) {
          targets.delete(el);
          el.removeAttribute(ATTRIBUTE);
        }
        return;
      }
      targets.set(el, { url });
      if (url.startsWith("data:image/svg") || isIcon(el)) {
        setMark(el, "allowed");
        return;
      }
      setMark(el, "unknown");
      visibility.observe(el);
    };

    const trackTree = (root: Element) => {
      track(root);
      for (const el of root.getElementsByTagName("*")) track(el);
    };

    const mutations = new MutationObserver(records => {
      for (const record of records) {
        if (record.type === "attributes") track(record.target as Element);
        for (const node of record.addedNodes) {
          if (node instanceof Element && node.isConnected) trackTree(node);
        }
      }
    });

    // With srcset the browser picks the URL late, without changing an attribute.
    const onLoad = (event: Event) => {
      if (event.target instanceof HTMLImageElement) track(event.target);
    };

    const stop = () => {
      mutations.disconnect();
      visibility.disconnect();
      document.removeEventListener("load", onLoad, true);
      targets = new WeakMap();
      marks = new Map();
      document.documentElement?.removeAttribute(PREVIEW_ATTRIBUTE);
      document.querySelectorAll(`[${ATTRIBUTE}]`).forEach(el => el.removeAttribute(ATTRIBUTE));
    };

    const start = () => {
      mutations.observe(document, {
        childList: true,
        subtree: true,
        attributes: true,
        attributeFilter: ["src", "srcset", "style", "class"],
      });
      document.addEventListener("load", onLoad, true);
      if (document.documentElement) trackTree(document.documentElement);
    };

    const refresh = async () => {
      const wasActive = filter.active;
      filter = await sendMessage("getFilterState", undefined);
      if (!filter.active) return stop();
      document.documentElement?.toggleAttribute(PREVIEW_ATTRIBUTE, filter.preview);
      if (!wasActive) return start();

      // Check everything again, keeping the current marks until the new ones arrive.
      marks = new Map();
      visibility.disconnect();
      document.querySelectorAll(`[${ATTRIBUTE}]`).forEach(el => {
        const target = targets.get(el);
        if (!target) return;
        targets.set(el, { ...target });
        visibility.observe(el);
      });
    };

    onMessage("filterChanged", refresh);
    onMessage("handleElementPick", ({ data }) => startPicker(data));
    // The extension was updated or removed, so nothing could uncover images any more.
    ctx.onInvalidated(() => { filter.active = false; stop(); });

    void refresh();
  }
});
