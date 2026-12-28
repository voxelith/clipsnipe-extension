import { createEngine } from "@/engine";
import { db } from "@/utils/db";
import { onMessage, sendMessage } from "@/utils/messaging";
import { buildMatcher, isHidden, similarity, type Group, type Matcher } from "@/utils/scoring";
import type { Collection, Example, Settings, Verdict } from "@/utils/types";

const defaultSettings: Settings = {
  imageThreshold: 0.7,
  textThreshold: 0.23,
  hideUnchecked: true,
  preview: false,
};

/** About 2 KB per image, so this caps the cache near 100 MB. */
const MAX_CACHED_EMBEDDINGS = 50_000;
const PRUNE_EVERY = 500;

/** Images this similar are the same picture, give or take rounding on the GPU. */
const SAME_IMAGE = 0.999;

interface Filter {
  matchers: Matcher[];
}

type EmbeddingLookup =
  | { status: "ok"; vector: ArrayLike<number> | null }
  | { status: "unreadable"; message: string };

export default defineBackground(() => {
  const engine = createEngine();

  const getSettings = async (): Promise<Settings> => ({
    ...defaultSettings,
    ...await storage.getItem<Partial<Settings>>("local:settings"),
  });

  // --- Model variant ---
  // Remembered so that cached images can be scored without loading the model.

  const getVariant = () => storage.getItem<string>("local:variant");

  const setVariant = async (variant: string) => {
    if (await getVariant() === variant) return;
    await storage.setItem("local:variant", variant);
    filter = null;
  };

  // --- Filter: the enabled collections, kept in memory ---

  let filter: Promise<Filter> | null = null;

  /** Image vectors only compare within one model variant, so redo outdated examples. */
  const refreshExample = async (example: Example, variant: string | null): Promise<Example> => {
    if (example.kind === "text" || variant === null || example.variant === variant) return example;
    const result = await engine.embedImage(example.thumbnail!);
    if (result.status !== "ok") return example;
    const updated = { ...example, vector: result.vector, variant: result.variant };
    await db.examples.update(example.id, { vector: result.vector, variant: result.variant });
    return updated;
  };

  const loadFilter = async (): Promise<Filter> => {
    const [settings, variant, collections, examples] = await Promise.all([
      getSettings(), getVariant(), db.collections.toArray(), db.examples.toArray(),
    ]);
    const enabledIds = new Set(collections.filter(c => c.enabled).map(c => c.id));
    const current = await Promise.all(
      examples.filter(e => enabledIds.has(e.collectionId)).map(e => refreshExample(e, variant))
    );
    return {
      matchers: collections
        .map(c => buildMatcher(c, current.filter(e => e.collectionId === c.id), settings))
        .filter(matcher => matcher.hide.length > 0),
    };
  };

  const getFilter = () => {
    if (filter === null) {
      const loading = loadFilter();
      filter = loading;
      loading.catch(() => { if (filter === loading) filter = null; });
    }
    return filter;
  };

  /** Call after changing collections, examples or settings. */
  const notifyFilterChanged = async () => {
    filter = null;
    const tabs = await browser.tabs.query({});
    for (const tab of tabs) {
      // Tabs without our content script reject the message.
      if (tab.id !== undefined) sendMessage("filterChanged", undefined, tab.id).catch(() => {});
    }
  };

  // --- Image embeddings ---

  const hash = async (value: string) => {
    const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(value));
    return Array.from(new Uint8Array(digest), byte => byte.toString(16).padStart(2, "0")).join("");
  };

  const cacheKey = (variant: string, id: string) => hash(`${variant}|${id}`);

  let writesUntilPrune = PRUNE_EVERY;
  const saveEmbedding = async (key: string, vector: number[] | null) => {
    await db.embeddings.put({ key, vector: vector && Float32Array.from(vector), createdAt: Date.now() });
    if (--writesUntilPrune > 0) return;
    writesUntilPrune = PRUNE_EVERY;
    const excess = await db.embeddings.count() - MAX_CACHED_EMBEDDINGS;
    if (excess > 0) {
      await db.embeddings.bulkDelete(await db.embeddings.orderBy("createdAt").limit(excess).primaryKeys());
    }
  };

  const lookUpEmbedding = async (url: string, dataUrl: string | undefined, persist: boolean): Promise<EmbeddingLookup> => {
    // blob: URLs are unique to one page load, so identify those images by content.
    const id = url.startsWith("blob:") && dataUrl ? dataUrl : url;
    const variant = await getVariant();
    if (variant !== null) {
      const cached = await db.embeddings.get(await cacheKey(variant, id));
      if (cached) return { status: "ok", vector: cached.vector };
    }

    const result = await engine.embedImage(dataUrl ?? url);
    if (result.status === "unreadable") return result;
    const vector = result.status === "ok" ? result.vector : null;
    if (result.status === "ok") await setVariant(result.variant);
    const usedVariant = result.status === "ok" ? result.variant : variant;
    if (persist && usedVariant !== null) await saveEmbedding(await cacheKey(usedVariant, id), vector);
    return { status: "ok", vector };
  };

  /** Requests in progress, so the same image in several places is embedded once. */
  const inFlight = new Map<string, Promise<EmbeddingLookup>>();

  const getEmbedding = (url: string, dataUrl: string | undefined, persist: boolean) => {
    const key = `${persist}|${dataUrl ?? url}`;
    let request = inFlight.get(key);
    if (!request) {
      request = lookUpEmbedding(url, dataUrl, persist).finally(() => inFlight.delete(key));
      inFlight.set(key, request);
    }
    return request;
  };

  // --- Filtering ---

  onMessage("getFilterState", async () => {
    const [settings, enabled, examples] = await Promise.all([
      getSettings(), db.collections.filter(c => c.enabled).primaryKeys(), db.examples.toArray(),
    ]);
    return {
      active: examples.some(e => !e.allow && enabled.includes(e.collectionId)),
      hideUnchecked: settings.hideUnchecked,
      preview: settings.preview,
    };
  });

  onMessage("classifyImage", async ({ data, sender }): Promise<Verdict> => {
    const persist = !sender.tab?.incognito;
    const embedding = await getEmbedding(data.url, data.dataUrl, persist);
    if (embedding.status === "unreadable") return embedding;
    const { vector } = embedding;
    if (vector === null) return { status: "allowed" };

    const { matchers } = await getFilter();
    const blocked = matchers.some(matcher => isHidden(vector, matcher));
    return { status: blocked ? "blocked" : "allowed" };
  });

  onMessage("getEngineStatus", () => engine.getStatus());

  // --- Settings ---

  onMessage("getSettings", getSettings);

  onMessage("updateSettings", async ({ data }) => {
    await storage.setItem("local:settings", { ...await getSettings(), ...data });
    await notifyFilterChanged();
  });

  onMessage("clearImageCache", () => db.embeddings.clear());

  // --- Collections ---

  const summarize = (groups: Group[]) => groups.map(({ exampleIds, threshold }) => ({ exampleIds, threshold }));

  onMessage("getCollections", async () => {
    const [settings, collections, allExamples] = await Promise.all([
      getSettings(), db.collections.toArray(), db.examples.toArray(),
    ]);
    return collections.map(collection => {
      const examples = allExamples.filter(example => example.collectionId === collection.id);
      const { hide, allow, classifier } = buildMatcher(collection, examples, settings);
      return {
        ...collection,
        examples: examples.map(({ vector, variant, ...summary }) => summary),
        hide: summarize(hide),
        allow: summarize(allow),
        isTrained: classifier !== null,
      };
    });
  });

  onMessage("createCollection", async ({ data }) => {
    const collection: Collection = { ...data, id: crypto.randomUUID(), enabled: true };
    await db.collections.add(collection);
    return collection;
  });

  onMessage("updateCollection", async ({ data }) => {
    await db.collections.update(data.id, data.changes);
    await notifyFilterChanged();
  });

  onMessage("deleteCollection", async ({ data: id }) => {
    await db.transaction("rw", db.collections, db.examples, async () => {
      await db.collections.delete(id);
      await db.examples.where("collectionId").equals(id).delete();
    });
    await notifyFilterChanged();
  });

  onMessage("addTextExample", async ({ data: { collectionId, text } }) => {
    const vector = await engine.embedText(text);
    await db.examples.add({ id: crypto.randomUUID(), collectionId, kind: "text", text, vector });
    await notifyFilterChanged();
  });

  onMessage("addImageExample", async ({ data: { collectionId, allow, url, dataUrl } }) => {
    const result = await engine.embedImage(dataUrl ?? url, true);
    if (result.status === "unreadable") return result;
    if (result.status === "skipped") throw new Error("Icons and SVG images cannot be used as examples");
    await setVariant(result.variant);
    const { vector, variant, thumbnail } = result;
    const id = await db.transaction("rw", db.examples, async () => {
      const existing = await db.examples.where("collectionId").equals(collectionId)
        .filter(e => e.variant === variant && similarity(e.vector, vector) >= SAME_IMAGE)
        .first();
      const id = existing?.id ?? crypto.randomUUID();
      if (existing) await db.examples.update(id, { allow });
      else await db.examples.add({ id, collectionId, kind: "image", allow, thumbnail, variant, vector });
      return id;
    });
    await notifyFilterChanged();
    return { status: "added", id } as const;
  });

  onMessage("deleteExample", async ({ data: id }) => {
    await db.examples.delete(id);
    await notifyFilterChanged();
  });
});
