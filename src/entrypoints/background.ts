import { createEngine } from "@/engine";
import { DamagedError } from "@/utils/backup";
import { db } from "@/utils/db";
import { onMessage, sendMessage, type SyncStatus } from "@/utils/messaging";
import { loadReference, loadReferenceWords } from "@/utils/reference";
import { buildMatcher, isHidden, type Group } from "@/utils/scoring";
import { isHiddenBySmartModel, trainSmartModel, type SmartModel } from "@/utils/smart";
import { createSyncApi, signIn, signOut, type Account, type Server } from "@/utils/server";
import { sync } from "@/utils/sync";
import type { Collection, Example, Settings, Verdict } from "@/utils/types";
import { average, similarity } from "@/utils/vectors";

const defaultSettings: Settings = {
  imageThreshold: 0.7,
  textThreshold: 0.23,
  hideUnchecked: true,
};

/** About 2 KB per image, so this caps the cache near 100 MB. */
const MAX_CACHED_EMBEDDINGS = 50_000;
const PRUNE_EVERY = 500;

/** Images this similar are the same picture, give or take rounding on the GPU. */
const SAME_IMAGE = 0.999;

/** Increase when training changes, to replace stored models. */
const SMART_MODEL_VERSION = 1;

/** Changes made quickly after each other are synced together. */
const SYNC_DELAY_MS = 2000;
/** Opening pages looks for changes from other devices, this often at most. */
const SYNC_INTERVAL_MS = 60_000;

/** Decides whether one collection hides an image. */
type Matcher = (vector: ArrayLike<number>) => boolean;

type EmbeddingLookup =
  | { status: "ok"; vector: ArrayLike<number> | null }
  | { status: "unreadable"; message: string };

export default defineBackground({
  // Android may stop the background page at any time, and only restarts it if it is not persistent.
  persistent: false,
  main,
});

function main() {
  const getAccount = () => storage.getItem<Account>("local:account");

  /** Where to run the model. Null for this device. */
  const getServer = async (): Promise<Server | null> => {
    const account = await getAccount();
    return account?.runsModel ? { url: account.url, token: account.token } : null;
  };

  const rawEngine = createEngine();
  const engine = {
    embedImage: async (url: string, thumbnail = false) => rawEngine.embedImage(url, thumbnail, await getServer()),
    embedText: async (text: string) => rawEngine.embedText(text, await getServer()),
    getStatus: rawEngine.getStatus,
  };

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

  let filter: Promise<Matcher[]> | null = null;

  /** CLIP was trained on captions, so averaging in a caption-like phrasing helps. */
  const embedPhrase = async (text: string, vector: number[]) => (
    /^(an? )?(photo|picture|image|drawing|painting)s? of /i.test(text)
      ? vector
      : average([vector, await engine.embedText(`a photo of ${text}`)])
  );

  /** Image vectors only compare within one model variant, so redo outdated examples. */
  const refreshExample = async (example: Example, variant: string | null): Promise<Example> => {
    if (example.kind === "text") {
      if (example.phraseVector) return example;
      const phraseVector = await embedPhrase(example.text!, example.vector);
      await db.examples.update(example.id, { phraseVector });
      return { ...example, phraseVector };
    }
    if ( variant === null || example.variant === variant) return example;
    const result = await engine.embedImage(example.thumbnail!);
    if (result.status !== "ok") return example;
    const updated = { ...example, vector: result.vector, variant: result.variant };
    await db.examples.update(example.id, { vector: result.vector, variant: result.variant });
    return updated;
  };

  const getSmartModel = async (collectionId: string, examples: Example[], variant: string | null): Promise<SmartModel> => {
    const ids = examples.map(({ id, allow }) => `${id}:${allow ? "allow" : "hide"}`).sort();
    const key = JSON.stringify([SMART_MODEL_VERSION, variant, ids]);
    const stored = await db.models.get(collectionId);
    if (stored?.key === key) return stored.model;

    const images = examples.filter(({ kind }) => kind === "image");
    const model = trainSmartModel({
      phrases: examples.filter(({ kind }) => kind === "text").map(({ phraseVector, vector }) => phraseVector ?? vector),
      hide: images.filter(({ allow }) => !allow).map(({ vector }) => vector),
      allow: images.filter(({ allow }) => allow).map(({ vector }) => vector),
    }, await loadReference(variant));
    await db.models.put({ collectionId, key, model });
    return model;
  };

  const createMatcher = async (
    collection: Collection, examples: Example[], settings: Settings, variant: string | null,
  ): Promise<Matcher> => {
    if (collection.type === "smart") {
      const [model, words] = await Promise.all([getSmartModel(collection.id, examples, variant), loadReferenceWords()]);
      return vector => isHiddenBySmartModel(model, vector, words, collection.strictness);
    }
    const matcher = buildMatcher(collection, examples, settings);
    return vector => isHidden(vector, matcher);
  };

  const loadFilter = async (): Promise<Matcher[]> => {
    const [settings, variant, collections, examples] = await Promise.all([
      getSettings(), getVariant(), db.collections.toArray(), db.examples.toArray(),
    ]);
    const enabledIds = new Set(collections.filter(c => c.enabled).map(c => c.id));
    const current = await Promise.all(
      examples.filter(e => enabledIds.has(e.collectionId)).map(e => refreshExample(e, variant))
    );
    const matchers: Matcher[] = [];
    for (const collection of collections) {
      const own = current.filter(e => e.collectionId === collection.id);
      if (own.some(e => !e.allow)) matchers.push(await createMatcher(collection, own, settings, variant));
    }
    return matchers;
  };

  const getFilter = () => {
    if (filter === null) {
      const loading = loadFilter();
      filter = loading;
      loading.catch(() => { if (filter === loading) filter = null; });
    }
    return filter;
  };

  const tellTabs = async () => {
    const tabs = await browser.tabs.query({});
    for (const tab of tabs) {
      // Tabs without our content script reject the message.
      if (tab.id !== undefined) sendMessage("filterChanged", undefined, tab.id).catch(() => {});
    }
  };

  let tellTabsTimer: ReturnType<typeof setTimeout> | undefined;

  const refreshFilter = () => {
    filter = null;
    // Labelling several images quickly should retrain and recheck pages once.
    clearTimeout(tellTabsTimer);
    tellTabsTimer = setTimeout(tellTabs, 250);
  };

  // --- Sync ---

  let syncing: Promise<void> | null = null;
  let isSyncWanted = false;
  let syncTimer: ReturnType<typeof setTimeout> | undefined;

  const syncOnce = async () => {
    const account = await getAccount();
    if (!account) return;
    const status = await storage.getItem<SyncStatus>("local:syncStatus") ?? {};
    try {
      const hasChanged = await sync({
        db,
        api: createSyncApi(account),
        readSettings: () => storage.getItem<Partial<Settings>>("local:settings"),
        writeSettings: settings => storage.setItem("local:settings", { ...defaultSettings, ...settings }),
      });
      if (hasChanged) refreshFilter();
      await storage.setItem<SyncStatus>("local:syncStatus", { syncedAt: Date.now() });
    } catch (error) {
      const message = error instanceof DamagedError
        ? "Update ClipSnipe on this device to sync again"
        : (error as Error).message;
      await storage.setItem<SyncStatus>("local:syncStatus", { ...status, error: message });
    }
  };

  /** One at a time. Asking during a sync runs another, to include the latest changes. */
  const syncNow = (): Promise<void> => {
    clearTimeout(syncTimer);
    isSyncWanted = true;
    syncing ??= (async () => {
      while (isSyncWanted) {
        isSyncWanted = false;
        await syncOnce();
      }
    })().finally(() => { syncing = null; });
    return syncing;
  };

  const scheduleSync = () => {
    clearTimeout(syncTimer);
    syncTimer = setTimeout(syncNow, SYNC_DELAY_MS);
  };

  let lastCheck = 0;
  const syncIfDue = () => {
    if (Date.now() - lastCheck < SYNC_INTERVAL_MS) return;
    lastCheck = Date.now();
    void syncNow();
  };

  /** Call after changing collections, examples or settings. */
  const notifyFilterChanged = () => {
    refreshFilter();
    scheduleSync();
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
    syncIfDue();
    const [settings, enabled, examples] = await Promise.all([
      getSettings(), db.collections.filter(c => c.enabled).primaryKeys(), db.examples.toArray(),
    ]);
    return {
      active: examples.some(e => !e.allow && enabled.includes(e.collectionId)),
      hideUnchecked: settings.hideUnchecked,
    };
  });

  onMessage("classifyImage", async ({ data, sender }): Promise<Verdict> => {
    const persist = !sender.tab?.incognito;
    const embedding = await getEmbedding(data.url, data.dataUrl, persist);
    if (embedding.status === "unreadable") return embedding;
    const { vector } = embedding;
    if (vector === null) return { status: "allowed" };

    const matchers = await getFilter();
    const blocked = matchers.some(isMatch => isMatch(vector));
    return { status: blocked ? "blocked" : "allowed" };
  });

  onMessage("getEngineStatus", () => engine.getStatus());

  // --- Settings ---

  onMessage("getSettings", getSettings);

  onMessage("updateSettings", async ({ data }) => {
    await storage.setItem("local:settings", { ...await getSettings(), ...data });
    notifyFilterChanged();
  });

  onMessage("clearImageCache", () => db.embeddings.clear());

  // --- Account ---

  const saveAccount = async (account: Account | null) => {
    const hadServer = await getServer() !== null;
    if (account) await storage.setItem("local:account", account);
    else await storage.removeItem("local:account");
    if (hadServer === (account?.runsModel ?? false)) return;
    // The server may use another variant than this device. The next image will tell.
    await storage.removeItem("local:variant");
    refreshFilter();
  };

  /** Without this, a later sign-in could take missing items for deleted ones. */
  const forgetSync = async () => {
    // A sync that is under way would write to it.
    isSyncWanted = false;
    await syncing;
    await db.synced.clear();
    await storage.removeItem("local:syncStatus");
  };

  onMessage("getAccount", async () => {
    const account = await getAccount();
    if (!account) return null;
    const { url, name, runsModel } = account;
    return { url, name, runsModel, ...await storage.getItem<SyncStatus>("local:syncStatus") };
  });

  onMessage("signIn", async ({ data }) => {
    const account = await signIn(data);
    const previous = await getAccount();
    await saveAccount(null);
    await forgetSync();
    await saveAccount({ ...account, runsModel: previous?.runsModel ?? false });
    await syncNow();
  });

  onMessage("signOut", async () => {
    const account = await getAccount();
    await saveAccount(null);
    await forgetSync();
    // The device is signed out either way.
    if (account) await signOut(account).catch(() => {});
  });

  onMessage("setServerRunsModel", async ({ data: runsModel }) => {
    const account = await getAccount();
    if (account) await saveAccount({ ...account, runsModel });
  });

  onMessage("syncNow", syncNow);

  // Version 0.8.0 kept a server password here, which nothing uses any more.
  void storage.removeItem("local:server");

  // --- Collections ---

  const toSummary = ({ vector, variant, phraseVector, ...summary }: Example) => summary;
  const summarize = (groups: Group[]) => groups.map(({ exampleIds, threshold }) => ({ exampleIds, threshold }));

  onMessage("getCollections", async () => {
    const [settings, collections, allExamples] = await Promise.all([
      getSettings(), db.collections.toArray(), db.examples.toArray(),
    ]);
    return collections.map(collection => {
      const examples = allExamples.filter(example => example.collectionId === collection.id);
      if (collection.type === "smart") {
        return { ...collection, examples: examples.map(toSummary), hide: [], allow: [], isTrained: false };
      }
      const { hide, allow, classifier } = buildMatcher(collection, examples, settings);
      return {
        ...collection,
        examples: examples.map(toSummary),
        hide: summarize(hide),
        allow: summarize(allow),
        isTrained: classifier !== null,
      };
    });
  });

  onMessage("createCollection", async ({ data }) => {
    const collection: Collection = { ...data, id: crypto.randomUUID(), enabled: true };
    await db.collections.add(collection);
    scheduleSync();
    return collection;
  });

  onMessage("updateCollection", async ({ data }) => {
    await db.collections.update(data.id, data.changes);
    notifyFilterChanged();
  });

  onMessage("deleteCollection", async ({ data: id }) => {
    await db.transaction("rw", db.collections, db.examples, db.models, async () => {
      await db.collections.delete(id);
      await db.models.delete(id);
      await db.examples.where("collectionId").equals(id).delete();
    });
    notifyFilterChanged();
  });

  onMessage("addTextExample", async ({ data: { collectionId, text } }) => {
    const vector = await engine.embedText(text);
    const phraseVector = await embedPhrase(text, vector);
    await db.examples.add({ id: crypto.randomUUID(), collectionId, kind: "text", text, vector, phraseVector });
    notifyFilterChanged();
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
    notifyFilterChanged();
    return { status: "added", id } as const;
  });

  onMessage("deleteExample", async ({ data: id }) => {
    await db.examples.delete(id);
    notifyFilterChanged();
  });
}
