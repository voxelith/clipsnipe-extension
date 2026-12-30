import type { Table } from 'dexie';
import { toCollection, toExample, toSettings } from './backup';
import type { Database } from './db';
import type { Collection, Example, Settings } from './types';

/** One collection, one example or the settings. A null value means it was deleted. */
export interface SyncItem {
  key: string;
  value: unknown;
}

export interface SyncApi {
  /** What other devices changed after `since`. */
  getChanges(since: number): Promise<{ items: SyncItem[], revision: number, more: boolean }>;
  saveChanges(changes: SyncItem[]): Promise<void>;
}

export interface SyncOptions {
  db: Database;
  api: SyncApi;
  /** Null if the user never changed any. */
  readSettings: () => Promise<Partial<Settings> | null>;
  writeSettings: (settings: Partial<Settings>) => Promise<void>;
}

const SETTINGS = 'settings';
/** The server accepts 2 MB and 1000 items at a time. */
const MAX_REQUEST_LENGTH = 1_000_000;
const MAX_REQUEST_ITEMS = 500;

/**
 * Tells whether the user changed something. Leaves out vectors, because each
 * device makes those with its own variant of the model.
 */
const collectionFingerprint = (c: Collection) => JSON.stringify([
  c.type, c.metadata.name, c.enabled, c.padding, c.splitBelow, c.allowPadding, c.strictness,
]);
const exampleFingerprint = (e: Example) => JSON.stringify([e.collectionId, e.kind, e.allow === true, e.text]);
const settingsFingerprint = (s: Partial<Settings>) => JSON.stringify([s.imageThreshold, s.textThreshold, s.hideUnchecked]);

/**
 * Exchanges changes with the server. The `synced` table remembers how each item
 * was after the last exchange, which shows what changed here since.
 *
 * - If an item changed both here and elsewhere, the version from here wins.
 * - If something was deleted elsewhere, it is deleted here, even if it changed.
 * - On the first sync, both sides are combined, and nothing is deleted.
 *
 * Returns whether anything changed here.
 */
export async function sync(options: SyncOptions): Promise<boolean> {
  const hasPulled = await pull(options);
  await push(options);
  return hasPulled;
}

async function pull({ db, api, readSettings, writeSettings }: SyncOptions): Promise<boolean> {
  let hasChanged = false;
  let more = true;
  while (more) {
    const since = (await db.synced.get('cursor'))?.revision ?? 0;
    const page = await api.getChanges(since);
    more = page.more;

    const received = page.items.find(({ key }) => key === SETTINGS)?.value;
    if (received) {
      const settings = toSettings(received);
      const [base, current] = await Promise.all([db.synced.get(SETTINGS), readSettings()]);
      const isChangedHere = base && current && settingsFingerprint(current) !== base.fingerprint;
      if (!isChangedHere) {
        await writeSettings(settings);
        await db.synced.put({ key: SETTINGS, fingerprint: settingsFingerprint(settings) });
        hasChanged = true;
      }
    }

    // Reads everything first. If this version cannot read an item, then nothing is changed.
    const collections: SyncItem[] = [];
    const examples: SyncItem[] = [];
    for (const { key, value } of page.items) {
      if (key.startsWith('collection:')) collections.push({ key, value: value && toCollection(value) });
      else if (key.startsWith('example:')) examples.push({ key, value: value && toExample(value) });
    }

    await db.transaction('rw', db.collections, db.examples, db.models, db.synced, async () => {
      const apply = async <T extends { id: string }>(
        table: Table<T, string>, items: SyncItem[], fingerprint: (value: T) => string,
        merge: (received: T, local: T) => T,
      ) => {
        for (const { key, value } of items) {
          const id = key.slice(key.indexOf(':') + 1);
          const [local, base] = await Promise.all([table.get(id), db.synced.get(key)]);
          if (value === null) {
            // Without a base, this device made or restored it apart from the server.
            if (!base) continue;
            await table.delete(id);
            await db.synced.delete(key);
            hasChanged = true;
            continue;
          }
          const isChangedHere = base && (!local || fingerprint(local) !== base.fingerprint);
          if (isChangedHere) continue;
          const next = value as T;
          await table.put(local ? merge(next, local) : next);
          await db.synced.put({ key, fingerprint: fingerprint(next) });
          hasChanged = true;
        }
      };
      await apply(db.collections, collections, collectionFingerprint, next => next);
      // Vectors from here are right for this device.
      await apply(db.examples, examples, exampleFingerprint, (next, local) => ({ ...local, allow: next.allow }));

      if (!page.more) {
        // Such as examples added here to a collection that was deleted elsewhere.
        const ids = await db.collections.toCollection().primaryKeys();
        await db.examples.where('collectionId').noneOf(ids).delete();
        await db.models.where('collectionId').noneOf(ids).delete();
      }
      await db.synced.put({ key: 'cursor', revision: page.revision });
    });
  }
  return hasChanged;
}

async function push({ db, api, readSettings }: SyncOptions) {
  const settings = await readSettings();
  const [collections, examples, synced] = await db.transaction('r', db.collections, db.examples, db.synced, () => (
    Promise.all([db.collections.toArray(), db.examples.toArray(), db.synced.toArray()])
  ));

  const current = [
    // Collections go first, so that other devices never see examples without theirs.
    ...collections.map(value => ({ key: `collection:${value.id}`, value, fingerprint: collectionFingerprint(value) })),
    ...examples.map(value => ({ key: `example:${value.id}`, value, fingerprint: exampleFingerprint(value) })),
    ...(settings ? [{ key: SETTINGS, value: settings, fingerprint: settingsFingerprint(settings) }] : []),
  ];
  const known = new Map(synced.map(({ key, fingerprint }) => [key, fingerprint]));
  const keys = new Set(current.map(({ key }) => key));
  const changes: Array<SyncItem & { fingerprint?: string }> = [
    ...current.filter(({ key, fingerprint }) => known.get(key) !== fingerprint),
    ...synced.filter(({ key }) => key !== 'cursor' && key !== SETTINGS && !keys.has(key))
      .map(({ key }) => ({ key, value: null })),
  ];

  while (changes.length > 0) {
    let count = 0;
    let length = 0;
    while (count < changes.length && count < MAX_REQUEST_ITEMS) {
      length += JSON.stringify(changes[count].value).length;
      if (count > 0 && length > MAX_REQUEST_LENGTH) break;
      count++;
    }
    const batch = changes.splice(0, count);
    await api.saveChanges(batch.map(({ key, value }) => ({ key, value })));
    await db.transaction('rw', db.synced, async () => {
      for (const { key, fingerprint } of batch) {
        if (fingerprint === undefined) await db.synced.delete(key);
        else await db.synced.put({ key, fingerprint });
      }
    });
  }
}
