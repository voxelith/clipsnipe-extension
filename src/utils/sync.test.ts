import 'fake-indexeddb/auto';
import { beforeEach, expect, it, vi } from 'vitest';
// @ts-expect-error The server is plain JavaScript.
import { openStore } from '../../server/store.mjs';
import { DamagedError } from './backup';
import { openDatabase } from './db';
import { sync, type SyncApi, type SyncItem } from './sync';
import type { Collection, Example, Settings } from './types';

vi.mock('./messaging', () => ({ sendMessage: vi.fn() }));

let store: any;
let account = 0;
beforeEach(async () => {
  store = openStore(':memory:');
  account++;
  await store.createAccount('me', 'password');
});

/** A device with its own database, signed in to the same account. */
async function createDevice(name: string) {
  const session = store.findSession(await store.signIn('me', 'password'));
  const db = openDatabase(`${account}-${name}`);
  const api: SyncApi = {
    getChanges: async since => store.getChanges(session, since),
    saveChanges: async changes => store.saveChanges(session, JSON.parse(JSON.stringify(changes))),
  };
  const device = {
    db,
    api,
    settings: null as Partial<Settings> | null,
    sync: () => sync({
      db, api, readSettings: async () => device.settings, writeSettings: async s => { device.settings = s; },
    }),
    ids: async () => [...await db.collections.toCollection().primaryKeys(), ...await db.examples.toCollection().primaryKeys()],
    addCollection: (id: string) => db.collections.add(collection(id)),
    addImage: (id: string, collectionId: string, variant = 'gpu') => db.examples.add(image(id, collectionId, variant)),
    deleteCollection: async (id: string) => {
      await db.collections.delete(id);
      await db.examples.where('collectionId').equals(id).delete();
    },
  };
  return device;
}

const collection = (id: string): Collection => ({ id, type: 'smart', metadata: { name: id }, enabled: true });
const image = (id: string, collectionId: string, variant: string): Example => ({
  id, collectionId, kind: 'image', allow: false, variant, thumbnail: 'data:image/jpeg;base64,AA==', vector: Array(512).fill(0.1),
});

it('copies everything to another device, once', async () => {
  const [a, b] = [await createDevice('a'), await createDevice('b')];
  await a.addCollection('dogs');
  await a.addImage('dog', 'dogs');
  a.settings = { imageThreshold: 0.5, hideUnchecked: false };
  expect(await a.sync()).toBe(false);
  expect(await b.sync()).toBe(true);
  expect(await b.db.examples.get('dog')).toEqual(await a.db.examples.get('dog'));
  expect(await b.db.collections.get('dogs')).toEqual(collection('dogs'));
  expect(b.settings).toEqual(a.settings);

  const save = vi.spyOn(a.api, 'saveChanges');
  expect([await a.sync(), await b.sync(), await a.sync()]).toEqual([false, false, false]);
  expect(save).not.toHaveBeenCalled();
});

it('combines both devices on the first sync', async () => {
  const [a, b] = [await createDevice('a'), await createDevice('b')];
  await a.addCollection('dogs');
  await b.addCollection('cats');
  a.settings = { imageThreshold: 0.5 };
  b.settings = { imageThreshold: 0.9 };
  for (const device of [a, b, a]) await device.sync();
  expect(await a.ids()).toEqual(['cats', 'dogs']);
  expect(await b.ids()).toEqual(['cats', 'dogs']);
  expect([a.settings, b.settings]).toEqual([{ imageThreshold: 0.5 }, { imageThreshold: 0.5 }]);
});

it('sends changes and deletions both ways', async () => {
  const [a, b] = [await createDevice('a'), await createDevice('b')];
  await a.addCollection('dogs');
  await a.addImage('one', 'dogs');
  await a.addImage('two', 'dogs');
  await a.sync();
  await b.sync();
  await b.db.examples.update('one', { allow: true });
  await b.db.examples.delete('two');
  await b.db.collections.update('dogs', { enabled: false });
  await b.sync();
  await a.sync();
  expect(await a.ids()).toEqual(['dogs', 'one']);
  expect((await a.db.examples.get('one'))!.allow).toBe(true);
  expect((await a.db.collections.get('dogs'))!.enabled).toBe(false);
});

it('keeps vectors that a device made with its own model', async () => {
  const [a, b] = [await createDevice('a'), await createDevice('b')];
  await a.addCollection('dogs');
  await a.addImage('dog', 'dogs');
  await a.sync();
  await b.sync();
  await b.db.examples.update('dog', { variant: 'cpu', vector: Array(512).fill(0.2) });
  const save = vi.spyOn(b.api, 'saveChanges');
  await b.sync();
  expect(save).not.toHaveBeenCalled();
  await a.db.examples.update('dog', { allow: true });
  await a.sync();
  await b.sync();
  expect(await b.db.examples.get('dog')).toMatchObject({ allow: true, variant: 'cpu' });
});

it('settles when both devices change the same things', async () => {
  const [a, b] = [await createDevice('a'), await createDevice('b')];
  await a.addCollection('dogs');
  await a.addCollection('cats');
  await a.sync();
  await b.sync();
  await a.db.collections.update('dogs', { metadata: { name: 'from a' } });
  await b.db.collections.update('dogs', { metadata: { name: 'from b' } });
  await a.deleteCollection('cats');
  await b.addImage('cat', 'cats');
  for (const device of [a, b, a, b]) await device.sync();
  expect((await a.db.collections.get('dogs'))!.metadata.name).toBe('from b');
  expect((await b.db.collections.get('dogs'))!.metadata.name).toBe('from b');
  // Deleting wins, and leaves no example without a collection.
  expect(await a.ids()).toEqual(['dogs']);
  expect(await b.ids()).toEqual(['dogs']);
});

it('keeps what is here when signing in again', async () => {
  const [a, b] = [await createDevice('a'), await createDevice('b')];
  await a.addCollection('dogs');
  await a.sync();
  await b.sync();
  await b.db.synced.clear();
  await a.deleteCollection('dogs');
  await a.sync();
  await b.sync();
  await a.sync();
  expect(await b.ids()).toEqual(['dogs']);
  expect(await a.ids()).toEqual(['dogs']);
});

it('continues after an interruption', async () => {
  const [a, b] = [await createDevice('a'), await createDevice('b')];
  await a.addCollection('dogs');
  // The server saves the changes, but the answer gets lost.
  const save = a.api.saveChanges;
  a.api.saveChanges = async changes => {
    await save(changes);
    throw new Error('Could not reach your server');
  };
  await expect(a.sync()).rejects.toThrow('reach');
  a.api.saveChanges = save;
  await a.sync();
  await b.sync();
  expect(await b.ids()).toEqual(['dogs']);
});

it('sends large amounts in parts', async () => {
  const [a, b] = [await createDevice('a'), await createDevice('b')];
  await a.addCollection('dogs');
  await a.db.examples.bulkAdd(Array.from({ length: 700 }, (_, i) => image(`${i}`, 'dogs', 'gpu')));
  const save = vi.spyOn(a.api, 'saveChanges');
  await a.sync();
  expect(save.mock.calls.length).toBeGreaterThan(1);
  for (const [changes] of save.mock.calls) expect(JSON.stringify({ changes }).length).toBeLessThan(2_000_000);
  await b.sync();
  expect(await b.db.examples.count()).toBe(700);
});

it('changes nothing if it cannot read what it gets', async () => {
  const [a, b] = [await createDevice('a'), await createDevice('b')];
  await b.addCollection('dogs');
  await b.sync();
  const items: SyncItem[] = [
    { key: 'collection:dogs', value: null },
    { key: 'collection:new', value: { ...collection('new'), type: 'invented later' } },
  ];
  await a.api.saveChanges(items);
  await expect(b.sync()).rejects.toThrow(DamagedError);
  expect(await b.ids()).toEqual(['dogs']);
});
