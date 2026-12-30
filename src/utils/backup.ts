import { db } from './db';
import { sendMessage } from './messaging';
import { COLLECTION_TYPES, type Collection, type CollectionType, type Example, type Settings } from './types';

/** Increase when older versions of the extension could no longer read the file. */
const FORMAT = 1;
const VECTOR_SIZE = 512;

/**
 * Everything the user made. The image cache and trained models are left out,
 * because the extension can rebuild them.
 */
export interface Backup {
  app: 'ClipSnipe';
  format: number;
  createdAt: string;
  settings: Partial<Settings>;
  collections: Collection[];
  examples: Example[];
}

export async function createBackup(): Promise<Backup> {
  const [settings, [collections, examples]] = await Promise.all([
    sendMessage('getSettings', undefined),
    db.transaction('r', db.collections, db.examples, () => Promise.all([
      db.collections.toArray(), db.examples.toArray(),
    ])),
  ]);
  return { app: 'ClipSnipe', format: FORMAT, createdAt: new Date().toISOString(), settings, collections, examples };
}

/**
 * Collections in the backup return to how they were. Others are kept.
 */
export async function restoreBackup({ settings, collections, examples }: Backup) {
  const ids = collections.map(({ id }) => id);
  await db.transaction('rw', db.collections, db.examples, async () => {
    await db.examples.where('collectionId').anyOf(ids).delete();
    await db.collections.bulkPut(collections);
    await db.examples.bulkPut(examples);
  });
  // Also makes the background and open pages use the restored collections.
  await sendMessage('updateSettings', settings);
}

// --- Reading files ---
// A file may be damaged or come from someone else, so only known, valid fields are kept.

type Fields = Record<string, unknown>;

export class DamagedError extends Error {
  constructor() {
    super('This backup is damaged, so nothing was restored.');
  }
}

const damaged = () => new DamagedError();

function toFields(value: unknown): Fields {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) throw damaged();
  return value as Fields;
}

function toList(value: unknown): Fields[] {
  if (!Array.isArray(value)) throw damaged();
  return value.map(toFields);
}

function toText(value: unknown): string {
  if (typeof value !== 'string' || value === '') throw damaged();
  return value;
}

function toVector(value: unknown): number[] {
  if (!Array.isArray(value) || value.length !== VECTOR_SIZE || !value.every(Number.isFinite)) throw damaged();
  return value;
}

/** Copies the listed fields that are present and of the right type. */
function pick(fields: Fields, type: 'number' | 'boolean', names: string[]): Fields {
  return Object.fromEntries(names.flatMap(name => {
    const value = fields[name];
    return typeof value === type && (type !== 'number' || Number.isFinite(value)) ? [[name, value]] : [];
  }));
}

export function toCollection(value: unknown): Collection {
  const fields = toFields(value);
  const type = fields.type as CollectionType;
  if (!COLLECTION_TYPES.includes(type)) throw damaged();
  const { name } = toFields(fields.metadata);
  return {
    id: toText(fields.id),
    type,
    metadata: typeof name === 'string' ? { name } : {},
    enabled: fields.enabled !== false,
    ...pick(fields, 'number', ['padding', 'splitBelow', 'allowPadding', 'strictness']),
  };
}

export function toExample(value: unknown): Example {
  const fields = toFields(value);
  const base = {
    id: toText(fields.id),
    collectionId: toText(fields.collectionId),
    vector: toVector(fields.vector),
  };
  if (fields.kind === 'text') {
    return {
      ...base,
      kind: 'text',
      text: toText(fields.text),
      ...(fields.phraseVector !== undefined && { phraseVector: toVector(fields.phraseVector) }),
    };
  }
  const thumbnail = toText(fields.thumbnail);
  // Any other address would be downloaded when the thumbnail is shown.
  if (fields.kind !== 'image' || !thumbnail.startsWith('data:image/')) throw damaged();
  return { ...base, kind: 'image', allow: fields.allow === true, thumbnail, variant: toText(fields.variant) };
}

export function toSettings(value: unknown): Partial<Settings> {
  const fields = toFields(value);
  return {
    ...pick(fields, 'number', ['imageThreshold', 'textThreshold']),
    ...pick(fields, 'boolean', ['hideUnchecked']),
  };
}

/** Reads the text of a backup file. Throws an error that can be shown to the user. */
export function parseBackup(text: string): Backup {
  let data: any;
  try {
    data = JSON.parse(text);
  } catch { /* Reported below. */ }
  if (data?.app !== 'ClipSnipe' || typeof data.format !== 'number') {
    throw new Error('This is not a ClipSnipe backup file.');
  }
  if (data.format > FORMAT) {
    throw new Error('This backup comes from a newer version of ClipSnipe. Update the extension first.');
  }
  const collections = toList(data.collections).map(toCollection);
  const ids = new Set(collections.map(({ id }) => id));
  return {
    app: 'ClipSnipe',
    format: data.format,
    createdAt: toText(data.createdAt),
    settings: toSettings(data.settings),
    collections,
    examples: toList(data.examples).map(toExample).filter(({ collectionId }) => ids.has(collectionId)),
  };
}
