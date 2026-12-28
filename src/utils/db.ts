import Dexie, { type Table } from 'dexie';
import type { Collection, Example } from './types';

export interface CachedEmbedding {
  /** Hash of model variant and image URL, so browsing history is not stored in plain text. */
  key: string;
  /** Null for images that are not worth classifying. */
  vector: Float32Array | null;
  createdAt: number;
}

const db = new Dexie('ClipSnipeDatabase') as Dexie & {
  collections: Table<Collection, string>,
  examples: Table<Example, string>,
  embeddings: Table<CachedEmbedding, string>,
};

db.version(1).stores({
  scores: '[url+collection_id], score',
  collections: '&id'
});

// Version 2 moves everything the server used to hold into the extension.
db.version(2).stores({
  scores: null,
  collections: '&id',
  examples: '&id, collectionId',
  embeddings: '&key, createdAt',
}).upgrade(tx => tx.table('collections').toCollection().modify(collection => {
  collection.enabled = true;
  collection.type ??= 'mean';
  collection.metadata ??= {};
}));

export { db };
