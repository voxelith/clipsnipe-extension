import Dexie, { type Table } from 'dexie';

interface ImageCollectionScore {
  url: string; // This prop will be used as primary key (see below)
  collection_id: string;
  score: number;
}

interface Collection {
  id: string;
  metadata: any;
}
const db = new Dexie('ClipSnipeDatabase') as Dexie & {
  scores: Table<ImageCollectionScore, 'id'>,
  collections: Table<Collection, 'id'>
};

// Schema declaration:
db.version(1).stores({
  scores: '[url+collection_id], score',
  collections: '&id'
});

export type { ImageCollectionScore, Collection };
export { db };
