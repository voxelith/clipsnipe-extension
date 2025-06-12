import Dexie, { type Table } from 'dexie';

interface ImageCollectionScore {
  url: string; // This prop will be used as primary key (see below)
  collection_id: string;
  score: number;
}

const db = new Dexie('ClipSnipeDatabase') as Dexie & {
  scores: Table<ImageCollectionScore, 'id'>
};

// Schema declaration:
db.version(1).stores({
  scores: '[url+collection_id], score'
});

export type { ImageCollectionScore };
export { db };
