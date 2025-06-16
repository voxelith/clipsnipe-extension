export interface Settings {
  serverUrl: string;
}

export interface CollectionFull {
  id: string;
  type: "mean" | "min" | "max";
  metadata: any;
  embedding_ids: string[];
}

export type CollectionSlim = Omit<Collection, "embedding_ids">;
export type CollectionCreate = Omit<Collection, "embedding_ids" | "id">;
export type CollectionUpdate = Omit<Collection, "embedding_ids" | "id">;

export interface Embedding {
  id: string;
  collection_id: string;
}

export interface CompareCollectionsItem {
  collection_id: string;
  score: number;
}

export interface CompareCollectionsResult {
  images: Array<Array<CompareCollectionsItem> | null>;
  prompts: Array<Array<CompareCollectionsItem>>;
}

export interface ImageScore {
  collectionId: string;
  score: number;
}

export interface ImageScores {
  uri: string;
  scores: ImageScore[];
}
