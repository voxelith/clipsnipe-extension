export interface Settings {
  serverUrl: string;
}

export interface Collection {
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

