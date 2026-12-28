export interface Settings {
  /** Minimum similarity to an example image for a match. */
  imageThreshold: number;
  /** Minimum similarity to a text prompt. CLIP scores text far lower than images. */
  textThreshold: number;
  /** Keep images hidden when they could not be downloaded or classified. */
  hideUnchecked: boolean;
}

/** How a collection combines its examples: average, all must match, or any may match. */
export type CollectionType = "mean" | "min" | "max";

export interface Collection {
  id: string;
  type: CollectionType;
  metadata: { name?: string };
  enabled: boolean;
}

export type CollectionCreate = Pick<Collection, "type" | "metadata">;
export type CollectionUpdate = Partial<Omit<Collection, "id">>;

export interface Example {
  id: string;
  collectionId: string;
  kind: "image" | "text";
  /** The prompt, for text examples. */
  text?: string;
  /** Preview, for image examples. Also used to re-embed when the model changes. */
  thumbnail?: string;
  /** Model variant that produced an image vector. */
  variant?: string;
  vector: number[];
}

export type ExampleSummary = Omit<Example, "vector" | "variant">;
export type CollectionDetails = Collection & { examples: ExampleSummary[] };

export interface FilterState {
  /** False when no enabled collection has examples, so nothing needs checking. */
  active: boolean;
  hideUnchecked: boolean;
}

/** The extension could not read the image; the page itself may be able to. */
export interface Unreadable {
  status: "unreadable";
  message: string;
}

export type Verdict = { status: "allowed" | "blocked" } | Unreadable;
