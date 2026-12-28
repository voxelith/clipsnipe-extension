import type { Group } from "./scoring";

export interface Settings {
  /** Minimum similarity to a single example image. Groups of images set their own. */
  imageThreshold: number;
  /** Minimum similarity to a text prompt. CLIP scores text far lower than images. */
  textThreshold: number;
  /** Keep images hidden when they could not be downloaded or classified. */
  hideUnchecked: boolean;
}

/**
 * How a collection combines its examples:
 * - mean: compare with their average
 * - hybrid: split them into groups of similar images, and compare with each average
 * - max: match any example
 * - min: match every example
 */
export type CollectionType = "mean" | "hybrid" | "max" | "min";

export interface Collection {
  id: string;
  type: CollectionType;
  metadata: { name?: string };
  enabled: boolean;
  /** How far below its least typical example a group's automatic threshold is set. */
  padding?: number;
  /** Hybrid only: split when an example is less similar than this to its group's average. */
  splitBelow?: number;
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
export type GroupSummary = Pick<Group, "exampleIds" | "threshold">;
export type CollectionDetails = Collection & { examples: ExampleSummary[]; groups: GroupSummary[] };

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
