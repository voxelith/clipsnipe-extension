import type { Group } from "./scoring";

export interface Settings {
  /** Minimum similarity to a single example image. Groups of images set their own. */
  imageThreshold: number;
  /** Minimum similarity to a text prompt. CLIP scores text far lower than images. */
  textThreshold: number;
  /** Keep images hidden when they could not be downloaded or classified. */
  hideUnchecked: boolean;
  /** Outline matching images in red instead of hiding anything. */
  preview: boolean;
}

/**
 * How a collection decides what to hide:
 * - smart: compare with a reference set of ordinary images and words
 *
 * The others only compare with the examples:
 * - mean: compare with their average
 * - hybrid: split them into groups of similar images, and compare with each average
 * - trained: like hybrid, but a classifier trained on the examples has the last word
 * - max: match any example
 * - min: match every example
 */
export type CollectionType = "smart" | "mean" | "hybrid" | "trained" | "max" | "min";

export interface Collection {
  id: string;
  type: CollectionType;
  metadata: { name?: string };
  enabled: boolean;
  /** How far below its least typical example a group's automatic threshold is set. */
  padding?: number;
  /** Hybrid and trained: split when an example is less similar than this to its group's average. */
  splitBelow?: number;
  /** Like `padding`, for groups of allowed images. */
  allowPadding?: number;
  /** Smart only. Positive hides more, negative hides less. */
  strictness?: number;
}

export type CollectionCreate = Pick<Collection, "type" | "metadata">;
export type CollectionUpdate = Partial<Omit<Collection, "id">>;

export interface Example {
  id: string;
  collectionId: string;
  kind: "image" | "text";
  /** Images like this one are shown, even though the collection would hide them. */
  allow?: boolean;
  /** The prompt, for text examples. */
  text?: string;
  /** Preview, for image examples. Also used to re-embed when the model changes. */
  thumbnail?: string;
  /** Model variant that produced an image vector. */
  variant?: string;
  vector: number[];
  /** For text examples, an average over phrasings. Used by the smart mode. */
  phraseVector?: number[];
}

export type ExampleSummary = Omit<Example, "vector" | "variant" | "phraseVector">;
export type GroupSummary = Pick<Group, "exampleIds" | "threshold">;
export type CollectionDetails = Collection & {
  examples: ExampleSummary[];
  hide: GroupSummary[];
  allow: GroupSummary[];
  /** Whether a trained collection has enough examples for its classifier. */
  isTrained: boolean;
};

export interface FilterState {
  /** False when no enabled collection has examples, so nothing needs checking. */
  active: boolean;
  hideUnchecked: boolean;
  preview: boolean;
}

/** The extension could not read the image; the page itself may be able to. */
export interface Unreadable {
  status: "unreadable";
  message: string;
}

export type Verdict = { status: "allowed" | "blocked" } | Unreadable;
