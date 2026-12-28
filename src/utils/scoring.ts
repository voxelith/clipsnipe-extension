import type { CollectionType, Example, Settings } from './types';

export type Thresholds = Pick<Settings, 'imageThreshold' | 'textThreshold'>;

/** Vectors are normalized, so the dot product is the cosine similarity. */
export function similarity(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let sum = 0;
  for (let i = 0; i < a.length; i++) sum += a[i] * b[i];
  return sum;
}

/**
 * Whether an image belongs to a collection.
 *
 * Text and image similarities are on different scales, so each is measured
 * relative to its own threshold before the examples are combined.
 */
export function matchesCollection(
  vector: ArrayLike<number>,
  type: CollectionType,
  examples: Pick<Example, 'kind' | 'vector'>[],
  thresholds: Thresholds,
): boolean {
  if (examples.length === 0) return false;
  const margins = examples.map(example => (
    similarity(vector, example.vector)
    - (example.kind === 'text' ? thresholds.textThreshold : thresholds.imageThreshold)
  ));
  switch (type) {
    case 'min': return Math.min(...margins) >= 0;
    case 'max': return Math.max(...margins) >= 0;
    case 'mean': return margins.reduce((sum, margin) => sum + margin, 0) >= 0;
  }
}
