import { describe, expect, it } from 'vitest';
import { matchesCollection } from './scoring';

const thresholds = { imageThreshold: 0.7, textThreshold: 0.25 };
const image = (vector: number[]) => ({ kind: 'image' as const, vector });
const text = (vector: number[]) => ({ kind: 'text' as const, vector });

describe('matchesCollection', () => {
  const vector = [1, 0];
  const near = [0.8, 0.6];
  const far = [0.3, 0.954];

  it('never matches an empty collection', () => {
    expect(matchesCollection(vector, 'min', [], thresholds)).toBe(false);
  });

  it('uses a separate threshold for text', () => {
    expect(matchesCollection(vector, 'max', [image(far)], thresholds)).toBe(false);
    expect(matchesCollection(vector, 'max', [text(far)], thresholds)).toBe(true);
  });

  it('combines examples by collection type', () => {
    const examples = [image(near), image(far)];
    expect(matchesCollection(vector, 'max', examples, thresholds)).toBe(true);
    expect(matchesCollection(vector, 'min', examples, thresholds)).toBe(false);
    expect(matchesCollection(vector, 'mean', examples, thresholds)).toBe(false);
    expect(matchesCollection(vector, 'mean', [image(near), image([0.7, 0.714])], thresholds)).toBe(true);
  });
});
