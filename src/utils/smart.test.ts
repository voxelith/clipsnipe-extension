import { describe, expect, it } from 'vitest';
import { isHiddenBySmartModel, trainSmartModel, type SmartExamples } from './smart';

/** Deterministic pseudo-random vectors around a direction. */
let seed = 1;
const random = () => (seed = (seed * 48271) % 2147483647) / 2147483647 - 0.5;
const near = (direction: number[], noise = 0.3) => {
  const vector = direction.map(value => value + random() * noise);
  const length = Math.hypot(...vector);
  return vector.map(value => value / length);
};
const axis = (index: number) => Array.from({ length: 8 }, (_, i) => (i === index ? 1 : 0));
const many = (count: number, index: number) => Array.from({ length: count }, () => near(axis(index)));

// Ordinary things lie along axes 0 to 4. Axis 6 is what should be hidden.
const reference = {
  images: [0, 1, 2, 3, 4].flatMap(index => many(20, index)),
  words: [0, 1, 2, 3, 4].map(index => near(axis(index), 0.05)),
};
const none: SmartExamples = { phrases: [], hide: [], allow: [] };
const hides = (examples: Partial<SmartExamples>, vector: number[], strictness = 0) =>
  isHiddenBySmartModel(trainSmartModel({ ...none, ...examples }, reference), vector, reference.words, strictness);

describe('smart mode', () => {
  it('hides what fits a phrase, and shows ordinary and unfamiliar images', () => {
    const phrases = [near(axis(6), 0.05)];
    expect(hides({ phrases }, near(axis(6)))).toBe(true);
    expect(hides({ phrases }, near(axis(2)))).toBe(false);
    expect(hides({ phrases }, near(axis(7)))).toBe(false);
  });

  it('hides what resembles the examples when there are no phrases', () => {
    const hide = many(3, 6);
    expect(hides({ hide }, near(axis(6)))).toBe(true);
    expect(hides({ hide }, near(axis(2)))).toBe(false);
  });

  it('hides picked images that the phrases do not describe, as well as the phrases', () => {
    const examples = { phrases: [near(axis(6), 0.05)], hide: many(4, 7) };
    expect(hides(examples, near(axis(7)))).toBe(true);
    expect(hides(examples, near(axis(6)))).toBe(true);
    expect(hides(examples, near(axis(2)))).toBe(false);
  });

  it('always respects labels', () => {
    const phrases = [near(axis(6), 0.05)];
    const wronglyHidden = near(axis(6));
    const missed = near(axis(2));
    expect(hides({ phrases, allow: [wronglyHidden] }, wronglyHidden)).toBe(false);
    expect(hides({ phrases, hide: [missed] }, missed)).toBe(true);
    expect(hides({ phrases, allow: [wronglyHidden] }, wronglyHidden, 5)).toBe(false);
  });

  it('shifts the decision with strictness', () => {
    const phrases = [near(axis(6), 0.05)];
    expect(hides({ phrases }, near(axis(6)), -1000)).toBe(false);
    expect(hides({ phrases }, near(axis(2)), 1000)).toBe(true);
  });

  it('hides nothing without examples', () => {
    expect(hides({}, near(axis(6)))).toBe(false);
  });
});
