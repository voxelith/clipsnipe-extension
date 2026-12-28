import { describe, expect, it } from 'vitest';
import type { CollectionType } from './types';
import { buildGroups, matchesGroups, similarity, splitIntoGroups } from './scoring';

const thresholds = { imageThreshold: 0.7, textThreshold: 0.25 };

/** Unit vector at an angle in degrees, so similarities are cosines of angles. */
const at = (degrees: number) => [Math.cos(degrees * Math.PI / 180), Math.sin(degrees * Math.PI / 180)];
const cos = (degrees: number) => at(degrees)[0];

const examples = (kind: 'image' | 'text', ...angles: number[]) =>
  angles.map(angle => ({ id: `${kind}${angle}`, kind, vector: at(angle) }));
const matches = (type: CollectionType, items: ReturnType<typeof examples>, angle: number, options = {}) =>
  matchesGroups(at(angle), type, buildGroups({ type, ...options }, items, thresholds));

describe('any and every', () => {
  it('never match an empty collection', () => {
    for (const type of ['min', 'max', 'mean', 'hybrid'] as const) expect(matches(type, [], 0)).toBe(false);
  });

  it('use a separate threshold for text', () => {
    expect(matches('max', examples('image', 60), 0)).toBe(false);
    expect(matches('max', examples('text', 60), 0)).toBe(true);
  });

  it('need one or all examples to match', () => {
    expect(matches('max', examples('image', 0, 90), 10)).toBe(true);
    expect(matches('min', examples('image', 0, 90), 10)).toBe(false);
    expect(matches('min', examples('image', 0, 20), 10)).toBe(true);
  });
});

describe('average', () => {
  it('hides every example without padding, and nothing further out', () => {
    const images = examples('image', 0, 10, 50);
    for (const angle of [0, 10, 50]) expect(matches('mean', images, angle, { padding: 0 })).toBe(true);
    expect(matches('mean', images, 60, { padding: 0 })).toBe(false);
  });

  it('lowers the threshold by the padding', () => {
    const [group] = buildGroups({ type: 'mean', padding: 0.1 }, examples('image', 0, 40), thresholds);
    expect(group.threshold).toBeCloseTo(cos(20) - 0.1, 2);
    expect(similarity(group.vector, at(20))).toBeCloseTo(1);
  });

  it('uses the fixed threshold for a single image', () => {
    expect(buildGroups({ type: 'mean' }, examples('image', 0), thresholds)[0].threshold).toBe(0.7);
  });

  it('keeps text apart from images', () => {
    const groups = buildGroups({ type: 'mean' }, [...examples('image', 0, 10), ...examples('text', 80, 90)], thresholds);
    expect(groups.map(group => [group.kind, group.exampleIds.length])).toEqual([['image', 2], ['text', 2]]);
    expect(groups[1].threshold).toBe(0.25);
  });
});

describe('hybrid', () => {
  it('keeps one group while the examples are close together', () => {
    expect(splitIntoGroups([at(0), at(10), at(20)], 0.9)).toEqual([[0, 1, 2]]);
  });

  it('splits distant examples into tight groups', () => {
    expect(splitIntoGroups([at(0), at(90), at(10), at(100), at(180)], 0.9)).toEqual([[0, 2], [1, 3], [4]]);
  });

  it('hides images near any group, but not between groups', () => {
    const images = examples('image', 0, 10, 90, 100);
    const options = { padding: 0.02, splitBelow: 0.9 };
    expect(matches('hybrid', images, 5, options)).toBe(true);
    expect(matches('hybrid', images, 95, options)).toBe(true);
    expect(matches('hybrid', images, 50, options)).toBe(false);
    expect(matches('mean', images, 50, options)).toBe(true);
  });
});
