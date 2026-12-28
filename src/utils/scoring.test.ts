import { describe, expect, it } from 'vitest';
import type { CollectionType } from './types';
import { classify } from './classifier';
import { buildMatcher, isHidden, splitIntoGroups } from './scoring';
import { similarity } from './vectors';

const thresholds = { imageThreshold: 0.7, textThreshold: 0.25 };

/** Unit vector at an angle in degrees, so similarities are cosines of angles. */
const at = (degrees: number) => [Math.cos(degrees * Math.PI / 180), Math.sin(degrees * Math.PI / 180)];
const cos = (degrees: number) => at(degrees)[0];

const examples = (kind: 'image' | 'text', ...angles: number[]) =>
  angles.map(angle => ({ id: `${kind}${angle}`, kind, vector: at(angle) }));
const matches = (type: CollectionType, items: ReturnType<typeof examples>, angle: number, options = {}) =>
  isHidden(at(angle), buildMatcher({ type, ...options }, items, thresholds));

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
    const [group] = buildMatcher({ type: 'mean', padding: 0.1 }, examples('image', 0, 40), thresholds).hide;
    expect(group.threshold).toBeCloseTo(cos(20) - 0.1, 2);
    expect(similarity(group.vector, at(20))).toBeCloseTo(1);
  });

  it('uses the fixed threshold for a single image', () => {
    expect(buildMatcher({ type: 'mean' }, examples('image', 0), thresholds).hide[0].threshold).toBe(0.7);
  });

  it('keeps text apart from images', () => {
    const groups = buildMatcher({ type: 'mean' }, [...examples('image', 0, 10), ...examples('text', 80, 90)], thresholds).hide;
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

describe('allowed images', () => {
  const allowed = (...angles: number[]) => examples('image', ...angles).map(example => ({ ...example, id: `ok${example.id}`, allow: true }));

  it('show an image that is closer to them than to the hide groups', () => {
    for (const type of ['mean', 'hybrid', 'max', 'min'] as const) {
      const items = [...examples('image', 0), ...allowed(40)];
      expect(matches(type, items, 30)).toBe(false);
      expect(matches(type, items, 10)).toBe(true);
      expect(matches(type, examples('image', 0), 30)).toBe(true);
    }
  });

  it('only count within their own threshold', () => {
    // 105 degrees is well outside the tight exception, so it stays hidden.
    expect(matches('mean', [...examples('image', 0, 100), ...allowed(170, 171)], 105, { padding: 0.3, allowPadding: 0 })).toBe(true);
  });

  it('are split even in average mode', () => {
    const { allow } = buildMatcher({ type: 'mean' }, allowed(0, 5, 170, 175), thresholds);
    expect(allow.map(group => group.exampleIds.length)).toEqual([2, 2]);
  });

  it('hide nothing on their own', () => {
    expect(matches('hybrid', allowed(0), 0)).toBe(false);
  });
});

describe('trained', () => {
  const allowed = (...angles: number[]) => examples('image', ...angles).map(example => ({ ...example, id: `ok${example.id}`, allow: true }));
  const hide = examples('image', 0, 2, 4, 6, 8);
  const allow = allowed(30, 31, 32, 33, 34, 35, 36, 37, 38, 39);
  const matcher = (items: ReturnType<typeof examples>) => buildMatcher({ type: 'trained', padding: 0.3 }, items, thresholds);

  it('works like hybrid until there are enough examples', () => {
    expect(matcher([...hide, ...allow.slice(1)]).classifier).toBeNull();
    expect(matcher([...hide.slice(1), ...allow]).classifier).toBeNull();
    expect(matches('trained', hide, 4)).toBe(true);
  });

  it('lets the classifier decide within the hide groups', () => {
    const trained = matcher([...hide, ...allow]);
    expect(isHidden(at(10), trained)).toBe(true);
    expect(isHidden(at(28), trained)).toBe(false);
    for (const example of [...hide, ...allow]) expect(isHidden(example.vector, trained)).toBe(!('allow' in example));
  });

  it('never hides what no group resembles', () => {
    const trained = matcher([...hide, ...allow]);
    expect(classify(trained.classifier!, at(-80))).toBeGreaterThan(0);
    expect(isHidden(at(-80), trained)).toBe(false);
  });

  it('still hides by text', () => {
    const trained = matcher([...hide, ...allow, ...examples('text', 120)]);
    expect(isHidden(at(110), trained)).toBe(true);
  });
});
