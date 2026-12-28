import { expect, it } from 'vitest';
import { trainClassifier } from './classifier';

it('separates two kinds of vectors, including unseen ones', () => {
  const classify = trainClassifier([[1, 0, 0], [0.9, 0.44, 0]], [[0, 0, 1], [0, 0.44, 0.9]]);
  expect(classify([0.95, 0.3, 0.1])).toBeGreaterThan(0);
  expect(classify([0.1, 0.3, 0.95])).toBeLessThan(0);
});

it('is not swayed by having many more examples of one kind', () => {
  const classify = trainClassifier([[1, 0]], Array.from({ length: 50 }, () => [0, 1]));
  expect(classify([1, 0])).toBeGreaterThan(0);
  expect(classify([0, 1])).toBeLessThan(0);
});
