import { expect, it } from 'vitest';
import { classify, trainClassifier } from './classifier';

const train = (hide: number[][], allow: number[][]) => {
  const params = trainClassifier([{ vectors: hide, hide: true, weight: 0.5 }, { vectors: allow, hide: false, weight: 0.5 }]);
  return (vector: number[]) => classify(params, vector);
};

it('separates two kinds of vectors, including unseen ones', () => {
  const score = train([[1, 0, 0], [0.9, 0.44, 0]], [[0, 0, 1], [0, 0.44, 0.9]]);
  expect(score([0.95, 0.3, 0.1])).toBeGreaterThan(0);
  expect(score([0.1, 0.3, 0.95])).toBeLessThan(0);
});

it('is not swayed by having many more examples of one kind', () => {
  const score = train([[1, 0]], Array.from({ length: 50 }, () => [0, 1]));
  expect(score([1, 0])).toBeGreaterThan(0);
  expect(score([0, 1])).toBeLessThan(0);
});
