export type Vector = ArrayLike<number>;

/** For normalized vectors, the dot product is the cosine similarity. */
export function similarity(a: Vector, b: Vector): number {
  // This runs hundreds of times per image. Four sums at once make it about twice as fast.
  const { length } = a;
  const end = length - (length % 4);
  let s0 = 0, s1 = 0, s2 = 0, s3 = 0;
  let i = 0;
  for (; i < end; i += 4) {
    s0 += a[i] * b[i];
    s1 += a[i + 1] * b[i + 1];
    s2 += a[i + 2] * b[i + 2];
    s3 += a[i + 3] * b[i + 3];
  }
  for (; i < length; i++) s0 += a[i] * b[i];
  return s0 + s1 + s2 + s3;
}

/** Normalized average of normalized vectors. */
export function average(vectors: Vector[]): number[] {
  const sum = new Array<number>(vectors[0].length).fill(0);
  for (const vector of vectors) {
    for (let i = 0; i < sum.length; i++) sum[i] += vector[i];
  }
  const length = Math.sqrt(similarity(sum, sum));
  return sum.map(value => value / length);
}

export function median(values: number[]): number {
  return [...values].sort((a, b) => a - b)[Math.floor(values.length / 2)];
}

/** Shifts and scales values so that the dot product of two results is their correlation. */
export function standardize(values: number[]): number[] {
  const mean = values.reduce((sum, value) => sum + value, 0) / values.length;
  const centered = values.map(value => value - mean);
  const length = Math.hypot(...centered) || 1;
  return centered.map(value => value / length);
}
