type Vector = ArrayLike<number>;

/** Returns a positive number for images to hide, and a negative one for images to show. */
export type Classifier = (vector: Vector) => number;

const STEPS = 150;
const LEARNING_RATE = 0.02;
const WEIGHT_DECAY = 1e-3;
/** Values in a normalized 512-dimensional vector are tiny; scaling them speeds up training. */
const INPUT_SCALE = 10;

/**
 * Trains logistic regression on CLIP embeddings, with the Adam optimizer.
 *
 * Both classes carry equal weight however many examples they have. The result
 * is deterministic, and takes well under a second for hundreds of examples.
 */
export function trainClassifier(hide: Vector[], allow: Vector[]): Classifier {
  const size = hide[0].length;
  const samples = [
    ...hide.map(vector => ({ vector, target: 1, weight: 0.5 / hide.length })),
    ...allow.map(vector => ({ vector, target: 0, weight: 0.5 / allow.length })),
  ];
  // The last parameter is the bias.
  const params = new Float64Array(size + 1);
  const mean = new Float64Array(size + 1);
  const variance = new Float64Array(size + 1);

  const classify: Classifier = vector => {
    let sum = 0;
    for (let i = 0; i < size; i++) sum += params[i] * vector[i];
    return sum * INPUT_SCALE + params[size];
  };

  for (let step = 1; step <= STEPS; step++) {
    const gradient = params.map(value => value * WEIGHT_DECAY);
    for (const { vector, target, weight } of samples) {
      const error = (1 / (1 + Math.exp(-classify(vector))) - target) * weight;
      for (let i = 0; i < size; i++) gradient[i] += error * vector[i] * INPUT_SCALE;
      gradient[size] += error;
    }
    for (let i = 0; i <= size; i++) {
      mean[i] = 0.9 * mean[i] + 0.1 * gradient[i];
      variance[i] = 0.999 * variance[i] + 0.001 * gradient[i] ** 2;
      const step1 = mean[i] / (1 - 0.9 ** step);
      const step2 = variance[i] / (1 - 0.999 ** step);
      params[i] -= LEARNING_RATE * step1 / (Math.sqrt(step2) + 1e-8);
    }
  }
  return classify;
}
