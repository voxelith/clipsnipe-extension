type Vector = ArrayLike<number>;

/** Weights followed by the bias. Positive scores mean "hide". */
export type ClassifierParams = Float64Array;

export interface TrainingSet {
  vectors: Vector[];
  hide: boolean;
  /** Combined influence of the whole set, however many vectors it has. */
  weight: number;
}

const STEPS = 150;
const LEARNING_RATE = 0.02;
const WEIGHT_DECAY = 1e-3;
/** Values in a normalized 512-dimensional vector are tiny; scaling them speeds up training. */
const INPUT_SCALE = 10;

export function classify(params: ClassifierParams, vector: Vector): number {
  const size = params.length - 1;
  let sum = 0;
  for (let i = 0; i < size; i++) sum += params[i] * vector[i];
  return sum * INPUT_SCALE + params[size];
}

/** Trains logistic regression on CLIP embeddings, with the Adam optimizer. Deterministic. */
export function trainClassifier(sets: TrainingSet[]): ClassifierParams {
  const samples = sets.flatMap(({ vectors, hide, weight }) => vectors.map(vector => ({
    vector: Float64Array.from(vector),
    target: hide ? 1 : 0,
    weight: weight / vectors.length,
  })));
  const size = samples[0].vector.length;
  const params = new Float64Array(size + 1);
  const mean = new Float64Array(size + 1);
  const variance = new Float64Array(size + 1);

  for (let step = 1; step <= STEPS; step++) {
    const gradient = params.map(value => value * WEIGHT_DECAY);
    for (const { vector, target, weight } of samples) {
      const error = (1 / (1 + Math.exp(-classify(params, vector))) - target) * weight;
      const scaled = error * INPUT_SCALE;
      for (let i = 0; i < size; i++) gradient[i] += scaled * vector[i];
      gradient[size] += error;
    }
    const meanCorrection = 1 - 0.9 ** step;
    const varianceCorrection = 1 - 0.999 ** step;
    for (let i = 0; i <= size; i++) {
      mean[i] = 0.9 * mean[i] + 0.1 * gradient[i];
      variance[i] = 0.999 * variance[i] + 0.001 * gradient[i] ** 2;
      params[i] -= LEARNING_RATE * (mean[i] / meanCorrection) / (Math.sqrt(variance[i] / varianceCorrection) + 1e-8);
    }
  }
  return params;
}
