import { classify, trainClassifier, type ClassifierParams, type TrainingSet } from './classifier';
import { median, similarity, standardize, type Vector } from './vectors';

/**
 * The smart mode asks whether an image is more like what should be hidden than
 * like ordinary things, using a reference set of ordinary images and words.
 */
export interface Reference {
  images: Vector[];
  words: Vector[];
}

/** How a phrase scores on ordinary images, which differs a lot between phrases. */
interface Phrase {
  vector: Vector;
  typical: number;
  spread: number;
  /** Indices of reference words with a clearly different meaning. */
  rivals: number[];
}

/** Plain data, so that it can be stored. */
export interface SmartModel {
  phrases: Phrase[];
  /** Refines the phrases with the labelled images. */
  refinement: ClassifierParams | null;
  /** Influence of the refinement, which grows with the number of labels. */
  refinementWeight: number;
  /** Recognizes images to hide that the phrases do not describe. */
  exampleClassifier: ClassifierParams | null;
  labels: Array<{ vector: Vector; allow: boolean }>;
}

export interface SmartExamples {
  phrases: Vector[];
  hide: Vector[];
  allow: Vector[];
}

// These were tuned on 27 phrases and 900 photos of 111 kinds.
const PHRASE_THRESHOLD = 2;
const RIVAL_WEIGHT = 60;
/** Words whose scores correlate more than this with a phrase's are related to it, not rivals. */
const RELATED_CORRELATION = 0.5;
const CLASSIFIER_WEIGHT = 2;
const LABELS_FOR_HALF_WEIGHT = 10;
/** Reference images this similar to an example to hide do not count as ordinary. */
const RELATED_IMAGE = 0.75;
/** An image this similar to a labelled one gets the same label. */
const SAME_SUBJECT = 0.95;

interface WordScores {
  /** For each image, its similarity to every word. */
  byImage: number[][];
  /** For each word, its standardized similarity to every image. */
  patterns: number[][];
}

const wordScoreCache = new WeakMap<Reference, WordScores>();

/** Takes most of a second, but does not depend on the examples. */
function getWordScores(reference: Reference): WordScores {
  let scores = wordScoreCache.get(reference);
  if (!scores) {
    const byImage = reference.images.map(image => reference.words.map(word => similarity(image, word)));
    const patterns = reference.words.map((_, i) => standardize(byImage.map(row => row[i])));
    scores = { byImage, patterns };
    wordScoreCache.set(reference, scores);
  }
  return scores;
}

function calibratePhrase(vector: Vector, images: Vector[], wordPatterns: number[][]): Phrase {
  const scores = images.map(image => similarity(image, vector));
  const typical = median(scores);
  // The median absolute deviation, scaled to match a standard deviation, ignores
  // the reference images that do show the phrase.
  const spread = 1.4826 * median(scores.map(score => Math.abs(score - typical))) || 1;
  const pattern = standardize(scores);
  const rivals = wordPatterns.flatMap((wordPattern, i) => (
    similarity(wordPattern, pattern) < RELATED_CORRELATION ? [i] : []
  ));
  return { vector, typical, spread, rivals };
}

/** Positive if the image fits one of the phrases. `wordScores` are its similarities to the reference words. */
function scorePhrases(phrases: Phrase[], vector: Vector, wordScores: number[]): number {
  return Math.max(...phrases.map(phrase => {
    const score = similarity(vector, phrase.vector);
    const standsOut = (score - phrase.typical) / phrase.spread;
    const bestRival = phrase.rivals.reduce((best, i) => Math.max(best, wordScores[i]), -Infinity);
    const beatsRivals = bestRival === -Infinity ? 0 : RIVAL_WEIGHT * (score - bestRival);
    return standsOut + beatsRivals - PHRASE_THRESHOLD;
  }));
}

/** Trains with both sides weighing the same, and every non-empty set within a side too. */
function trainBalanced(hide: Vector[][], show: Vector[][]): ClassifierParams | null {
  const toSets = (groups: Vector[][], isHide: boolean): TrainingSet[] => groups
    .filter(vectors => vectors.length > 0)
    .map((vectors, _, { length }) => ({ vectors, hide: isHide, weight: 0.5 / length }));
  const hideSets = toSets(hide, true);
  const showSets = toSets(show, false);
  return hideSets.length > 0 && showSets.length > 0 ? trainClassifier([...hideSets, ...showSets]) : null;
}

export function trainSmartModel(examples: SmartExamples, reference: Reference): SmartModel {
  const { images, words } = reference;
  const { hide, allow } = examples;
  const labelCount = hide.length + allow.length;
  // Without phrases, words play no part.
  const wordScores = examples.phrases.length > 0 ? getWordScores(reference) : null;
  const phrases = wordScores
    ? examples.phrases.map(vector => calibratePhrase(vector, images, wordScores.patterns))
    : [];

  const matching: Vector[] = [];
  const ordinary: Vector[] = [];
  images.forEach((image, i) => {
    if (wordScores && scorePhrases(phrases, image, wordScores.byImage[i]) > 0) matching.push(image);
    else if (hide.every(example => similarity(example, image) < RELATED_IMAGE)) ordinary.push(image);
  });
  const undescribed = hide.filter(vector => (
    phrases.length === 0 || scorePhrases(phrases, vector, words.map(word => similarity(vector, word))) <= 0
  ));

  return {
    phrases,
    // Reference images that fit the phrases count as examples too. Otherwise a few
    // labels would teach it to reject everything else the phrases mean.
    refinement: phrases.length > 0 && labelCount > 0 ? trainBalanced([hide, matching], [allow, ordinary]) : null,
    refinementWeight: CLASSIFIER_WEIGHT * labelCount / (labelCount + LABELS_FOR_HALF_WEIGHT),
    exampleClassifier: trainBalanced([undescribed], [allow, ordinary]),
    labels: [
      ...hide.map(vector => ({ vector, allow: false })),
      ...allow.map(vector => ({ vector, allow: true })),
    ],
  };
}

/** `strictness` shifts the decision: positive hides more, negative hides less. */
export function isHiddenBySmartModel(
  { phrases, refinement, refinementWeight, exampleClassifier, labels }: SmartModel,
  vector: Vector,
  words: Vector[],
  strictness = 0,
): boolean {
  // The user has already decided about this image, or one nearly identical to it.
  let closest = { score: SAME_SUBJECT, allow: null as boolean | null };
  for (const label of labels) {
    const score = similarity(vector, label.vector);
    if (score >= closest.score) closest = { score, allow: label.allow };
  }
  if (closest.allow !== null) return !closest.allow;

  const scores = [];
  if (phrases.length > 0) {
    const wordScores = words.map(word => similarity(vector, word));
    const refined = refinement ? refinementWeight * classify(refinement, vector) : 0;
    scores.push(scorePhrases(phrases, vector, wordScores) + refined);
  }
  if (exampleClassifier) scores.push(CLASSIFIER_WEIGHT * classify(exampleClassifier, vector));
  return scores.some(score => score + strictness > 0);
}
