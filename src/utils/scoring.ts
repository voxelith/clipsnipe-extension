import type { Collection, Example, Settings } from './types';

export type Thresholds = Pick<Settings, 'imageThreshold' | 'textThreshold'>;
export type GroupingOptions = Pick<Collection, 'type' | 'padding' | 'splitBelow' | 'allowPadding'>;
type Vector = ArrayLike<number>;
type ExampleVector = Pick<Example, 'id' | 'kind' | 'vector' | 'allow'>;

/** One thing to compare images with: an example, or the average of several. */
export interface Group {
  exampleIds: string[];
  kind: Example['kind'];
  vector: Vector;
  /** Similarity from which an image matches. */
  threshold: number;
}

/** A collection's groups: images to hide, and exceptions to show. */
export interface Matcher {
  type: Collection['type'];
  hide: Group[];
  allow: Group[];
}

export const DEFAULT_PADDING = 0.1;
export const DEFAULT_SPLIT_BELOW = 0.8;

/** Absorbs rounding, so that with no padding a group still matches its own examples. */
const ROUNDING = 0.001;

/** Vectors are normalized, so the dot product is the cosine similarity. */
export function similarity(a: Vector, b: Vector): number {
  let sum = 0;
  for (let i = 0; i < a.length; i++) sum += a[i] * b[i];
  return sum;
}

function average(vectors: Vector[]): number[] {
  const sum = new Array<number>(vectors[0].length).fill(0);
  for (const vector of vectors) {
    for (let i = 0; i < sum.length; i++) sum[i] += vector[i];
  }
  const length = Math.sqrt(similarity(sum, sum));
  return sum.map(value => value / length);
}

/** Similarity between a group's average and its least typical member. */
function tightness(vectors: Vector[]): number {
  const center = average(vectors);
  return Math.min(...vectors.map(vector => similarity(center, vector)));
}

/**
 * Splits vectors into groups whose members all stay within `minTightness` of
 * their group's average. Returns indices. One group is kept if it is tight
 * enough; otherwise the closest groups are merged for as long as that holds.
 */
export function splitIntoGroups(vectors: Vector[], minTightness: number): number[][] {
  const all = vectors.map((_, i) => i);
  if (vectors.length < 2 || tightness(vectors) >= minTightness) return [all];

  let groups = all.map(i => ({ members: [i], center: Array.from(vectors[i]) }));
  let pairs = groups.flatMap((a, i) => groups.slice(i + 1).map(b => ({ a, b, score: similarity(a.center, b.center) })));

  while (pairs.length > 0) {
    const best = pairs.reduce((max, pair) => (pair.score > max.score ? pair : max));
    const members = [...best.a.members, ...best.b.members];
    if (tightness(members.map(i => vectors[i])) < minTightness) {
      pairs = pairs.filter(pair => pair !== best);
      continue;
    }
    const merged = { members, center: average(members.map(i => vectors[i])) };
    const isReplaced = (group: typeof merged) => group === best.a || group === best.b;
    groups = groups.filter(group => !isReplaced(group));
    pairs = pairs.filter(pair => !isReplaced(pair.a) && !isReplaced(pair.b));
    for (const group of groups) {
      pairs.push({ a: group, b: merged, score: similarity(group.center, merged.center) });
    }
    groups.push(merged);
  }
  return groups.map(group => group.members.sort((a, b) => a - b)).sort((a, b) => a[0] - b[0]);
}

/**
 * Turns a collection's examples into the groups that images are compared with.
 *
 * Text and image vectors lie in different regions, so they never share a group.
 * Automatic thresholds need at least two images to measure a spread; a single
 * image, and all text, use the fixed thresholds from the settings.
 */
function buildGroups(
  { type, padding = DEFAULT_PADDING, splitBelow = DEFAULT_SPLIT_BELOW }: GroupingOptions,
  examples: ExampleVector[],
  thresholds: Thresholds,
): Group[] {
  const toGroup = (members: ExampleVector[]): Group => {
    const { kind } = members[0];
    const vectors = members.map(member => member.vector);
    let threshold = kind === 'text' ? thresholds.textThreshold : thresholds.imageThreshold;
    if (kind === 'image' && members.length > 1) threshold = tightness(vectors) - padding - ROUNDING;
    return {
      exampleIds: members.map(member => member.id),
      kind,
      vector: members.length > 1 ? average(vectors) : vectors[0],
      threshold,
    };
  };

  const images = examples.filter(example => example.kind === 'image');
  const texts = examples.filter(example => example.kind === 'text');
  const separate = (items: ExampleVector[]) => items.map(item => toGroup([item]));
  const together = (items: ExampleVector[]) => (items.length > 0 ? [toGroup(items)] : []);

  switch (type) {
    case 'mean':
      return [...together(images), ...together(texts)];
    case 'hybrid': {
      if (images.length === 0) return separate(texts);
      const split = splitIntoGroups(images.map(image => image.vector), splitBelow);
      return [...split.map(members => toGroup(members.map(i => images[i]))), ...separate(texts)];
    }
    case 'min':
    case 'max':
      return separate(examples);
  }
}

export function buildMatcher(options: GroupingOptions, examples: ExampleVector[], thresholds: Thresholds): Matcher {
  const { type } = options;
  return {
    type,
    hide: buildGroups(options, examples.filter(example => !example.allow), thresholds),
    // One average over unrelated exceptions would let almost anything through, so always split them.
    allow: buildGroups(
      { ...options, type: type === 'mean' ? 'hybrid' : type, padding: options.allowPadding },
      examples.filter(example => example.allow),
      thresholds,
    ),
  };
}

/**
 * Whether a collection hides an image: it matches the hide groups (every group
 * for `min`, otherwise any), and no exception applies.
 *
 * An exception only applies if the image is at least as close to it as to
 * anything it should be hidden for. Otherwise a few allowed images would also
 * let through many that were meant to be hidden.
 */
export function isHidden(vector: Vector, { type, hide, allow }: Matcher): boolean {
  const score = (groups: Group[]) => groups.map(group => {
    const value = similarity(vector, group.vector);
    return { value, matches: value >= group.threshold };
  });
  const closest = (scores: ReturnType<typeof score>) =>
    Math.max(-Infinity, ...scores.filter(({ matches }) => matches).map(({ value }) => value));

  const hideScores = score(hide);
  const closestHide = closest(hideScores);
  if (closestHide === -Infinity) return false;
  if (type === 'min' && !hideScores.every(({ matches }) => matches)) return false;
  return closest(score(allow)) < closestHide;
}
