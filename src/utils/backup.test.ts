import { describe, expect, it, vi } from 'vitest';

vi.mock('./db', () => ({ db: {} }));
vi.mock('./messaging', () => ({ sendMessage: vi.fn() }));
const { parseBackup } = await import('./backup');

const vector = Array.from({ length: 512 }, (_, i) => i / 512);
const backup = () => ({
  app: 'ClipSnipe',
  format: 1,
  createdAt: '2026-01-02T03:04:05.000Z',
  settings: { imageThreshold: 0.7, textThreshold: 0.23, hideUnchecked: false },
  collections: [{ id: 'c', type: 'smart', metadata: { name: 'dogs' }, enabled: false, strictness: 0.5 }],
  examples: [
    { id: 't', collectionId: 'c', kind: 'text', text: 'dogs', vector, phraseVector: vector },
    { id: 'i', collectionId: 'c', kind: 'image', allow: true, thumbnail: 'data:image/jpeg;base64,AA', variant: 'm:q8', vector },
  ] as any[],
});
const parse = (data: unknown) => parseBackup(JSON.stringify(data));

describe('parseBackup', () => {
  it('keeps everything in a valid backup', () => {
    expect(parse(backup())).toEqual(backup());
  });

  it('rejects other files and newer formats', () => {
    expect(() => parseBackup('hello')).toThrow('not a ClipSnipe backup');
    expect(() => parse(null)).toThrow('not a ClipSnipe backup');
    expect(() => parse({ collections: [] })).toThrow('not a ClipSnipe backup');
    expect(() => parse({ ...backup(), format: 2 })).toThrow('newer version');
  });

  it.each([
    ['a short vector', { vector: [1, 2] }],
    ['a vector with gaps', { vector: vector.map((value, i) => (i === 3 ? null : value)) }],
    ['a remote thumbnail', { thumbnail: 'https://example.com/track.png' }],
    ['a missing id', { id: undefined }],
    ['an unknown kind', { kind: 'video' }],
  ])('rejects %s', (_, changes) => {
    const data = backup();
    Object.assign(data.examples[1], changes);
    expect(() => parse(data)).toThrow('damaged');
  });

  it('rejects unknown collection types', () => {
    const data = backup();
    data.collections[0].type = 'other';
    expect(() => parse(data)).toThrow('damaged');
  });

  it('drops unknown fields and examples without a collection', () => {
    const data = backup() as any;
    data.settings.preview = true;
    data.collections[0].extra = 1;
    data.examples.push({ ...data.examples[0], id: 'x', collectionId: 'gone' });
    expect(parse(data)).toEqual(backup());
  });
});
