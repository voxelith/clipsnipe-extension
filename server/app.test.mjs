import { afterAll, beforeAll, expect, it, vi } from 'vitest';
import { createApp } from './app.mjs';
import { openStore } from './store.mjs';

const inviteCode = 'an invite code';
const password = 'correct horse';
let release = null;
const store = openStore(':memory:');
const app = createApp({
  inviteCode,
  store,
  variant: 'model:fp32',
  embedImages: async files => files.map(file => (file.length === 0 ? null : [file[0], 0.5])),
  embedText: async text => {
    if (text === 'wait') await new Promise(resolve => { release = resolve; });
    if (text === 'crash') throw new Error('secret detail');
    return [text.length];
  },
});
let url;
let token;
const call = async (path, body, key = token, method = body === undefined ? 'GET' : 'POST') => {
  const response = await fetch(url + path, {
    method,
    headers: key === null ? {} : { authorization: `Bearer ${key}` },
    body: body === undefined || typeof body === 'string' ? body : JSON.stringify(body),
  });
  return { status: response.status, body: await response.json() };
};
const signUp = async name => (await call('/accounts', { name, password, invite: inviteCode }, null)).body.token;
const signIn = async name => (await call('/sessions', { name, password }, null)).body.token;
const decode = text => Array.from(new Float32Array(new Uint8Array(Buffer.from(text, 'base64')).buffer));

beforeAll(async () => {
  await new Promise(resolve => app.listen(0, '127.0.0.1', resolve));
  url = `http://127.0.0.1:${app.address().port}`;
  token = await signUp('me');
});
afterAll(() => app.close());

it('requires a token', async () => {
  for (const key of [null, 'wrong', password]) {
    expect((await call('/embed', { text: 'cat' }, key)).status).toBe(401);
    expect((await call('/changes?since=0', undefined, key)).status).toBe(401);
  }
});

it('creates accounts only with the invite code', async () => {
  const create = async changes => (await call('/accounts', { name: 'new', password, invite: inviteCode, ...changes }, null)).status;
  expect(await create({ invite: 'wrong' })).toBe(403);
  expect(await create({ invite: undefined })).toBe(403);
  expect(await create({ password: 'short' })).toBe(400);
  expect(await create({ name: ' ' })).toBe(400);
  expect(await create({ name: ' ME ' })).toBe(409);
  expect(await create({})).toBe(200);
});

it('signs in and out', async () => {
  const other = await signIn('Me');
  expect((await call('/changes?since=0', undefined, other)).status).toBe(200);
  expect((await call('/sessions', undefined, other, 'DELETE')).status).toBe(200);
  expect((await call('/changes?since=0', undefined, other)).status).toBe(401);
  expect((await call('/changes?since=0')).status).toBe(200);
});

it('stops guessing, also when done all at once', async () => {
  await signUp('target');
  const guess = async () => (await call('/sessions', { name: 'target', password: 'wrong guess' }, null)).status;
  const statuses = await Promise.all(Array.from({ length: 15 }, guess));
  expect(statuses.filter(status => status === 403)).toHaveLength(10);
  expect(statuses.filter(status => status === 429)).toHaveLength(5);
  expect(await signIn('target')).toBe(undefined);
  expect(await signIn('me')).toBeTruthy();
});

it('gives changes to the other devices of the same account only', async () => {
  const [one, stranger] = [await signUp('sync'), await signUp('stranger')];
  const two = await signIn('sync');
  await call('/changes', { changes: [{ key: 'a', value: { n: 1 } }, { key: 'b', value: { n: 2 } }] }, one);
  const { body } = await call('/changes?since=0', undefined, two);
  expect(body).toEqual({ items: [{ key: 'a', value: { n: 1 } }, { key: 'b', value: { n: 2 } }], revision: 2, more: false });
  expect((await call('/changes?since=0', undefined, one)).body.items).toEqual([]);
  expect((await call('/changes?since=0', undefined, stranger)).body.items).toEqual([]);
  await call('/changes', { changes: [{ key: 'a', value: null }] }, one);
  expect((await call('/changes?since=2', undefined, two)).body.items).toEqual([{ key: 'a', value: null }]);
});

it('splits many changes into pages', async () => {
  const [one, two] = [await signUp('pages'), await signIn('pages')];
  const big = 'x'.repeat(400_000);
  for (let i = 0; i < 7; i++) await call('/changes', { changes: [{ key: `${i}`, value: { big } }] }, one);
  const keys = [];
  for (let since = 0, more = true; more;) {
    const { body } = await call(`/changes?since=${since}`, undefined, two);
    keys.push(body.items.map(({ key }) => key).join(''));
    ({ revision: since, more } = body);
  }
  expect(keys).toEqual(['012', '345', '6']);
});

it('resets passwords and deletes accounts', async () => {
  const device = await signUp('reset');
  expect(await store.setPassword('reset', 'another password')).toBe(true);
  expect((await call('/changes?since=0', undefined, device)).status).toBe(401);
  expect(await signIn('reset')).toBe(undefined);
  expect(store.deleteAccount('reset')).toBe(true);
  expect(store.listAccounts()).not.toContain('reset');
});

it('embeds images and text', async () => {
  const { body } = await call('/embed', { images: [Buffer.from([7]).toString('base64'), ''] });
  expect(body.variant).toBe('model:fp32');
  expect(decode(body.vectors[0])).toEqual([7, 0.5]);
  expect(body.vectors[1]).toBe(null);
  expect(decode((await call('/embed', { text: 'cat' })).body.vectors[0])).toEqual([3]);
});

it('refuses invalid requests', async () => {
  for (const body of ['{', 'null', {}, { images: [] }, { images: [1] }, { images: Array(17).fill('AA==') }, { text: ' ' }]) {
    expect((await call('/embed', body)).status).toBe(400);
  }
  for (const changes of [undefined, [{}], [{ key: 'a' }], [{ key: 'a', value: 1 }]]) {
    expect((await call('/changes', { changes })).status).toBe(400);
  }
  expect((await call('/changes?since=x')).status).toBe(400);
  expect((await call('/other')).status).toBe(404);
});

it('refuses large requests', async () => {
  // The connection may close before the answer arrives.
  const status = await call('/embed', 'x'.repeat(5 * 1024 * 1024)).then(result => result.status, () => 413);
  expect(status).toBe(413);
});

it('hides internal errors, and keeps working after one', async () => {
  expect(await call('/embed', { text: 'crash' })).toEqual({ status: 500, body: { error: 'Internal error' } });
  expect((await call('/embed', { text: 'cat' })).status).toBe(200);
});

it('refuses work when too much is waiting', async () => {
  const first = call('/embed', { text: 'wait' });
  await vi.waitUntil(() => release !== null);
  const waiting = [first, ...Array.from({ length: 69 }, () => call('/embed', { text: 'cat' }))];
  let refused = 0;
  for (const request of waiting) void request.then(({ status }) => { if (status === 503) refused++; });
  await vi.waitUntil(() => refused === 6);
  release();
  const statuses = (await Promise.all(waiting)).map(({ status }) => status);
  expect(statuses.filter(status => status === 200)).toHaveLength(64);
});
