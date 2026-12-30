import { afterAll, beforeAll, expect, it, vi } from 'vitest';
import { createApp } from './app.mjs';

const password = 'correct horse battery staple';
let release = null;
const app = createApp({
  password,
  variant: 'model:fp32',
  embedImages: async files => files.map(file => (file.length === 0 ? null : [file[0], 0.5])),
  embedText: async text => {
    if (text === 'wait') await new Promise(resolve => { release = resolve; });
    if (text === 'crash') throw new Error('secret detail');
    return [text.length];
  },
});
let url;
beforeAll(async () => {
  await new Promise(resolve => app.listen(0, '127.0.0.1', resolve));
  url = `http://127.0.0.1:${app.address().port}`;
});
afterAll(() => app.close());

const call = async (path, body, key = password) => {
  const response = await fetch(url + path, {
    method: body === undefined ? 'GET' : 'POST',
    headers: key === null ? {} : { authorization: `Bearer ${key}` },
    body: typeof body === 'string' ? body : JSON.stringify(body),
  });
  return { status: response.status, body: await response.json() };
};
const decode = text => Array.from(new Float32Array(new Uint8Array(Buffer.from(text, 'base64')).buffer));

it('requires the password', async () => {
  expect((await call('/health', undefined, null)).status).toBe(401);
  expect((await call('/embed', { text: 'cat' }, 'wrong')).status).toBe(401);
  expect(await call('/health')).toEqual({ status: 200, body: { variant: 'model:fp32' } });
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
