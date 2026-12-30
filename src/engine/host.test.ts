import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { createEngineHost } from './host';

class FakeWorker {
  static all: FakeWorker[] = [];
  onmessage!: (event: { data: unknown }) => void;
  posted: any[] = [];
  terminated = false;
  constructor() { FakeWorker.all.push(this); }
  postMessage(message: unknown) { this.posted.push(message); }
  terminate() { this.terminated = true; }
}

beforeEach(() => {
  FakeWorker.all = [];
  vi.useFakeTimers();
  vi.stubGlobal('Worker', FakeWorker);
  vi.stubGlobal('browser', { runtime: { getURL: (path: string) => path } });
});
afterEach(() => vi.useRealTimers());

it('restarts a worker that stops responding', async () => {
  const engine = createEngineHost();
  const stuck = engine.embedText('cat', null).catch(error => error.message);

  await vi.advanceTimersByTimeAsync(80_000);
  FakeWorker.all[0].onmessage({ data: { status: { state: 'loading', progress: 50 } } });
  await vi.advanceTimersByTimeAsync(80_000);
  expect(FakeWorker.all[0].terminated).toBe(false); // Still making progress.

  await vi.advanceTimersByTimeAsync(20_000);
  expect(await stuck).toMatch(/stopped responding/);
  expect((await engine.getStatus()).state).toBe('error');

  const retry = engine.embedText('cat', null);
  const { id } = FakeWorker.all[1].posted[0];
  FakeWorker.all[1].onmessage({ data: { id, result: [1] } });
  expect(await retry).toEqual([1]);
});

it('frees the model when idle', async () => {
  const engine = createEngineHost();
  const request = engine.embedText('cat', null);
  FakeWorker.all[0].onmessage({ data: { id: FakeWorker.all[0].posted[0].id, result: [1] } });
  await request;
  await vi.advanceTimersByTimeAsync(6 * 60_000);
  expect(FakeWorker.all[0].terminated).toBe(true);
  expect((await engine.getStatus()).state).toBe('idle');
});
