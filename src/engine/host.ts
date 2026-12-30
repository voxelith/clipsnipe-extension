import type { Server } from '@/utils/server';
import type { EngineRequest, EngineStatus, ImageResult, WorkerInput, WorkerOutput } from './protocol';

// The loaded model takes a few hundred MB, so free it when nothing needs it.
const IDLE_TIMEOUT_MS = 5 * 60_000;
/** Working or downloading, the worker reports often. Silence means it is stuck. */
const STALL_TIMEOUT_MS = 90_000;
/** Firefox stops a background page after 30 s in which no browser API was used. */
const KEEP_ALIVE_MS = 10_000;

/**
 * Owns the CLIP worker. Runs in a context that is allowed to create workers:
 * the offscreen document in Chrome, the background page in Firefox.
 */
export function createEngineHost() {
  let worker: Worker | null = null;
  let status: EngineStatus = { state: 'idle' };
  let timer: ReturnType<typeof setTimeout> | undefined;
  let keepAlive: ReturnType<typeof setInterval> | undefined;
  let nextId = 0;
  const pending = new Map<number, { resolve: (value: any) => void; reject: (error: Error) => void }>();

  const stop = (reason: string) => {
    worker?.terminate();
    worker = null;
    clearInterval(keepAlive);
    pending.forEach(({ reject }) => reject(new Error(reason)));
    pending.clear();
  };

  const fail = (message: string) => {
    stop(message);
    status = { state: 'error', message };
  };

  const resetTimer = () => {
    clearTimeout(timer);
    timer = pending.size > 0
      ? setTimeout(() => fail('The CLIP engine stopped responding'), STALL_TIMEOUT_MS)
      : setTimeout(() => {
        stop('Engine idle');
        status = { state: 'idle' };
      }, IDLE_TIMEOUT_MS);
  };

  const start = () => {
    const created = new Worker(browser.runtime.getURL('/clip-worker.js' as any));
    created.onmessage = ({ data }: MessageEvent<WorkerOutput>) => {
      if ('status' in data) {
        status = data.status;
        resetTimer();
        return;
      }
      const request = pending.get(data.id);
      pending.delete(data.id);
      if ('error' in data) request?.reject(new Error(data.error));
      else request?.resolve(data.result);
      resetTimer();
    };
    // Being stopped would lose the loaded model, or a download that is under way.
    if (import.meta.env.FIREFOX) {
      keepAlive = setInterval(() => { void browser.runtime.getPlatformInfo(); }, KEEP_ALIVE_MS);
    }
    created.onerror = event => fail(event.message || 'The CLIP engine crashed');
    return created;
  };

  const send = <T>(request: EngineRequest): Promise<T> => new Promise((resolve, reject) => {
    worker ??= start();
    const id = nextId++;
    pending.set(id, { resolve, reject });
    worker.postMessage({ id, request } satisfies WorkerInput);
    if (pending.size === 1) resetTimer();
  });

  return {
    embedImage: (url: string, thumbnail: boolean, server: Server | null) =>
      send<ImageResult>({ type: 'embedImage', url, thumbnail, server }),
    embedText: (text: string, server: Server | null) => send<number[]>({ type: 'embedText', text, server }),
    getStatus: async () => status,
  };
}

export type Engine = ReturnType<typeof createEngineHost>;
