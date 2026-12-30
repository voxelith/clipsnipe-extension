import type { SyncApi } from './sync';

/** An account on the user's own server. See the server folder. */
export interface Account {
  url: string;
  name: string;
  /** Identifies this device. The password is not kept. */
  token: string;
  /** Whether the server runs CLIP, instead of this device. */
  runsModel: boolean;
}

/** What is needed for requests. */
export type Server = Pick<Account, 'url' | 'token'>;

const TIMEOUT_MS = 20_000;

/** The server no longer accepts the token. */
export class SignedOutError extends Error {
  constructor() {
    super('This device was signed out. Press Sign out in the settings, then sign in again');
  }
}

/** Returns the address without a trailing slash. Throws an error that can be shown to the user. */
export function parseServerUrl(input: string): string {
  const text = input.trim();
  let url: URL;
  try {
    url = new URL(/^https?:\/\//i.test(text) ? text : `https://${text}`);
  } catch {
    throw new Error('Enter an address such as https://clip.example.com');
  }
  const isLocal = ['localhost', '127.0.0.1', '[::1]'].includes(url.hostname);
  if (url.protocol !== 'https:' && !isLocal) {
    throw new Error('The address must start with https://, so that nobody can read your images and password on the way.');
  }
  return url.origin + url.pathname.replace(/\/+$/, '');
}

async function request(url: string, method: string, path: string, body?: unknown, token?: string): Promise<any> {
  let response: Response;
  try {
    response = await fetch(url + path, {
      method,
      headers: {
        ...(token && { authorization: `Bearer ${token}` }),
        ...(body !== undefined && { 'content-type': 'application/json' }),
      },
      body: body === undefined ? undefined : JSON.stringify(body),
      cache: 'no-store',
      credentials: 'omit',
      redirect: 'error',
      signal: AbortSignal.timeout(TIMEOUT_MS),
    });
  } catch {
    throw new Error('Could not reach your server');
  }
  if (response.status === 401) throw new SignedOutError();
  const data = await response.json().catch(() => null);
  if (!response.ok) {
    throw new Error(typeof data?.error === 'string' ? data.error : `Your server answered with error ${response.status}`);
  }
  if (data === null) throw new Error('Your server sent an unexpected answer');
  return data;
}

const toVector = (base64: string): number[] => {
  const bytes = Uint8Array.from(atob(base64), char => char.charCodeAt(0));
  return Array.from(new Float32Array(bytes.buffer));
};

export interface Credentials {
  url: string;
  name: string;
  password: string;
  /** Creates an account if present. */
  invite?: string;
}

export async function signIn({ url: input, name, password, invite }: Credentials): Promise<Account> {
  const url = parseServerUrl(input);
  const { token } = await request(
    url, 'POST', invite === undefined ? '/sessions' : '/accounts', { name, password, invite },
  );
  if (typeof token !== 'string') throw new Error('Something else answered at this address');
  return { url, name: name.trim().toLowerCase(), token, runsModel: false };
}

export const signOut = ({ url, token }: Server) => request(url, 'DELETE', '/sessions', undefined, token);

export const createSyncApi = ({ url, token }: Server): SyncApi => ({
  getChanges: since => request(url, 'GET', `/changes?since=${since}`, undefined, token),
  saveChanges: changes => request(url, 'POST', '/changes', { changes }, token),
});

/** Takes base64 image files. A vector is null if the server could not read the image. */
export async function embedImagesOnServer(
  { url, token }: Server, images: string[],
): Promise<{ variant: string, vectors: Array<number[] | null> }> {
  const { variant, vectors } = await request(url, 'POST', '/embed', { images }, token);
  return { variant, vectors: vectors.map((vector: string | null) => vector && toVector(vector)) };
}

export async function embedTextOnServer({ url, token }: Server, text: string): Promise<number[]> {
  const { vectors } = await request(url, 'POST', '/embed', { text }, token);
  return toVector(vectors[0]);
}
