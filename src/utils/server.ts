/** A server that runs CLIP instead of this device. See the server folder. */
export interface Server {
  url: string;
  password: string;
}

const TIMEOUT_MS = 20_000;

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

async function request({ url, password }: Server, path: string, body?: unknown): Promise<any> {
  let response: Response;
  try {
    response = await fetch(url + path, {
      method: body === undefined ? 'GET' : 'POST',
      headers: { authorization: `Bearer ${password}`, 'content-type': 'application/json' },
      body: body === undefined ? undefined : JSON.stringify(body),
      credentials: 'omit',
      redirect: 'error',
      signal: AbortSignal.timeout(TIMEOUT_MS),
    });
  } catch {
    throw new Error('Could not reach your server');
  }
  if (response.status === 401) throw new Error('Your server refused the password');
  if (!response.ok) throw new Error(`Your server answered with error ${response.status}`);
  try {
    return await response.json();
  } catch {
    throw new Error('Your server sent an unexpected answer');
  }
}

const toVector = (base64: string): number[] => {
  const bytes = Uint8Array.from(atob(base64), char => char.charCodeAt(0));
  return Array.from(new Float32Array(bytes.buffer));
};

export async function checkServer(server: Server) {
  const { variant } = await request(server, '/health');
  if (typeof variant !== 'string') throw new Error('Something else answered at this address');
}

/** Takes base64 image files. A vector is null if the server could not read the image. */
export async function embedImagesOnServer(server: Server, images: string[]): Promise<{ variant: string, vectors: Array<number[] | null> }> {
  const { variant, vectors } = await request(server, '/embed', { images });
  return { variant, vectors: vectors.map((vector: string | null) => vector && toVector(vector)) };
}

export async function embedTextOnServer(server: Server, text: string): Promise<number[]> {
  const { vectors } = await request(server, '/embed', { text });
  return toVector(vectors[0]);
}
