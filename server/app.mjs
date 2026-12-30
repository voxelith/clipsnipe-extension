import { createHash, timingSafeEqual } from 'node:crypto';
import { createServer } from 'node:http';

const MAX_BODY_BYTES = 2 * 1024 * 1024;
const MAX_IMAGES = 16;
const MAX_TEXT_LENGTH = 1000;
/** Refuse work beyond this, rather than let it pile up. */
const MAX_WAITING = 64;

class HttpError extends Error {
  constructor(status, message) {
    super(message);
    this.status = status;
  }
}

const hash = value => createHash('sha256').update(value).digest();

async function readJson(request) {
  const chunks = [];
  let size = 0;
  for await (const chunk of request) {
    size += chunk.length;
    if (size > MAX_BODY_BYTES) throw new HttpError(413, 'Request too large');
    chunks.push(chunk);
  }
  try {
    return JSON.parse(Buffer.concat(chunks).toString('utf8'));
  } catch {
    throw new HttpError(400, 'Invalid JSON');
  }
}

/** Float32 values, little-endian, as base64. */
const encode = vector => Buffer.from(Float32Array.from(vector).buffer).toString('base64');

/**
 * The HTTP side of the server. Nothing about requests is logged or stored.
 *
 *   GET  /health                        → { variant }
 *   POST /embed { images: [base64] }    → { variant, vectors: [base64 or null] }
 *   POST /embed { text }                → { vectors: [base64] }
 *
 * `embedImages` returns null for images it cannot read.
 */
export function createApp({ password, variant, embedImages, embedText }) {
  const expected = hash(`Bearer ${password}`);

  // The model already uses every core, so run one request at a time.
  let last = Promise.resolve();
  let waiting = 0;
  const enqueue = task => {
    if (waiting >= MAX_WAITING) throw new HttpError(503, 'Too busy');
    waiting++;
    const result = last.then(task).finally(() => { waiting--; });
    last = result.catch(() => {});
    return result;
  };

  const embed = async ({ images, text } = {}) => {
    if (typeof text === 'string' && text.trim() !== '' && text.length <= MAX_TEXT_LENGTH) {
      return { vectors: [encode(await enqueue(() => embedText(text)))] };
    }
    const isValid = Array.isArray(images) && images.length > 0 && images.length <= MAX_IMAGES
      && images.every(image => typeof image === 'string');
    if (!isValid) throw new HttpError(400, 'Send 1 to 16 images, or a text');
    const files = images.map(image => Buffer.from(image, 'base64'));
    const vectors = await enqueue(() => embedImages(files));
    return { variant, vectors: vectors.map(vector => vector && encode(vector)) };
  };

  const handle = async request => {
    if (!timingSafeEqual(hash(request.headers.authorization ?? ''), expected)) {
      throw new HttpError(401, 'Wrong password');
    }
    if (request.method === 'GET' && request.url === '/health') return { variant };
    if (request.method === 'POST' && request.url === '/embed') return embed(await readJson(request) ?? undefined);
    throw new HttpError(404, 'Not found');
  };

  return createServer(async (request, response) => {
    let status = 200;
    let body;
    try {
      body = await handle(request);
    } catch (error) {
      status = error.status ?? 500;
      body = { error: status === 500 ? 'Internal error' : error.message };
      if (status === 500) console.error(error);
      // Do not read the rest of a refused request.
      if (!request.complete) response.setHeader('connection', 'close');
    }
    response.writeHead(status, { 'content-type': 'application/json', 'cache-control': 'no-store' });
    response.end(JSON.stringify(body));
  });
}
