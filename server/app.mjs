import { createHash, timingSafeEqual } from 'node:crypto';
import { createServer } from 'node:http';

const MAX_BODY_BYTES = 2 * 1024 * 1024;
const MAX_IMAGES = 16;
const MAX_TEXT_LENGTH = 1000;
const MAX_CHANGES = 1000;
const MIN_PASSWORD_LENGTH = 10;
/** Wrong passwords per account name, before making the sender wait. */
const MAX_FAILURES = 10;
const FAILURE_WINDOW_MS = 15 * 60_000;
const MAX_TRACKED_NAMES = 1000;
/** Refuse work beyond this, rather than let it pile up. */
const MAX_WAITING = 64;

class HttpError extends Error {
  constructor(status, message) {
    super(message);
    this.status = status;
  }
}

const hash = value => createHash('sha256').update(value).digest();

async function readJson(request, maxBytes = MAX_BODY_BYTES) {
  const chunks = [];
  let size = 0;
  for await (const chunk of request) {
    size += chunk.length;
    if (size > maxBytes) throw new HttpError(413, 'Request too large');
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

/** Slows down guessing. Kept in memory, so a restart forgets it. */
function createFailureLimit() {
  const failures = new Map();
  const find = key => {
    const entry = failures.get(key);
    if (entry && Date.now() - entry.since < FAILURE_WINDOW_MS) return entry;
    failures.delete(key);
    return null;
  };
  return {
    check(key) {
      if ((find(key)?.count ?? 0) >= MAX_FAILURES) throw new HttpError(429, 'Too many wrong attempts. Try again in 15 minutes');
    },
    add(key) {
      const entry = find(key);
      if (entry) {
        entry.count++;
        return;
      }
      if (failures.size >= MAX_TRACKED_NAMES) failures.delete(failures.keys().next().value);
      failures.set(key, { count: 1, since: Date.now() });
    },
    clear: key => failures.delete(key),
  };
}

function readCredentials(body) {
  const { name, password } = body ?? {};
  if (typeof name !== 'string' || typeof password !== 'string' || password.length > 1000) {
    throw new HttpError(400, 'Send a name and password');
  }
  const trimmed = name.trim().toLowerCase();
  if (trimmed === '' || trimmed.length > 64) throw new HttpError(400, 'Use a name of 1 to 64 characters');
  return { name: trimmed, password };
}

/**
 * The HTTP side of the server. Nothing about requests is logged.
 *
 *   POST   /accounts { name, password, invite }  → { token }
 *   POST   /sessions { name, password }          → { token }
 *
 * The others need the token, as "Authorization: Bearer …":
 *
 *   DELETE /sessions                             signs the device out
 *   GET    /changes?since=0                      → { items: [{ key, value }], revision, more }
 *   POST   /changes { changes: [{ key, value }] }   (a null value deletes)
 *   POST   /embed { images: [base64] }           → { variant, vectors: [base64 or null] }
 *   POST   /embed { text }                       → { vectors: [base64] }
 *
 * `embedImages` returns null for images it cannot read.
 */
export function createApp({ inviteCode, store, variant, embedImages, embedText }) {
  const expectedInvite = hash(inviteCode);
  const failures = createFailureLimit();

  const signUp = async body => {
    const { name, password } = readCredentials(body);
    failures.check('invite');
    if (typeof body.invite !== 'string' || !timingSafeEqual(hash(body.invite.trim()), expectedInvite)) {
      failures.add('invite');
      throw new HttpError(403, 'Wrong invite code');
    }
    if (password.length < MIN_PASSWORD_LENGTH) {
      throw new HttpError(400, `Use a password of at least ${MIN_PASSWORD_LENGTH} characters`);
    }
    const token = await store.createAccount(name, password);
    if (token === null) throw new HttpError(409, 'That name is taken');
    return { token };
  };

  const signIn = async body => {
    const { name, password } = readCredentials(body);
    const key = `name:${name}`;
    failures.check(key);
    // Counted before the slow check, so that guesses sent at the same time count too.
    failures.add(key);
    const token = await store.signIn(name, password);
    if (token === null) throw new HttpError(403, 'Wrong name or password');
    failures.clear(key);
    return { token };
  };

  const saveChanges = (session, { changes } = {}) => {
    const isValid = Array.isArray(changes) && changes.length <= MAX_CHANGES && changes.every(change => (
      typeof change?.key === 'string' && change.key.length <= 200
      && (change.value === null || typeof change.value === 'object')
    ));
    if (!isValid) throw new HttpError(400, 'Invalid changes');
    store.saveChanges(session, changes);
    return {};
  };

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
    const { pathname, searchParams } = new URL(request.url, 'http://server');
    const route = `${request.method} ${pathname}`;
    if (route === 'POST /accounts') return signUp(await readJson(request, 10_000));
    if (route === 'POST /sessions') return signIn(await readJson(request, 10_000));

    const token = /^Bearer (.+)$/.exec(request.headers.authorization ?? '')?.[1];
    const session = token && store.findSession(token);
    if (!session) throw new HttpError(401, 'Not signed in');
    switch (route) {
      case 'DELETE /sessions':
        store.signOut(token);
        return {};
      case 'GET /changes': {
        const since = Number(searchParams.get('since'));
        if (!Number.isSafeInteger(since) || since < 0) throw new HttpError(400, 'Invalid revision');
        return store.getChanges(session, since);
      }
      case 'POST /changes': return saveChanges(session, await readJson(request) ?? undefined);
      case 'POST /embed': return embed(await readJson(request) ?? undefined);
      default: throw new HttpError(404, 'Not found');
    }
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
