import { createHash, randomBytes, scrypt, timingSafeEqual } from 'node:crypto';
import { promisify } from 'node:util';

const { DatabaseSync } = process.getBuiltinModule('node:sqlite');
const hashPassword = promisify(scrypt);
const HASH_BYTES = 32;
const PAGE_BYTES = 1024 * 1024;

const newToken = () => randomBytes(32).toString('base64url');
const hashToken = token => createHash('sha256').update(token).digest('base64');

/** Accounts, and the items they sync. Items are opaque to the server. */
export function openStore(path) {
  const db = new DatabaseSync(path);
  db.exec(`
    PRAGMA journal_mode = WAL;
    PRAGMA foreign_keys = ON;
    CREATE TABLE IF NOT EXISTS accounts (
      id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE, salt BLOB NOT NULL, hash BLOB NOT NULL,
      revision INTEGER NOT NULL DEFAULT 0
    );
    -- One per signed-in device. Only a hash is kept, so a leaked database lets nobody in.
    CREATE TABLE IF NOT EXISTS sessions (
      token TEXT PRIMARY KEY, id INTEGER NOT NULL,
      account INTEGER NOT NULL REFERENCES accounts ON DELETE CASCADE
    );
    -- A null value marks something deleted, so that other devices delete it too.
    CREATE TABLE IF NOT EXISTS items (
      account INTEGER NOT NULL REFERENCES accounts ON DELETE CASCADE,
      key TEXT NOT NULL, value TEXT, revision INTEGER NOT NULL, session INTEGER NOT NULL,
      PRIMARY KEY (account, key)
    );
    CREATE INDEX IF NOT EXISTS items_by_revision ON items (account, revision);
  `);

  const transaction = task => {
    db.exec('BEGIN IMMEDIATE');
    try {
      const result = task();
      db.exec('COMMIT');
      return result;
    } catch (error) {
      db.exec('ROLLBACK');
      throw error;
    }
  };

  const findAccount = db.prepare('SELECT * FROM accounts WHERE name = ?');
  const addSession = account => {
    const token = newToken();
    // Random rather than counted, so that a new device never gets the id of an old one.
    db.prepare('INSERT INTO sessions (token, id, account) VALUES (?, ?, ?)')
      .run(hashToken(token), randomBytes(6).readUIntBE(0, 6), account);
    return token;
  };

  return {
    close: () => db.close(),

    /** Returns a token for the device, or null if the name is taken. */
    async createAccount(name, password) {
      const salt = randomBytes(16);
      const hash = await hashPassword(password, salt, HASH_BYTES);
      return transaction(() => {
        if (findAccount.get(name)) return null;
        const { lastInsertRowid } = db.prepare('INSERT INTO accounts (name, salt, hash) VALUES (?, ?, ?)')
          .run(name, salt, hash);
        return addSession(lastInsertRowid);
      });
    },

    /** Returns a token for the device, or null if the name or password is wrong. */
    async signIn(name, password) {
      const account = findAccount.get(name);
      // Takes as long for unknown names, so that they cannot be told apart.
      const hash = await hashPassword(password, account?.salt ?? Buffer.alloc(16), HASH_BYTES);
      return account && timingSafeEqual(hash, account.hash) ? addSession(account.id) : null;
    },

    signOut: token => { db.prepare('DELETE FROM sessions WHERE token = ?').run(hashToken(token)); },

    /** Returns { id, account }, or undefined if the token is not valid. */
    findSession: token => db.prepare('SELECT id, account FROM sessions WHERE token = ?').get(hashToken(token)),

    /** Signs every device out. Returns false if there is no such account. */
    async setPassword(name, password) {
      const salt = randomBytes(16);
      const hash = await hashPassword(password, salt, HASH_BYTES);
      return transaction(() => {
        const account = findAccount.get(name);
        if (!account) return false;
        db.prepare('UPDATE accounts SET salt = ?, hash = ? WHERE id = ?').run(salt, hash, account.id);
        db.prepare('DELETE FROM sessions WHERE account = ?').run(account.id);
        return true;
      });
    },

    listAccounts: () => db.prepare('SELECT name FROM accounts ORDER BY name').all().map(({ name }) => name),
    deleteAccount: name => db.prepare('DELETE FROM accounts WHERE name = ?').run(name).changes > 0,

    /** What other devices changed after `since`. Call again from `revision` while there is more. */
    getChanges({ id, account }, since) {
      return transaction(() => {
        const items = [];
        let bytes = 0;
        const rows = db.prepare(
          'SELECT key, value, revision FROM items WHERE account = ? AND revision > ? AND session != ? ORDER BY revision',
        ).iterate(account, since, id);
        for (const { key, value, revision } of rows) {
          items.push({ key, value: value === null ? null : JSON.parse(value) });
          bytes += value?.length ?? 0;
          if (bytes >= PAGE_BYTES) return { items, revision, more: true };
        }
        const { revision } = db.prepare('SELECT revision FROM accounts WHERE id = ?').get(account);
        return { items, revision, more: false };
      });
    },

    saveChanges({ id, account }, changes) {
      transaction(() => {
        const next = db.prepare('UPDATE accounts SET revision = revision + 1 WHERE id = ? RETURNING revision');
        const save = db.prepare(`
          INSERT INTO items (account, key, value, revision, session) VALUES (?, ?, ?, ?, ?)
          ON CONFLICT DO UPDATE SET value = excluded.value, revision = excluded.revision, session = excluded.session`);
        for (const { key, value } of changes) {
          save.run(account, key, value === null ? null : JSON.stringify(value), next.get(account).revision, id);
        }
      });
    },
  };
}
