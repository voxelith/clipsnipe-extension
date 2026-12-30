import { mkdirSync } from 'node:fs';
import { createApp } from './app.mjs';
import { loadModel } from './model.mjs';
import { openStore } from './store.mjs';

const { INVITE_CODE = '', PORT = '8080', HOST = '0.0.0.0', DATA = 'data' } = process.env;
if (INVITE_CODE.length < 16) {
  console.error('Set INVITE_CODE to at least 16 characters. "openssl rand -hex 12" makes a good one.');
  process.exit(1);
}

mkdirSync(DATA, { recursive: true });
const store = openStore(`${DATA}/clipsnipe.db`);
const app = createApp({ inviteCode: INVITE_CODE, store, ...await loadModel() });
app.listen(Number(PORT), HOST, () => console.log(`Ready on port ${PORT}`));
for (const signal of ['SIGINT', 'SIGTERM']) {
  process.on(signal, () => {
    store.close();
    process.exit();
  });
}
