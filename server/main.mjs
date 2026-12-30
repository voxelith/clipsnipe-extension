import { createApp } from './app.mjs';
import { loadModel } from './model.mjs';

// The Dockerfile uses this to put the model in the image.
if (process.argv.includes('--download')) {
  await loadModel();
  process.exit();
}

const { PASSWORD = '', PORT = '8080', HOST = '0.0.0.0' } = process.env;
if (PASSWORD.length < 20) {
  console.error('Set PASSWORD to at least 20 characters. "openssl rand -hex 24" makes a good one.');
  process.exit(1);
}

const app = createApp({ password: PASSWORD, ...await loadModel() });
app.listen(Number(PORT), HOST, () => console.log(`Ready on port ${PORT}`));
for (const signal of ['SIGINT', 'SIGTERM']) process.on(signal, () => process.exit());
