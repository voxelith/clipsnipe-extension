// The Dockerfile uses this to put the model in the image.
import { loadModel } from './model.mjs';

await loadModel();
