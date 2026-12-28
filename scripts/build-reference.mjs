/**
 * Builds the reference set in public/reference: CLIP embeddings of ordinary
 * images and words, which images are compared with to decide what stands out.
 *
 *   node scripts/build-reference.mjs <work folder> [q8|fp32|words ...]
 *
 * Images are a sample of the Open Images validation set (CC BY 2.0). Only their
 * embeddings are published. Set CLIP_MODELS to a folder holding the model to
 * avoid downloading it.
 */
import { createRequire } from 'node:module';
import { access, mkdir, readFile, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { AutoTokenizer, CLIPTextModelWithProjection, CLIPVisionModelWithProjection, Tensor, env } from '@huggingface/transformers';

// Installed as a dependency of @huggingface/transformers.
const sharp = createRequire(import.meta.resolve('@huggingface/transformers'))('sharp');

const IMAGE_COUNT = 1200;
const IMAGE_LIST = 'https://storage.googleapis.com/openimages/2018_04/validation/validation-images-with-rotation.csv';
const CLASS_LIST = 'https://storage.googleapis.com/openimages/v7/oidv7-class-descriptions-boxable.csv';
const imageUrl = id => `https://s3.amazonaws.com/open-images-dataset/validation/${id}.jpg`;

/** Things that fill web pages but are missing from the Open Images classes. */
const EXTRA_WORDS = [
  'screenshot', 'website', 'user interface', 'text', 'document', 'chart', 'diagram', 'map', 'logo', 'icon', 'meme',
  'cartoon', 'comic', 'drawing', 'painting', 'video game', 'album cover', 'movie poster', 'advertisement', 'infographic',
  'abstract pattern', 'plain background', 'landscape', 'beach', 'mountain', 'forest', 'sky', 'sunset', 'ocean', 'river',
  'desert', 'snow', 'city street', 'night sky', 'garden', 'field', 'road', 'room', 'kitchen', 'office', 'restaurant',
  'store', 'crowd', 'party', 'concert', 'wedding', 'sports match', 'portrait', 'selfie', 'family', 'baby', 'meal', 'product',
  'jewelry', 'electronics', 'machine', 'factory', 'bridge', 'ruins', 'statue', 'church', 'school', 'hospital', 'farm',
  'airport', 'train station', 'space', 'planet', 'fire', 'smoke', 'rain', 'rock', 'grass', 'leaf', 'water', 'texture',
];

const MODEL = 'Xenova/clip-vit-base-patch32';
const SIZE = 224;
const MEAN = [0.48145466, 0.4578275, 0.40821073];
const STD = [0.26862954, 0.26130258, 0.27577711];

const [work, ...requested] = process.argv.slice(2);
if (!work) throw new Error('Pass a work folder for downloads');
const parts = requested.length > 0 ? requested : ['q8', 'fp32', 'words'];
const output = join(import.meta.dirname, '../public/reference');
await mkdir(join(work, 'images'), { recursive: true });
await mkdir(output, { recursive: true });

let model = MODEL;
if (process.env.CLIP_MODELS) {
  env.localModelPath = join(process.env.CLIP_MODELS, '..');
  env.allowRemoteModels = false;
  model = process.env.CLIP_MODELS.split('/').filter(Boolean).at(-1);
}

const download = async (url, file) => {
  try {
    await access(file);
  } catch {
    const response = await fetch(url);
    if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
    await writeFile(file, Buffer.from(await response.arrayBuffer()));
  }
  return file;
};

/** One signed byte per value, scaled per vector. Readers normalize the result. */
const quantize = vectors => Buffer.concat(vectors.map(vector => {
  const scale = 127 / Math.max(...vector.map(Math.abs));
  return Buffer.from(Int8Array.from(vector, value => Math.round(value * scale)).buffer);
}));

const listImages = async () => {
  const csv = await readFile(await download(IMAGE_LIST, join(work, 'images.csv')), 'utf8');
  const ids = csv.split('\n').slice(1).map(line => line.split(',')[0]).filter(id => /^[0-9a-f]{16}$/.test(id)).sort();
  const step = ids.length / IMAGE_COUNT;
  return Array.from({ length: IMAGE_COUNT }, (_, i) => ids[Math.floor(i * step)]);
};

const readPixels = async file => {
  const data = await sharp(file).resize(SIZE, SIZE, { fit: 'cover' }).toColourspace('srgb').removeAlpha().raw().toBuffer();
  const area = SIZE * SIZE;
  const pixels = new Float32Array(3 * area);
  for (let i = 0; i < area; i++) {
    for (let c = 0; c < 3; c++) pixels[c * area + i] = (data[i * 3 + c] / 255 - MEAN[c]) / STD[c];
  }
  return pixels;
};

const ids = await listImages();
const queue = [...ids];
await Promise.all(Array.from({ length: 24 }, async () => {
  for (let id = queue.pop(); id; id = queue.pop()) await download(imageUrl(id), join(work, 'images', `${id}.jpg`));
}));
console.log(`${ids.length} images ready`);

for (const dtype of parts.filter(part => part !== 'words')) {
  const vision = await CLIPVisionModelWithProjection.from_pretrained(model, { dtype });
  const vectors = [];
  for (const id of ids) {
    const pixels = await readPixels(join(work, 'images', `${id}.jpg`));
    const { image_embeds } = await vision({ pixel_values: new Tensor('float32', pixels, [1, 3, SIZE, SIZE]) });
    vectors.push(Array.from(image_embeds.data));
  }
  await writeFile(join(output, `images-${dtype}.bin`), quantize(vectors));
  console.log(`images-${dtype}.bin written`);
}

if (parts.includes('words')) {
  const csv = await readFile(await download(CLASS_LIST, join(work, 'classes.csv')), 'utf8');
  const classes = csv.trim().split('\n').slice(1).map(line => line.slice(line.indexOf(',') + 1).replace(/"|\s*\(.*\)/g, '').trim().toLowerCase());
  const words = [...new Set([...classes, ...EXTRA_WORDS])];
  const tokenizer = await AutoTokenizer.from_pretrained(model);
  const text = await CLIPTextModelWithProjection.from_pretrained(model, { dtype: 'q8' });
  const vectors = [];
  for (const word of words) {
    const { text_embeds } = await text(tokenizer(`a photo of ${word}`, { padding: true, truncation: true }));
    vectors.push(Array.from(text_embeds.data));
  }
  await writeFile(join(output, 'words.bin'), quantize(vectors));
  await writeFile(join(work, 'words.json'), JSON.stringify(words));
  console.log(`words.bin written, ${words.length} words`);
}
