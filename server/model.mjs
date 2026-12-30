import { createRequire } from 'node:module';
import {
  AutoTokenizer, CLIPTextModelWithProjection, CLIPVisionModelWithProjection, Tensor, env,
} from '@huggingface/transformers';

// Installed as a dependency of @huggingface/transformers.
const sharp = createRequire(import.meta.resolve('@huggingface/transformers'))('sharp');

const MODEL = 'Xenova/clip-vit-base-patch32';
const SIZE = 224;
const AREA = SIZE * SIZE;
const MEAN = [0.48145466, 0.4578275, 0.40821073];
const STD = [0.26862954, 0.26130258, 0.27577711];
const MAX_PIXELS = 4096 * 4096;

if (process.env.MODEL_CACHE) env.cacheDir = process.env.MODEL_CACHE;

const normalize = vector => {
  const length = Math.hypot(...vector);
  return Array.from(vector, value => value / length);
};

/** The extension already crops to 224×224, so this normally only decodes. */
async function readPixels(file) {
  try {
    return await sharp(file, { limitInputPixels: MAX_PIXELS })
      .resize(SIZE, SIZE, { fit: 'cover' }).toColourspace('srgb').removeAlpha().raw().toBuffer();
  } catch {
    return null;
  }
}

/**
 * Image embeddings are full precision, so they are comparable with those that
 * the extension makes on a GPU. Text uses the same small model as the extension.
 */
export async function loadModel() {
  const [vision, tokenizer, text] = await Promise.all([
    CLIPVisionModelWithProjection.from_pretrained(MODEL, { dtype: 'fp32' }),
    AutoTokenizer.from_pretrained(MODEL),
    CLIPTextModelWithProjection.from_pretrained(MODEL, { dtype: 'q8' }),
  ]);

  return {
    variant: `${MODEL}:fp32`,

    async embedImages(files) {
      const images = await Promise.all(files.map(readPixels));
      const readable = images.filter(image => image !== null);
      if (readable.length === 0) return images;
      const input = new Float32Array(readable.length * 3 * AREA);
      readable.forEach((image, n) => {
        for (let c = 0; c < 3; c++) {
          const offset = (n * 3 + c) * AREA;
          for (let i = 0; i < AREA; i++) input[offset + i] = (image[i * 3 + c] / 255 - MEAN[c]) / STD[c];
        }
      });
      const { image_embeds } = await vision({
        pixel_values: new Tensor('float32', input, [readable.length, 3, SIZE, SIZE]),
      });
      const size = image_embeds.data.length / readable.length;
      let next = 0;
      return images.map(image => (
        image && normalize(image_embeds.data.slice(next * size, ++next * size))
      ));
    },

    async embedText(input) {
      const { text_embeds } = await text(tokenizer(input, { padding: true, truncation: true }));
      return normalize(text_embeds.data);
    },
  };
}
