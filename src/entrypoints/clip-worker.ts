import {
  AutoTokenizer,
  CLIPTextModelWithProjection,
  CLIPVisionModelWithProjection,
  Tensor,
  env,
} from '@huggingface/transformers';
import type { EngineStatus, ImageRequest, ImageResult, WorkerInput, WorkerOutput } from '@/engine/protocol';

const MODEL = 'Xenova/clip-vit-base-patch32';
const SIZE = 224;
const MEAN = [0.48145466, 0.4578275, 0.40821073];
const STD = [0.26862954, 0.26130258, 0.27577711];

/** Images smaller than this in both directions are icons or spacers. */
const MIN_IMAGE_SIZE = 32;
const MAX_IMAGE_BYTES = 30 * 1024 * 1024;
const FETCH_TIMEOUT_MS = 15_000;
const PREPARE_CONCURRENCY = 6;
const MAX_BATCH = { webgpu: 8, wasm: 1 };
/** After a failed model download, wait before trying again. */
const LOAD_RETRY_MS = 15_000;

type Device = 'webgpu' | 'wasm';

interface VisionModel {
  device: Device;
  /** Embeddings from different variants are not comparable. */
  variant: string;
  run: (pixels: Float32Array, count: number) => Promise<Float32Array>;
}

export default defineUnlistedScript(() => {
  const ortUrl = (file: string) => new URL(`/ort/${file}`, self.location.origin).href;
  env.useWasmCache = false;
  env.backends.onnx.wasm!.wasmPaths = {
    mjs: ortUrl('ort-wasm-simd-threaded.asyncify.mjs'),
    wasm: ortUrl('ort-wasm-simd-threaded.asyncify.wasm'),
  };

  const post = (message: WorkerOutput) => self.postMessage(message);
  const setStatus = (status: EngineStatus) => post({ status });

  const onProgress = (info: any) => {
    if (info.status === 'progress_total') setStatus({ state: 'loading', progress: info.progress });
  };

  /** Runs `load` once and shares the result; a failure is retried after a pause. */
  const once = <T>(load: () => Promise<T>) => {
    let promise: Promise<T> | null = null;
    const get = () => {
      if (promise === null) {
        const current = load();
        promise = current;
        current.catch(error => {
          setStatus({ state: 'error', message: String(error?.message ?? error) });
          setTimeout(() => { if (promise === current) promise = null; }, LOAD_RETRY_MS);
        });
      }
      return promise;
    };
    return { get, reset: () => { promise = null; } };
  };

  // --- Models ---

  let webgpuFailed = false;

  const pickDevice = async (): Promise<{ device: Device; dtype: 'fp16' | 'fp32' | 'q8' }> => {
    const gpu = (navigator as any).gpu;
    const adapter = webgpuFailed ? null : await gpu?.requestAdapter().catch(() => null);
    if (!adapter) return { device: 'wasm', dtype: 'q8' };
    return { device: 'webgpu', dtype: adapter.features.has('shader-f16') ? 'fp16' : 'fp32' };
  };

  const loadVision = async (): Promise<VisionModel> => {
    const { device, dtype } = await pickDevice();
    setStatus({ state: 'loading', device });
    try {
      const model = await CLIPVisionModelWithProjection.from_pretrained(MODEL, {
        device,
        dtype,
        progress_callback: onProgress,
      });
      setStatus({ state: 'ready', device });
      return {
        device,
        variant: `${MODEL}:${dtype}`,
        run: async (pixels, count) => {
          const pixel_values = new Tensor('float32', pixels, [count, 3, SIZE, SIZE]);
          const { image_embeds } = await model({ pixel_values });
          return image_embeds.data as Float32Array;
        },
      };
    } catch (error) {
      if (device !== 'webgpu') throw error;
      console.warn('WebGPU failed, falling back to WASM', error);
      webgpuFailed = true;
      return loadVision();
    }
  };

  const vision = once(loadVision);

  const text = once(async () => {
    setStatus({ state: 'loading' });
    const [tokenizer, model] = await Promise.all([
      AutoTokenizer.from_pretrained(MODEL),
      CLIPTextModelWithProjection.from_pretrained(MODEL, {
        device: 'wasm',
        dtype: 'q8',
        progress_callback: onProgress,
      }),
    ]);
    setStatus({ state: 'ready' });
    return { tokenizer, model };
  });

  const normalize = (vector: Float32Array): number[] => {
    const length = Math.hypot(...vector);
    return Array.from(vector, value => value / length);
  };

  // --- Image preparation ---

  const canvas = () => new OffscreenCanvas(SIZE, SIZE);

  /** Scales the short edge to 224 and crops the centre, as CLIP was trained. */
  const drawCropped = (bitmap: ImageBitmap) => {
    const ctx = canvas().getContext('2d', { willReadFrequently: true })!;
    ctx.fillStyle = '#fff';
    ctx.fillRect(0, 0, SIZE, SIZE);
    ctx.imageSmoothingQuality = 'high';
    const crop = Math.min(bitmap.width, bitmap.height);
    ctx.drawImage(
      bitmap,
      (bitmap.width - crop) / 2, (bitmap.height - crop) / 2, crop, crop,
      0, 0, SIZE, SIZE,
    );
    return ctx;
  };

  const toPixels = (ctx: OffscreenCanvasRenderingContext2D) => {
    const { data } = ctx.getImageData(0, 0, SIZE, SIZE);
    const area = SIZE * SIZE;
    const pixels = new Float32Array(3 * area);
    for (let i = 0; i < area; i++) {
      for (let c = 0; c < 3; c++) {
        pixels[c * area + i] = (data[i * 4 + c] / 255 - MEAN[c]) / STD[c];
      }
    }
    return pixels;
  };

  const toDataUrl = async (ctx: OffscreenCanvasRenderingContext2D) => {
    const blob = await ctx.canvas.convertToBlob({ type: 'image/jpeg', quality: 0.9 });
    const bytes = new Uint8Array(await blob.arrayBuffer());
    return `data:image/jpeg;base64,${btoa(String.fromCharCode(...bytes))}`;
  };

  const readImage = async (url: string): Promise<ImageBitmap | null> => {
    // No cookies: pages must not be able to trigger logged-in requests through us.
    const response = await fetch(url, {
      credentials: 'omit',
      signal: AbortSignal.timeout(FETCH_TIMEOUT_MS),
    });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    if (Number(response.headers.get('content-length')) > MAX_IMAGE_BYTES) throw new Error('Image too large');
    const blob = await response.blob();
    if (blob.type.startsWith('image/svg')) return null;

    const bitmap = await createImageBitmap(blob);
    if (bitmap.width < MIN_IMAGE_SIZE && bitmap.height < MIN_IMAGE_SIZE) {
      bitmap.close();
      return null;
    }
    return bitmap;
  };

  // --- Inference queue ---

  interface Job {
    pixels: Float32Array;
    resolve: (result: { vector: number[]; variant: string }) => void;
    reject: (error: unknown) => void;
  }

  const jobs: Job[] = [];
  let running = false;

  const runBatch = async (model: VisionModel, batch: Job[]) => {
    const pixels = new Float32Array(batch.length * 3 * SIZE * SIZE);
    batch.forEach((job, i) => pixels.set(job.pixels, i * job.pixels.length));
    const output = await model.run(pixels, batch.length);
    const dims = output.length / batch.length;
    batch.forEach((job, i) => job.resolve({
      vector: normalize(output.slice(i * dims, (i + 1) * dims)),
      variant: model.variant,
    }));
  };

  const drain = async () => {
    if (running) return;
    running = true;
    while (jobs.length > 0) {
      let batch: Job[] = [];
      try {
        const model = await vision.get();
        batch = jobs.splice(0, MAX_BATCH[model.device]);
        try {
          await runBatch(model, batch);
        } catch (error) {
          if (model.device !== 'webgpu') throw error;
          // For example a lost GPU device. Retry these images on the CPU.
          console.warn('WebGPU inference failed, falling back to WASM', error);
          webgpuFailed = true;
          vision.reset();
          jobs.unshift(...batch);
        }
      } catch (error) {
        // Without a model nothing in the queue can run.
        if (batch.length === 0) batch = jobs.splice(0);
        batch.forEach(job => job.reject(error));
      }
    }
    running = false;
  };

  const infer = (pixels: Float32Array) => new Promise<{ vector: number[]; variant: string }>((resolve, reject) => {
    jobs.push({ pixels, resolve, reject });
    void drain();
  });

  let preparing = 0;
  const waiting: Array<() => void> = [];
  const withPrepareSlot = async <T>(task: () => Promise<T>): Promise<T> => {
    if (preparing >= PREPARE_CONCURRENCY) await new Promise<void>(resolve => waiting.push(resolve));
    else preparing++;
    try {
      return await task();
    } finally {
      // Hand the slot straight to the next task, if there is one.
      const next = waiting.shift();
      if (next) next();
      else preparing--;
    }
  };

  const embedImage = async (request: ImageRequest): Promise<ImageResult> => {
    let prepared: { pixels: Float32Array; thumbnail?: string } | null;
    try {
      prepared = await withPrepareSlot(async () => {
        const bitmap = await readImage(request.url);
        if (bitmap === null) return null;
        const ctx = drawCropped(bitmap);
        bitmap.close();
        return {
          pixels: toPixels(ctx),
          thumbnail: request.thumbnail ? await toDataUrl(ctx) : undefined,
        };
      });
    } catch (error) {
      return { status: 'unreadable', message: String(error) };
    }
    if (prepared === null) return { status: 'skipped' };
    return { status: 'ok', thumbnail: prepared.thumbnail, ...await infer(prepared.pixels) };
  };

  const embedText = async (input: string): Promise<number[]> => {
    const { tokenizer, model } = await text.get();
    const { text_embeds } = await model(tokenizer(input, { padding: true, truncation: true }));
    return normalize(text_embeds.data as Float32Array);
  };

  self.onmessage = async ({ data: { id, request } }: MessageEvent<WorkerInput>) => {
    try {
      const result = request.type === 'embedImage' ? await embedImage(request) : await embedText(request.text);
      post({ id, result });
    } catch (error) {
      post({ id, error: String((error as Error)?.message ?? error) });
    }
  };
});
