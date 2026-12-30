import type { Server } from '@/utils/server';

export interface ImageRequest {
  type: 'embedImage';
  /** Any URL the extension can fetch, including data: URLs. */
  url: string;
  /** Also return a small JPEG preview. */
  thumbnail?: boolean;
  /** Where to run the model. Null for this device. */
  server: Server | null;
}

export interface TextRequest {
  type: 'embedText';
  text: string;
  server: Server | null;
}

export type EngineRequest = ImageRequest | TextRequest;

export type ImageResult =
  | { status: 'ok'; vector: number[]; variant: string; thumbnail?: string }
  /** Icons, spacers and SVGs: not worth classifying. */
  | { status: 'skipped' }
  /** The image could not be downloaded or decoded. */
  | { status: 'unreadable'; message: string };

export interface EngineStatus {
  state: 'idle' | 'loading' | 'ready' | 'error';
  /** Download progress from 0 to 100, while loading. */
  progress?: number;
  device?: 'webgpu' | 'wasm' | 'server';
  message?: string;
}

export type WorkerInput = { id: number; request: EngineRequest };
export type WorkerOutput =
  | { id: number; result: unknown }
  | { id: number; error: string }
  | { status: EngineStatus };
