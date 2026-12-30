import { defineExtensionMessaging } from '@webext-core/messaging';
import type { EngineStatus, ImageResult } from '@/engine/protocol';
import type { Account, Credentials, Server } from './server';
import type {
  Collection, CollectionCreate, CollectionDetails, CollectionUpdate, FilterState, Settings,
  Unreadable, Verdict,
} from './types';

export interface SyncStatus {
  /** When the last successful sync was. */
  syncedAt?: number;
  /** Why the latest sync failed. */
  error?: string;
}

export type AccountState = Pick<Account, 'url' | 'name' | 'runsModel'> & SyncStatus;

interface ProtocolMap {
  // Settings
  getSettings(): Settings;
  updateSettings(settings: Partial<Settings>): void;
  clearImageCache(): void;

  // Account
  getAccount(): AccountState | null;
  /** Signs in, or creates an account if there is an invite code. */
  signIn(credentials: Credentials): void;
  /** Keeps the collections on this device. */
  signOut(): void;
  setServerRunsModel(runsModel: boolean): void;
  /** Resolves when done, also if it failed. See `getAccount` for the result. */
  syncNow(): void;

  // Collections
  getCollections(): CollectionDetails[];
  createCollection(collection: CollectionCreate): Collection;
  updateCollection(data: { id: string, changes: CollectionUpdate }): void;
  deleteCollection(id: string): void;
  addTextExample(data: { collectionId: string, text: string }): void;
  /** Labels an image. If the collection already has it, only its label changes. */
  addImageExample(data: { collectionId: string, allow: boolean, url: string, dataUrl?: string }): { status: 'added', id: string } | Unreadable;
  deleteExample(id: string): void;

  // Filtering. `dataUrl` carries the image when only the page can read it.
  getFilterState(): FilterState;
  classifyImage(data: { url: string, dataUrl?: string }): Verdict;
  getEngineStatus(): EngineStatus;

  // Background to content
  filterChanged(): void;

  // Popup to content
  handleElementPick(data: { collectionId: string, allow: boolean }): void;

  // Background to offscreen document
  engineEmbedImage(data: { url: string, thumbnail: boolean, server: Server | null }): ImageResult;
  engineEmbedText(data: { text: string, server: Server | null }): number[];
  engineStatus(): EngineStatus;
}

export const { sendMessage, onMessage } = defineExtensionMessaging<ProtocolMap>();
