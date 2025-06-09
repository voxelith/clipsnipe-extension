import { defineExtensionMessaging } from '@webext-core/messaging';
import { Settings, Collection, CollectionCreate, CollectionUpdate, CollectionSlim, Embedding } from './types';

interface ProtocolMap {
  getSettings(): Settings;
  updateSettings(settings: Settings): boolean;

  handleImagesFound(urls: string[]): void;

  // Background queries
  getCollections(): CollectionSlim[];
  getCollection(id: string): Collection;
  createCollection(collection: CollectionCreate): CollectionSlim;
  updateCollection(id: string, collection: CollectionUpdate): CollectionSlim;
  deleteCollection(id: string): void;

  createImageEmbedding(collection_id: string, uri: string): Embedding;
  createPromptEmbedding(collection_id: string, text: string): Embedding;
  deleteEmbedding(id: string): void;

  // Background events
  handleCollectionsUpdated(collection: CollectionSlim[]): void;

  // Content queries
  handleElementPick(collection_id: string): boolean;
}

export const { sendMessage, onMessage } = defineExtensionMessaging<ProtocolMap>();
