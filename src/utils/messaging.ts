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

  createImageEmbedding(data: { collectionId: string, uri: string }): Embedding;
  createPromptEmbedding(data: { collectionId: string, text: string }): Embedding;
  deleteEmbedding(id: string): void;

  // Background CRUD
  getScores(url: string): ImageCollectionScore[];

  // Background events
  handleCollectionsUpdated(collection: CollectionSlim[]): void;
  handleScoresUpdated(imageUrls: string[]): void;

  // Content queries
  handleElementPick(collectionId: string): boolean;
}

export const { sendMessage, onMessage } = defineExtensionMessaging<ProtocolMap>();
