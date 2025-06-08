import { defineExtensionMessaging } from '@webext-core/messaging';

interface ProtocolMap {
  handleImagesFound(urls: string[]): void;
}

export const { sendMessage, onMessage } = defineExtensionMessaging<ProtocolMap>();
