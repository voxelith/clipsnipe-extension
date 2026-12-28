import { createEngineHost } from '@/engine/host';
import { onMessage } from '@/utils/messaging';

const engine = createEngineHost();

onMessage('engineEmbedImage', ({ data }) => engine.embedImage(data.url, data.thumbnail));
onMessage('engineEmbedText', ({ data }) => engine.embedText(data));
onMessage('engineStatus', () => engine.getStatus());
