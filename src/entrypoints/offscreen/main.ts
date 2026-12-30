import { createEngineHost } from '@/engine/host';
import { onMessage } from '@/utils/messaging';

const engine = createEngineHost();

onMessage('engineEmbedImage', ({ data }) => engine.embedImage(data.url, data.thumbnail, data.server));
onMessage('engineEmbedText', ({ data }) => engine.embedText(data.text, data.server));
onMessage('engineStatus', () => engine.getStatus());
