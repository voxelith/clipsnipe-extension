import { sendMessage } from '@/utils/messaging';
import { createEngineHost, type Engine } from './host';

const OFFSCREEN_PATH = 'offscreen.html';

/** Chrome: service workers cannot create workers, so go through an offscreen document. */
function createOffscreenEngine(): Engine {
  let creating: Promise<void> | null = null;

  const isOpen = async () => {
    const contexts = await browser.runtime.getContexts({
      contextTypes: ['OFFSCREEN_DOCUMENT' as any],
    });
    return contexts.length > 0;
  };

  const open = () => {
    creating ??= (async () => {
      if (await isOpen()) return;
      await browser.offscreen.createDocument({
        url: OFFSCREEN_PATH,
        reasons: ['WORKERS' as any],
        justification: 'Runs the CLIP image model in a Web Worker.',
      });
    })().finally(() => { creating = null; });
    return creating;
  };

  return {
    embedImage: async (url, thumbnail, server) => {
      await open();
      return sendMessage('engineEmbedImage', { url, thumbnail, server });
    },
    embedText: async (text, server) => {
      await open();
      return sendMessage('engineEmbedText', { text, server });
    },
    getStatus: async () => (
      await isOpen() ? sendMessage('engineStatus', undefined) : { state: 'idle' }
    ),
  };
}

export const createEngine = (): Engine =>
  import.meta.env.FIREFOX ? createEngineHost() : createOffscreenEngine();
