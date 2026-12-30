import { useEffect, useState } from 'react';
import type { EngineStatus } from '@/engine/protocol';
import { sendMessage } from '@/utils/messaging';

function describe({ state, progress, device, message }: EngineStatus): string {
  if (device === 'server' && state === 'ready') return 'Using your server';
  switch (state) {
    case 'idle': return 'Model loads when needed';
    case 'loading': return progress === undefined ? 'Loading model…' : `Loading model… ${Math.round(progress)}%`;
    case 'ready': return device ? `Model ready (${device === 'webgpu' ? 'GPU' : 'CPU'})` : 'Model ready';
    case 'error': return device === 'server' ? `${message}` : `Model error: ${message}`;
  }
}

export default function EngineStatusLine() {
  const [status, setStatus] = useState<EngineStatus>({ state: 'idle' });
  useEffect(() => {
    const update = () => sendMessage('getEngineStatus', undefined).then(setStatus).catch(() => {});
    update();
    const timer = setInterval(update, 1000);
    return () => clearInterval(timer);
  }, []);

  return (
    <p className={`px-3 py-1.5 text-xs truncate ${status.state === 'error' ? 'text-red-300' : 'text-stone-400'}`} title={describe(status)}>
      {describe(status)}
    </p>
  );
}
