import { useCallback, useEffect, useState } from 'react';
import { Button } from '@headlessui/react';
import { PlusIcon } from '@heroicons/react/16/solid';
import CollectionCard, { CollectionCreateCard } from '@/components/CollectionCard';
import EngineStatusLine from '@/components/EngineStatusLine';
import { sendMessage } from '@/utils/messaging';
import type { CollectionCreate, CollectionDetails } from '@/utils/types';

export default function App() {
  const [collections, setCollections] = useState<CollectionDetails[]>([]);
  const refresh = useCallback(async () => {
    setCollections(await sendMessage("getCollections", undefined));
  }, []);
  useEffect(() => {
    refresh();
    // Shows what changed on other devices, if there is an account.
    sendMessage("syncNow", undefined).then(refresh);
  }, [refresh]);

  const [newCollection, setNewCollection] = useState<CollectionCreate | null>(null);
  const isCreating = newCollection !== null;

  const [useNameAsPhrase, setUseNameAsPhrase] = useState(true);
  const [createStatus, setCreateStatus] = useState<string | null>(null);

  const handleCreateCollection = async () => {
    const name = newCollection?.metadata.name?.trim();
    if (!newCollection || !name || createStatus === "Working…") return;
    setCreateStatus("Working…");
    try {
      const { id } = await sendMessage("createCollection", { ...newCollection, metadata: { name } });
      if (useNameAsPhrase) {
        await sendMessage("addTextExample", { collectionId: id, text: name }).catch(async error => {
          await sendMessage("deleteCollection", id);
          throw error;
        });
      }
      setNewCollection(null);
      setCreateStatus(null);
      await refresh();
    } catch (error) {
      setCreateStatus((error as Error).message);
    }
  };

  return (
    <div className='bg-stone-900 w-xs select-none pointer-coarse:w-full pointer-coarse:h-dvh pointer-coarse:flex pointer-coarse:flex-col'>
      <h1 className='text-5xl text-emerald-200 font-extralight py-4 text-center'>Clip<span className='font-semibold text-emerald-400'>Snipe</span></h1>
      <div className='p-2 h-80 pointer-coarse:h-auto pointer-coarse:grow overflow-y-auto [&::-webkit-scrollbar]:w-2 [&::-webkit-scrollbar-track]:bg-none [&::-webkit-scrollbar-thumb]:rounded-xs [&::-webkit-scrollbar-thumb]:bg-stone-500'>
        <ul className='space-y-2'>
          {collections.map(collection => (
            <CollectionCard collection={collection} onChange={refresh} key={collection.id} />
          ))}
          {
            isCreating ?
              <CollectionCreateCard
                collection={newCollection}
                updateCollection={setNewCollection}
                onCreateCollection={handleCreateCollection}
                status={createStatus}
                useNameAsPhrase={useNameAsPhrase}
                setUseNameAsPhrase={setUseNameAsPhrase}
              /> :
              <Button
                as="li"
                title="Create Collection"
                className="w-full h-10 flex flex-row items-center justify-center rounded-sm text-emerald-300 bg-stone-800 border-2 border-transparent hover:border-stone-700 cursor-pointer"
                onClick={() => {
                  setNewCollection({ metadata: { name: "" }, type: "smart" });
                  setCreateStatus(null);
                }}
              >
                <PlusIcon className='size-6' />
              </Button>
          }
        </ul>
      </div>
      <div className='flex items-start justify-between'>
        <EngineStatusLine />
        <button
          className='shrink-0 px-3 py-2 pointer-coarse:py-4 text-xs pointer-coarse:text-sm text-emerald-200 underline cursor-pointer'
          onClick={() => browser.runtime.openOptionsPage()}
        >
          Account and settings
        </button>
      </div>
      <div
        data-creating={isCreating ? true : undefined}
        onClick={() => {
          setNewCollection(null);
        }}
        className='absolute inset-0 bg-stone-900/70 backdrop-blur-md pointer-events-none opacity-0 data-[creating]:opacity-100 data-[creating]:pointer-events-auto transition-opacity duration-300'
      />
    </div>
  );
}
