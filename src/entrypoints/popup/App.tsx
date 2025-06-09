import { Button } from '@headlessui/react';
import { PlusIcon } from '@heroicons/react/16/solid';
import CollectionCard, { CollectionCreateCard } from '@/components/CollectionCard';
import { CollectionCreate, CollectionSlim } from '@/utils/types';

export default function App() {
  const [collections, setCollections] = useState<CollectionSlim[]>([]);
  useEffect(() => {
    sendMessage("getCollections", undefined).then(setCollections)
  }, []);

  const [newCollection, setNewCollection] = useState<CollectionCreate | null>(null);
  const isCreating = newCollection !== null;

  const handleCreateCollection = () => {
    if (newCollection !== null) {
      sendMessage("createCollection", newCollection);
    }
  }

  return (
    <div className='bg-stone-900 w-xs select-none'>
      <h1 className='text-5xl text-emerald-200 font-extralight py-4 text-center'>Clip<span className='font-semibold text-emerald-400'>Snipe</span></h1>
      <div className='p-2 h-80 overflow-y-auto [&::-webkit-scrollbar]:w-2 [&::-webkit-scrollbar-track]:bg-none [&::-webkit-scrollbar-thumb]:rounded-xs [&::-webkit-scrollbar-thumb]:bg-stone-500'>
        <ul className='space-y-2'>
          {collections.map((collection, index) => (
            <CollectionCard name={collection.metadata.name || ""} key={index} />
          ))
          }
          {
            isCreating ?
              <CollectionCreateCard
                collection={newCollection}
                updateCollection={setNewCollection}
                onCreateCollection={handleCreateCollection}
              /> :
              <Button
                as="li"
                title="Create Collection"
                className="w-full h-10 flex flex-row items-center justify-center rounded-sm text-emerald-300 bg-stone-800 border-2 border-transparent hover:border-stone-700 cursor-pointer"
                onClick={() => {
                  setNewCollection({ metadata: { name: "" }, type: "mean" })
                }}
              >
                <PlusIcon className='size-6' />
              </Button>
          }
        </ul>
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
