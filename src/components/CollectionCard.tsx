import { CollectionCreate, CollectionSlim } from "@/utils/types";
import { Button, Fieldset, Input } from "@headlessui/react";
import { EyeDropperIcon, EyeSlashIcon } from "@heroicons/react/16/solid";

export interface CollectionCardProps {
  collection: CollectionSlim;
}

export interface CollectionCreateCardProps {
  collection: CollectionCreate;
  updateCollection: (collection: CollectionCreate) => void;
  onCreateCollection: () => void;
}

export default function CollectionCard({ collection }: CollectionCardProps) {
  return (
    <Button as="li" className="w-full h-10 p-1 pl-2 group text-base font-regular text-nowrap text-emerald-200 bg-stone-700 border-transparent border-2 hover:border-stone-500 rounded-sm shadow-sm flex flex-row items-center cursor-pointer">
      <div className='mr-4 grow'>
        {collection.metadata.name || ""}
      </div>
      <Button
        className='p-1.5 rounded-lg hover:bg-emerald-200 hover:text-stone-700 cursor-pointer opacity-0 group-hover:opacity-100 transition-opacity'
        onClick={async () => {
          const [tab] = await browser.tabs.query({ active: true, currentWindow: true });
          console.log(tab.id);
          await sendMessage("handleElementPick", collection.id, tab.id);
          console.log("Element Picked.");
        }}
      >
        <EyeDropperIcon className='size-4' />
      </Button>
      <Button className='p-1.5 rounded-lg hover:bg-emerald-200 hover:text-stone-700 cursor-pointer opacity-0 group-hover:opacity-100 transition-opacity'>
        <EyeSlashIcon
          className='size-4'
        />
      </Button>
    </Button>
  );
}

export function CollectionCreateCard({ collection, updateCollection, onCreateCollection }: CollectionCreateCardProps) {
  return (
    <Fieldset as="li" className="z-10 relative w-full p-1 group text-base font-regular text-nowrap text-emerald-200 bg-stone-700 border-transparent border-2 hover:border-stone-500 rounded-sm shadow-sm cursor-pointer">
      <Input
        autoFocus
        type="text"
        className="bg-stone-900 border-stone-600 border-2 text-stone-200 text-sm rounded-sm focus:outline-none focus:border-emerald-400 data-[invalid]:border-red-400 block w-full p-2.5 mb-2"
        placeholder="Name"
        title="Collection Name"
        value={collection.metadata.name || ""}
        onChange={(event) => {
          updateCollection({ ...collection, metadata: { ...collection.metadata, name: event.target.value } })
        }}
      />
      <Button
        title="Create Collection"
        className="w-full h-10 flex flex-row items-center justify-center rounded-sm bg-emerald-400 text-stone-800 border-2 border-transparent hover:border-emerald-100 cursor-pointer"
        onClick={() => onCreateCollection()}
      >
        Save
      </Button>
    </Fieldset>
  );
}
