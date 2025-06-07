import { Button } from '@headlessui/react';
import { PlusIcon } from '@heroicons/react/16/solid';
import CollectionCard from '@/components/CollectionCard';

export default function App() {
  return (
    <div className='bg-stone-900 w-xs'>
      <h1 className='text-5xl text-emerald-200 font-extralight py-4 text-center'>Clip<span className='font-semibold text-emerald-400'>Snipe</span></h1>
      <div className='p-2 h-80 select-none overflow-y-auto [&::-webkit-scrollbar]:w-2 [&::-webkit-scrollbar-track]:bg-none [&::-webkit-scrollbar-thumb]:rounded-xs [&::-webkit-scrollbar-thumb]:bg-stone-500'>
        <ul className='space-y-2'>
          <CollectionCard name="Default Collection" />
          <CollectionCard name="Cars and Trucks" />
          <CollectionCard name="Political Iconography" />
          <Button as="li" title="Create Collection" className="w-full h-10 flex flex-row items-center justify-center rounded-sm text-emerald-300 bg-stone-800 border-2 border-transparent hover:border-stone-700 cursor-pointer">
            <PlusIcon className='size-6' />
          </Button>
        </ul>
      </div>
    </div>
  );
}
