import { Button } from "@headlessui/react";
import { EyeDropperIcon, EyeSlashIcon } from "@heroicons/react/16/solid";

export interface CollectionCardProps {
  name: string;
}

export default function CollectionCard({ name }: CollectionCardProps) {
  return (
    <Button as="li" className="w-full h-10 p-1 pl-2 group text-base font-regular text-nowrap text-emerald-200 bg-stone-700 border-transparent border-2 hover:border-stone-500 rounded-sm shadow-sm flex flex-row items-center cursor-pointer">
      <div className='mr-4 grow'>
        {name}
      </div>
      <Button className='p-1.5 rounded-lg hover:bg-emerald-200 hover:text-stone-700 cursor-pointer opacity-0 group-hover:opacity-100 transition-opacity'>
        <EyeDropperIcon className='size-4' />
      </Button>
      <Button className='p-1.5 rounded-lg hover:bg-emerald-200 hover:text-stone-700 cursor-pointer opacity-0 group-hover:opacity-100 transition-opacity'>
        <EyeSlashIcon className='size-4' />
      </Button>
    </Button>
  );
}
