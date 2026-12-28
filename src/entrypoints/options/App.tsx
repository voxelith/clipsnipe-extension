import { useEffect, useState } from 'react';
import { Button, Checkbox, Field, Input, Label } from '@headlessui/react';
import { CheckIcon } from '@heroicons/react/16/solid';
import { sendMessage } from '@/utils/messaging';
import type { Settings } from '@/utils/types';

interface ThresholdProps {
  label: string;
  hint: string;
  value: number;
  max: number;
  onChange: (value: number) => void;
}

function Threshold({ label, hint, value, max, onChange }: ThresholdProps) {
  return (
    <Field>
      <Label className="flex justify-between text-sm font-medium text-stone-300">
        {label}<span>{value.toFixed(2)}</span>
      </Label>
      <Input
        type="range"
        className="w-full accent-emerald-500"
        min={0}
        max={max}
        step={0.01}
        value={value}
        onChange={event => onChange(Number(event.target.value))}
      />
      <p className="text-xs text-stone-400">{hint}</p>
    </Field>
  );
}

export default function App() {
  const [settings, setSettings] = useState<Settings | null>(null);
  const [message, setMessage] = useState("");

  useEffect(() => {
    sendMessage("getSettings", undefined).then(setSettings);
  }, []);

  if (settings === null) return null;

  const update = (changes: Partial<Settings>) => {
    setSettings({ ...settings, ...changes });
    setMessage("");
  };

  return (
    <div className='flex flex-col items-stretch p-16 w-md space-y-6 select-none'>
      <h1 className='text-5xl text-emerald-500 font-extralight text-center'>Settings</h1>
      <Threshold
        label="Image similarity"
        hint="How closely an image must resemble a single example image. Lower hides more. Averages of several images work out their own threshold."
        max={1}
        value={settings.imageThreshold}
        onChange={imageThreshold => update({ imageThreshold })}
      />
      <Threshold
        label="Text similarity"
        hint="How closely an image must fit your descriptions. Good values are much lower than for images."
        max={0.5}
        value={settings.textThreshold}
        onChange={textThreshold => update({ textThreshold })}
      />
      <Field className="flex items-center gap-2">
        <Checkbox
          checked={settings.hideUnchecked}
          onChange={hideUnchecked => update({ hideUnchecked })}
          className="group size-5 shrink-0 rounded-sm border-2 border-stone-500 data-checked:bg-emerald-400 cursor-pointer"
        >
          <CheckIcon className="hidden group-data-checked:block size-4" />
        </Checkbox>
        <Label className="text-sm text-stone-300">Keep images hidden when they can't be checked</Label>
      </Field>
      <Button
        className="w-full h-10 rounded-sm bg-emerald-400 text-stone-800 border-2 border-transparent hover:border-emerald-600 cursor-pointer"
        onClick={async () => {
          // The popup owns the preview switch, and may have changed it since this page loaded.
          const { preview, ...changes } = settings;
          await sendMessage("updateSettings", changes);
          setMessage("Settings saved");
        }}
      >
        Save
      </Button>
      <Button
        className="text-sm text-stone-300 underline cursor-pointer"
        onClick={async () => {
          await sendMessage("clearImageCache", undefined);
          setMessage("Image cache cleared");
        }}
      >
        Clear image cache
      </Button>
      <p role="status" className="h-5 text-center text-sm text-emerald-300">{message}</p>
    </div>
  );
}
