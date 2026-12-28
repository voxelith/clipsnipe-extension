import { useEffect, useState } from 'react';
import { Field, Label, Switch } from '@headlessui/react';
import { sendMessage } from '@/utils/messaging';

export default function PreviewToggle() {
  const [preview, setPreview] = useState(false);
  useEffect(() => {
    sendMessage('getSettings', undefined).then(settings => setPreview(settings.preview));
  }, []);

  return (
    <Field className="flex items-center justify-between px-3 pt-2 text-sm text-emerald-200">
      <Label title="Outlines matching images in red. Nothing is hidden while this is on.">
        Preview: outline instead of hiding
      </Label>
      <Switch
        checked={preview}
        onChange={async checked => {
          setPreview(checked);
          await sendMessage('updateSettings', { preview: checked });
        }}
        className="group h-5 w-9 shrink-0 rounded-full bg-stone-600 p-0.5 data-checked:bg-red-500 cursor-pointer"
      >
        <span className="block size-4 rounded-full bg-stone-100 transition-transform group-data-checked:translate-x-4" />
      </Switch>
    </Field>
  );
}
