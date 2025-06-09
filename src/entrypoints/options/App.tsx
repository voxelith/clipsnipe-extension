import { Button, Field, Input, Label } from '@headlessui/react';
import { useState } from 'react';

function validateApiUrl(s: string): string | null {
  let url;
  try {
    url = new URL(s);
  } catch (_) {
    return null;
  }

  if (!(url.protocol === "http:" || url.protocol === "https:")) {
    return null;
  }

  return url.origin;
}

export default function App() {
  const [serverUrl, setServerUrl] = useState("");
  const [serverUrlError, setServerUrlError] = useState(false);

  useEffect(() => {
    sendMessage("getSettings", undefined).then(settings => {
      setServerUrl(settings.serverUrl);
    })
  }, []);

  const handleSave = async () => {
    const validatedUrl = validateApiUrl(serverUrl);
    if (validatedUrl !== null) {
      const success = await sendMessage("updateSettings", { serverUrl });
      if (success) console.info("Saved settings successfully");
    } else {
      console.error("URL does not match format");
      setServerUrlError(true);
      return;
    }
  };

  return (
    <div className='flex flex-col items-stretch justify-center p-16 w-md select-none'>
      <h1 className='text-5xl text-emerald-300 font-extralight pb-4 text-center'>Settings</h1>
      <div className='p-2 w-full text-base [&::-webkit-scrollbar]:w-2 [&::-webkit-scrollbar-track]:bg-none [&::-webkit-scrollbar-thumb]:rounded-xs [&::-webkit-scrollbar-thumb]:bg-stone-500'>
        <ul className='space-y-2'>
          <Field className="pb-4">
            <Label className="block mb-2 text-sm font-medium text-stone-600">Server URL</Label>
            <Input
              type="text"
              className="bg-stone-900 border-stone-600 border-2 text-stone-200 text-sm rounded-sm focus:outline-none focus:border-emerald-400 data-[invalid]:border-red-400 block w-full p-2.5"
              placeholder="https://server.com"
              required
              invalid={serverUrlError}
              value={serverUrl}
              onChange={(event) => {
                setServerUrl(event.target.value);
                setServerUrlError(false);
              }}
            />
          </Field>
          <Button
            as="li"
            title="Create Collection"
            className="w-full h-10 flex flex-row items-center justify-center rounded-sm bg-emerald-400 text-stone-800 border-2 border-transparent hover:border-emerald-100 cursor-pointer"
            onClick={() => {
              handleSave();
            }}
          >
            Save
          </Button>
        </ul>
      </div>
    </div>
  );
}
