import { useEffect, useRef, useState } from 'react';
import { Button, Checkbox, Field, Input, Label } from '@headlessui/react';
import { CheckIcon } from '@heroicons/react/16/solid';
import { createBackup, parseBackup, restoreBackup } from '@/utils/backup';
import { sendMessage } from '@/utils/messaging';
import { checkServer, parseServerUrl, type Server } from '@/utils/server';
import type { Settings } from '@/utils/types';

const secondaryClass = "h-10 grow rounded-sm text-stone-200 border-2 border-stone-600 hover:border-emerald-400 cursor-pointer";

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

const textInputClass = "w-full h-10 px-2 rounded-sm bg-stone-800 border-2 border-stone-600 text-stone-200 focus:outline-none focus:border-emerald-400";

function ServerSection() {
  const [current, setCurrent] = useState<Server | null>(null);
  const [url, setUrl] = useState("");
  const [password, setPassword] = useState("");
  const [message, setMessage] = useState("");

  useEffect(() => {
    sendMessage("getServer", undefined).then(server => {
      setCurrent(server);
      setUrl(server?.url ?? "");
      setPassword(server?.password ?? "");
    });
  }, []);

  const apply = async (server: Server | null) => {
    await sendMessage("setServer", server);
    setCurrent(server);
  };

  const connect = async () => {
    setMessage("Connecting…");
    try {
      // Firefox asks before an extension may send page content anywhere. This has to
      // come first, because browsers only allow it right after a click.
      if (import.meta.env.FIREFOX) {
        const isAllowed = await browser.permissions.request({ data_collection: ["websiteContent"] } as any);
        if (!isAllowed) throw new Error("Without this permission, images can't be sent to your server");
      }
      const server = { url: parseServerUrl(url), password: password.trim() };
      await checkServer(server);
      await apply(server);
      setUrl(server.url);
      setMessage("Connected. Your server now does the work.");
    } catch (error) {
      setMessage((error as Error).message);
    }
  };

  return (
    <section className="space-y-2 border-t border-stone-600 pt-6">
      <h2 className="text-xl text-emerald-500">Use my server</h2>
      <p className="text-xs text-stone-400">
        For slow devices. A small copy of each new image you see, and any words you add, go to a server you run. While it can't be reached, new images stay unchecked.
      </p>
      <form className="space-y-2" onSubmit={event => { event.preventDefault(); void connect(); }}>
        <Input
          type="text" inputMode="url" autoComplete="off" className={textInputClass}
          aria-label="Server address" placeholder="https://clip.example.com"
          value={url} onChange={event => setUrl(event.target.value)}
        />
        <Input
          type="password" autoComplete="off" className={textInputClass}
          aria-label="Server password" placeholder="Password"
          value={password} onChange={event => setPassword(event.target.value)}
        />
        <div className="flex gap-2">
          <Button type="submit" className={secondaryClass}>Connect</Button>
          {current && (
            <Button className={secondaryClass} onClick={async () => {
              await apply(null);
              setMessage("This device does the work again");
            }}>
              Stop using it
            </Button>
          )}
        </div>
      </form>
      <p role="status" className="min-h-5 text-center text-sm text-emerald-300">{message}</p>
    </section>
  );
}

const plural = (count: number, noun: string) => `${count} ${noun}${count === 1 ? "" : "s"}`;

interface BackupProps {
  onRestore: (settings: Partial<Settings>) => void;
}

function BackupSection({ onRestore }: BackupProps) {
  const fileInput = useRef<HTMLInputElement>(null);
  const [message, setMessage] = useState("");

  const run = async (action: () => Promise<string>) => {
    setMessage("");
    try {
      setMessage(await action());
    } catch (error) {
      setMessage((error as Error).message);
    }
  };

  const save = async () => {
    const backup = await createBackup();
    const url = URL.createObjectURL(new Blob([JSON.stringify(backup)], { type: "application/json" }));
    const link = document.createElement("a");
    link.href = url;
    // Swedish dates are written as year-month-day.
    link.download = `clipsnipe-backup-${new Date().toLocaleDateString("sv")}.json`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 60_000);
    return `Saved ${plural(backup.collections.length, "collection")} to a file`;
  };

  const restore = async (file: File) => {
    const backup = parseBackup(await file.text());
    const contents = `${plural(backup.collections.length, "collection")} and ${plural(backup.examples.length, "example")}`;
    const date = new Date(backup.createdAt).toLocaleString();
    if (!confirm(
      `Restore ${contents} from ${date}?\n\nThis also restores your settings. Collections that are in the backup go back to how they were then. Others are kept.`
    )) return "";
    await restoreBackup(backup);
    onRestore(backup.settings);
    return `Restored ${contents}`;
  };

  return (
    <section className="space-y-2 border-t border-stone-600 pt-6">
      <h2 className="text-xl text-emerald-500">Backup</h2>
      <p className="text-xs text-stone-400">
        Saves your collections, examples and settings to a file. It includes small copies of the images you picked, so keep it private.
      </p>
      <div className="flex gap-2">
        <Button className={secondaryClass} onClick={() => run(save)}>Save backup</Button>
        <Button className={secondaryClass} onClick={() => fileInput.current?.click()}>Restore backup</Button>
      </div>
      <input
        ref={fileInput}
        type="file"
        accept=".json,application/json"
        aria-label="Backup file"
        hidden
        onChange={event => {
          const file = event.target.files?.[0];
          // Lets the same file be chosen again.
          event.target.value = "";
          if (file) run(() => restore(file));
        }}
      />
      <p role="status" className="min-h-5 text-center text-sm text-emerald-300">{message}</p>
    </section>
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
    <div className='mx-auto flex flex-col items-stretch p-6 sm:p-16 w-full max-w-md space-y-6 select-none'>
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
          await sendMessage("updateSettings", settings);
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
      <ServerSection />
      <BackupSection onRestore={update} />
    </div>
  );
}
