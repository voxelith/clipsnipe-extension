import { useCallback, useEffect, useRef, useState } from 'react';
import { Button, Checkbox, Field, Input, Label, type InputProps } from '@headlessui/react';
import { CheckIcon } from '@heroicons/react/16/solid';
import { createBackup, parseBackup, restoreBackup } from '@/utils/backup';
import { sendMessage, type AccountState } from '@/utils/messaging';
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

const linkClass = "text-sm underline cursor-pointer text-stone-300";

function AccountSection({ onSync }: { onSync: () => void }) {
  // Undefined until known.
  const [account, setAccount] = useState<AccountState | null>();
  const refresh = useCallback(async () => setAccount(await sendMessage("getAccount", undefined)), []);
  useEffect(() => { refresh(); }, [refresh]);

  const handleChange = async () => {
    await refresh();
    onSync();
  };
  return (
    <section className="space-y-3 border-t border-stone-600 pt-6">
      <h2 className="text-xl text-emerald-500">Account</h2>
      {account === null && <SignInForm onChange={handleChange} />}
      {account && <AccountDetails account={account} onChange={handleChange} />}
    </section>
  );
}

function SignInForm({ onChange }: { onChange: () => void }) {
  const [fields, setFields] = useState({ url: "", name: "", password: "", invite: "" });
  const [isNew, setIsNew] = useState(false);
  const [message, setMessage] = useState("");

  const submit = async () => {
    setMessage(isNew ? "Creating your account…" : "Signing in…");
    try {
      // Firefox asks before an extension may send page content anywhere. This has to
      // come first, because browsers only allow it right after a click.
      if (import.meta.env.FIREFOX) {
        const isAllowed = await browser.permissions.request(
          { data_collection: ["authenticationInfo", "websiteContent"] } as any,
        );
        if (!isAllowed) throw new Error("Without this permission, nothing can be sent to your server");
      }
      const { invite, ...credentials } = fields;
      await sendMessage("signIn", { ...credentials, ...(isNew && { invite }) });
      onChange();
    } catch (error) {
      setMessage((error as Error).message);
    }
  };

  const input = (key: keyof typeof fields, label: string, props: InputProps) => (
    <Input
      autoCapitalize="none" autoCorrect="off" spellCheck={false} required className={textInputClass}
      aria-label={label} placeholder={label} value={fields[key]}
      onChange={event => setFields({ ...fields, [key]: event.target.value })}
      {...props}
    />
  );
  return (
    <>
      <p className="text-xs text-stone-400">
        Keeps your collections and settings the same on all your devices, through a server you run. What is on this device now is added to the account.
      </p>
      <form className="space-y-2" onSubmit={event => { event.preventDefault(); void submit(); }}>
        {input("url", "Server address", { type: "text", inputMode: "url", placeholder: "https://clip.example.com" })}
        {input("name", "Name", { type: "text", autoComplete: "username" })}
        {input("password", isNew ? "Password, at least 10 characters" : "Password", {
          type: "password", autoComplete: isNew ? "new-password" : "current-password", minLength: isNew ? 10 : undefined,
        })}
        {isNew && input("invite", "Invite code, from your server's .env file", { type: "text", autoComplete: "off" })}
        <Button type="submit" className={`${secondaryClass} w-full`}>{isNew ? "Create account" : "Sign in"}</Button>
      </form>
      <Button className={linkClass} onClick={() => { setIsNew(!isNew); setMessage(""); }}>
        {isNew ? "I already have an account" : "Create an account"}
      </Button>
      <p role="status" className="min-h-5 text-center text-sm text-emerald-300">{message}</p>
    </>
  );
}

function AccountDetails({ account, onChange }: { account: AccountState, onChange: () => void }) {
  const [isWorking, setIsWorking] = useState(false);
  const run = async (action: () => Promise<unknown>) => {
    setIsWorking(true);
    await action();
    onChange();
    setIsWorking(false);
  };

  const { syncedAt, error } = account;
  const syncedText = syncedAt ? `Last synced ${new Date(syncedAt).toLocaleString()}` : "Not synced yet";
  return (
    <>
      <p className="text-sm text-stone-300 break-words">
        Signed in as <strong>{account.name}</strong> at {new URL(account.url).host}
      </p>
      <p role="status" className={`text-sm ${error ? "text-red-300" : "text-emerald-300"}`}>
        {isWorking ? "Working…" : error ? `Couldn't sync: ${error}. ${syncedText}.` : syncedText}
      </p>
      <Field className="flex gap-2 items-start">
        <Checkbox
          checked={account.runsModel} disabled={isWorking}
          onChange={runsModel => run(() => sendMessage("setServerRunsModel", runsModel))}
          className="group size-5 mt-0.5 shrink-0 rounded-sm border-2 border-stone-500 data-checked:bg-emerald-400 cursor-pointer"
        >
          <CheckIcon className="hidden group-data-checked:block size-4" />
        </Checkbox>
        <div>
          <Label className="text-sm text-stone-300 cursor-pointer">Check images on the server</Label>
          <p className="text-xs text-stone-400">
            Only for this device, if it is slow. A small copy of each new image you see goes to your server. While it can't be reached, new images stay unchecked.
          </p>
        </div>
      </Field>
      <div className="flex gap-2">
        <Button className={secondaryClass} disabled={isWorking} onClick={() => run(() => sendMessage("syncNow", undefined))}>Sync now</Button>
        <Button className={secondaryClass} disabled={isWorking} onClick={() => run(() => sendMessage("signOut", undefined))}>Sign out</Button>
      </div>
      <p className="text-xs text-stone-400">Signing out keeps your collections on this device.</p>
    </>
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

  const loadSettings = useCallback(async () => setSettings(await sendMessage("getSettings", undefined)), []);
  useEffect(() => { loadSettings(); }, [loadSettings]);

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
      <AccountSection onSync={loadSettings} />
      <BackupSection onRestore={update} />
    </div>
  );
}
