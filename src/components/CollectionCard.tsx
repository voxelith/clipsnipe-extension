import { useState } from "react";
import type { CollectionCreate, CollectionDetails, CollectionType, ExampleSummary } from "@/utils/types";
import { DEFAULT_PADDING, DEFAULT_SPLIT_BELOW } from "@/utils/scoring";
import { sendMessage } from "@/utils/messaging";
import { Button, Fieldset, Input, Select } from "@headlessui/react";
import { EyeDropperIcon, EyeIcon, EyeSlashIcon, TrashIcon, XMarkIcon } from "@heroicons/react/16/solid";

export interface CollectionCardProps {
  collection: CollectionDetails;
  onChange: () => void;
}

export interface CollectionCreateCardProps {
  collection: CollectionCreate;
  updateCollection: (collection: CollectionCreate) => void;
  onCreateCollection: () => void;
}

const inputClass = "bg-stone-900 border-stone-600 border-2 text-stone-200 text-sm rounded-sm focus:outline-none focus:border-emerald-400 block w-full p-2";
const iconClass = "p-1.5 rounded-lg hover:bg-emerald-200 hover:text-stone-700 cursor-pointer";

const typeLabels: Record<CollectionType, string> = {
  mean: "Match on average",
  hybrid: "Match grouped averages",
  max: "Match any example",
  min: "Match every example",
};

function TypeSelect({ value, onChange }: { value: CollectionType, onChange: (type: CollectionType) => void }) {
  return (
    <Select
      aria-label="How examples are combined"
      className={inputClass}
      value={value}
      onChange={event => onChange(event.target.value as CollectionType)}
    >
      {Object.entries(typeLabels).map(([type, label]) => <option value={type} key={type}>{label}</option>)}
    </Select>
  );
}

interface SliderProps {
  label: string;
  hint: string;
  value: number;
  min: number;
  max: number;
  /** Called when the user lets go, since every change rechecks all open pages. */
  onCommit: (value: number) => void;
}

function Slider({ label, hint, value, min, max, onCommit }: SliderProps) {
  const [draft, setDraft] = useState(value);
  const commit = () => { if (draft !== value) onCommit(draft); };
  return (
    <label className="block text-xs text-stone-300" title={hint}>
      <span className="flex justify-between">{label}<span>{draft.toFixed(2)}</span></span>
      <input
        type="range"
        className="block w-full accent-emerald-400 cursor-pointer"
        min={min}
        max={max}
        step={0.01}
        value={draft}
        onChange={event => setDraft(Number(event.target.value))}
        onPointerUp={commit}
        onKeyUp={commit}
        onBlur={commit}
      />
    </label>
  );
}

function ExampleChip({ example, onRemove }: { example: ExampleSummary, onRemove: () => void }) {
  const isImage = example.kind === "image";
  return (
    <li className="relative flex items-center rounded-sm bg-stone-800 text-sm">
      {isImage
        ? <img src={example.thumbnail} alt="Example" className="size-12 rounded-sm object-cover" />
        : <span className="px-2 py-1 break-words min-w-0">{example.text}</span>}
      <Button
        className={`${iconClass} p-0.5 ${isImage ? "absolute top-0 right-0 bg-stone-800/80" : ""}`}
        title="Remove example"
        onClick={onRemove}
      >
        <XMarkIcon className="size-4" />
      </Button>
    </li>
  );
}

export default function CollectionCard({ collection, onChange }: CollectionCardProps) {
  const { id, enabled, examples, groups, type } = collection;
  const isAveraged = type === "mean" || type === "hybrid";
  const [isOpen, setIsOpen] = useState(false);
  const [text, setText] = useState("");
  const [isBusy, setIsBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const run = async (action: () => Promise<unknown>) => {
    setIsBusy(true);
    setError(null);
    try {
      await action();
      onChange();
    } catch (error) {
      setError((error as Error).message);
    } finally {
      setIsBusy(false);
    }
  };

  const pickImage = () => run(async () => {
    const [tab] = await browser.tabs.query({ active: true, currentWindow: true });
    try {
      await sendMessage("handleElementPick", id, tab.id);
    } catch {
      throw new Error("Images can't be picked here. Try reloading the page.");
    }
    window.close();
  });

  const addText = () => run(async () => {
    if (!text.trim()) return;
    await sendMessage("addTextExample", { collectionId: id, text: text.trim() });
    setText("");
  });

  return (
    <li className="w-full text-base text-emerald-200 bg-stone-700 border-transparent border-2 hover:border-stone-500 rounded-sm shadow-sm">
      <div className="h-10 p-1 pl-2 flex flex-row items-center">
        <button
          className={`mr-2 grow min-w-0 truncate text-left cursor-pointer ${enabled ? "" : "opacity-50"}`}
          aria-expanded={isOpen}
          onClick={() => setIsOpen(!isOpen)}
        >
          {collection.metadata.name || "Untitled"}
          <span className="ml-2 text-xs text-stone-400">{examples.length}</span>
        </button>
        <Button className={iconClass} title="Pick an image on this page" onClick={pickImage}>
          <EyeDropperIcon className='size-4' />
        </Button>
        <Button
          className={iconClass}
          title={enabled ? "Hiding matches. Click to turn off" : "Turned off. Click to hide matches"}
          onClick={() => run(() => sendMessage("updateCollection", { id, changes: { enabled: !enabled } }))}
        >
          {enabled ? <EyeSlashIcon className='size-4' /> : <EyeIcon className='size-4' />}
        </Button>
      </div>
      {error && <p className="px-2 pb-2 text-xs text-red-300">{error}</p>}
      {isOpen && (
        <div className="p-2 pt-0 space-y-2">
          <form onSubmit={event => { event.preventDefault(); addText(); }}>
            <Input
              type="text"
              className={inputClass}
              placeholder={isBusy ? "Working…" : "Describe an image, then press Enter"}
              title="Add a text example"
              disabled={isBusy}
              value={text}
              onChange={event => setText(event.target.value)}
            />
          </form>
          {groups.map(group => (
            <section key={group.exampleIds.join()} className={isAveraged ? "rounded-sm border border-stone-600 p-1" : ""}>
              {isAveraged && (
                <p className="mb-1 text-xs text-stone-400">Hides from {group.threshold.toFixed(2)} similarity</p>
              )}
              <ul className="flex flex-wrap gap-1">
                {examples.filter(example => group.exampleIds.includes(example.id)).map(example => (
                  <ExampleChip
                    key={example.id}
                    example={example}
                    onRemove={() => run(() => sendMessage("deleteExample", example.id))}
                  />
                ))}
              </ul>
            </section>
          ))}
          {isAveraged && (
            <Slider
              label="Padding"
              hint="How much further than your least typical example an image may be. Higher hides more."
              min={0}
              max={0.4}
              value={collection.padding ?? DEFAULT_PADDING}
              onCommit={padding => run(() => sendMessage("updateCollection", { id, changes: { padding } }))}
            />
          )}
          {type === "hybrid" && (
            <Slider
              label="Split groups below"
              hint="Images less similar than this to their group's average get split off. Higher makes more, tighter groups."
              min={0.5}
              max={0.95}
              value={collection.splitBelow ?? DEFAULT_SPLIT_BELOW}
              onCommit={splitBelow => run(() => sendMessage("updateCollection", { id, changes: { splitBelow } }))}
            />
          )}
          <div className="flex flex-row items-center gap-2">
            <TypeSelect
              value={type}
              onChange={type => run(() => sendMessage("updateCollection", { id, changes: { type } }))}
            />
            <Button className={iconClass} title="Delete collection" onClick={() => {
              if (confirm(`Delete "${collection.metadata.name || "Untitled"}"?`)) run(() => sendMessage("deleteCollection", id));
            }}>
              <TrashIcon className="size-4" />
            </Button>
          </div>
        </div>
      )}
    </li>
  );
}

export function CollectionCreateCard({ collection, updateCollection, onCreateCollection }: CollectionCreateCardProps) {
  return (
    <Fieldset as="li" className="z-10 relative w-full p-1 space-y-2 text-base text-emerald-200 bg-stone-700 border-transparent border-2 hover:border-stone-500 rounded-sm shadow-sm">
      <Input
        autoFocus
        type="text"
        className={inputClass}
        placeholder="Name"
        title="Collection Name"
        value={collection.metadata.name || ""}
        onChange={(event) => {
          updateCollection({ ...collection, metadata: { ...collection.metadata, name: event.target.value } })
        }}
        onKeyDown={event => { if (event.key === "Enter") onCreateCollection(); }}
      />
      <TypeSelect value={collection.type} onChange={type => updateCollection({ ...collection, type })} />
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
