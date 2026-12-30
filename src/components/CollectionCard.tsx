import { useEffect, useRef, useState } from "react";
import type { CollectionCreate, CollectionDetails, CollectionType, ExampleSummary, GroupSummary } from "@/utils/types";
import {
  DEFAULT_PADDING, DEFAULT_SPLIT_BELOW, DEFAULT_TRAINED_PADDING, MIN_TRAINING_ALLOW, MIN_TRAINING_HIDE,
} from "@/utils/scoring";
import { sendMessage } from "@/utils/messaging";
import { Button, Fieldset, Input, Select } from "@headlessui/react";
import { CheckCircleIcon, EyeDropperIcon, EyeIcon, EyeSlashIcon, TrashIcon, XMarkIcon } from "@heroicons/react/16/solid";

export interface CollectionCardProps {
  collection: CollectionDetails;
  onChange: () => void;
}

export interface CollectionCreateCardProps {
  /** Null while editing, otherwise what is happening or went wrong. */
  status: string | null;
  useNameAsPhrase: boolean;
  setUseNameAsPhrase: (value: boolean) => void;
  collection: CollectionCreate;
  updateCollection: (collection: CollectionCreate) => void;
  onCreateCollection: () => void;
}

const inputClass = "bg-stone-900 border-stone-600 border-2 text-stone-200 text-sm rounded-sm focus:outline-none focus:border-emerald-400 block w-full p-2";
const iconClass = "p-1.5 pointer-coarse:p-3.5 rounded-lg hover:bg-emerald-200 hover:text-stone-700 cursor-pointer";

const typeLabels: Record<CollectionType, string> = {
  smart: "Smart (recommended)",
  mean: "Match on average",
  hybrid: "Match grouped averages",
  trained: "Match with a trained model",
  max: "Match any example",
  min: "Match every example",
};

function TypeSelect({ value, onChange }: { value: CollectionType, onChange: (type: CollectionType) => void }) {
  return (
    <Select
      aria-label="Matching mode"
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
  /** Replaces the number, for values that mean nothing to people. */
  format?: (value: number) => string;
  hint: string;
  value: number;
  min: number;
  max: number;
  step?: number;
  /** Called when the user lets go, since every change rechecks all open pages. */
  onCommit: (value: number) => void;
}

function Slider({ label, hint, value, min, max, step = 0.01, format = value => value.toFixed(2), onCommit }: SliderProps) {
  const [draft, setDraft] = useState(value);
  const commit = () => { if (draft !== value) onCommit(draft); };
  return (
    <label className="block text-xs text-stone-300" title={hint}>
      <span className="flex justify-between">{label}<span>{format(draft)}</span></span>
      <input
        type="range"
        className="block w-full accent-emerald-400 cursor-pointer"
        min={min}
        max={max}
        step={step}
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

interface GroupListProps {
  groups: GroupSummary[];
  examples: ExampleSummary[];
  /** Describes the groups' thresholds. Omit when each group is a single example. */
  verb?: string;
  onRemove: (exampleId: string) => void;
}

function GroupList({ groups, examples, verb, onRemove }: GroupListProps) {
  return groups.map(group => (
    <section key={group.exampleIds.join()} className={verb ? "rounded-sm border border-stone-600 p-1" : ""}>
      {verb && <p className="mb-1 text-xs text-stone-400">{verb} from {group.threshold.toFixed(2)} similarity</p>}
      <ul className="flex flex-wrap gap-1">
        {examples.filter(example => group.exampleIds.includes(example.id)).map(example => (
          <ExampleChip key={example.id} example={example} onRemove={() => onRemove(example.id)} />
        ))}
      </ul>
    </section>
  ));
}

function describeStrictness(value: number): string {
  if (value === 0) return "Balanced";
  return `${Math.abs(value) > 1 ? "Much" : "A little"} ${value > 0 ? "stricter" : "looser"}`;
}

interface SmartExamplesProps {
  examples: ExampleSummary[];
  onRemove: (exampleId: string) => void;
}

function SmartExamples({ examples, onRemove }: SmartExamplesProps) {
  const chips = (items: ExampleSummary[]) => (
    <ul className="flex flex-wrap gap-1">
      {items.map(example => <ExampleChip key={example.id} example={example} onRemove={() => onRemove(example.id)} />)}
    </ul>
  );
  const hidden = examples.filter(example => !example.allow);
  const allowed = examples.filter(example => example.allow);
  return (
    <>
      {hidden.length === 0
        ? <p className="text-xs text-amber-200">Describe what to hide, or pick images to hide.</p>
        : chips(hidden)}
      {allowed.length > 0 && (
        <div className="space-y-2 border-t border-stone-600 pt-2">
          <h2 className="text-sm">Allowed</h2>
          {chips(allowed)}
        </div>
      )}
    </>
  );
}

function TrainingStatus({ collection: { examples, isTrained } }: { collection: CollectionDetails }) {
  const images = examples.filter(example => example.kind === "image");
  const allowed = images.filter(example => example.allow).length;
  const hidden = images.length - allowed;
  if (isTrained) {
    return (
      <p className="text-xs text-emerald-300">
        Trained on {hidden} hidden and {allowed} allowed images. Allow many different kinds of images for the best results.
      </p>
    );
  }
  const needs = [
    hidden < MIN_TRAINING_HIDE && `${MIN_TRAINING_HIDE - hidden} more to hide`,
    allowed < MIN_TRAINING_ALLOW && `${MIN_TRAINING_ALLOW - allowed} more to allow`,
  ].filter(Boolean).join(" and ");
  return <p className="text-xs text-amber-200">Not trained yet: pick {needs}. Using grouped averages until then.</p>;
}

interface QuestionProps {
  text: string;
  action: string;
  onConfirm: () => void;
  onCancel: () => void;
}

/** Browser dialogs are unreliable in extension popups, above all on phones. */
function Question({ text, action, onConfirm, onCancel }: QuestionProps) {
  const card = useRef<HTMLDivElement>(null);
  useEffect(() => { card.current?.scrollIntoView({ block: "nearest" }); }, []);
  const buttonClass = "grow h-9 pointer-coarse:h-11 rounded-sm border-2 cursor-pointer";
  return (
    <div ref={card} role="alertdialog" aria-label={text} className="p-2 space-y-2 text-sm text-stone-200">
      <p>{text}</p>
      <div className="flex gap-2">
        <Button autoFocus className={`${buttonClass} border-stone-500 hover:border-emerald-400`} onClick={onCancel}>Cancel</Button>
        <Button className={`${buttonClass} border-transparent bg-red-400 text-stone-900 hover:border-red-200`} onClick={onConfirm}>{action}</Button>
      </div>
    </div>
  );
}

export default function CollectionCard({ collection, onChange }: CollectionCardProps) {
  const { id, enabled, examples, hide, allow, type, isTrained } = collection;
  const isGrouped = type === "hybrid" || type === "trained";
  const isAveraged = type === "mean" || isGrouped;
  const [isOpen, setIsOpen] = useState(false);
  const [text, setText] = useState("");
  const [isBusy, setIsBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [question, setQuestion] = useState<"turnOff" | "delete" | null>(null);
  const name = collection.metadata.name || "Untitled";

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

  const removeExample = (exampleId: string) => run(() => sendMessage("deleteExample", exampleId));

  const pickImage = (allow: boolean) => run(async () => {
    const [tab] = await browser.tabs.query({ active: true, currentWindow: true });
    try {
      await sendMessage("handleElementPick", { collectionId: id, allow }, tab.id);
    } catch {
      throw new Error("Images can't be picked here. Try reloading the page.");
    }
    window.close();
  });

  const toggleEnabled = () => {
    setQuestion(null);
    run(() => sendMessage("updateCollection", { id, changes: { enabled: !enabled } }));
  };

  const addText = () => run(async () => {
    if (!text.trim()) return;
    await sendMessage("addTextExample", { collectionId: id, text: text.trim() });
    setText("");
  });

  return (
    <li className="w-full text-base text-emerald-200 bg-stone-700 border-transparent border-2 hover:border-stone-500 rounded-sm shadow-sm">
      <div className="h-10 pointer-coarse:h-13 p-1 pl-2 flex flex-row items-center">
        <button
          className={`mr-2 grow min-w-0 truncate text-left cursor-pointer ${enabled ? "" : "opacity-50"}`}
          aria-expanded={isOpen}
          onClick={() => setIsOpen(!isOpen)}
        >
          {name}
          <span className="ml-2 text-xs text-stone-400">{examples.length}</span>
        </button>
        <Button className={iconClass} title="Pick images to hide" onClick={() => pickImage(false)}>
          <EyeDropperIcon className='size-4' />
        </Button>
        <Button className={iconClass} title="Pick images to allow" onClick={() => pickImage(true)}>
          <CheckCircleIcon className='size-4' />
        </Button>
        <Button
          className={iconClass}
          title={enabled ? "Hiding matches. Click to turn off" : "Turned off. Click to hide matches"}
          onClick={() => (enabled ? setQuestion("turnOff") : toggleEnabled())}
        >
          {enabled ? <EyeSlashIcon className='size-4' /> : <EyeIcon className='size-4' />}
        </Button>
      </div>
      {error && <p className="px-2 pb-2 text-xs text-red-300">{error}</p>}
      {question === "turnOff" && (
        <Question
          text={`Turn off "${name}"? The images it hides will show in all open tabs.`}
          action="Turn off"
          onConfirm={toggleEnabled}
          onCancel={() => setQuestion(null)}
        />
      )}
      {question === "delete" && (
        <Question
          text={`Delete "${name}"? This also deletes its examples.`}
          action="Delete"
          onConfirm={() => run(() => sendMessage("deleteCollection", id))}
          onCancel={() => setQuestion(null)}
        />
      )}
      {isOpen && (
        <div className="p-2 pt-0 space-y-2">
          <form onSubmit={event => { event.preventDefault(); addText(); }}>
            <Input
              type="text"
              className={inputClass}
              placeholder={isBusy ? "Working…" : "Add words, such as dogs"}
              title="Add a text example"
              disabled={isBusy}
              value={text}
              onChange={event => setText(event.target.value)}
            />
          </form>
          {type === "smart" && (
            <>
              <SmartExamples examples={examples} onRemove={removeExample} />
              <Slider
                label="Strictness"
                hint="Stricter hides more images, including more by mistake."
                min={-2}
                max={2}
                step={0.5}
                format={describeStrictness}
                value={collection.strictness ?? 0}
                onCommit={strictness => run(() => sendMessage("updateCollection", { id, changes: { strictness } }))}
              />
            </>
          )}
          {type === "trained" && <TrainingStatus collection={collection} />}
          <GroupList groups={hide} examples={examples} verb={isTrained ? "Considers" : isAveraged ? "Hides" : undefined} onRemove={removeExample} />
          {isAveraged && (
            <Slider
              // The default changes once trained, so start over with the new value.
              key={String(isTrained)}
              label="Padding"
              hint="How much further than your least typical example an image may be. Higher hides more."
              min={0}
              max={0.4}
              value={collection.padding ?? (isTrained ? DEFAULT_TRAINED_PADDING : DEFAULT_PADDING)}
              onCommit={padding => run(() => sendMessage("updateCollection", { id, changes: { padding } }))}
            />
          )}
          {isGrouped && (
            <Slider
              label="Split groups below"
              hint="Images less similar than this to their group's average get split off. Higher makes more, tighter groups."
              min={0.5}
              max={0.95}
              value={collection.splitBelow ?? DEFAULT_SPLIT_BELOW}
              onCommit={splitBelow => run(() => sendMessage("updateCollection", { id, changes: { splitBelow } }))}
            />
          )}
          {allow.length > 0 && (
            <div className="space-y-2 border-t border-stone-600 pt-2">
              <h2 className="text-sm" title={isTrained ? "Examples of what to show, for training" : "Shown when closer to these than to anything above"}>Allowed</h2>
              <GroupList groups={allow} examples={examples} verb={isAveraged && !isTrained ? "Allows" : undefined} onRemove={removeExample} />
              {isAveraged && !isTrained && (
                <Slider
                  label="Allow padding"
                  hint="How much further than your least typical allowed image an image may be. Higher shows more."
                  min={0}
                  max={0.4}
                  value={collection.allowPadding ?? DEFAULT_PADDING}
                  onCommit={allowPadding => run(() => sendMessage("updateCollection", { id, changes: { allowPadding } }))}
                />
              )}
            </div>
          )}
          <div className="flex flex-row items-start gap-2">
            <details className="grow text-xs text-stone-300" open={type !== "smart"}>
              <summary className="py-1 cursor-pointer">Advanced</summary>
              <TypeSelect
                value={type}
                onChange={type => run(() => sendMessage("updateCollection", { id, changes: { type } }))}
              />
            </details>
            <Button className={iconClass} title="Delete collection" onClick={() => setQuestion("delete")}>
              <TrashIcon className="size-4" />
            </Button>
          </div>
        </div>
      )}
    </li>
  );
}

export function CollectionCreateCard({
  collection, updateCollection, onCreateCollection, status, useNameAsPhrase, setUseNameAsPhrase,
}: CollectionCreateCardProps) {
  // The form opens at the end of the list, which may be out of view.
  const saveButton = useRef<HTMLButtonElement>(null);
  useEffect(() => { saveButton.current?.scrollIntoView({ block: "end" }); }, []);

  return (
    <Fieldset as="li" className="z-10 relative w-full p-1 space-y-2 text-base text-emerald-200 bg-stone-700 border-transparent border-2 hover:border-stone-500 rounded-sm shadow-sm">
      <Input
        autoFocus
        type="text"
        className={inputClass}
        placeholder="What to hide, such as dogs"
        title="Collection Name"
        value={collection.metadata.name || ""}
        onChange={(event) => {
          updateCollection({ ...collection, metadata: { ...collection.metadata, name: event.target.value } })
        }}
        onKeyDown={event => { if (event.key === "Enter") onCreateCollection(); }}
      />
      <label className="flex items-center gap-2 px-1 text-sm">
        <input
          type="checkbox"
          className="accent-emerald-400"
          checked={useNameAsPhrase}
          onChange={event => setUseNameAsPhrase(event.target.checked)}
        />
        Hide images that match this name
      </label>
      {status && <p role="status" className="px-1 text-xs text-stone-300">{status}</p>}
      <Button
        ref={saveButton}
        title="Create Collection"
        className="w-full h-10 flex flex-row items-center justify-center rounded-sm bg-emerald-400 text-stone-800 border-2 border-transparent hover:border-emerald-100 cursor-pointer"
        onClick={() => onCreateCollection()}
      >
        Save
      </Button>
    </Fieldset>
  );
}
