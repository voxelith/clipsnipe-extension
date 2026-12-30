# ClipSnipe

A browser extension that hides images matching collections you define, using CLIP embeddings. Everything runs in the browser: images are not sent to a server, unless you turn that on for [your own](server/README.md).

## Using it

1. Create a collection in the popup and name what to hide, such as "dogs".
2. Correct mistakes: use the pick icons to label images on the page to hide or allow.

The CLIP model (`Xenova/clip-vit-base-patch32`) is downloaded from huggingface.co the first time it is needed, then cached. That is about 90 MB for images on the CPU, or 180–350 MB with WebGPU, plus 65 MB for text.

## Smart matching

New collections use the smart mode. It compares each image with a built-in reference set of ordinary images and words, to decide whether it is more like what should be hidden than like everything else:

- **Words** are scored by how far an image stands out from how the phrase scores on the reference images, and by whether it beats reference words with a different meaning.
- **Labelled images** train a small classifier (logistic regression) against the reference images. Its influence grows with the number of labels.
- An image nearly identical to a labelled one always gets that label.

The strictness slider shifts the decision either way. Specific words work better than broad ones: "cats" and "dogs" beat "animals".

The reference set in `public/reference` holds CLIP embeddings of 1,200 images from [Open Images](https://storage.googleapis.com/openimages/web/index.html) (images CC BY 2.0, class names CC BY 4.0). `scripts/build-reference.mjs` rebuilds it.

## Advanced matching modes

These only look at the examples, not at the reference set.

| Mode | Hides an image when |
| --- | --- |
| Match on average | it is close enough to the average of all example images |
| Match grouped averages | it is close enough to the average of any group of similar examples |
| Match with a trained model | it is close enough to a group, and a classifier trained on your examples agrees |
| Match any example | it is close enough to at least one example |
| Match every example | it is close enough to all examples |

The averaging modes set their own thresholds: the similarity of the least typical example to its average, minus the collection's **padding**. Grouped averages start as one group, and split when an example is less similar to its average than **split groups below**. Text examples never mix with images. They, and images on their own, use the fixed thresholds from the options.

### Allowed images

The two pick icons in a collection start labelling images on the page: click images to hide or allow them, click again to undo, hold Ctrl (Command on a Mac) to do the opposite, and press Escape when done. Hidden images show while you point at them. Allowed images form groups with their own thresholds and padding, and make exceptions within their collection. An image that matches both kinds of group is shown only if it is closer to an allowed group than to any hide group, so a few exceptions do not undo the filter.

### Trained model

The trained mode fits a logistic regression to the embeddings of the hidden and allowed images. It retrains whenever they change, which takes a fraction of a second. It needs 5 images to hide and 10 to allow, and works like grouped averages until then.

The classifier only judges images that already match a hide group. On its own it would be unreliable for kinds of images it has no examples of. For the same reason, allow a variety of images rather than many similar ones.

## Backup

**Settings and backup** in the popup saves your collections, examples and settings to a JSON file, and restores them. Restoring returns the collections in the file to how they were, and keeps any others. The file holds small copies of the images you picked. The image cache and trained models are left out, because the extension rebuilds them.

## Accounts and your own server

Nothing needs a server: the model runs on the device, in a Web Worker. If you run [the server](server/README.md), an account on it keeps your collections and settings the same on all your devices. Devices that are too slow for the model can also let the server check their images.

A device syncs a few seconds after you change something, when you open the popup, and at most once a minute when you open pages. If the same thing changed on two devices, the last one to sync wins. Turning a collection off turns it off everywhere.

## Firefox and Android

`npm run zip:firefox` builds the version for Firefox, which also runs on Firefox for Android. Firefox only installs add-ons signed by Mozilla: submit the zip at [addons.mozilla.org](https://addons.mozilla.org/developers/), along with the sources zip that the same command makes.

## How it works

```
content script       finds images near the screen, hides them until checked
  → background       looks up cached embeddings, scores them against collections
  → offscreen page   (Chrome only; Firefox starts the worker from its background page)
  → clip-worker      downloads and resizes the image, runs CLIP on WebGPU or WASM (or asks your server)
```

- Embeddings are cached in IndexedDB under a hash of the image URL, so changing a collection does not run the model again.
- If the extension cannot download an image, the content script tries to read it from inside the page. This covers `blob:` URLs and images that need cookies.

## Development

```bash
npm install
npm run dev          # or dev:firefox
npm run compile      # type check
npm test
npm run build        # or build:firefox
```
