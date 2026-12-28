# ClipSnipe

A browser extension that hides images matching collections you define, using CLIP embeddings. Everything runs in the browser: images are never sent to a server.

## Using it

1. Create a collection in the popup.
2. Add examples: describe an image in text, or use the eyedropper to pick an image on the page.
3. Images that match an enabled collection are hidden. Tune the thresholds in the extension's options.

The CLIP model (`Xenova/clip-vit-base-patch32`) is downloaded from huggingface.co the first time it is needed, then cached. That is about 90 MB for images on the CPU, or 180–350 MB with WebGPU, plus 65 MB for text.

## How it works

```
content script       finds images near the screen, hides them until checked
  → background       looks up cached embeddings, scores them against collections
  → offscreen page   (Chrome only; Firefox starts the worker from its background page)
  → clip-worker      downloads and resizes the image, runs CLIP on WebGPU or WASM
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
