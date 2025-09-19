import { sendMessage, onMessage } from "@/utils/messaging";
import { db } from "@/utils/db";
import "./style.css";
import { max, maxBy, some } from "lodash";

interface PickerContext {
  highlightEl: HTMLDivElement;
  backgroundEl: HTMLDivElement;
  collectionId: string;
}

function findImages(elements: HTMLCollection | Element[]): [HTMLImageElement[], HTMLElement[]] {
  const images: HTMLImageElement[] = [];
  const bgImages: HTMLElement[] = [];

  Array.prototype.forEach.call(elements, (el) => {
    var style = window.getComputedStyle(el);
    if (el.tagName === "IMG") {
      images.push(el);
    } else if (style.backgroundImage != "none") {
      bgImages.push(el);
    }
  });
  return [images, bgImages];
}

function extractBackgroundImageUrl(el: HTMLElement): string {
  const style = window.getComputedStyle(el, null);
  const url = style.backgroundImage.slice(4, -1).replace(/"/g, "");
  return url;
}

export default defineContentScript({
  matches: ['http://*/*', 'https://*/*'],
  runAt: 'document_end',
  main() {
    console.info('Content script loaded.');

    const imageElements = new Map<string, Set<HTMLElement>>();
    const threshold = 0.7;

    const updateImageElements = (url: string, el: HTMLElement) => {
      const urlElementSet = imageElements.get(url) || new Set();
      urlElementSet.add(el);
      imageElements.set(url, urlElementSet);
    }

    const handleImagesFound = async (elements: HTMLImageElement[]) => {
      if (elements.length == 0) return [];
      const urls = elements.map(el => {
        const url = el.src;
        updateImageElements(url, el);
        //prerenderImage(el);
        return url;
      });
      elements.forEach(el => el.classList.add("csnipe-unknown"));
      sendMessage('handleImagesFound', urls);
      return urls;
    };

    const handleBgImagesFound = async (elements: HTMLElement[]) => {
      const urls = elements.map(el => {
        const url = extractBackgroundImageUrl(el);
        updateImageElements(url, el);
        return url;
      });
      const filteredUrls = urls.filter(url => (
        url.startsWith("http:") || url.startsWith("https:") || url.startsWith("data:")
      ))
      if (filteredUrls.length == 0) return [];
      elements.forEach(el => el.classList.add("csnipe-unknown"));
      sendMessage('handleImagesFound', filteredUrls);
      return filteredUrls;
      //elements.forEach(el => el.style.filter = 'blur(15px)');
    };

    const maxPixels = 256 * 256;
    const canvas = document.createElement("canvas");
    const imageCtx = canvas.getContext("2d");

    const prerenderImage = (el: HTMLElement) => {
      if (el instanceof HTMLImageElement) {
        const nPixels = el.naturalWidth * el.naturalHeight;
        const scale = Math.sqrt(Math.min(maxPixels / nPixels, 1));
        const width = Math.floor(el.naturalWidth * scale);
        const height = Math.floor(el.naturalHeight * scale);

        canvas.width = width;
        canvas.height = height;
        imageCtx?.clearRect(0, 0, width, height);
        imageCtx?.drawImage(el, 0, 0, el.naturalWidth, el.naturalHeight, 0, 0, width, height);

        const imageUrl = canvas.toDataURL("image/png");
        console.log(imageUrl);
      }
    }

    const hideAboveThreshold = async (urls: string[], threshold = 0.7) => {
      for (const url of urls) {
        const scores = await sendMessage("getScores", url);
        if (scores.length == 0) return;
        const isBlocked = some(scores, item => item.score >= threshold);
        const elementSet = imageElements.get(url);
        if (elementSet !== undefined) {
          if (isBlocked) {
            elementSet.forEach(el => {
              el.classList.remove("csnipe-unknown");
              el.classList.add("csnipe-blocked");
            })
          } else {
            elementSet.forEach(el => {
              el.classList.remove("csnipe-unknown");
              el.classList.add("csnipe-allowed");
            })
          }
        }
      }
    }

    const initialImages: HTMLImageElement[] = [].slice.call(document.images);
    handleImagesFound(initialImages).then(urls => hideAboveThreshold(urls));

    const elements = document.body.getElementsByTagName("*");
    const [images, bgImages] = findImages(elements);

    handleImagesFound(images).then(urls => hideAboveThreshold(urls));
    handleBgImagesFound(bgImages).then(urls => hideAboveThreshold(urls));

    const imageObserver = new MutationObserver((mutationList) => {
      Array.prototype.forEach.call(mutationList, mutation => {
        if (mutation.type == 'childList') {
          if (mutation.target instanceof HTMLElement) {
            const [images, bgImages] = findImages(mutation.target.children);
            handleImagesFound(images).then(urls => hideAboveThreshold(urls));
            handleBgImagesFound(bgImages).then(urls => hideAboveThreshold(urls));
          }
        }
      });
    });
    imageObserver.observe(document.body, {
      characterData: true,
      attributes: false,
      childList: true,
      subtree: true
    });

    let pickerContext: PickerContext | null = null;

    onMessage("handleElementPick", async message => {
      const handleMouseOver = (event: MouseEvent) => {
        const el = document.elementsFromPoint(event.clientX, event.clientY)[1];
        if (el === undefined) return;
        if (pickerContext === null) return;
        const { highlightEl } = pickerContext;
        const rect = el.getBoundingClientRect();
        highlightEl.style.top = `${rect.top.toString()}px`;
        highlightEl.style.left = `${rect.left.toString()}px`;
        highlightEl.style.width = `${rect.width.toString()}px`;
        highlightEl.style.height = `${rect.height.toString()}px`;
      }

      const collectionId = message.data;
      if (pickerContext === null) {
        const backgroundEl = document.createElement("div");
        backgroundEl.className = "csnipe-picker-bg";

        const highlightEl = document.createElement("div");
        highlightEl.className = "csnipe-picker";

        backgroundEl.appendChild(highlightEl);
        document.body.prepend(backgroundEl);

        pickerContext = { highlightEl, backgroundEl, collectionId };

        backgroundEl.addEventListener("mousemove", handleMouseOver);
        backgroundEl.addEventListener("click", (event: MouseEvent) => {
          const elements = document.elementsFromPoint(event.clientX, event.clientY).slice(1);

          const [images, bgImages] = findImages(elements);
          if (images[0] !== undefined) {
            sendMessage("createImageEmbedding", { collectionId, uri: images[0].src });
          } else if (bgImages[0] !== undefined) {
            const uri = extractBackgroundImageUrl(bgImages[0]);
            sendMessage("createImageEmbedding", { collectionId, uri })
          }

          // Clean up everything
          backgroundEl.removeEventListener("mousemove", handleMouseOver);
          pickerContext?.backgroundEl.remove();
          pickerContext = null;
        }, { once: true });
      }


      return true;
    });

    onMessage("handleScoresUpdated", async message => {
      const urls = message.data;
      hideAboveThreshold(urls);
    });
  }
});
