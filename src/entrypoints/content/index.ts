import { sendMessage, onMessage } from "@/utils/messaging";
import "./style.css";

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

    const handleImagesFound = async (elements: HTMLImageElement[]) => {
      if (elements.length == 0) return;
      const urls = elements.map(el => el.src);
      await sendMessage('handleImagesFound', urls);
      //elements.forEach(el => el.style.filter = 'blur(15px)');
    };

    const handleBgImagesFound = async (elements: HTMLElement[]) => {
      const urls = elements.map(extractBackgroundImageUrl);
      const filteredUrls = urls.filter(url => (
        url.startsWith("http:") || url.startsWith("https:") || url.startsWith("data:")
      ))
      if (filteredUrls.length == 0) return;
      await sendMessage('handleImagesFound', filteredUrls);
      //elements.forEach(el => el.style.filter = 'blur(15px)');
    };

    const initialImages: HTMLImageElement[] = [].slice.call(document.images);
    handleImagesFound(initialImages);

    const elements = document.body.getElementsByTagName("*");
    const [images, bgImages] = findImages(elements);

    handleImagesFound(images);
    handleBgImagesFound(bgImages);

    const imageObserver = new MutationObserver((mutationList) => {
      Array.prototype.forEach.call(mutationList, mutation => {
        if (mutation.type == 'childList') {
          if (mutation.target instanceof HTMLElement) {
            const [images, bgImages] = findImages(mutation.target.children);
            handleImagesFound(images);
            handleBgImagesFound(bgImages);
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
  }
});
