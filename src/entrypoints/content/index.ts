import { sendMessage, onMessage } from "@/utils/messaging";

function findImages(elements: HTMLCollection): [HTMLImageElement[], HTMLElement[]] {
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
      if (elements.length == 0) return;
      const urls = elements.map(el => {
        const style = window.getComputedStyle(el, null);
        const url = style.backgroundImage.slice(4, -1).replace(/"/g, "");
        return url;
      });
      await sendMessage('handleImagesFound', urls);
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

    let pickerBgElement: HTMLDivElement | null = null;
    let pickerElement: HTMLDivElement | null = null;

    onMessage("handleElementPick", async message => {
      console.log("Pick time!");
      if (pickerElement === null) {
        pickerBgElement = document.createElement("div");
        pickerBgElement.className = "csnipe-picker-background";

        pickerElement = document.createElement("div");
        pickerElement.className = "csnipe-picker";

        pickerBgElement.appendChild(pickerElement);
        document.body.prepend(pickerBgElement);

        console.log(pickerBgElement);
      }

      const collectionId = message.data;

      const handleMouseOver = (event: MouseEvent) => {
        if (pickerElement !== null) {

        }
      }

      document.addEventListener("mousemove", handleMouseOver);
      document.addEventListener("click", (event: MouseEvent) => {
        document.removeEventListener("mousemove", handleMouseOver);
      });
      return true;
    });
  }
});
