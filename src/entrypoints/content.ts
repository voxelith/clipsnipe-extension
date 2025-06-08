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

    const imagesFound = (elements: HTMLImageElement[]) => {
      if (elements.length == 0) return;
      const urls = elements.map(el => el.src);
      //elements.forEach(el => el.style.filter = 'blur(15px)');
    };

    const bgImagesFound = (elements: HTMLElement[]) => {
      if (elements.length == 0) return;
      const urls = elements.map(el => {
        const style = window.getComputedStyle(el, null);
        const url = style.backgroundImage.slice(4, -1).replace(/"/g, "");
        return url;
      });
      //elements.forEach(el => el.style.filter = 'blur(15px)');
    };

    const initialImages: HTMLImageElement[] = [].slice.call(document.images);
    imagesFound(initialImages);

    const elements = document.body.getElementsByTagName("*");
    const [images, bgImages] = findImages(elements);

    imagesFound(images);
    bgImagesFound(bgImages);

    const imageObserver = new MutationObserver((mutationList) => {
      mutationList.forEach(mutation => {
        if (mutation.type == 'childList') {
          if (mutation.target instanceof HTMLElement) {
            const [images, bgImages] = findImages(mutation.target.children);
            imagesFound(images);
            bgImagesFound(bgImages);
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

  }
});
