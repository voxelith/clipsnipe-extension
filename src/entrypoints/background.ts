export default defineBackground(() => {
  console.log('Hello background!', { id: browser.runtime.id });

  const imageMap = new Map();

  onMessage("handleImagesFound", message => {
    const newImages = message.data.filter(url => {
      if (!imageMap.has(url)) {
        imageMap.set(url, {});
        return true;
      }
    });

    if (newImages.length) console.log("Images found: ", newImages);
  });
});
