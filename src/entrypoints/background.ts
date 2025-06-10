import { CollectionCreate, CollectionSlim, CompareCollectionsResult, Embedding, ImageScore, Settings } from "@/utils/types";
import axios from "axios";

const defaultSettings: Settings = {
  serverUrl: "http://localhost:8000"
}

let axiosInstance = axios.create({
  baseURL: defaultSettings.serverUrl
})

interface ImageScores {
  scores: Map<string, number>
}

export default defineBackground(() => {
  const imageMap = new Map<string, ImageScores>();

  const processImages = async (imageUrls: string[], collectionIds: string[]) => {
    const response = await axiosInstance.post("/compare", { images: imageUrls, collection_ids: collectionIds, prompts: [] });
    const data = response.data as CompareCollectionsResult;
    const updatedImages: ImageScores[] = data.images.map((imageScores, index) => {
      if (imageScores === null) return;
      const imageUrl = imageUrls[index];
      // Get the image entry in the map, else create one
      const imageEntry = imageMap.get(imageUrl) || { scores: new Map([]) };
      imageScores.forEach((score) => {
        // Update the entry for the url + collection_id
        imageEntry.scores.set(score.collection_id, score.score);
      });
      imageMap.set(imageUrl, imageEntry);
      return {
        uri: imageUrl, scores: Array.prototype.map.call(imageScores.entries(),
          ([collectionId, score]) => ({ collectionId, score })
        )
      };
    });

    console.log("Updated image scores: ", updatedImages);
    sendMessage("handleScoresUpdated", updatedImages);
  }

  onMessage("handleImagesFound", async message => {
    const newImages = message.data.filter(url => {
      if (!imageMap.has(url)) {
        imageMap.set(url, { scores: new Map([]) });
        return true;
      }
    });

    const response = await axiosInstance.get("/collections");
    const collections = response.data as CollectionSlim[];

    if (newImages.length) console.log("Images found: ", newImages);
    processImages(newImages, collections.map(c => c.id));
  });

  onMessage("updateSettings", async message => {
    const newSettings = message.data;
    const previousSettings = await storage.getItem<Settings | null>("local:settings");
    const settings = { ...previousSettings, ...newSettings };
    await storage.setItem<Settings>("local:settings", settings);


    axiosInstance = axios.create({
      baseURL: settings.serverUrl
    });

    return true;
  });

  onMessage("getSettings", async () => {
    const settings = await storage.getItem<Settings | null>("local:settings") || {};
    return { ...defaultSettings, ...settings };
  });

  // API Access
  onMessage("getCollections", async () => {
    const response = await axiosInstance.get("/collections");
    return response.data as CollectionSlim[];
  })

  onMessage("createCollection", async message => {
    const response = await axiosInstance.post("/collection", message.data);
    return response.data as CollectionSlim;
  })

  onMessage("createImageEmbedding", async message => {
    const response = await axiosInstance.post("/embedding/create_image", {
      collection_id: message.data.collectionId,
      uri: message.data.uri
    });
    return response.data as Embedding;
  })

  onMessage("createPromptEmbedding", async message => {
    const response = await axiosInstance.post("/embedding/create_prompt", {
      collection_id: message.data.collectionId,
      uri: message.data.text
    });
    return response.data as Embedding;
  })
});
