import { CollectionSlim, Embedding, Settings } from "@/utils/types";
import axios from "axios";
import { sendMessage } from "@/utils/messaging";
import { db } from "@/utils/db";
import { difference } from "lodash";

const defaultSettings: Settings = {
  serverUrl: "http://localhost:8000"
}

let axiosInstance = axios.create({
  baseURL: defaultSettings.serverUrl
})

interface CollectionScore {
  collection_id: string;
  score: number;
}

export default defineBackground(() => {
  let imageQueue: string[] = [];
  const processImages = async (imageUrls: string[], collectionIds: string[]) => {
    const response = await axiosInstance.post("/compare/images", { images: imageUrls, collection_ids: collectionIds });
    const data = response.data as Array<Array<CompareCollectionsItem> | null>;

    let index = 0;
    for (const imageScoreArray of data) {
      if (imageScoreArray === null) return;
      const url = imageUrls[index];
      for (const item of imageScoreArray) {
        await db.scores.put({ url, collection_id: item.collection_id, score: item.score });
      }
      index++;
    }

    const updatedImageUrls = data
      .filter(imageScores => imageScores !== null)
      .map((_, index) => imageUrls[index]);

    const tabs = await browser.tabs.query({ active: true });
    tabs.forEach(tab => {
      if (tab.id === undefined) return;
      sendMessage("handleScoresUpdated", updatedImageUrls, tab.id);
    })

    // console.log(await db.scores.where("url").anyOf(updatedImageUrls).toArray());
  }

  const getCollections = async () => {
    const existingCollections = await db.collections.toArray();
    if (existingCollections.length > 0) return existingCollections;

    const response = await axiosInstance.get("/collections");
    const collections = response.data as CollectionSlim[];
    await db.collections.bulkAdd(collections);

    return collections;
  }

  onMessage("getScores", async message => {
    const url = message.data;
    const scores = await db.scores.where("url").equals(url).toArray();
    return scores;
  });

  onMessage("handleImagesFound", async message => {
    const urls = message.data;
    const scoreRecords = await db.scores.where("url").anyOf(urls).toArray();
    const newImageUrls = difference(urls, scoreRecords.map(item => item.url));

    // const collections = await getCollections();
    newImageUrls.forEach(url => imageQueue.push(url));

    //if (newImageUrls.length == 0) return;
    // processImages(newImageUrls, collections.map(c => c.id));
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

  onMessage("refreshCollections", async () => {
    await db.collections.clear();

    const response = await axiosInstance.get("/collections");
    const collections = response.data as CollectionSlim[];
    await db.collections.bulkAdd(collections);

    return collections;
  })

  // API Access
  onMessage("getCollections", getCollections);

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

  setInterval(async () => {
    const collections = await getCollections();
    if (imageQueue.length == 0) return;

    processImages(imageQueue, collections.map(c => c.id));
    imageQueue = [];
  }, 250);

  browser.webRequest.onBeforeRequest.addListener((details) => {
    if (details.type !== "image") return;
    imageQueue.push(details.url);
    return undefined;
  }, { urls: ["<all_urls>"] });
});
