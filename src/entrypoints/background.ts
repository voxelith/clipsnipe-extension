import { CollectionCreate, CollectionSlim, Settings } from "@/utils/types";
import axios from "axios";

const defaultSettings: Settings = {
  serverUrl: "http://localhost:8000"
}

let axiosInstance = axios.create({
  baseURL: defaultSettings.serverUrl
})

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
});
