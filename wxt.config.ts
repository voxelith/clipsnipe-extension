import { defineConfig } from 'wxt';
import tailwindcss from "@tailwindcss/vite";

// See https://wxt.dev/api/config.html
export default defineConfig({
  manifest: {
    name: "ClipSnipe",
    description: "Filter images with the power of CLIP embeddings!",
    permissions: ['storage', 'tabs', 'webRequest']
  },
  modules: ['@wxt-dev/module-react'],
  srcDir: 'src',
  vite: () => ({
    plugins: [tailwindcss()],
  }),
});
