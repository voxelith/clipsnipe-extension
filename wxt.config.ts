import { createRequire } from 'node:module';
import { dirname, join } from 'node:path';
import { defineConfig } from 'wxt';
import tailwindcss from "@tailwindcss/vite";

const require = createRequire(import.meta.url);

// Extensions may not load remote code, so ONNX Runtime ships inside the package.
const ortDir = dirname(require.resolve('onnxruntime-web/ort-wasm-simd-threaded.asyncify.wasm'));
const ortFiles = ['ort-wasm-simd-threaded.asyncify.mjs', 'ort-wasm-simd-threaded.asyncify.wasm'];

// See https://wxt.dev/api/config.html
export default defineConfig({
  manifest: ({ browser, manifestVersion }) => ({
    name: "ClipSnipe",
    description: "Filter images with the power of CLIP embeddings!",
    permissions: [
      'storage',
      'unlimitedStorage',
      ...(browser === 'firefox' ? [] : ['offscreen']),
    ],
    ...(browser === 'firefox' && {
      browser_specific_settings: {
        gecko: {
          id: 'clipsnipe@voxelith',
          strict_min_version: '140.0',
          // Images only leave the device if the user signs in to a server, which asks first.
          data_collection_permissions: { required: ['none'], optional: ['authenticationInfo', 'websiteContent'] },
        },
        gecko_android: { strict_min_version: '142.0' },
      },
    }),
    // Lets the CLIP worker download images from any site without CORS errors.
    host_permissions: ['<all_urls>'],
    content_security_policy: {
      extension_pages: "script-src 'self' 'wasm-unsafe-eval'; object-src 'self';",
    },
    // Cross-origin isolation enables multi-threaded WASM.
    ...(manifestVersion === 3 && {
      cross_origin_embedder_policy: { value: 'require-corp' },
      cross_origin_opener_policy: { value: 'same-origin' },
    }),
  }),
  modules: ['@wxt-dev/module-react'],
  srcDir: 'src',
  publicDir: 'public',
  hooks: {
    'build:publicAssets': (_, files) => {
      for (const file of ortFiles) {
        files.push({ absoluteSrc: join(ortDir, file), relativeDest: `ort/${file}` });
      }
    },
  },
  vite: () => ({
    plugins: [tailwindcss()],
    resolve: {
      alias: {
        // The default entry inlines its loader and makes Vite embed the 27 MB WASM file.
        'onnxruntime-web/webgpu': join(ortDir, 'ort.webgpu.min.mjs'),
      },
    },
  }),
});
