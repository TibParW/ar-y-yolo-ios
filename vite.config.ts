import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { defineConfig, type Plugin } from 'vite';
import react from '@vitejs/plugin-react';
import tailwindcss from '@tailwindcss/vite';
import basicSsl from '@vitejs/plugin-basic-ssl';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ortDir = path.resolve(__dirname, 'public/ort');

const crossOriginHeaders = {
  'Cross-Origin-Opener-Policy': 'same-origin',
  'Cross-Origin-Embedder-Policy': 'require-corp',
};

const edgeProxy = {
  '/ws-edge': {
    target: 'ws://127.0.0.1:8765',
    ws: true,
  },
};

/**
 * Serves prebuilt ONNX Runtime Web `.mjs`/`.wasm` files directly from `public/ort/`
 * before Vite's transform middleware intercepts dynamic `/ort/*.mjs` imports.
 */
function serveOrtAssets(): Plugin {
  return {
    name: 'serve-ort-assets',
    configureServer(server) {
      server.middlewares.use((req, res, next) => {
        if ((req.method !== 'GET' && req.method !== 'HEAD') || !req.url) {
          next();
          return;
        }

        const urlPath = req.url.split('?')[0];
        if (!urlPath.startsWith('/ort/')) {
          next();
          return;
        }

        const rel = urlPath.slice('/ort/'.length);
        if (!rel || rel.includes('/') || rel.includes('\\')) {
          next();
          return;
        }

        const safeName = path.basename(rel);
        const filePath = path.resolve(ortDir, safeName);
        if (!filePath.startsWith(ortDir + path.sep) || !fs.existsSync(filePath)) {
          next();
          return;
        }

        const stat = fs.statSync(filePath);
        if (!stat.isFile()) {
          next();
          return;
        }

        if (safeName.endsWith('.mjs') || safeName.endsWith('.js')) {
          res.setHeader('Content-Type', 'text/javascript; charset=utf-8');
        } else if (safeName.endsWith('.wasm')) {
          res.setHeader('Content-Type', 'application/wasm');
        }
        res.setHeader('Content-Length', String(stat.size));
        res.setHeader('Cross-Origin-Resource-Policy', 'same-origin');
        res.setHeader('Cross-Origin-Opener-Policy', 'same-origin');
        res.setHeader('Cross-Origin-Embedder-Policy', 'require-corp');
        res.setHeader('Cache-Control', 'no-cache');

        if (req.method === 'HEAD') {
          res.end();
          return;
        }

        fs.createReadStream(filePath).pipe(res);
      });
    },
  };
}

export default defineConfig({
  base: '/yolo/',
  plugins: [serveOrtAssets(), react(), tailwindcss(), basicSsl()],
  server: {
    host: true,
    port: 5173,
    headers: crossOriginHeaders,
    proxy: edgeProxy,
  },
  preview: {
    host: true,
    port: 4173,
    headers: crossOriginHeaders,
    proxy: edgeProxy,
  },
  optimizeDeps: {
    exclude: ['onnxruntime-web', 'onnxruntime-web/all'],
  },
});
