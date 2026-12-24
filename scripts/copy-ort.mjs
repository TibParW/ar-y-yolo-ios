import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const rootDir = path.resolve(__dirname, '..');

const srcDir = path.join(rootDir, 'node_modules', 'onnxruntime-web', 'dist');
const destDir = path.join(rootDir, 'public', 'ort');

if (!fs.existsSync(srcDir)) {
  console.warn(`[copy-ort] Source directory not found: ${srcDir}`);
  process.exit(0);
}

fs.mkdirSync(destDir, { recursive: true });

// Remove stale .wasm and .mjs artifacts before copying current ORT assets.
for (const entry of fs.readdirSync(destDir)) {
  if (entry.endsWith('.wasm') || entry.endsWith('.mjs')) {
    fs.unlinkSync(path.join(destDir, entry));
  }
}

const files = fs
  .readdirSync(srcDir)
  .filter((name) => name.endsWith('.wasm') || name.endsWith('.mjs'))
  .sort();

for (const file of files) {
  fs.copyFileSync(path.join(srcDir, file), path.join(destDir, file));
}

console.log(`[copy-ort] Copied ${files.length} ORT assets to ${destDir}`);
