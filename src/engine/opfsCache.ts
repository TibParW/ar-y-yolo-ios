const CACHE_DIR_NAME = 'ary-model-cache';
const memoryFallback = new Map<string, Uint8Array>();

let persistRequested = false;

function sanitizeCacheKey(key: string): string {
  const safe = key.replace(/[^a-zA-Z0-9._-]/g, '_');
  return safe.length > 120 ? safe.slice(0, 120) : safe || 'model';
}

async function getCacheDirectory(): Promise<FileSystemDirectoryHandle | null> {
  if (
    typeof navigator === 'undefined' ||
    !navigator.storage ||
    typeof navigator.storage.getDirectory !== 'function'
  ) {
    return null;
  }
  const root = await navigator.storage.getDirectory();
  return root.getDirectoryHandle(CACHE_DIR_NAME, { create: true });
}

/**
 * Stores ONNX model bytes in Origin Private File System (OPFS) with best-effort
 * persistence, falling back to an in-memory Map when OPFS is unavailable.
 */
export async function cacheModelBytes(key: string, bytes: Uint8Array): Promise<boolean> {
  const copy = new Uint8Array(bytes.byteLength);
  copy.set(bytes);
  memoryFallback.set(key, copy);

  try {
    if (!persistRequested && typeof navigator !== 'undefined' && typeof navigator.storage?.persist === 'function') {
      persistRequested = true;
      void navigator.storage.persist().catch(() => false);
    }

    const dir = await getCacheDirectory();
    if (!dir) {
      return false;
    }

    const fileHandle = await dir.getFileHandle(sanitizeCacheKey(key), { create: true });
    const writable = await fileHandle.createWritable();
    await writable.write(copy);
    await writable.close();
    return true;
  } catch {
    return false;
  }
}

/**
 * Loads cached ONNX model bytes from OPFS, or from the in-memory fallback Map.
 */
export async function loadCachedModelBytes(key: string): Promise<Uint8Array | null> {
  try {
    const dir = await getCacheDirectory();
    if (dir) {
      const fileHandle = await dir.getFileHandle(sanitizeCacheKey(key), { create: false });
      const file = await fileHandle.getFile();
      const buffer = await file.arrayBuffer();
      const bytes = new Uint8Array(buffer);
      memoryFallback.set(key, bytes);
      return bytes;
    }
  } catch {
    // Missing entry or OPFS error; fall through to in-memory cache.
  }

  return memoryFallback.get(key) ?? null;
}

/**
 * Clears all cached model entries from OPFS and the in-memory fallback Map.
 */
export async function clearModelCache(): Promise<void> {
  memoryFallback.clear();
  try {
    if (
      typeof navigator !== 'undefined' &&
      navigator.storage &&
      typeof navigator.storage.getDirectory === 'function'
    ) {
      const root = await navigator.storage.getDirectory();
      await root.removeEntry(CACHE_DIR_NAME, { recursive: true });
    }
  } catch {
    // Ignore when cache directory does not exist or OPFS is unsupported.
  }
}
