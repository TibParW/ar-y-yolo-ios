import { spawn, execSync } from 'node:child_process';
import fs from 'node:fs';
import net from 'node:net';
import os from 'node:os';
import path from 'node:path';
import WebSocket from 'ws';

const EDGE_PATH = 'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe';
const TIMEOUT_MS = 120_000;

function getFreePort() {
  return new Promise((resolve, reject) => {
    const srv = net.createServer();
    srv.unref();
    srv.on('error', reject);
    srv.listen(0, '127.0.0.1', () => {
      const addr = srv.address();
      const port = typeof addr === 'object' && addr ? addr.port : 0;
      srv.close((err) => (err ? reject(err) : resolve(port)));
    });
  });
}

function killTree(pid) {
  if (!pid) return;
  try {
    if (process.platform === 'win32') {
      execSync(`taskkill /PID ${pid} /T /F`, { stdio: 'ignore' });
    } else {
      process.kill(pid, 'SIGKILL');
    }
  } catch {
    // Ignore already exited processes
  }
}

async function waitForHttpJson(url, timeoutMs) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    try {
      const res = await fetch(url);
      if (res.ok) {
        return await res.json();
      }
    } catch {
      // retry
    }
    await new Promise((r) => setTimeout(r, 250));
  }
  throw new Error(`Timed out waiting for ${url}`);
}

class CdpClient {
  constructor(wsUrl) {
    this.ws = new WebSocket(wsUrl);
    this.nextId = 1;
    this.pending = new Map();
  }

  async connect() {
    await new Promise((resolve, reject) => {
      this.ws.once('open', resolve);
      this.ws.once('error', reject);
    });
    this.ws.on('message', (raw) => {
      try {
        const msg = JSON.parse(String(raw));
        if (msg.id && this.pending.has(msg.id)) {
          const { resolve, reject } = this.pending.get(msg.id);
          this.pending.delete(msg.id);
          if (msg.error) reject(new Error(msg.error.message || JSON.stringify(msg.error)));
          else resolve(msg.result);
        }
      } catch {
        // ignore
      }
    });
  }

  send(method, params = {}) {
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.ws.send(JSON.stringify({ id, method, params }));
    });
  }

  close() {
    try {
      this.ws.close();
    } catch {
      // ignore
    }
  }
}

async function main() {
  if (!fs.existsSync(EDGE_PATH)) {
    console.error(`Microsoft Edge not found at ${EDGE_PATH}`);
    process.exit(1);
  }

  const vitePort = await getFreePort();
  const cdpPort = await getFreePort();
  const tmpProfile = fs.mkdtempSync(path.join(os.tmpdir(), 'ary-selftest-edge-'));

  let viteProc = null;
  let edgeProc = null;
  let cdp = null;

  try {
    viteProc = spawn(
      process.execPath,
      [
        path.resolve('node_modules/vite/bin/vite.js'),
        '--port',
        String(vitePort),
        '--strictPort',
        '--bypass-lock',
      ],
      {
        stdio: ['ignore', 'pipe', 'pipe'],
        env: { ...process.env, FORCE_COLOR: '0' },
      }
    );

    let viteReady = false;
    let viteOut = '';
    const waitVite = new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        if (!viteReady) reject(new Error(`Vite startup timed out:\n${viteOut}`));
      }, 30_000);

      const onData = (chunk) => {
        viteOut += chunk.toString();
        if (!viteReady && (viteOut.includes(`:${vitePort}`) || viteOut.includes('ready in'))) {
          viteReady = true;
          clearTimeout(timer);
          resolve();
        }
      };
      viteProc.stdout.on('data', onData);
      viteProc.stderr.on('data', onData);
      viteProc.once('exit', (code) => {
        if (!viteReady) {
          clearTimeout(timer);
          reject(new Error(`Vite exited early (${code}):\n${viteOut}`));
        }
      });
    });

    await waitVite;

    edgeProc = spawn(
      EDGE_PATH,
      [
        '--headless=new',
        `--remote-debugging-port=${cdpPort}`,
        '--enable-unsafe-webgpu',
        '--enable-features=Vulkan',
        '--ignore-certificate-errors',
        '--disable-gpu-sandbox',
        '--no-first-run',
        '--no-default-browser-check',
        `--user-data-dir=${tmpProfile}`,
        'about:blank',
      ],
      { stdio: ['ignore', 'pipe', 'pipe'] }
    );

    const pages = await waitForHttpJson(`http://127.0.0.1:${cdpPort}/json/list`, 20_000);
    const target = pages.find((p) => p.type === 'page') ?? pages[0];
    if (!target?.webSocketDebuggerUrl) {
      throw new Error(`No CDP page target found: ${JSON.stringify(pages)}`);
    }

    cdp = new CdpClient(target.webSocketDebuggerUrl);
    await cdp.connect();
    await cdp.send('Page.enable');
    await cdp.send('Runtime.enable');

    const url = `https://127.0.0.1:${vitePort}/selftest.html`;
    await cdp.send('Page.navigate', { url });

    const deadline = Date.now() + TIMEOUT_MS;
    let report = null;
    while (Date.now() < deadline) {
      const evalRes = await cdp.send('Runtime.evaluate', {
        expression: 'window.__selftest',
        returnByValue: true,
      });
      const val = evalRes?.result?.value;
      if (val && val.done === true) {
        report = val;
        break;
      }
      await new Promise((r) => setTimeout(r, 500));
    }

    if (!report) {
      throw new Error(`Selftest timed out after ${TIMEOUT_MS / 1000}s`);
    }

    console.log(
      `\nWebGPU Adapter: available=${report.adapter.available} vendor="${report.adapter.vendor}" arch="${report.adapter.architecture}" shader-f16=${report.adapter.hasF16}\n`
    );

    const rows = report.results.map((r) => ({
      mode: r.mode,
      source: r.sourceKind,
      activeEp: r.activeEp,
      dets: r.detectionsCount,
      topLabels: r.topLabels.map((t) => `${t.label}:${t.score}`).join(', '),
      preMs: r.preMs,
      inferMs: r.inferMs,
      postMs: r.postMs,
      e2eMs: r.e2eMs,
      path: r.preprocessPath,
      error: r.error ?? '',
    }));

    console.table(rows);

    for (const r of report.results) {
      if (r.error || r.detectionsCount === 0) {
        console.log(`\n--- Logs for ${r.mode} (${r.sourceKind}) ---`);
        for (const line of r.logs) console.log(`  ${line}`);
      }
    }

    const canvasRef = report.results.find((r) => r.mode === 'webgpu-canvas');
    const zeroCopyRuns = report.results.filter((r) => r.mode === 'webgpu-zerocopy');
    const wasmRun = report.results.find((r) => r.mode === 'wasm');

    if (!report.adapter.available) {
      console.warn('\nWARN: No WebGPU adapter exposed in headless Edge environment.');
      if (!wasmRun || wasmRun.error || wasmRun.detectionsCount === 0) {
        process.exitCode = 1;
      }
      return;
    }

    if (canvasRef && canvasRef.detectionsCount > 0) {
      for (const zc of zeroCopyRuns) {
        if (zc.detectionsCount === 0 || zc.error) {
          console.error(
            `\nFAIL: ${zc.mode} (${zc.sourceKind}) returned ${zc.detectionsCount} detections while webgpu-canvas returned ${canvasRef.detectionsCount}.`
          );
          process.exitCode = 1;
        }
      }
    } else {
      console.error('\nFAIL: webgpu-canvas reference returned 0 detections.');
      process.exitCode = 1;
    }
  } finally {
    cdp?.close();
    killTree(edgeProc?.pid);
    killTree(viteProc?.pid);
    try {
      fs.rmSync(tmpProfile, { recursive: true, force: true });
    } catch {
      // ignore temp cleanup errors
    }
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
