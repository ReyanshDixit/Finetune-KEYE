import { defineConfig } from 'vite';

// Development-only fixture mode uses a separate loopback port; production preview stays on the runtime.
const proxy = (port: number) => ({ '^/(?:v1/chat/stream|v1/vision/analyze|v1/vision/frames|healthz)$': { target: `http://127.0.0.1:${port}`, changeOrigin: false } });
export default defineConfig(({ mode }) => ({
  server: { host: '127.0.0.1', proxy: proxy(mode === 'fixture' ? 8092 : mode === 'keye' ? 8191 : 8091) },
  preview: { host: '127.0.0.1', proxy: proxy(8091) },
}));
