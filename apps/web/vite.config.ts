import { defineConfig } from 'vite';

// A same-origin loopback proxy forwards only the verified runtime path.
const proxy = { '^/v1/chat/stream$': { target: 'http://127.0.0.1:8091', changeOrigin: false } };
export default defineConfig({ server: { host: '127.0.0.1', proxy }, preview: { host: '127.0.0.1', proxy } });
