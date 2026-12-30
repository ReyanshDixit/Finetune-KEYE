import { defineConfig, loadEnv, type Plugin } from 'vite';

const proxy = (port: number) => ({ '^/(?:v1/chat/stream|v1/vision/analyze|v1/vision/frames|healthz)$': { target: `http://127.0.0.1:${port}`, changeOrigin: false } });
const mobileProxy = { '^/(?:v1/chat/stream|healthz)$': { target: 'http://127.0.0.1:8191', changeOrigin: false } };

export function validMobileHost(host: string): boolean {
  return host.length <= 253 && /^(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.){2,}ts\.net$/.test(host);
}

export function mobileRequestAllowed(host: string, authority: string | undefined, origin: string | undefined, method: string | undefined, target: string): boolean {
  if (!validMobileHost(host) || authority !== host || (origin !== undefined && origin !== `https://${host}`)) return false;
  if (method === 'POST') return target === '/v1/chat/stream' && origin === `https://${host}`;
  if (method !== 'GET' && method !== 'HEAD') return false;
  return ['/', '/index.html', '/manifest.webmanifest', '/healthz'].includes(target)
    || /^\/(?:assets|fonts|icons)\/[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)+$/.test(target);
}

function privateMobilePreview(host: string): Plugin {
  return {
    name: 'keye-private-mobile-preview',
    configurePreviewServer(server) {
      server.middlewares.use((req, res, next) => {
        const request = req as unknown as { rawHeaders: string[]; headers: { host?: string; origin?: string }; method?: string; url?: string };
        const raw = request.rawHeaders.filter((_value: string, i: number) => i % 2 === 0).map((value: string) => value.toLowerCase());
        const unique = raw.filter((value: string) => value === 'host').length === 1 && raw.filter((value: string) => value === 'origin').length <= 1;
        if (!unique || !mobileRequestAllowed(host, request.headers.host, request.headers.origin, request.method, request.url ?? '')) {
          res.statusCode = 403; res.setHeader('Cache-Control', 'no-store'); res.end('Private mobile request rejected');
          return;
        }
        res.setHeader('Cache-Control', 'no-store');
        res.setHeader('Referrer-Policy', 'no-referrer');
        res.setHeader('X-Content-Type-Options', 'nosniff');
        res.setHeader('X-Frame-Options', 'DENY');
        next();
      });
    },
  };
}

export default defineConfig(({ mode, command, isPreview }) => {
  if (mode === 'keye-mobile') {
    const host = loadEnv(mode, '.', 'KEYE_').KEYE_PRIVATE_MOBILE_HOST ?? '';
    if (!validMobileHost(host) || (command === 'serve' && !isPreview)) throw new Error('Private mobile mode requires an exact Tailscale HTTPS hostname and a built preview.');
    return { plugins: [privateMobilePreview(host)], preview: { host: '127.0.0.1', allowedHosts: [host], proxy: mobileProxy, cors: false } };
  }
  return {
    server: { host: '127.0.0.1', proxy: proxy(mode === 'fixture' ? 8092 : mode === 'keye' ? 8191 : 8091) },
    preview: { host: '127.0.0.1', proxy: proxy(8091) },
  };
});
