import { describe, expect, it } from 'vitest';
import { validMobileHost, mobileRequestAllowed } from '../vite.config';

const host = 'keye.example-tailnet.ts.net';
const origin = `https://${host}`;
describe('private mobile preview policy', () => {
  it('requires one exact DNS hostname, no wildcard, URL, port, or public suffix', () => {
    expect(validMobileHost(host)).toBe(true);
    for (const invalid of ['.ts.net', '*.ts.net', 'ts.net', 'foo.ts.net', 'https://' + host, host + ':443', 'example.org', 'x..ts.net', '-x.y.ts.net', 'x.y-.ts.net']) expect(validMobileHost(invalid)).toBe(false);
  });
  it('allows the same-origin chat stream and frontend assets', () => {
    expect(mobileRequestAllowed(host, host, origin, 'POST', '/v1/chat/stream')).toBe(true);
    expect(mobileRequestAllowed(host, host, undefined, 'GET', '/')).toBe(true);
    expect(mobileRequestAllowed(host, host, undefined, 'GET', '/assets/main.js')).toBe(true);
    expect(mobileRequestAllowed(host, host, undefined, 'GET', '/healthz')).toBe(true);
    expect(mobileRequestAllowed(host, host, undefined, 'GET', '/icons/k-180.png')).toBe(true);
    for (const path of ['/icons/k-mark.svg', '/icons/lang-github.svg']) {
      expect(mobileRequestAllowed(host, host, undefined, 'GET', path)).toBe(true);
      expect(mobileRequestAllowed(host, host + ':8443', undefined, 'GET', path, '8443')).toBe(true);
      expect(mobileRequestAllowed(host, 'evil.example', undefined, 'GET', path)).toBe(false);
    }
  });
  it('uses the exact alternate HTTPS authority without weakening the default', () => {
    const alternate = host + ':8443';
    expect(mobileRequestAllowed(host, alternate, 'https://' + alternate, 'POST', '/v1/chat/stream', '8443')).toBe(true);
    expect(mobileRequestAllowed(host, alternate, 'https://' + alternate, 'POST', '/v1/chat/stream')).toBe(false);
    expect(mobileRequestAllowed(host, host, origin, 'POST', '/v1/chat/stream', '8443')).toBe(false);
    expect(mobileRequestAllowed(host, alternate, origin, 'POST', '/v1/chat/stream', '8443')).toBe(false);
    expect(mobileRequestAllowed(host, alternate, 'https://' + alternate, 'POST', '/v1/chat/stream', '9999')).toBe(false);
  });
  it('rejects hostile, missing, and local origins and hosts on chat requests', () => {
    for (const bad of [undefined, 'null', 'http://' + host, 'https://evil.test', origin + '.evil.test']) expect(mobileRequestAllowed(host, host, bad, 'POST', '/v1/chat/stream')).toBe(false);
    expect(mobileRequestAllowed(host, 'localhost:4288', origin, 'POST', '/v1/chat/stream')).toBe(false);
  });
  it('rejects vision, other API routes, development file routes, and unknown methods', () => {
    for (const path of ['/v1/vision/analyze', '/v1/vision/frames', '/v1/vision/ocr', '/v1/models', '/v1/chat/stream?x=1', '/api/other']) expect(mobileRequestAllowed(host, host, origin, 'POST', path)).toBe(false);
    for (const path of ['/v1/models', '/@fs/private', '/api/other', '/assets/../index.html', '/%76%31/models', '/src/main.tsx']) expect(mobileRequestAllowed(host, host, undefined, 'GET', path)).toBe(false);
    expect(mobileRequestAllowed(host, host, origin, 'OPTIONS', '/v1/chat/stream')).toBe(false);
  });
});
