const { createServer } = require('node:http');
const { spawn } = require('node:child_process');
const { readFileSync, writeFileSync, mkdirSync, existsSync } = require('node:fs');
const { join } = require('node:path');
const assert = require('node:assert/strict');
const repo = process.argv[2];
const url = process.argv[3] || 'http://127.0.0.1:4175/';
const stamp = new Date().toISOString().replace(/[-:]/g, '').replace(/\.\d{3}Z$/, 'Z');
const evidence = join(repo, 'reports/ui/evidence');
const profile = join(require('node:os').tmpdir(), 'chat-visual-' + stamp);
const wait = ms => new Promise(resolve => setTimeout(resolve, ms));
const markdown = [
  'This is a visual preview from a deterministic fixture, not a model response.',
  '## Compare two approaches',
  '| Approach | Best for |\n| --- | --- |\n| List | Ordered items |\n| Set | Unique items |',
  'Use a set when you need to remove duplicates.',
  '```python\nvalues = [1, 1, 2, 3]\nunique = sorted(set(values))\nprint(unique)\n```',
  'Read the [Source: Python documentation](https://docs.python.org/3/tutorial/datastructures.html).'
].join('\n\n');
const frame = (event, data) => 'event: ' + event + '\ndata: ' + JSON.stringify(data) + '\n\n';
const fake = createServer((req, res) => {
  if (req.method !== 'POST' || req.url !== '/v1/chat/stream') { res.writeHead(404).end(); return; }
  req.resume(); req.on('end', async () => {
    res.writeHead(200, { 'Content-Type': 'text/event-stream; charset=utf-8', 'Cache-Control': 'no-store' });
    const frames = [
      frame('message.start', { request_id: 'visual', message_id: 'sample', role: 'assistant', model: 'visual-fixture' }),
      frame('tool.status', { name: 'citations', state: 'completed' }),
      ...markdown.match(/[\s\S]{1,60}/g).map(delta => frame('message.delta', { message_id: 'sample', delta })),
      frame('message.usage', { message_id: 'sample', usage: { prompt_tokens: 12, completion_tokens: 76, cached_tokens: 0, retrieval_tokens: 0, compression_ratio: 1 } }),
      frame('message.completed', { message_id: 'sample', finish_reason: 'stop' })
    ];
    for (const chunk of frames) { if (res.destroyed) return; res.write(chunk); await wait(240); }
    res.end();
  });
});
async function until(fn, timeout=15000) {
  const end = Date.now() + timeout;
  while (Date.now() < end) { try { const value = await fn(); if (value) return value; } catch {} await wait(80); }
  throw Error('Timed out waiting for browser state');
}
(async () => {
  let browser, ws;
  try {
    mkdirSync(evidence, { recursive: true });
    await new Promise((resolve, reject) => { fake.once('error', reject); fake.listen(8091, '127.0.0.1', resolve); });
    browser = spawn('/Applications/Brave Browser.app/Contents/MacOS/Brave Browser', ['--headless=new', '--remote-debugging-port=0', '--user-data-dir=' + profile, '--no-first-run', '--disable-background-networking', '--window-size=1200,900', 'about:blank'], { stdio: 'ignore' });
    const portFile = join(profile, 'DevToolsActivePort');
    const lines = await until(() => existsSync(portFile) && readFileSync(portFile, 'utf8').trim().split('\n'));
    ws = new WebSocket('ws://127.0.0.1:' + lines[0] + lines[1]);
    await new Promise((resolve, reject) => { ws.addEventListener('open', resolve, { once: true }); ws.addEventListener('error', reject, { once: true }); });
    let seq = 0, session, pending = new Map(); const errors = [];
    ws.addEventListener('message', e => {
      const m = JSON.parse(e.data);
      if (m.id && pending.has(m.id)) { const p = pending.get(m.id); pending.delete(m.id); m.error ? p.reject(Error(m.error.message)) : p.resolve(m.result); }
      else if (m.method === 'Runtime.exceptionThrown') errors.push(m.params.exceptionDetails.text);
    });
    const send = (method, params = {}, sid = session) => new Promise((resolve, reject) => {
      const id = ++seq; pending.set(id, { resolve, reject }); ws.send(JSON.stringify({ id, method, params, ...(sid ? { sessionId: sid } : {}) }));
    });
    const targets = await send('Target.getTargets', {}, null);
    const page = targets.targetInfos.find(t => t.type === 'page');
    session = (await send('Target.attachToTarget', { targetId: page.targetId, flatten: true }, null)).sessionId;
    await send('Page.enable'); await send('Runtime.enable');
    await send('Emulation.setDeviceMetricsOverride', { width: 1200, height: 900, deviceScaleFactor: 1, mobile: false });
    await send('Emulation.setEmulatedMedia', { features: [{ name: 'prefers-reduced-motion', value: 'reduce' }] });
    const evaluate = async expression => {
      const r = await send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true });
      if (r.exceptionDetails) throw Error(r.exceptionDetails.text); return r.result.value;
    };
    const capture = async name => {
      const r = await send('Page.captureScreenshot', { format: 'png', captureBeyondViewport: false });
      const path = join(evidence, stamp + '-' + name + '.png'); writeFileSync(path, Buffer.from(r.data, 'base64')); console.log(path);
    };
    await send('Page.navigate', { url });
    await until(() => evaluate("Boolean(document.querySelector('.main[data-transport] .empty'))"));
    const font = await evaluate("getComputedStyle(document.documentElement).fontFamily");
    assert.ok(font.startsWith('Figtree'));
    await capture('classic-empty');
    await evaluate("document.querySelector('.empty button').click()");
    await until(() => evaluate("document.querySelector('#composer').value.length > 0"));
    await evaluate("document.querySelector('form button[type=submit]').click()");
    await until(() => evaluate("document.querySelector('.status.streaming') && document.querySelector('.stream-text')?.textContent.length > 25"));
    await capture('classic-streaming');
    await until(() => evaluate("Boolean(document.querySelector('.status.complete, .status.error, .status.partial'))"));
    try { await until(() => evaluate("Boolean(document.querySelector('.code-block') && document.querySelector('table'))"), 5000); } catch (error) { console.error(await evaluate("document.body.innerText"), errors); throw error; }
    assert.equal(await evaluate("document.querySelector('.status.complete')?.textContent"), "Complete");
    const details = await evaluate("({table:document.querySelector('table').rows.length, citation:document.querySelector('.citation')?.textContent, usage:document.querySelector('.usage')?.textContent, code:document.querySelector('.code-block pre')?.textContent, overflow:document.documentElement.scrollWidth>innerWidth})");
    assert.equal(details.table, 3); assert.ok(details.citation.includes('Source: Python documentation')); assert.ok(details.citation.includes('https://docs.python.org/3/tutorial/datastructures.html')); assert.equal(details.usage, '12 input · 76 output'); assert.ok(details.code.includes('sorted(set(values))')); assert.equal(details.overflow, false);
    await until(() => evaluate("Boolean(document.querySelector('form button[type=submit]'))"));
    await capture('classic-complete');
    await send('Emulation.setDeviceMetricsOverride', { width: 390, height: 844, deviceScaleFactor: 1, mobile: true });
    const mobile = await evaluate("({document:document.documentElement.scrollWidth, viewport:innerWidth, table:document.querySelector('.table-scroll').clientWidth, parent:document.querySelector('.message.assistant').clientWidth})");
    assert.ok(mobile.document <= mobile.viewport); assert.ok(mobile.table <= mobile.parent);
    await capture('classic-mobile');
    assert.deepEqual(errors, []);
    console.log(JSON.stringify({ stamp, font, details, mobile, errors }));
  } finally { if (ws) ws.close(); if (browser) browser.kill('SIGTERM'); fake.closeAllConnections(); fake.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
