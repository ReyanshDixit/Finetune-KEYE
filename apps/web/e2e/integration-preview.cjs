const { createServer } = require('node:http');
const { spawn } = require('node:child_process');
const { readFileSync, writeFileSync, mkdirSync, existsSync } = require('node:fs');
const { join } = require('node:path');
const assert = require('node:assert/strict');
const repo = process.argv[2];
const url = process.argv[3] || 'http://127.0.0.1:4177/';
const runtimeUrl = process.argv[4] || 'http://127.0.0.1:4176/';
const liveOnly = process.argv.includes('--live-only');
const stamp = new Date().toISOString().replace(/[-:]/g, '').replace(/\.\d{3}Z$/, 'Z');
const evidence = join(repo, 'reports/ui/evidence');
const profile = join(require('node:os').tmpdir(), 'chat-visual-' + stamp);
const wait = ms => new Promise(resolve => setTimeout(resolve, ms));
const frame = (event, data) => 'event: ' + event + '\ndata: ' + JSON.stringify(data) + '\n\n';
const tool = (name, state) => frame('tool.status', { name, state });
const delta = text => frame('message.delta', { message_id: 'sample', delta: text });
const fake = createServer((req, res) => {
  if (req.method !== 'POST' || req.url !== '/v1/chat/stream') { res.writeHead(404).end(); return; }
  let raw = ''; req.on('data', chunk => { raw += chunk; });
  req.on('end', async () => {
    const prompt = JSON.parse(raw).messages.at(-1).content;
    res.writeHead(200, { 'Content-Type': 'text/event-stream; charset=utf-8', 'Cache-Control': 'no-store' });
    const frames = [frame('message.start', { request_id: 'visual', message_id: 'sample', role: 'assistant', model: 'model-one' })];
    if (prompt.includes('fixture error')) {
      frames.push(delta('The preview could not finish.'), frame('error', { code: 'temporary', message: 'Temporary fixture failure. No live model call was made.', retryable: true }));
    } else {
      frames.push(tool('retrieval', 'started'), tool('web_search', 'started'), tool('web_fetch', 'started'),
        tool('web_fetch', 'completed'), tool('web_search', 'completed'), tool('retrieval', 'completed'),
        delta('This deterministic fixture demonstrates a progressive response. '),
        delta('A set stores unique items. [Source: Python documentation](https://docs.python.org/3/tutorial/datastructures.html).'),
        delta(' Sources: https://example.com/reference (retrieved 2026-12-24T00:00:00Z).'),
        frame('message.usage', { message_id: 'sample', usage: { prompt_tokens: 12, completion_tokens: 34, cached_tokens: 0, retrieval_tokens: 6, compression_ratio: 1 } }),
        frame('message.completed', { message_id: 'sample', finish_reason: 'stop' }));
    }
    for (const chunk of frames) { if (res.destroyed) return; res.write(chunk); await wait(900); }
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
    if (!liveOnly) await new Promise((resolve, reject) => { fake.once('error', reject); fake.listen(8092, '127.0.0.1', resolve); });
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
    const prompt = async text => {
      await evaluate(`(()=>{const box=document.querySelector('#composer');Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype,'value').set.call(box,${JSON.stringify(text)});box.dispatchEvent(new Event('input',{bubbles:true}));})()`);
      await until(() => evaluate("!document.querySelector('form button[type=submit]').disabled"));
      await evaluate("document.querySelector('form button[type=submit]').click()");
    };
    const ready = () => evaluate("Boolean(document.querySelector('form button[type=submit]') && document.querySelector('.status.complete'))");
    if (liveOnly) {
      await send('Page.navigate', { url: runtimeUrl });
      await until(() => evaluate("document.querySelector('.action-row')?.textContent.includes('Runtime · local endpoint')"));
      await prompt('Explain the difference between Python lists and sets in three concise bullet points.');
      await until(() => evaluate("Boolean(document.querySelector('.status.streaming') && document.querySelector('.stream-text')?.textContent.trim())"), 90000);
      await capture('model-one-live-streaming');
      await until(ready, 90000);
      const live = await evaluate("({model:'Runtime model identifier: '+document.querySelector('.message.assistant').dataset.model,answer:document.querySelector('.message.assistant .message-content').innerText,usage:document.querySelector('.usage')?.textContent})");
      assert.equal(live.model, 'Runtime model identifier: model-one');
      assert.ok(live.answer.trim().length > 0); assert.ok(live.usage);
      await capture('model-one-live-complete');
      assert.deepEqual(errors, []);
      console.log(JSON.stringify({ stamp, live, errors }));
      return;
    }
    await send('Page.navigate', { url });
    await until(() => evaluate("document.querySelector('.action-row')?.textContent.includes('Fixture preview')"));
    await prompt('Show fixture tool activity and sources');
    await until(() => evaluate("document.querySelector('.tool-status')?.textContent.includes('Searching the web')"));
    await capture('model-one-tool-search');
    await until(() => evaluate("document.querySelector('.tool-status')?.textContent === 'Reading source…'"));
    await capture('model-one-tool-reading');
    await until(() => evaluate("Boolean(document.querySelector('.status.streaming') && document.querySelector('.stream-text')?.textContent.includes('deterministic fixture') && !document.querySelector('.tool-status'))"));
    await capture('model-one-streaming');
    await until(ready);
    await until(() => evaluate("document.querySelectorAll('.citation').length === 2"));
    const details = await evaluate("({links:[...document.querySelectorAll('.citation')].map(a=>({href:a.getAttribute('href'),name:a.getAttribute('aria-label')})),usage:document.querySelector('.usage')?.textContent})");
    assert.equal(details.links[0].href, 'https://docs.python.org/3/tutorial/datastructures.html');
    assert.equal(details.links[1].href, 'https://example.com/reference');
    assert.equal(details.usage, '12 input · 34 output');
    await capture('model-one-sources');
    await send('Emulation.setDeviceMetricsOverride', { width: 390, height: 844, deviceScaleFactor: 1, mobile: true });
    const mobile = await evaluate("({document:document.documentElement.scrollWidth,viewport:innerWidth,source:document.querySelector('.source-list').clientWidth, parent:document.querySelector('.message.assistant').clientWidth})");
    assert.ok(mobile.document <= mobile.viewport); assert.ok(mobile.source <= mobile.parent);
    await capture('model-one-mobile');
    await send('Emulation.setDeviceMetricsOverride', { width: 1200, height: 900, deviceScaleFactor: 1, mobile: false });
    await evaluate("document.querySelector('.new-chat').click()");
    await prompt('Show fixture error');
    await until(() => evaluate("Boolean(document.querySelector('.status.error') && document.querySelector('form button[type=submit]') && document.querySelector('[role=alert]'))"));
    assert.equal(await evaluate("document.querySelector('[role=alert]').textContent.includes('Retry is available.')"), true);
    await capture('model-one-error');

    await send('Page.navigate', { url: runtimeUrl });
    await until(() => evaluate("document.querySelector('.action-row')?.textContent.includes('Runtime · local endpoint')"));
    await prompt('Search the web for current Python set documentation and cite URLs. Preview ' + stamp);
    await until(ready);
    await until(() => evaluate("document.querySelectorAll('.source-list .citation').length > 0"));
    const runtime = await evaluate("({model:'Runtime model identifier: '+document.querySelector('.message.assistant').dataset.model,urls:[...document.querySelectorAll('.source-list .citation')].map(a=>a.getAttribute('href')),usage:document.querySelector('.usage').textContent})");
    assert.equal(runtime.model, 'Runtime model identifier: model-one');
    await capture('model-one-offline-runtime');
    assert.deepEqual(errors, []);
    console.log(JSON.stringify({ stamp, details, mobile, runtime, errors }));
  } finally { if (ws) ws.close(); if (browser) browser.kill('SIGTERM'); if (fake.listening) { fake.closeAllConnections(); fake.close(); } }
})().catch(error => { console.error(error); process.exitCode = 1; });
