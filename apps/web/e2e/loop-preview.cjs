const { createServer } = require('node:http');
const { spawn } = require('node:child_process');
const { readFileSync, writeFileSync, mkdirSync, existsSync } = require('node:fs');
const { join } = require('node:path');
const assert = require('node:assert/strict');
const repo = process.argv[2];
const url = process.argv[3] || 'http://127.0.0.1:4180/';
const cycle = process.argv[4] || '1';
const stamp = new Date().toISOString().replace(/[-:]/g, '').replace(/\.\d{3}Z$/, 'Z');
const evidence = join(repo, 'reports/ui/evidence');
const profile = join(require('node:os').tmpdir(), 'chat-visual-' + stamp);
const wait = ms => new Promise(resolve => setTimeout(resolve, ms));
const frame = (event, data) => 'event: ' + event + '\ndata: ' + JSON.stringify(data) + '\n\n';
const delta = text => frame('message.delta', { message_id: 'sample', delta: text });
let stalledOnce = false;
const fake = createServer((req, res) => {
  if (cycle === 'short' && req.method === 'GET' && req.url === '/healthz') {
    res.writeHead(200, { 'Content-Type': 'application/json' });
    res.end(JSON.stringify({status: 'ok', mode: 'fake', vision_enabled: true, vision_frames_enabled: true, visual_chat_enabled: true})); return;
  }
  if (cycle === 'short' && req.method === 'POST' && req.url === '/v1/vision/analyze') {
    req.resume(); req.on('end', () => {
      res.writeHead(200, { 'Content-Type': 'application/json' }); res.end(JSON.stringify({observation: 'Visual layout fixture only.', verified: false}));
    }); return;
  }
  if (req.method !== 'POST' || req.url !== '/v1/chat/stream') { res.writeHead(404).end(); return; }
  let raw = ''; req.on('data', chunk => { raw += chunk; });
  req.on('end', async () => {
    const prompt = JSON.parse(raw).messages.at(-1).content;
    res.writeHead(200, { 'Content-Type': 'text/event-stream; charset=utf-8', 'Cache-Control': 'no-store' });
    const frames = [frame('message.start', { request_id: 'visual', message_id: 'sample', role: 'assistant', model: 'model-one' })];
    const stall = prompt.includes('idle-stall') && !stalledOnce;
    if (stall) { stalledOnce = true; frames.push(delta('This prefix arrived before the connection stalled.')); }
    else if (prompt.includes('stream-code')) {
      frames.push(delta('Here is a snippet.\n\n```python\n'), delta('print("hello")'), delta('\n```\nDone.'), frame('message.completed', { message_id: 'sample', finish_reason: 'stop' }));
    }
    else if (prompt.includes('style-sample')) {
      frames.push(frame('tool.status', {name: 'citations', state: 'completed'}), delta('## Clear, considered answers\n\nA readable paragraph with *lighter body text* and a compact example.\n\n```python\nvalues = [1, 2, 2]\nprint(set(values))\n```\n\nRead [Source: Python documentation](https://docs.python.org/).'), frame('message.usage', { message_id: 'sample', usage: { prompt_tokens: 12, completion_tokens: 34, cached_tokens: 0, retrieval_tokens: 0, compression_ratio: 1 } }), frame('message.completed', { message_id: 'sample', finish_reason: 'stop' }));
    }
    else if (prompt.includes('source-literal')) {
      frames.push(delta('```text\nSources: https://example.com/code (retrieved 2026-12-24T00:00:00Z).'), frame('message.completed', { message_id: 'sample', finish_reason: 'interrupted' }));
    } else if (prompt.includes('source-list')) {
      frames.push(frame('tool.status', {name: 'citations', state: 'completed'}), delta('Verified fixture source list. Sources: https://example.com/path;parameter (retrieved 2026-12-24T00:00:00Z); https://example.com/two (retrieved 2026-12-24T00:00:00Z).'), frame('message.completed', { message_id: 'sample', finish_reason: 'stop' }));
    } else if (prompt.includes('malformed')) {
      frames.push(delta('This valid prefix is preserved.'), frame('message.delta', { message_id: 'sample', delta: 9 }),
        delta('This tail must not appear.'), frame('message.completed', { message_id: 'sample', finish_reason: 'stop' }));
    } else {
      frames.push(delta('A complete response from the local fixture.'), frame('message.usage', { message_id: 'sample', usage: { prompt_tokens: 12, completion_tokens: 8, cached_tokens: 0, retrieval_tokens: 0, compression_ratio: 1 } }),
        frame('message.completed', { message_id: 'sample', finish_reason: 'stop' }));
    }
    for (const chunk of frames) { if (res.destroyed) return; res.write(chunk); await wait(prompt.includes('stream-code') ? 550 : prompt.includes('motion-sample') ? 350 : prompt.includes('slow') ? 1200 : 90); }
    if (!stall) res.end();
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
    await new Promise((resolve, reject) => { fake.once('error', reject); fake.listen(8092, '127.0.0.1', resolve); });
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
    await send('Page.navigate', { url });
    await until(() => evaluate("document.querySelector('.action-row')?.textContent.includes('Fixture preview')"));
    if (cycle === 'motion') {
      await send('Emulation.setEmulatedMedia', { features: [{ name: 'prefers-reduced-motion', value: 'no-preference' }] });
      const frameLayout = await evaluate("['.sidebar','.main'].map(selector=>{const e=document.querySelector(selector);const r=e.getBoundingClientRect();return {top:r.top,bottom:r.bottom,radius:getComputedStyle(e).borderRadius}})");
      assert.deepEqual(frameLayout,[{top:0,bottom:900,radius:'0px'},{top:0,bottom:900,radius:'0px'}]);
      const emptyComposer = await evaluate("document.querySelector('.compose-area form').getBoundingClientRect().y");assert.ok(emptyComposer>300 && emptyComposer<530);
      const button = await evaluate("(()=>{const e=document.querySelector('.new-chat');const r=e.getBoundingClientRect();return {x:r.x+r.width/2,y:r.y+r.height/2,radius:getComputedStyle(e).borderRadius,color:getComputedStyle(e).color,background:getComputedStyle(e).backgroundColor,icon:!!e.querySelector('svg')}})()");
      assert.equal(button.radius,'8px');assert.equal(button.icon,true);
      await send('Input.dispatchMouseEvent',{type:'mouseMoved',x:button.x,y:button.y});
      const hover = await until(async () => { const background = await evaluate("getComputedStyle(document.querySelector('.new-chat')).backgroundColor"); return background === 'rgb(72, 70, 65)' && background; });
      assert.equal(hover,'rgb(72, 70, 65)'); assert.notEqual(hover,button.background);
      await capture('workspace-frames');
      await prompt('Show motion-sample response');
      await until(() => evaluate("Boolean(document.querySelector('.loading-dots i'))"));
      assert.equal(await evaluate("getComputedStyle(document.querySelector('.loading-dots i')).animationName"),'pulse');
      await until(() => evaluate("Boolean(document.querySelector('.stream-text')?.textContent)"));
      const motion = await evaluate("getComputedStyle(document.querySelector('.stream-text')).animationName");assert.equal(motion,'response-reveal');
      await capture('response-motion');
      await until(() => evaluate("Boolean(document.querySelector('.status.complete'))"));
      await send('Emulation.setEmulatedMedia', { features: [{ name: 'prefers-reduced-motion', value: 'reduce' }] });
      await prompt('Show another motion-sample response');
      await until(() => evaluate("Boolean(document.querySelector('.stream-text')?.textContent)"));
      assert.equal(await evaluate("getComputedStyle(document.querySelector('.stream-text')).animationName"),'none');
      await until(() => evaluate("document.querySelectorAll('.status.complete').length === 2"));
      assert.deepEqual(errors,[]);console.log(JSON.stringify({stamp,frameLayout,button,hover,motion,errors}));return;
    }
    if (cycle === 'compact') {
      await send('Emulation.setDeviceMetricsOverride', {width:390,height:844,deviceScaleFactor:1,mobile:true});
      const layout=await evaluate("(()=>{const form=document.querySelector('.compose-area form');const r=form.getBoundingClientRect();const s=getComputedStyle(form);const m=form.querySelector('.composer-model').getBoundingClientRect();const b=form.querySelector('.primary').getBoundingClientRect();return {x:r.x,y:r.y,w:r.width,h:r.height,modelGap:b.left-m.right,radius:s.borderTopLeftRadius,opacity:s.opacity,background:s.backgroundColor,hiddenMetadata:!document.querySelector('.model-meta,.disclaimer,.sidebar-footer'),settingsClosed:!document.querySelector('.history-settings').open}})()");
      assert.ok(Math.abs(layout.x-12)<=1);assert.ok(Math.abs(layout.w-366)<=1);assert.ok(layout.modelGap>=0&&layout.modelGap<=12);assert.ok(layout.h>=90 && layout.h<=115);assert.ok(Math.abs(layout.y+layout.h-832)<=1);assert.equal(layout.radius,'14px');assert.equal(layout.opacity,'1');assert.equal(layout.hiddenMetadata,true);assert.equal(layout.settingsClosed,true);
      await send('Input.dispatchMouseEvent',{type:'mousePressed',x:80,y:layout.y+24,button:'left',clickCount:1});
      await send('Input.dispatchMouseEvent',{type:'mouseReleased',x:80,y:layout.y+24,button:'left',clickCount:1});
      const tap=await evaluate("({focus:document.activeElement.id,outline:getComputedStyle(document.activeElement).outlineStyle,keyboard:document.querySelector('.shell').dataset.keyboard})");
      assert.equal(tap.focus,'composer');assert.equal(tap.outline,'none');assert.equal(tap.keyboard,'false');
      await capture('compact-composer-mobile');
      await send('Emulation.setDeviceMetricsOverride',{width:1200,height:900,deviceScaleFactor:1,mobile:false});
      await capture('compact-composer-desktop');
      assert.deepEqual(errors,[]); console.log(JSON.stringify({stamp,layout,tap,errors}));return;
    }
    if (cycle === 'dock') {
      await send('Emulation.setDeviceMetricsOverride',{width:1440,height:900,deviceScaleFactor:1,mobile:false});
      const dimensions = () => evaluate("(()=>{const f=document.querySelector('.composer-form'),r=f.getBoundingClientRect(),p=f.querySelector('.composer-plus').getBoundingClientRect(),t=f.querySelector('textarea').getBoundingClientRect(),m=f.querySelector('.composer-model').getBoundingClientRect(),b=f.querySelector('.primary').getBoundingClientRect();return {width:r.width,height:r.height,top:r.top,radius:getComputedStyle(f).borderRadius,plusLeft:p.left,textLeft:t.left,modelLeft:m.left,modelRight:m.right,sendLeft:b.left,resize:getComputedStyle(f.querySelector('textarea')).resize,viewport:innerWidth,overflow:document.documentElement.scrollWidth>innerWidth}})()");
      const empty=await dimensions();
      assert.ok(Math.abs(empty.width-656)<=1);assert.ok(empty.height>=96&&empty.height<=115);assert.equal(empty.radius,'14px');assert.equal(empty.resize,'none');assert.equal(empty.overflow,false);assert.ok(empty.modelLeft>empty.plusLeft&&empty.sendLeft-empty.modelRight>=0&&empty.sendLeft-empty.modelRight<=12);
      await evaluate("document.querySelector('.composer-plus').click()");
      await until(() => evaluate("document.querySelector('.composer-plus').getAttribute('aria-expanded')==='true'"));
      const popup = await evaluate("(()=>{const r=document.querySelector('.composer-tools').getBoundingClientRect(),f=document.querySelector('.composer-form').getBoundingClientRect(),w=document.querySelector('.web-mode');return {left:r.left,right:r.right,bottom:r.bottom,top:r.top,dock:f.top,width:r.width,pressed:w.getAttribute('aria-pressed'),label:w.textContent}})()");
      assert.ok(popup.width<=236&&popup.left>=0&&popup.right<=1440&&popup.top>=0&&popup.bottom<popup.dock);
      assert.equal(popup.pressed,'true'); assert.ok(popup.label.includes('Web search on'));
      assert.equal((await dimensions()).top,empty.top);
      await evaluate("document.querySelector('.web-mode').click()");
      await until(() => evaluate("document.querySelector('.composer-plus').getAttribute('aria-expanded')==='false'"));
      assert.equal(await evaluate("document.querySelector('.web-mode').getAttribute('aria-pressed')"),'false');
      await evaluate("document.querySelector('.composer-plus').click()");
      await until(() => evaluate("document.querySelector('.composer-plus').getAttribute('aria-expanded')==='true'"));
      await evaluate("document.querySelector('.web-mode').click()");
      await until(() => evaluate("document.querySelector('.composer-plus').getAttribute('aria-expanded')==='false'"));
      assert.equal(await evaluate("document.querySelector('.web-mode').getAttribute('aria-pressed')"),'true');
      await evaluate("document.querySelector('.composer-plus').click()");
      await until(() => evaluate("document.querySelector('.composer-plus').getAttribute('aria-expanded')==='true'"));
      const point=await evaluate("(()=>{const r=document.querySelector('#composer').getBoundingClientRect();return {x:r.left+8,y:r.top+8}})()");
      await send('Input.dispatchMouseEvent',{type:'mousePressed',...point,button:'left',clickCount:1});
      await send('Input.dispatchMouseEvent',{type:'mouseReleased',...point,button:'left',clickCount:1});
      await until(() => evaluate("document.querySelector('.composer-plus').getAttribute('aria-expanded')==='false'"));
      await prompt('Measure active dock');
      await until(() => evaluate("Boolean(document.querySelector('.status.complete'))"));
      const short=await dimensions();
      assert.ok(Math.abs(short.width-768)<=1);assert.ok(short.height>=44&&short.height<=55);assert.ok(short.plusLeft<short.textLeft&&short.textLeft<short.modelLeft&&short.modelLeft<short.sendLeft);assert.equal(short.radius,'14px');
      await evaluate("(()=>{const box=document.querySelector('#composer');Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype,'value').set.call(box,Array.from({length:12},()=> 'A long multiline draft').join('\\n'));box.dispatchEvent(new Event('input',{bubbles:true}));})()");
      await until(async () => (await dimensions()).height>short.height+15);
      const long=await dimensions();assert.ok(long.height>short.height&&long.height<=115);assert.equal(long.overflow,false);
      for (const width of [320,393,768,1440]) {
        await send('Emulation.setDeviceMetricsOverride',{width,height:720,deviceScaleFactor:1,mobile:width<=700});
        const layout=await dimensions();assert.equal(layout.overflow,false);assert.ok(layout.width<=width);assert.ok(layout.plusLeft<layout.textLeft&&layout.textLeft<layout.modelLeft&&layout.modelLeft<layout.sendLeft);
      }
      assert.deepEqual(errors,[]); console.log(JSON.stringify({stamp,empty,popup,short,long,errors}));return;
    }
    if (cycle === 'short') {
      await until(() => evaluate("[...document.querySelectorAll('.composer-tools button')].some(b=>b.textContent==='Describe image')"));
      await evaluate("document.querySelector('.composer-plus').click()");
      await until(() => evaluate("document.querySelector('.composer-plus').getAttribute('aria-expanded')==='true'"));
      await evaluate("[...document.querySelectorAll('.composer-tools button')].find(b=>b.textContent==='Describe image').click()");
      await until(() => evaluate("Boolean(document.querySelector('.visual-analysis-panel'))"));
      await evaluate("(()=>{const input=document.querySelector('.vision-panel input[type=file]');const dt=new DataTransfer();dt.items.add(new File([Uint8Array.from(atob('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aX1sAAAAASUVORK5CYII='),c=>c.charCodeAt(0))],'synthetic-layout.png',{type:'image/png'}));input.files=dt.files;input.dispatchEvent(new Event('change',{bubbles:true}));})()");
      await until(() => evaluate("!document.querySelector('.vision-panel button[type=submit]').disabled"));
      await evaluate("document.querySelector('.vision-panel button[type=submit]').click()");
      await until(() => evaluate("[...document.querySelectorAll('.vision-panel button')].some(b=>b.textContent==='Attach observation')"));
      await evaluate("[...document.querySelectorAll('.vision-panel button')].find(b=>b.textContent==='Attach observation').click();document.querySelector('.composer-plus').click()");
      await until(() => evaluate("document.querySelector('.composer-plus').getAttribute('aria-expanded')==='true'"));
      await evaluate("[...document.querySelectorAll('.composer-tools button')].find(b=>b.textContent==='Describe video frames').click()");
      await until(() => evaluate("document.querySelector('[aria-label=\"Pending visual attachment\"]') && document.querySelectorAll('.visual-analysis-panel').length===2"));
      await evaluate("(()=>{const box=document.querySelector('#composer');Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype,'value').set.call(box,'slow layout control');box.dispatchEvent(new Event('input',{bubbles:true}));box.style.height='130px';})()");
      const cells=[];
      for (const height of [320,360]) {
        await send('Emulation.setDeviceMetricsOverride',{width:390,height,deviceScaleFactor:1,mobile:true});
        const geometry = await evaluate("(()=>{const btn=document.querySelector('.composer-form .primary'),r=btn.getBoundingClientRect(),acc=document.querySelector('.composer-accessories');return {height:innerHeight,width:innerWidth,scrollWidth:document.documentElement.scrollWidth,sendTop:r.top,sendBottom:r.bottom,sendHeight:r.height,accessoriesHeight:acc.clientHeight,accessoriesScroll:acc.scrollHeight,webOff:document.querySelector('.web-mode').getAttribute('aria-pressed')==='false'&&document.querySelector('.web-mode').disabled,sendEnabled:!btn.disabled}})()");
        assert.equal(geometry.height,height);assert.ok(geometry.scrollWidth<=geometry.width);assert.ok(geometry.sendTop>=0&&geometry.sendBottom<=height);assert.ok(geometry.sendHeight>=36);assert.ok(geometry.accessoriesHeight>0&&geometry.accessoriesScroll>geometry.accessoriesHeight);assert.ok(geometry.webOff&&geometry.sendEnabled);cells.push(geometry);
      }
      await evaluate("document.querySelector('.composer-form button[type=submit]').click()");
      await until(() => evaluate("Boolean(document.querySelector('.composer-form .stop'))"));
      const stop = await evaluate("(()=>{const r=document.querySelector('.composer-form .stop').getBoundingClientRect();return {top:r.top,bottom:r.bottom,height:r.height,viewport:innerHeight}})()");
      assert.ok(stop.top>=0&&stop.bottom<=stop.viewport&&stop.height>=36);
      await evaluate("document.querySelector('.composer-form .stop').click()");
      await until(() => evaluate("Boolean(document.querySelector('.status.aborted'))"));
      assert.deepEqual(errors,[]); console.log(JSON.stringify({stamp,cells,stop,errors}));return;
    }
    if (cycle === 'stream-code') {
      await prompt('Show stream-code');
      await until(() => evaluate("document.querySelector('.status.streaming') && document.querySelector('.code-block pre')?.textContent?.includes('print(')"));
      const partial=await evaluate("(()=>{const box=document.querySelector('.code-block'),pre=box.querySelector('pre'),head=box.querySelector('.code-head'),button=head.querySelector('button');return {text:pre.textContent,language:pre.getAttribute('data-language'),heading:head.textContent,copyDisabled:button.disabled,copyWidth:button.getBoundingClientRect().width,position:getComputedStyle(head).position,radius:getComputedStyle(box).borderTopLeftRadius,padding:getComputedStyle(pre).paddingTop,hasHighlight:!!box.querySelector('.code-string'),complete:!!document.querySelector('.status.complete')}})()");
      assert.equal(partial.text,'print("hello")');assert.equal(partial.language,'python');assert.equal(partial.heading,'');assert.ok(partial.copyDisabled&&partial.hasHighlight&&!partial.complete);assert.equal(partial.copyWidth,32);assert.equal(partial.position,'absolute');assert.equal(partial.radius,'14px');assert.equal(partial.padding,'14px');
      await capture('stream-code-partial');
      await until(() => evaluate("document.querySelector('.status.complete')&&!document.querySelector('.code-head button').disabled"));
      const final=await evaluate("(()=>{const box=document.querySelector('.code-block'),pre=box.querySelector('pre'),button=box.querySelector('button');return {text:pre.textContent,heading:box.querySelector('.code-head').textContent,copy:button.getAttribute('aria-label'),disabled:button.disabled}})()");
      assert.equal(final.text,'print("hello")\n');assert.equal(final.heading,'');assert.equal(final.copy,'Copy python code');assert.equal(final.disabled,false);
      await send('Emulation.setDeviceMetricsOverride',{width:320,height:720,deviceScaleFactor:1,mobile:true});
      assert.ok(await evaluate("document.documentElement.scrollWidth<=innerWidth"));
      await capture('stream-code-final-mobile');
      assert.deepEqual(errors,[]);console.log(JSON.stringify({stamp,partial,final,errors}));return;
    }
    if (cycle === 'style') {
      await evaluate("document.fonts.ready.then(()=>true)");
      const empty = await evaluate("({font:getComputedStyle(document.documentElement).fontFamily,bodyWeight:getComputedStyle(document.body).fontWeight,heading:getComputedStyle(document.querySelector('.empty h2')).color,headingWeight:getComputedStyle(document.querySelector('.empty h2')).fontWeight,headingFont:getComputedStyle(document.querySelector('.empty h2')).fontFamily,loaded:[...document.fonts].some(f=>f.family==='Figtree' && f.status==='loaded')})");
      assert.ok(empty.font.startsWith('Figtree')); assert.equal(empty.bodyWeight,'400'); assert.equal(empty.heading,'rgb(238, 234, 227)'); assert.equal(empty.headingWeight,'400'); assert.ok(empty.headingFont.startsWith('Georgia')); assert.equal(empty.loaded,true);
      await capture('figtree-empty');
      await prompt('Show style-sample');
      await until(() => evaluate("Boolean(document.querySelector('.status.complete') && document.querySelector('.code-block') && document.querySelector('.citation'))"));
      await evaluate("document.fonts.ready.then(()=>true)");
      const boxes = await evaluate("['.composer-form','.message.user','.code-block','.citation'].map(selector=>{const style=getComputedStyle(document.querySelector(selector));return {selector,radius:style.borderTopLeftRadius,background:style.backgroundColor,opacity:style.opacity,border:style.borderTopWidth}})");
      const colors={'.composer-form':'rgb(48, 48, 46)','.message.user':'rgb(42, 41, 40)','.code-block':'rgb(37, 37, 36)','.citation':'rgb(48, 48, 46)'};
      for (const box of boxes) { assert.equal(box.radius,'14px'); assert.equal(box.background,colors[box.selector]); assert.equal(box.opacity,'1'); assert.equal(box.border,'0px'); }
      assert.equal(await evaluate("getComputedStyle(document.querySelector('.usage')).backgroundColor"),'rgba(0, 0, 0, 0)');
      const typography = await evaluate("({headline:getComputedStyle(document.querySelector('.message-content h2')).fontWeight,color:getComputedStyle(document.querySelector('.message-content h2')).color,body:getComputedStyle(document.querySelector('.message-content p')).fontWeight,face:[...document.fonts].filter(f=>f.family==='Figtree'&&f.status==='loaded').map(f=>f.style)})");
      assert.equal(typography.headline,'700'); assert.equal(typography.color,'rgb(238, 234, 227)'); assert.equal(typography.body,'400'); assert.ok(typography.face.includes('normal')); assert.equal(await evaluate("getComputedStyle(document.querySelector('.message-content em')).fontStyle"),'normal');
      await evaluate("document.querySelector('.code-head button').focus()");
      await send('Input.dispatchKeyEvent',{type:'keyDown',key:'Tab',code:'Tab',windowsVirtualKeyCode:9});
      await send('Input.dispatchKeyEvent',{type:'keyUp',key:'Tab',code:'Tab',windowsVirtualKeyCode:9});
      const focus=await evaluate("({width:getComputedStyle(document.activeElement).outlineWidth,color:getComputedStyle(document.activeElement).outlineColor,tag:document.activeElement.tagName})");
      assert.equal(focus.tag,'PRE');
      assert.equal(focus.width,'3px'); assert.equal(focus.color,'rgb(220, 161, 130)');
      await capture('figtree-desktop');
      await send('Emulation.setDeviceMetricsOverride',{width:390,height:844,deviceScaleFactor:1,mobile:true});
      const mobile=await evaluate("({document:document.documentElement.scrollWidth,viewport:innerWidth})");
      assert.ok(mobile.document<=mobile.viewport); await capture('figtree-mobile');
      assert.deepEqual(errors,[]); console.log(JSON.stringify({stamp,empty,boxes,typography,focus,mobile,errors})); return;
    }
    if (cycle === '6') {
      const reload = async () => { const before = await evaluate('performance.timeOrigin'); await send('Page.reload'); await until(() => evaluate(`performance.timeOrigin !== ${before} && document.readyState !== 'loading'`)); };
      assert.equal(await evaluate("localStorage.getItem('rey.chat.history.v1')"),null);
      await prompt('Keep this fixture conversation');
      await until(() => evaluate("Boolean(document.querySelector('.status.complete') && document.querySelector('form button[type=submit]'))"));
      assert.equal(await evaluate("localStorage.getItem('rey.chat.history.v1')"),null);
      await evaluate("document.querySelector('.history-settings').open=true; [...document.querySelectorAll('button')].find(b=>b.textContent==='Save chats locally').click()");
      await evaluate("(()=>{const box=document.querySelector('#composer');Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype,'value').set.call(box,'Reload-safe draft');box.dispatchEvent(new Event('input',{bubbles:true}));})()");
      await until(() => evaluate("localStorage.getItem('rey.chat.history.v1')?.includes('Reload-safe draft')"));
      await reload();
      await until(() => evaluate("Boolean(document.querySelector('.status.complete') && document.querySelector('#composer').value==='Reload-safe draft')"));
      const restored = await evaluate("({draft:document.querySelector('#composer').value,answer:document.querySelector('.message.assistant .message-content').innerText,pressed:[...document.querySelectorAll('button')].find(b=>b.textContent==='Save chats locally').getAttribute('aria-pressed')})");
      assert.equal(restored.draft,'Reload-safe draft'); assert.equal(restored.answer,'A complete response from the local fixture.'); assert.equal(restored.pressed,'true');
      await evaluate("document.querySelector('.skip-link').focus()");
      await send('Input.dispatchKeyEvent',{type:'keyDown',key:'Enter',code:'Enter',windowsVirtualKeyCode:13});
      await send('Input.dispatchKeyEvent',{type:'keyUp',key:'Enter',code:'Enter',windowsVirtualKeyCode:13});
      const focus = await evaluate("({id:document.activeElement.id,outline:getComputedStyle(document.activeElement).outlineWidth})");
      assert.equal(focus.id,'composer'); assert.equal(focus.outline,'3px');
      await capture('ui-loop-6-restored');
      await prompt('Show idle-stall restore');
      await until(() => evaluate("Boolean(document.querySelector('.status.streaming') && document.querySelector('.stream-text')?.textContent.includes('prefix arrived'))"));
      await reload();
      await until(() => evaluate("Boolean(document.querySelector('.status.partial') && document.querySelector('form button[type=submit]'))"));
      const partial = await evaluate("({text:[...document.querySelectorAll('.message.assistant .message-content')].at(-1).innerText,stop:Boolean(document.querySelector('.stop')),retry:[...document.querySelectorAll('button')].find(b=>b.textContent==='Retry').disabled})");
      assert.ok(partial.text.includes('This prefix arrived before the connection stalled.')); assert.equal(partial.stop,false); assert.equal(partial.retry,false);
      await capture('ui-loop-6-restored-partial');
      await evaluate("document.querySelector('.history-settings').open=true; [...document.querySelectorAll('button')].find(b=>b.textContent==='Save chats locally').click()");
      assert.equal(await evaluate("localStorage.getItem('rey.chat.history.v1')"),null);
      await reload();
      await until(() => evaluate("Boolean(document.querySelector('.empty') && document.querySelectorAll('.message').length===0)"));
      await capture('ui-loop-6-opt-out');
      assert.deepEqual(errors,[]); console.log(JSON.stringify({stamp,restored,focus,partial,storageCleared:true,errors})); return;
    }
    if (cycle === '5') {
      await prompt('Show idle-stall example');
      await until(() => evaluate("Boolean(document.querySelector('.status.partial') && document.querySelector('[role=alert]')?.textContent.includes('stopped sending data') && document.querySelector('form button[type=submit]'))"));
      const partial = await evaluate("({text:document.querySelector('.message.assistant .message-content').innerText,announcement:document.querySelector('[aria-label=\"Chat announcements\"]').textContent,retry:[...document.querySelectorAll('button')].find(b=>b.textContent==='Retry').disabled})");
      assert.equal(partial.text,'This prefix arrived before the connection stalled.'); assert.equal(partial.announcement,'Response cut off.'); assert.equal(partial.retry,false);
      await evaluate("[...document.querySelectorAll('button')].find(b=>b.textContent==='Retry').focus()");
      const focus = await evaluate("({name:document.activeElement.textContent,outline:getComputedStyle(document.activeElement).outlineWidth})");
      assert.equal(focus.name,'Retry'); assert.equal(focus.outline,'3px');
      await capture('ui-loop-5-idle-partial');
      await evaluate("[...document.querySelectorAll('button')].find(b=>b.textContent==='Retry').click()");
      try { await until(() => evaluate("Boolean(document.querySelector('.status.complete') && document.querySelector('form button[type=submit]'))")); } catch (error) { console.error(await evaluate('document.body.innerText'), errors); throw error; }
      const recovered = await evaluate("({assistant:document.querySelectorAll('.message.assistant').length,text:document.querySelector('.message.assistant .message-content').innerText,announcement:document.querySelector('[aria-label=\"Chat announcements\"]').textContent})");
      assert.equal(recovered.assistant,1); assert.equal(recovered.text,'A complete response from the local fixture.'); assert.equal(recovered.announcement,'Response complete.');
      await capture('ui-loop-5-recovered');
      assert.deepEqual(errors,[]); console.log(JSON.stringify({stamp,partial,focus,recovered,errors})); return;
    }
    if (cycle === '4') {
      await prompt('Show source-literal example');
      await until(() => evaluate("Boolean(document.querySelector('.status.partial') && document.querySelector('.code-block pre'))"));
      const literal = await evaluate("({code:document.querySelector('.code-block pre').textContent,links:document.querySelectorAll('.source-list .citation').length})");
      assert.ok(literal.code.includes('Sources: https://example.com/code')); assert.equal(literal.links,0);
      await evaluate("document.querySelector('.code-head button').focus()");
      await send('Input.dispatchKeyEvent', {type:'keyDown',key:'Tab',code:'Tab',windowsVirtualKeyCode:9});
      await send('Input.dispatchKeyEvent', {type:'keyUp',key:'Tab',code:'Tab',windowsVirtualKeyCode:9});
      const focus = await evaluate("({tag:document.activeElement.tagName,label:document.activeElement.getAttribute('aria-label'),outline:getComputedStyle(document.activeElement).outlineWidth})");
      assert.equal(focus.tag,'PRE'); assert.equal(focus.label,'text code block'); assert.equal(focus.outline,'3px');
      await capture('ui-loop-4-code-literal');
      await evaluate("document.querySelector('.new-chat').click()");
      await prompt('Show source-list example');
      await until(() => evaluate("Boolean(document.querySelector('.status.complete') && document.querySelector('.message.assistant .message-content')?.textContent.trim() === 'Verified fixture source list.')"));
      const urls = await evaluate("[...document.querySelectorAll('.source-list .citation')].map(a=>({href:a.getAttribute('href'),name:a.getAttribute('aria-label')}))");
      assert.deepEqual(urls,[]);
      await capture('ui-loop-4-sources');
      assert.deepEqual(errors,[]); console.log(JSON.stringify({stamp,literal,focus,urls,errors})); return;
    }
    if (cycle === '3') {
      for (let i=0; i<12; i++) {
        await prompt('History turn ' + i);
        await until(() => evaluate("Boolean(document.querySelector('form button[type=submit]') && !document.querySelector('.stop') && document.querySelector('#composer').value==='')"));
      }
      await until(() => evaluate("Boolean(document.querySelector('.virtual-list') && [...document.querySelectorAll('button')].some(b=>b.textContent==='Show all messages'))"));
      const compact = await evaluate("document.querySelectorAll('.virtual-row').length");
      assert.ok(compact > 0 && compact < 24);
      await evaluate("document.querySelector('.transcript').scrollTop=120");
      await until(() => evaluate("[...document.querySelectorAll('button')].some(b=>b.textContent==='Jump to latest')"));
      const position = await evaluate("document.querySelector('.transcript').scrollTop");
      await evaluate("document.querySelector('.new-chat').click()");
      await evaluate("[...document.querySelectorAll('nav button')].find(b=>b.textContent==='History turn 0').click()");
      await until(() => evaluate("Math.abs(document.querySelector('.transcript').scrollTop-120)<8"));
      const restored = await evaluate("document.querySelector('.transcript').scrollTop");
      await evaluate("(()=>{const b=[...document.querySelectorAll('button')].find(b=>b.textContent==='Show all messages');b.focus();b.click()})()");
      await until(() => evaluate("document.querySelectorAll('.message-row').length===24 && document.querySelector('.transcript').scrollTop===0"));
      const all = await evaluate("({messages:document.querySelectorAll('.message-row').length,pressed:document.activeElement.getAttribute('aria-pressed'),focus:document.activeElement.textContent,outline:getComputedStyle(document.activeElement).outlineWidth,transcript:document.querySelector('.transcript').tabIndex})");
      assert.equal(all.messages,24); assert.equal(all.pressed,'true'); assert.equal(all.focus,'Show all messages'); assert.equal(all.outline,'3px'); assert.equal(all.transcript,0);
      await capture('ui-loop-3-full-transcript');
      await evaluate("[...document.querySelectorAll('button')].find(b=>b.textContent==='Jump to latest').click()");
      const latest = await evaluate("({focus:document.activeElement.getAttribute('aria-label'),distance:document.querySelector('.transcript').scrollHeight-document.querySelector('.transcript').scrollTop-document.querySelector('.transcript').clientHeight})");
      assert.equal(latest.focus,'Chat transcript'); assert.ok(latest.distance<32);
      await capture('ui-loop-3-latest');
      assert.deepEqual(errors,[]); console.log(JSON.stringify({stamp,compact,position,restored,all,latest,errors})); return;
    }
    if (cycle === '2') {
      await prompt('Keep this slow conversation running');
      await until(() => evaluate("Boolean(document.querySelector('.status.streaming') && document.querySelector('.stream-text')?.textContent)"));
      await evaluate("document.querySelector('.new-chat').click()");
      await evaluate("(()=>{const box=document.querySelector('#composer');Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype,'value').set.call(box,'An independent unsent draft');box.dispatchEvent(new Event('input',{bubbles:true}));})()");
      const background = await evaluate("({notice:document.querySelector('.background-run')?.textContent, draft:document.querySelector('#composer').value,disabled:document.querySelector('form button[type=submit]').disabled,announcement:document.querySelector('[aria-label=\"Chat announcements\"]').textContent})");
      assert.ok(background.notice.includes('Response running in Keep this slow conversation running')); assert.equal(background.draft,'An independent unsent draft'); assert.equal(background.disabled,true); assert.ok(background.announcement.includes('another conversation'));
      await evaluate("document.querySelector('.skip-link').focus()");
      await send('Input.dispatchKeyEvent', { type:'keyDown', key:'Enter', code:'Enter', windowsVirtualKeyCode:13 });
      await send('Input.dispatchKeyEvent', { type:'keyUp', key:'Enter', code:'Enter', windowsVirtualKeyCode:13 });
      const accessibility = await evaluate("({focus:document.activeElement.id,outline:getComputedStyle(document.activeElement).outlineWidth,transcript:document.querySelector('.transcript').tabIndex})");
      assert.equal(accessibility.focus,'composer'); assert.equal(accessibility.outline,'3px'); assert.equal(accessibility.transcript,0);
      await capture('ui-loop-2-background');
      await evaluate("[...document.querySelectorAll('nav button')].find(b=>b.textContent.includes('Keep this slow conversation')).click()");
      await until(() => evaluate("Boolean(document.querySelector('.status.complete'))"));
      await evaluate("[...document.querySelectorAll('nav button')].find(b=>b.textContent==='New conversation').click()");
      const restored = await evaluate("({draft:document.querySelector('#composer').value,enabled:!document.querySelector('form button[type=submit]').disabled,notice:Boolean(document.querySelector('.background-run'))})");
      assert.equal(restored.draft,'An independent unsent draft'); assert.equal(restored.enabled,true); assert.equal(restored.notice,false);
      await capture('ui-loop-2-draft-restored');
      assert.deepEqual(errors,[]); console.log(JSON.stringify({stamp,background,accessibility,restored,errors})); return;
    }
    await prompt('Show malformed fixture stream');
    await until(() => evaluate("Boolean(document.querySelector('.status.partial') && document.querySelector('form button[type=submit]'))"));
    const result = await evaluate("({text:document.querySelector('.message.assistant .message-content').innerText,status:document.querySelector('.status').textContent,alert:document.querySelector('[role=alert]').textContent,retry:[...document.querySelectorAll('button')].find(b=>b.textContent==='Retry').disabled,announcement:document.querySelector('[aria-label=\"Chat announcements\"]').textContent})");
    assert.equal(result.text,'This valid prefix is preserved.'); assert.equal(result.status,'Response cut off'); assert.equal(result.retry,false); assert.equal(result.announcement,'Response cut off.');
    // Activate the skip link by keyboard and verify an actual focus-visible ring.
    await evaluate("document.querySelector('.skip-link').focus()");
    await send('Input.dispatchKeyEvent', { type:'keyDown', key:'Enter', code:'Enter', windowsVirtualKeyCode:13 });
    await send('Input.dispatchKeyEvent', { type:'keyUp', key:'Enter', code:'Enter', windowsVirtualKeyCode:13 });
    const accessibility = await evaluate("({focus:document.activeElement.id,outline:getComputedStyle(document.activeElement).outlineWidth,transcript:document.querySelector('.transcript').tabIndex,motion:getComputedStyle(document.querySelector('.message')).animationName})");
    assert.equal(accessibility.focus,'composer'); assert.equal(accessibility.outline,'3px'); assert.equal(accessibility.transcript,0); assert.equal(accessibility.motion,'none');
    await capture('ui-loop-1-partial');
    assert.deepEqual(errors, []);
    console.log(JSON.stringify({stamp,result,accessibility,errors}));
  } finally { if (ws) ws.close(); if (browser) browser.kill('SIGTERM'); if (fake.listening) { fake.closeAllConnections(); fake.close(); } }
})().catch(error => { console.error(error); process.exitCode = 1; });
