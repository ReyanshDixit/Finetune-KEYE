const { createServer } = require('node:http');
const { spawn, execFileSync } = require('node:child_process');
const { readFileSync, writeFileSync, existsSync, readdirSync, mkdtempSync, rmSync } = require('node:fs');
const { gzipSync } = require('node:zlib');
const { join, resolve, extname, sep } = require('node:path');
const { tmpdir } = require('node:os');
const assert = require('node:assert/strict');
const builds=[resolve(process.argv[2]),resolve(process.argv[3])];
let dist=builds[0];
const output=resolve(process.argv[4]);
const count=Number(process.argv[5] ?? 3);
if (!Number.isInteger(count)||count<1||count>5) throw Error('pair-set count must be 1–5');
const order=Array.from({length:count},()=>[0,1,1,0]).flat();
const browserPath='/Applications/Brave Browser.app/Contents/MacOS/Brave Browser';
const browserVersion=execFileSync(browserPath,['--version'],{encoding:'utf8',timeout:3000}).trim();
const profile=mkdtempSync(join(tmpdir(),'keye-perf-brave-'));
const wait=ms=>new Promise(r=>setTimeout(r,ms));
const markdown=Array.from({length:75},(_,i)=>`## Section ${i+1}\n\nThis reproducible benchmark exercises **structured Markdown** without a model. Read the code and the explanation carefully.\n\n\`\`\`python\nresult = ${i+1} * 2\nprint(result)\n\`\`\`\n\n`).join('');
const parts=markdown.match(/[\s\S]{1,100}/g);
const frame=(event,data)=>'event: '+event+'\ndata: '+JSON.stringify(data)+'\n\n';
const frames=[frame('message.start',{request_id:'r',message_id:'m',role:'assistant',model:'frontend-perf-fixture'}),...parts.map(delta=>frame('message.delta',{message_id:'m',delta})),frame('message.usage',{message_id:'m',usage:{prompt_tokens:10,completion_tokens:1000,cached_tokens:0,retrieval_tokens:0,compression_ratio:1}}),frame('message.completed',{message_id:'m',finish_reason:'stop'})];
const mime={'.html':'text/html; charset=utf-8','.js':'text/javascript; charset=utf-8','.css':'text/css; charset=utf-8','.woff2':'font/woff2','.svg':'image/svg+xml','.png':'image/png','.ico':'image/x-icon'};
let serverFirstDelta=null;
const server=createServer((req,res)=>{
  const path=new URL(req.url,'http://127.0.0.1').pathname;
  if (path==='/healthz'&&req.method==='GET') {res.writeHead(200,{'Content-Type':'application/json'});res.end(JSON.stringify({status:'ok',mode:'fake'}));return;}
  if(path==='/v1/chat/stream'&&req.method==='POST'){
    let size=0;req.on('data',c=>{size+=c.length;if(size>8192) req.destroy()});req.on('end',async()=>{
      if(req.destroyed)return;
      res.writeHead(200,{'Content-Type':'text/event-stream; charset=utf-8','Cache-Control':'no-store'});
      for(let i=0;i<frames.length;i++){
        if(res.destroyed)return;
        if(i===1)serverFirstDelta=Date.now();
        res.write(frames[i]);await wait(12);
      }
      res.end();
    });return;
  }
  if(req.method!=='GET'||path.includes('..')) {res.writeHead(404).end();return;}
  const file=resolve(dist,'.'+(path==='/'?'/index.html':path));
  if(!file.startsWith(dist+sep)){res.writeHead(404).end();return;}
  try {const data=readFileSync(file);res.writeHead(200,{'Content-Type':mime[extname(file)]||'application/octet-stream','Cache-Control':'no-store'});res.end(data)}catch {res.writeHead(404).end()}
});
async function until(fn,ms=20000){const end=Date.now()+ms;while(Date.now()<end){const x=await fn();if(x)return x;await wait(25)}throw Error('Timed out waiting for test condition')}
const percentile=(xs,p)=>{const a=[...xs].sort((x,y)=>x-y);return a[Math.ceil(p*a.length)-1]};
const median=xs=>{const a=[...xs].sort((x,y)=>x-y),m=Math.floor(a.length/2);return (a.length%2)?a[m]:(a[m-1]+a[m])/2};
let browser,ws;
(async()=>{
 try {
  await new Promise((resolve,reject)=>{server.once('error',reject);server.listen(0,'127.0.0.1',resolve)});
  const port=server.address().port;
  browser=spawn(browserPath,['--headless=new','--remote-debugging-port=0','--user-data-dir='+profile,'--no-first-run','--disable-default-apps','--disable-background-networking','--window-size=1200,780','about:blank'],{stdio:'ignore'});
  const lines=await until(()=>{const f=join(profile,'DevToolsActivePort');return existsSync(f)&&readFileSync(f,'utf8').trim().split('\n')});
  ws=new WebSocket('ws://127.0.0.1:'+lines[0]+lines[1]);
  await new Promise((resolve,reject)=>{ws.addEventListener('open',resolve,{once:true});ws.addEventListener('error',reject,{once:true})});
  let seq=0,session,pending=new Map(),errors=[];
  ws.addEventListener('message',ev=>{const m=JSON.parse(ev.data);if(m.id&&pending.has(m.id)){const p=pending.get(m.id);pending.delete(m.id);m.error?p.reject(Error(m.error.message)):p.resolve(m.result)}else if(m.method==='Runtime.exceptionThrown')errors.push(m.params?.exceptionDetails?.text??'runtime exception')});
  const send=(method,params={},at=session)=>new Promise((resolve,reject)=>{const id=++seq;pending.set(id,{resolve,reject});ws.send(JSON.stringify({id,method,params,...(at?{sessionId:at}:{})}));setTimeout(()=>{if(pending.has(id)){pending.delete(id);reject(Error('Timeout '+method))}},10000).unref()});
  const target=await send('Target.createTarget',{url:'about:blank'},null);session=(await send('Target.attachToTarget',{targetId:target.targetId,flatten:true},null)).sessionId;
  await send('Runtime.enable');await send('Page.enable');await send('Network.enable');await send('Performance.enable');await send('Network.setCacheDisabled',{cacheDisabled:true});await send('Emulation.setDeviceMetricsOverride',{width:1200,height:780,deviceScaleFactor:1,mobile:false});await send('Emulation.setEmulatedMedia',{features:[{name:'prefers-reduced-motion',value:'reduce'}]});
  const evalJS=async expression=>{const r=await send('Runtime.evaluate',{expression,returnByValue:true});if(r.exceptionDetails)throw Error(r.exceptionDetails.text??'page exception');return r.result.value};
  await send('Page.addScriptToEvaluateOnNewDocument',{ source: `(()=>{window.__bench={mounted:null,firstText:null,firstPaintProxy:null,active:false,intervals:[],longTasks:[],previous:null,done:null,liveMutations:0};const b=window.__bench;
    const monitor=new MutationObserver(items=>{if(b.mounted===null&&document.getElementById('composer'))b.mounted=performance.now();if(!b.active)return;for(const m of items){let n=m.target.nodeType===1?m.target:m.target.parentElement;if(n?.closest('[aria-live=polite]'))b.liveMutations++;}
    if(b.firstText===null&&document.querySelector('.message.assistant .message-content')?.textContent.includes('Section 1')){b.firstText=performance.now();requestAnimationFrame(()=>{b.firstPaintProxy=performance.now()});}
    if(b.done===null&&document.querySelector('.status.complete')&&document.querySelectorAll('.message.assistant .code-block').length===75)b.done=performance.now();});monitor.observe(document,{subtree:true,childList:true,characterData:true,attributes:true,attributeFilter:['class']});
    if(window.PerformanceObserver&&PerformanceObserver.supportedEntryTypes.includes('longtask'))new PerformanceObserver(list=>{if(b.active)for(const e of list.getEntries())b.longTasks.push(e.duration)}).observe({type:'longtask',buffered:false});
    function tick(t){if(b.active){if(b.previous!==null)b.intervals.push(t-b.previous);b.previous=t;}requestAnimationFrame(tick)}requestAnimationFrame(tick);})()` });
  const runs=[];
  for(let i=0;i<order.length;i++){
    dist=builds[order[i]];
    serverFirstDelta=null;
    await send('Page.navigate',{url:`http://127.0.0.1:${port}/?run=${i}`});
    await until(()=>evalJS("document.readyState!=='loading' && Boolean(document.querySelector('#composer'))"));
    await evalJS("document.getElementById('composer').focus()");
    await send('Input.insertText',{text:'Performance stream'});
    const ready=await until(()=>evalJS("(()=>{const e=document.querySelector('button[type=submit]');return e&&!e.disabled?performance.now():false})()"));
    const metricsBefore=Object.fromEntries((await send('Performance.getMetrics')).metrics.map(x=>[x.name,x.value]));
    const sent=await evalJS("(()=>{window.__bench.active=true;const sent=performance.now();document.querySelector('button[type=submit]').click();return sent})()");
    await until(()=>evalJS("window.__bench.done!==null"),25000);
    await until(()=>evalJS("performance.getEntriesByName('first-contentful-paint').length>0"));
    const m=await evalJS("(()=>{const b=window.__bench;b.active=false;return { ...b,timeOrigin:performance.timeOrigin,fcp:performance.getEntriesByName('first-contentful-paint')[0].startTime,codeBlocks:document.querySelectorAll('.message.assistant .code-block').length,usage:document.querySelector('.message.assistant .usage')?.textContent,overflow:document.documentElement.scrollWidth>innerWidth}})()");
    const after=Object.fromEntries((await send('Performance.getMetrics')).metrics.map(x=>[x.name,x.value]));
    assert.equal(m.codeBlocks,75);assert.equal(m.overflow,false);assert.ok(m.firstText!==null&&m.firstPaintProxy!==null&&m.intervals.length>20);assert.ok(serverFirstDelta!==null);
    const interval=m.intervals;
    runs.push({build:order[i]?'candidate':'baseline',fcpMs:m.fcp,mountMs:m.mounted,interactiveProxyMs:ready,firstVisibleDeltaMs:m.firstText-sent,firstRafAfterDeltaMs:m.firstPaintProxy-sent,serverDeltaToDomApproxMs:m.timeOrigin+m.firstText-serverFirstDelta,fullFormattingMs:m.done-sent,frameSamples:interval.length,medianFrameMs:percentile(interval,.5),p95FrameMs:percentile(interval,.95),maxFrameMs:Math.max(...interval),gapsOver25ms:interval.filter(x=>x>25).length,estimatedMissedFrames:interval.reduce((n,x)=>n+Math.max(0,Math.round(x/16.667)-1),0),longTaskCount:m.longTasks.length,longTaskTotalMs:m.longTasks.reduce((n,x)=>n+x,0),liveMutations:m.liveMutations,scriptDurationMs:(after.ScriptDuration-metricsBefore.ScriptDuration)*1000,layoutDurationMs:(after.LayoutDuration-metricsBefore.LayoutDuration)*1000,styleDurationMs:(after.RecalcStyleDuration-metricsBefore.RecalcStyleDuration)*1000,taskDurationMs:(after.TaskDuration-metricsBefore.TaskDuration)*1000});
    console.log(JSON.stringify({sample:i+1,...runs.at(-1)}));
  }
  assert.deepEqual(errors,[]);
  const assets=Object.fromEntries(builds.map((build,i)=>[i?'candidate':'baseline',readdirSync(join(build,'assets')).filter(n=>/\.(js|css)$/.test(n)).map(n=>{const b=readFileSync(join(build,'assets',n));return {name:n,bytes:b.length,gzip:gzipSync(b).length}})]));
  const result={browser:browserVersion+' headless',nodeVersion:process.version,viewport:'1200x780',cacheDisabled:true,reducedMotion:true,fixture:'synthetic local HTTP SSE, no model',workload:{characters:markdown.length,deltaFrames:parts.length,spacingMs:12,runCount:order.length,order:'ABBA repeated'},assets,runs,errors};
  writeFileSync(output,JSON.stringify(result,null,2));
  console.log(JSON.stringify({summary:Object.fromEntries(['baseline','candidate'].map(name=>[name,Object.fromEntries(Object.keys(runs[0]).filter(k=>k!=='build').map(k=>[k,median(runs.filter(r=>r.build===name).map(r=>r[k]))]))]))}));
 }finally{if(ws)ws.close();if(browser?.pid){browser.kill('SIGTERM');await Promise.race([new Promise(r=>browser.once('exit',r)),wait(1000)])}server.closeAllConnections();server.close();try{rmSync(profile,{recursive:true,force:true})}catch{}}
})().catch(e=>{console.error(e);process.exitCode=1});
