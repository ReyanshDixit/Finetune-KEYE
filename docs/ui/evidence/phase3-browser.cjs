const {createServer}=require('node:http');
const assert=require('node:assert/strict');
const {spawn}=require('node:child_process');
const {readFileSync,writeFileSync,existsSync,readdirSync,statSync}=require('node:fs');
const {gzipSync}=require('node:zlib');
const {join}=require('node:path');
const base=process.argv[2], phase=process.argv[3], web=join(base,'repo','apps','web');
const profile=join(base,'browser-profile-'+phase+'-'+Date.now());
const wait=ms=>new Promise(r=>setTimeout(r,ms));
const short=readFileSync(join(web,'e2e','fixtures','chat-success.sse'),'utf8').trim().split(/\r?\n\r?\n/);
const long=Array.from({length:75},(_,i)=>`## Section ${i+1}\n\nThis reproducible benchmark exercises **structured Markdown** without a model. Read the code and the explanation carefully.\n\n\`\`\`python\nresult = ${i+1} * 2\nprint(result)\n\`\`\`\n\n`).join('');
const parts=long.match(/[\s\S]{1,100}/g);
const frame=(event,data)=>'event: '+event+'\ndata: '+JSON.stringify(data)+'\n\n';
const frames=[frame('message.start',{request_id:'r',message_id:'m',role:'assistant',model:'benchmark'}),...parts.map(delta=>frame('message.delta',{message_id:'m',delta})),frame('message.usage',{message_id:'m',usage:{prompt_tokens:10,completion_tokens:1000,cached_tokens:0,retrieval_tokens:0,compression_ratio:1}}),frame('message.completed',{message_id:'m',finish_reason:'stop'})];
let vite,brave,ws;
const fake=createServer((req,res)=>{
  if(req.method!=='POST'||req.url!=='/v1/chat/stream'){res.writeHead(404).end();return}
  let body='';req.on('data',c=>body+=c.toString());req.on('end',async()=>{
    const isLong=body.includes('Performance stream');res.writeHead(200,{'Content-Type':'text/event-stream; charset=utf-8','Cache-Control':'no-store'});
    for(const f of isLong?frames:short.map(x=>x+'\n\n')){if(res.destroyed)return;res.write(f);await wait(isLong?12:130)}res.end()
  })
});
async function until(fn,ms=15000){const end=Date.now()+ms;while(Date.now()<end){try{const x=await fn();if(x)return x}catch{}await wait(60)}throw Error('Timed out waiting for test condition')}
const median=a=>[...a].sort((x,y)=>x-y)[Math.floor(a.length/2)];
(async()=>{
  try{
    await new Promise((resolve,reject)=>{fake.once('error',reject);fake.listen(8091,'127.0.0.1',resolve)});
    vite=spawn('npm',['exec','--','vite','preview','--host','127.0.0.1','--port','4174','--strictPort'],{cwd:web,stdio:'ignore',env:{...process.env,npm_config_cache:join(base,'npm-cache')},detached:true});
    await until(async()=>{const r=await fetch('http://127.0.0.1:4174/');return r.ok});
    brave=spawn('/Applications/Brave Browser.app/Contents/MacOS/Brave Browser',['--headless=new','--remote-debugging-port=0','--user-data-dir='+profile,'--no-first-run','--disable-default-apps','--disable-background-networking','--window-size=1200,780','about:blank'],{stdio:'ignore'});
    const portFile=join(profile,'DevToolsActivePort');
    const lines=await until(()=>existsSync(portFile)&&readFileSync(portFile,'utf8').trim().split('\n'));
    ws=new WebSocket('ws://127.0.0.1:'+lines[0]+lines[1]);
    await new Promise((resolve,reject)=>{ws.addEventListener('open',resolve,{once:true});ws.addEventListener('error',reject,{once:true})});
    let seq=0,session,pending=new Map(),errors=[];
    ws.addEventListener('message',ev=>{const m=JSON.parse(ev.data);if(m.id&&pending.has(m.id)){const p=pending.get(m.id);pending.delete(m.id);m.error?p.reject(Error(m.error.message)):p.resolve(m.result)}else if(m.method==='Runtime.exceptionThrown')errors.push(m.params?.exceptionDetails?.text??'runtime exception')});
    const send=(method,params={},at=session)=>new Promise((resolve,reject)=>{const id=++seq;pending.set(id,{resolve,reject});ws.send(JSON.stringify({id,method,params,...(at?{sessionId:at}:{})}));setTimeout(()=>{if(pending.has(id)){pending.delete(id);reject(Error('Timeout '+method))}},10000).unref()});
    const target=await send('Target.createTarget',{url:'about:blank'},null);session=(await send('Target.attachToTarget',{targetId:target.targetId,flatten:true},null)).sessionId;
    await send('Runtime.enable');await send('Page.enable');await send('Network.enable');await send('Network.setCacheDisabled',{cacheDisabled:true});await send('Emulation.setDeviceMetricsOverride',{width:1200,height:780,deviceScaleFactor:1,mobile:false});await send('Emulation.setEmulatedMedia',{features:[{name:'prefers-reduced-motion',value:'reduce'}]});
    const evalJS=async expression=>(await send('Runtime.evaluate',{expression,returnByValue:true})).result.value;
    const navigate=async()=>{await send('Page.navigate',{url:'http://127.0.0.1:4174/?run='+Date.now()});await until(()=>evalJS("Boolean(document.getElementById('composer')) && document.body.innerText.includes('How can I help?')"))};
    const key=async(key,code,num,modifiers=0)=>{await send('Input.dispatchKeyEvent',{type:'keyDown',key,code,windowsVirtualKeyCode:num,modifiers});await send('Input.dispatchKeyEvent',{type:'keyUp',key,code,windowsVirtualKeyCode:num,modifiers})};
    const focusExpr="(()=>{const el=document.activeElement,s=getComputedStyle(el);return {tag:el.tagName,id:el.id,label:el.getAttribute('aria-label')||el.textContent.trim().slice(0,70),outline:s.outlineStyle,width:s.outlineWidth,color:s.outlineColor}})()";
    const order=[]; await navigate();for(let i=0;i<6;i++){await key('Tab','Tab',9);order.push(await evalJS(focusExpr))}
    await evalJS("document.getElementById('composer').focus()");await send('Input.insertText',{text:'Code sample'});await key('Enter','Enter',13);
    await until(()=>evalJS("document.body.innerText.includes('12 input · 8 output') && document.body.innerText.includes('Complete')"));
    await until(()=>evalJS("!Array.from(document.querySelectorAll('button')).some(e=>e.textContent==='Stop')"));
    await until(()=>evalJS("Boolean(document.querySelector('.code-head button'))"));
    const accessibility=await evalJS("(()=>{const p=document.querySelector('.code-block pre'),c=p?.querySelector('code'),l=document.querySelector('.transcript');return {htmlLang:document.documentElement.lang,composerFocused:document.activeElement?.id==='composer',transcriptTabIndex:l.tabIndex,transcriptRole:l.getAttribute('role'),codeTabIndex:p.tabIndex,codeLang:c?.getAttribute('lang'),codeClass:c?.className,codeLabel:p.getAttribute('aria-label'),reducedMotion:getComputedStyle(document.querySelector('.message')).animationName,liveRegions:[...document.querySelectorAll('[aria-live]')].map(e=>({role:e.getAttribute('role'),label:e.getAttribute('aria-label'),live:e.getAttribute('aria-live'),text:e.textContent.trim().slice(0,50)}))}})()");
    const completedOrder=[];for(let i=0;i<10;i++){await key('Tab','Tab',9);completedOrder.push(await evalJS(focusExpr))}
    await evalJS("document.querySelector('.code-head button').focus()");
    const copyContrast=await evalJS("(()=>{const e=document.activeElement,s=getComputedStyle(e),bg=getComputedStyle(e.parentElement).backgroundColor;const rgb=x=>x.match(/\\d+(?:\\.\\d+)?/g).slice(0,3).map(Number);const l=x=>rgb(x).map(v=>v/255).map(v=>v<=0.04045?v/12.92:((v+.055)/1.055)**2.4).reduce((a,v,i)=>a+v*[.2126,.7152,.0722][i],0);const a=l(s.outlineColor),b=l(bg);return {outline:s.outlineColor,background:bg,contrast:(Math.max(a,b)+.05)/(Math.min(a,b)+.05)}})()");
    if(phase==='after'){const png=await send('Page.captureScreenshot',{format:'png',fromSurface:true,captureBeyondViewport:false});writeFileSync(join(base,'phase3-accessibility.png'),Buffer.from(png.data,'base64'))}
    if(phase==='after'){
      assert.equal(accessibility.htmlLang,'en');assert.equal(accessibility.composerFocused,true);assert.equal(accessibility.transcriptTabIndex,0);assert.equal(accessibility.transcriptRole,'region');
      assert.equal(accessibility.codeTabIndex,0);assert.equal(accessibility.codeLang,'zxx');assert.equal(accessibility.codeClass,'language-python');assert.equal(accessibility.codeLabel,'python code block');assert.equal(accessibility.reducedMotion,'none');assert.ok(copyContrast.contrast>=3);
      for(const label of ['Skip to message composer','Chat transcript','Copy python code','python code block','Retry','Edit last'])assert.ok([...order,...completedOrder].some(x=>x.label===label),label);
      for(const el of [...order,...completedOrder].filter(e=>e.tag!=='BODY'))assert.ok(el.outline==='solid' && parseFloat(el.width)>=3,el.label);
      await navigate();await key('Tab','Tab',9);assert.equal(await evalJS("document.activeElement.textContent.trim()"),'Skip to message composer');await key('Enter','Enter',13);assert.equal(await evalJS("document.activeElement.id"),'composer');
    }
    const runs=[];
    for(let attempt=0;attempt<3;attempt++){
      await navigate();await evalJS("document.getElementById('composer').focus()");
      await send('Input.insertText',{text:'Performance stream'});
      const ready=await until(()=>evalJS("(()=>{const e=document.querySelector('button[type=submit]');return e&&!e.disabled?performance.now():false})()"));
      await evalJS("(()=>{window.__bench={intervals:[],previous:null,active:true,liveMutations:0};let b=window.__bench;let monitor=new MutationObserver(items=>{for(const m of items){let n=m.target.nodeType===1?m.target:m.target.parentElement;if(n?.closest('[aria-live=polite]'))b.liveMutations++;}});monitor.observe(document.body,{subtree:true,childList:true,characterData:true});b.monitor=monitor;function tick(t){if(!b.active)return;if(b.previous!==null)b.intervals.push(t-b.previous);b.previous=t;requestAnimationFrame(tick)}requestAnimationFrame(tick)})()");
      const sentAt=await evalJS("performance.now()");await key('Enter','Enter',13);
      await until(()=>evalJS("Array.from(document.querySelectorAll('.status')).some(e=>e.textContent==='Complete') && document.body.innerText.includes('10 input · 1000 output') && document.querySelectorAll('.code-block').length===75"),25000);
      const formattedAt=await evalJS("performance.now()");const sample=await evalJS("(()=>{const b=window.__bench;b.active=false;b.monitor.disconnect();return {intervals:b.intervals,liveMutations:b.liveMutations}})()");
      const intervals=sample.intervals.sort((a,b)=>a-b),med=median(intervals),p95=intervals[Math.floor(intervals.length*.95)],gap=intervals.filter(n=>n>25).length,missed=intervals.reduce((sum,n)=>sum+Math.max(0,Math.round(n/16.667)-1),0);
      runs.push({interactiveProxyMs:+ready.toFixed(2),fullAnswerMs:+(formattedAt-sentAt).toFixed(2),samples:intervals.length,medianFrameMs:+med.toFixed(2),p95FrameMs:+p95.toFixed(2),maxFrameMs:+intervals.at(-1).toFixed(2),gapsOver25ms:gap,estimatedMissedFrames:missed,liveRegionMutations:sample.liveMutations});
    }
    if(errors.length)throw Error(errors.join(';'));
    if(phase==='after')for(const run of runs)assert.ok(run.liveRegionMutations<=6,'live region changed too often');
    const assets=readdirSync(join(web,'dist','assets')).filter(n=>/\.(js|css)$/.test(n)).map(n=>{const b=readFileSync(join(web,'dist','assets',n));return {name:n,bytes:b.length,gzip:gzipSync(b).length}});
    const result={phase,browser:'installed Brave headless',viewport:'1200x780',reducedMotion:true,workload:{characters:long.length,deltaFrames:parts.length,spacingMs:12,runCount:3},assets,keyboardEmpty:order,keyboardCompleted:completedOrder,accessibility,copyContrast,runs,errors};
    writeFileSync(join(base,phase+'.json'),JSON.stringify(result,null,2));console.log(JSON.stringify(result));
  }finally{if(ws)ws.close();if(brave?.pid)brave.kill('SIGTERM');if(vite?.pid){try{process.kill(-vite.pid,'SIGTERM')}catch{}}fake.closeAllConnections();fake.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
