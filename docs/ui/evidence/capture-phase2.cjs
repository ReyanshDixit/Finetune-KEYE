const {createServer}=require('node:http');
const {spawn}=require('node:child_process');
const {readFileSync,writeFileSync,existsSync}=require('node:fs');
const {join}=require('node:path');
const base=process.argv[2], web=join(base,'repo','apps','web'), profile=join(base,'visual-browser-profile');
const fixture=readFileSync(join(web,'e2e','fixtures','chat-success.sse'),'utf8').trim().split(/\r?\n\r?\n/);
const wait=ms=>new Promise(r=>setTimeout(r,ms));
let vite,brave,ws;
const fake=createServer((req,res)=>{
  if(req.method!=='POST'||req.url!=='/v1/chat/stream'){res.writeHead(404).end();return;}
  req.resume();req.on('end',async()=>{res.writeHead(200,{'Content-Type':'text/event-stream; charset=utf-8','Cache-Control':'no-store'});for(const frame of fixture){if(res.destroyed)return;res.write(frame+'\n\n');await wait(180)}res.end()});
});
async function until(fn,ms=10000){const end=Date.now()+ms;let last;while(Date.now()<end){try{last=await fn();if(last)return last}catch{}await wait(120)}throw Error('Timed out waiting for expected application state')}
(async()=>{
  try {
    await new Promise((resolve,reject)=>{fake.once('error',reject);fake.listen(8091,'127.0.0.1',resolve)});
    vite=spawn('npm',['run','dev','--','--port','4174','--strictPort'],{cwd:web,stdio:'inherit',env:{...process.env,npm_config_cache:join(base,'npm-cache')},detached:true});
    await until(async()=>{const r=await fetch('http://127.0.0.1:4174/');return r.ok});
    brave=spawn('/Applications/Brave Browser.app/Contents/MacOS/Brave Browser',['--headless=new','--remote-debugging-port=0','--user-data-dir='+profile,'--no-first-run','--disable-default-apps','--disable-background-networking','--window-size=1200,780','about:blank'],{stdio:['ignore','ignore','ignore']});
    const portFile=join(profile,'DevToolsActivePort');
    const lines=await until(()=>existsSync(portFile)&&readFileSync(portFile,'utf8').trim().split('\n'));
    ws=new WebSocket('ws://127.0.0.1:'+lines[0]+lines[1]);
    await new Promise((resolve,reject)=>{ws.addEventListener('open',resolve,{once:true});ws.addEventListener('error',reject,{once:true})});
    let sequence=0, session, pending=new Map(), errors=[];
    ws.addEventListener('message',ev=>{const m=JSON.parse(ev.data);if(m.id&&pending.has(m.id)){const p=pending.get(m.id);pending.delete(m.id);m.error?p.reject(Error(m.error.message)):p.resolve(m.result)}else if(m.method==='Runtime.exceptionThrown')errors.push(m.params?.exceptionDetails?.text??'runtime exception')});
    const send=(method,params={},at=session)=>new Promise((resolve,reject)=>{const id=++sequence;pending.set(id,{resolve,reject});ws.send(JSON.stringify({id,method,params,...(at?{sessionId:at}:{})}));setTimeout(()=>{if(pending.has(id)){pending.delete(id);reject(Error('Protocol timeout: '+method))}},10000).unref()});
    const target=await send('Target.createTarget',{url:'about:blank'},null);session=(await send('Target.attachToTarget',{targetId:target.targetId,flatten:true},null)).sessionId;
    await send('Runtime.enable');await send('Page.enable');await send('Emulation.setDeviceMetricsOverride',{width:1200,height:780,deviceScaleFactor:1,mobile:false});await send('Emulation.setEmulatedMedia',{features:[{name:'prefers-reduced-motion',value:'reduce'}]});await send('Page.navigate',{url:'http://127.0.0.1:4174/'});
    const evaluate=async expression=>(await send('Runtime.evaluate',{expression,returnByValue:true})).result.value;
    await until(()=>evaluate("Boolean(document.getElementById('composer'))"));
    await evaluate("document.getElementById('composer').focus()");
    await send('Input.insertText',{text:'Show a Python example.'});
    await send('Input.dispatchKeyEvent',{type:'keyDown',key:'Enter',code:'Enter',windowsVirtualKeyCode:13});await send('Input.dispatchKeyEvent',{type:'keyUp',key:'Enter',code:'Enter',windowsVirtualKeyCode:13});
    await until(()=>evaluate("document.body.innerText.includes('12 input · 8 output') && document.body.innerText.includes('Complete') && Boolean(document.querySelector('button[aria-label=\"Copy code\"]'))"));
    if(errors.length)throw Error('Runtime errors: '+errors.join(','));
    const png=await send('Page.captureScreenshot',{format:'png',captureBeyondViewport:false,fromSurface:true});
    const path=join(base,'phase2-runtime.png');writeFileSync(path,Buffer.from(png.data,'base64'));
    console.log('actual browser fake-server response, usage, code control, no page errors');console.log('screenshot_path='+path);
  }finally{if(ws)ws.close();if(brave?.pid)brave.kill('SIGTERM');if(vite?.pid){try{process.kill(-vite.pid,'SIGTERM')}catch{}}fake.closeAllConnections();fake.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
