# Local stream overload and recovery drill

## Change and motivation

I tested combined main `c1af69a8d68aa9969feea3cf78fc6f1514a6b504` after the preference, retrieval and HTTP admission changes. The aim was to exercise actual streaming HTTP behavior, not model quality. I used the repository's real `build_runtime(backend="fake")` with an instrumented `FakeModel`, temporary loopback listeners, synthetic unique prompts, 16 output tokens, and retrieval disabled. The fake model makes no network calls. I added no runtime changes and did not start Ollama, use a GPU, alter a gate or modify the original checkout.

## Workload and method

Each phase used a fresh server and fresh fake runtime. The concurrent workload consisted of 100 POST requests, 10 concurrent client threads in 10 successive barrier-synchronized waves; each wave also sent one health request. Both fake model routes slept for 80 milliseconds per generation to exercise overlap. A thread-safe in-process tracker counted calls and peak simultaneous generation entries; handler threads were sampled every five milliseconds. Each request used a two-second socket timeout. I counted all SSE terminal outcomes, including retryable refusals, and reported wall-clock transport completion latency separately for successful responses. Medians use `statistics.median`; p95 is the nearest-rank 95th percentile. These are one-run local synthetic observations, not performance distributions for the deployed model.

The rate phase sent 40 distinct sequential POSTs with zero artificial provider delay against the unmodified default rate settings, waiting for handler release after each completed request; then it waited 0.65 seconds and retried a new request. The socket phase opened 16 connections with incomplete request lines, followed by four additional connections; it observed active workers at saturation and after 5.5 seconds, then closed only its own sockets and verified health and a fresh chat. All phases finished and shut down their temporary listeners.

For a reversible comparison I created a detached worktree at `c1af69a`, ran `git revert --no-commit c1af69a`, and verified `git diff --cached --exit-code e1beceb` and `git diff --exit-code` both exited 0. The isolated reverted tree exactly matched the pre-admission parent (`e1beceb`), retaining the earlier retrieval and preference changes. I ran the same driver there. No revert was committed, pushed, applied to main, or applied to a live service. The candidate branch itself remained clean during the experiment. Reverting in production would restore the demonstrated local exposure and is not a recommendation.

## Metrics and verification

| 100-request concurrent drill | Hardened combined main | Isolated rollback comparator |
| --- | ---: | ---: |
| Completed | 10 | 100 |
| Retryable `model_busy` | 90 | 0 |
| Other request outcomes | 0 | 0 |
| Actual fake-model calls | 10 | 100 |
| Peak simultaneous generation entries | 1 | 10 |
| Provider active after requests | 0 | 0 |
| Peak sampled HTTP handlers | 6 | 11 |
| HTTP handlers after requests | 0 | 0 |
| Health success during waves | 10/10 | 10/10 |
| All outcomes transport p50 / p95 (ms) | 12.917 / 97.830 | 113.377 / 182.729 |
| Completed-only transport p50 / p95 (ms) | 98.173 / 109.698 | 113.377 / 182.729 |
| Health transport p50 / p95 (ms) | 8.765 / 22.188 | 3.976 / 96.256 |
| Actual external network provider calls | 0 | 0 |

The higher refusal count is intentional fail-fast admission. The all-outcomes latency includes quick refusals and must not be interpreted as faster inference or equal throughput. Completed-only sample sizes differ (10 versus 100); no statistical or production latency claim follows.

| Rate/recovery phase | Hardened combined main | Isolated rollback comparator |
| --- | ---: | ---: |
| Sequential requests | 40 | 40 |
| Completed | 32 | 40 |
| Retryable `rate_limited` | 8 | 0 |
| Workload duration (seconds) | 0.151 | 0.175 |
| All-outcomes transport p50 / p95 (ms) | 2.944 / 3.421 | 2.973 / 3.997 |
| Completed-only transport p50 / p95 (ms) | 3.018 / 3.424 | 2.973 / 3.997 |
| Fake-model calls including cooldown retry | 33 | 41 |
| Fresh request after 0.65-second cooldown | Completed | Completed |
| Health after cooldown | 200 | 200 |
| Handlers after phase | 0 | 0 |

| Idle connection pressure | Hardened combined main | Isolated rollback comparator |
| --- | ---: | ---: |
| Accepted workers for 16 incomplete headers | 16 | 16 |
| Immediate HTTP 503 excess responses | 4/4 | 0/4 |
| Excess sockets without response after 0.25-second receive timeout | 0 | 4 |
| Workers after excess pressure | 16 | 20 |
| Workers after 5.5 seconds | 0 | 20 |
| Workers after closing drill sockets | 0 | 0 |
| Health after recovery | 200 | 200 |
| Fresh chat after recovery | Completed | Completed |
| Fake-model calls during socket phase | 1 | 1 |

Both driver invocations exited 0. The expected local admission cap, rate refusal/refill, header expiry and operational recovery were observed without an unclassified response. The rollback restored the vulnerable prior behavior in isolation; this is a negative control and mechanical rollback check, not a deployed rollback exercise.

## Residual risk and uncertainty

No real-model inference or GPU, public network load, cross-worker quota, provider cancellation, monitored deployment, production rollback or user review was tested. The concurrent workload intentionally uses fail-fast refusal instead of queueing; 90/100 requests were not completed and no automatic retry is implied. Sampled handler peak during the waves can miss very short-lived handlers; the separate idle-socket test provides the exact observed plateau. The results cannot satisfy the real-model CPU latency or deployment/load-and-rollback release gates. Production status remains NO-GO. The full release gate is unchanged. Focused admission regression tests ran 6/6 (exit 0); protected-path diff and diff check exited 0. The release gate returned exit 1 with the same seven blockers.

## Rollback path

This evidence-only change can be reverted without runtime effect. The preceding admission code can be mechanically reverted as demonstrated in a disposable detached checkout; retain prior security controls and do not roll back to the exposed behavior in production. No migrations or adapter changes.

## Decision and acceptance criteria

The limited synthetic local stress and recovery evidence supports the scoped admission protection. It makes no release, quality, or SLA claim. Accept only after the exact-head independent review and hosted checks. Keep all release gates unchanged.

## Reproduction and raw aggregate evidence

Save the driver below as a temporary file, run it with Python 3 from each isolated worktree, and keep the same workload and timing. The actual commands used `python3 -B <driver.py> candidate` and `python3 -B <driver.py> isolated_rollback`. The driver emits only aggregate JSON and keeps synthetic prompts in process. SHA-256 of the exact driver: `fcb3381719804ec84bc9b6d23db8104c4df846a473a849f171eae442acede757`. Raw aggregate file digests (including trailing newline) are `d015ab469d6732c3c3b65b99e11a9e2d30b2647e23d5dbeac0181939b9d1ead2` (candidate) and `76a494ddeb0abd49d96c93df4dac19a54e76ec7e679a3ef9c1d05b8d38dee579` (rollback).

```jsonl
{"concurrency": {"all_transport": {"p50_ms": 12.917, "p95_ms": 97.83}, "completed_transport": {"p50_ms": 98.173, "p95_ms": 109.698}, "count": 100, "handlers_after": 0, "health_outcomes": {"200": 10}, "health_transport": {"p50_ms": 8.765, "p95_ms": 22.188}, "network_calls": 0, "outcomes": {"completed": 10, "model_busy": 90}, "peak_handlers_sampled": 6, "peak_provider_active": 1, "provider_active_after": 0, "provider_calls": 10}, "mode": "candidate", "rate": {"all_transport": {"p50_ms": 2.944, "p95_ms": 3.421}, "completed_transport": {"p50_ms": 3.018, "p95_ms": 3.424}, "count": 40, "elapsed_seconds": 0.151, "handlers_after": 0, "health_after": 200, "network_calls": 0, "outcomes": {"completed": 32, "rate_limited": 8}, "provider_calls_with_recovery": 33, "recovery_outcome": "completed"}, "socket": {"chat_after": "completed", "excess": {"http_503": 4}, "first_16_workers": 16, "handlers_after_close": 0, "health_after": 200, "peak_after_excess": 16, "provider_calls": 1, "workers_after_5_5_seconds": 0}}
{"concurrency": {"all_transport": {"p50_ms": 113.377, "p95_ms": 182.729}, "completed_transport": {"p50_ms": 113.377, "p95_ms": 182.729}, "count": 100, "handlers_after": 0, "health_outcomes": {"200": 10}, "health_transport": {"p50_ms": 3.976, "p95_ms": 96.256}, "network_calls": 0, "outcomes": {"completed": 100}, "peak_handlers_sampled": 11, "peak_provider_active": 10, "provider_active_after": 0, "provider_calls": 100}, "mode": "isolated_rollback", "rate": {"all_transport": {"p50_ms": 2.973, "p95_ms": 3.997}, "completed_transport": {"p50_ms": 2.973, "p95_ms": 3.997}, "count": 40, "elapsed_seconds": 0.175, "handlers_after": 0, "health_after": 200, "network_calls": 0, "outcomes": {"completed": 40}, "provider_calls_with_recovery": 41, "recovery_outcome": "completed"}, "socket": {"chat_after": "completed", "excess": {"no_immediate_response": 4}, "first_16_workers": 16, "handlers_after_close": 0, "health_after": 200, "peak_after_excess": 20, "provider_calls": 1, "workers_after_5_5_seconds": 20}}
```

```python
import collections, concurrent.futures, contextlib, http.client, importlib.util, json, math, os, pathlib, socket, statistics, sys, threading, time
root = pathlib.Path.cwd()
spec = importlib.util.spec_from_file_location('drill_runtime_server', root / 'api/server.py')
server = importlib.util.module_from_spec(spec)
spec.loader.exec_module(server)
from orchestrator.fake_model import FakeModel
os.environ['WEB_SEARCH_PROVIDER'] = ''
os.environ['ASSISTANT_WEB_SEARCH'] = '0'
os.environ.pop('KEYE_VISION_ENABLED', None)

class Tracker:
    def __init__(self):
        self.lock = threading.Lock(); self.active = self.peak = self.calls = 0

class TrackedModel(FakeModel):
    def __init__(self, name, tracker, delay):
        super().__init__(name, delay_seconds=delay); self.tracker = tracker
    def generate(self, *args, **kwargs):
        with self.tracker.lock:
            self.tracker.calls += 1; self.tracker.active += 1
            self.tracker.peak = max(self.tracker.peak, self.tracker.active)
        try: return super().generate(*args, **kwargs)
        finally:
            with self.tracker.lock: self.tracker.active -= 1

def handler_count():
    return sum('process_request_thread' in t.name for t in threading.enumerate())

def wait_until(p, budget=1.5):
    end = time.monotonic() + budget
    while not p() and time.monotonic() < end: time.sleep(.005)
    return p()

@contextlib.contextmanager
def listener(delay):
    tracker = Tracker(); primary = TrackedModel('primary', tracker, delay); small = TrackedModel('small', tracker, delay)
    runtime = server.build_runtime(backend='fake', primary_model=primary, small_model=small, retries=0, timeout_seconds=2.0)
    s = server.make_server(host='127.0.0.1', port=0, runtime=runtime)
    t = threading.Thread(target=s.serve_forever, daemon=True); t.start()
    try: yield s, tracker, [primary, small]
    finally: s.shutdown(); s.server_close(); t.join(2)

def post(s, index, barrier=None):
    if barrier: barrier.wait(2)
    start = time.perf_counter(); conn = http.client.HTTPConnection('127.0.0.1', s.server_port, timeout=2)
    try:
        payload = json.dumps({'messages':[{'role':'user','content': f'Explain synthetic example number {index} in one sentence.'}], 'retrieval':False, 'max_output_tokens':16})
        conn.request('POST', '/v1/chat/stream', body=payload, headers={'Content-Type':'application/json','Connection':'close'})
        reply = conn.getresponse(); text = reply.read().decode('utf8')
        if reply.status != 200: result = f'http_{reply.status}'
        else:
            frames = []
            for block in text.strip().split('\n\n'):
                if block:
                    lines = block.splitlines(); frames.append((lines[0][7:], json.loads(lines[1][6:])))
            if frames and frames[-1][0]=='message.completed': result = 'completed'
            elif frames and frames[-1][0]=='error': result = frames[-1][1].get('code','unknown_error') + ('_not_retryable' if not frames[-1][1].get('retryable') else '')
            else: result='unexpected_sse'
    except (OSError,ValueError,http.client.HTTPException) as exc: result = 'transport_' + type(exc).__name__
    finally: conn.close()
    return result, (time.perf_counter()-start)*1000

def health(s):
    start=time.perf_counter(); conn=http.client.HTTPConnection('127.0.0.1', s.server_port, timeout=2)
    try:
        conn.request('GET','/healthz',headers={'Connection':'close'}); r=conn.getresponse(); r.read(); status=r.status
    except (OSError,http.client.HTTPException) as exc: status=type(exc).__name__
    finally: conn.close()
    return status,(time.perf_counter()-start)*1000

def percentiles(values):
    if not values: return None
    a=sorted(values); return {'p50_ms':round(statistics.median(a),3),'p95_ms':round(a[math.ceil(.95*len(a))-1],3)}

def summary(rows):
    return {'count':len(rows),'outcomes':dict(collections.Counter(x[0] for x in rows)), 'all_transport':percentiles([x[1] for x in rows]),'completed_transport':percentiles([x[1] for x in rows if x[0]=='completed'])}

def concurrent_run():
    with listener(.08) as (s, tr, ms):
        rows=[]; hs=[]; plateau=[]; end=threading.Event()
        def sample():
            while not end.wait(.005): plateau.append(handler_count())
        sample_thread=threading.Thread(target=sample,daemon=True); sample_thread.start()
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=10) as pool:
                for wave in range(10):
                    barrier=threading.Barrier(10)
                    tasks=[pool.submit(post,s,wave*10+i,barrier) for i in range(10)]
                    hs.append(health(s)); rows.extend(x.result(timeout=4) for x in tasks)
                    wait_until(lambda:handler_count()==0)
            wait_until(lambda:handler_count()==0)
        finally: end.set(); sample_thread.join(1)
        return {**summary(rows),'provider_calls':tr.calls,'peak_provider_active':tr.peak,'provider_active_after':tr.active,'peak_handlers_sampled':max(plateau,default=0),'handlers_after':handler_count(),'health_outcomes':dict(collections.Counter(h[0] for h in hs)), 'health_transport':percentiles([h[1] for h in hs]),'network_calls':sum(m.network_calls for m in ms)}

def rate_run():
    with listener(0) as (s,tr,ms):
        rows=[]; start=time.perf_counter()
        for i in range(40):
            rows.append(post(s,200+i)); wait_until(lambda:handler_count()==0)
        elapsed=time.perf_counter()-start
        time.sleep(.65); recovered=post(s,999); wait_until(lambda:handler_count()==0)
        return {**summary(rows),'elapsed_seconds':round(elapsed,3),'provider_calls_with_recovery':tr.calls,'recovery_outcome':recovered[0],'health_after':health(s)[0],'handlers_after':handler_count(),'network_calls':sum(m.network_calls for m in ms)}

def socket_run():
    with listener(0) as (s,tr,ms):
        sockets=[]; result={}; start=time.monotonic()
        try:
            for _ in range(16):
                c=socket.create_connection(('127.0.0.1',s.server_port),timeout=2);c.sendall(b'G');sockets.append(c)
            assert wait_until(lambda:handler_count()>=16)
            result['first_16_workers']=handler_count(); excess=[]
            for _ in range(4):
                c=socket.create_connection(('127.0.0.1',s.server_port),timeout=2);sockets.append(c)
                c.settimeout(.25)
                try:
                    data=c.recv(1024); excess.append('http_503' if b'503' in data else 'other_frame')
                except TimeoutError: excess.append('no_immediate_response')
            result['excess']=dict(collections.Counter(excess)); result['peak_after_excess']=handler_count()
            time.sleep(max(0,5.5-(time.monotonic()-start)))
            result['workers_after_5_5_seconds']=handler_count()
        finally:
            for c in sockets:c.close()
            wait_until(lambda:handler_count()==0)
        result['handlers_after_close']=handler_count(); result['health_after']=health(s)[0];result['chat_after']=post(s,1500)[0];result['provider_calls']=tr.calls
        return result

mode=sys.argv[1]; result={'mode':mode,'concurrency':concurrent_run(),'rate':rate_run(),'socket':socket_run()}
print(json.dumps(result,sort_keys=True))
```
