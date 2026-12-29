"""Loopback-only synthetic fast-search response-budget probe; no real model or provider."""
import argparse
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import statistics
import sys
import threading
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "src", ROOT / "packages"):
    sys.path.insert(0, str(path))
from search_budget import SEARCH_SECONDS, MAX_WORKERS, budget_deadline, race_search, valid_payload
from tools.planner import plan_query

FIXTURES = [
    ("Explain a Python list", "local"), ("Write a Python factorial", "local"),
    ("Hi", "local"), ("Search a sorted array using binary search", "local"),
    ("What is the latest copper price?", "fast"), ("Who is the CEO of Synthetic Company?", "fast"),
    ("What is today's weather in Synthetic City?", "fast"), ("What is the latest public release?", "race"),
    ("What is the current weather in Synthetic City?", "race"), ("What is the latest public report?", "race"),
    ("Who is the prime minister of Synthetic Land?", "deadline"), ("What is today's gold price?", "deadline"),
    ("What is the latest election result?", "deadline"), ("What is the latest public event?", "empty"),
    ("What is today's public forecast?", "empty"),
]


def payload(kind):
    if kind == "empty": return {"status":"no_results","results":[]}
    return {"status":"ok","results":[{"title":"Synthetic source", "excerpt":"Synthetic public fixture, not real evidence.",
        "url":"http://127.0.0.1/private" if kind=="invalid" else "https://example.org/synthetic-fixture",
        "retrieved_at":"2025-01-01T00:00:00Z"}]}


class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args): pass
    def do_GET(self):
        kind=self.path.lstrip("/")
        time.sleep({"fast":.025,"valid":.14,"invalid":.01,"deadline":1.65,"empty":.025}[kind])
        raw=json.dumps(payload(kind)).encode()
        try:
            self.send_response(200); self.send_header("Content-Type","application/json"); self.send_header("Content-Length",str(len(raw))); self.end_headers(); self.wfile.write(raw)
        except (BrokenPipeError,ConnectionResetError): pass


def summarize(rows):
    if not rows: return {"count":0,"p50_ms":None,"p95_ms":None}
    values=sorted(row["latency_ms"] for row in rows)
    return {"count":len(values),"p50_ms":round(statistics.median(values),3),"p95_ms":round(values[math.ceil(.95*len(values))-1],3)}


def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument("--output",type=Path,required=True); args=parser.parse_args()
    server=ThreadingHTTPServer(("127.0.0.1",0),Handler); server.daemon_threads=True
    thread=threading.Thread(target=server.serve_forever,daemon=True); thread.start()
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    def fetch(kind):
        with opener.open(f"http://127.0.0.1:{server.server_port}/{kind}",timeout=max(.001,min(8.,budget_deadline(float("inf"))-time.monotonic()))) as response:
            return json.loads(response.read(8192))
    rows=[]
    try:
        for index,(query,kind) in enumerate(FIXTURES):
            baseline_start=time.monotonic(); baseline_plan=plan_query(query)
            baseline_status="local"
            if baseline_plan["search"]:
                baseline=fetch("invalid" if kind=="race" else kind)
                baseline_status="ok" if valid_payload(baseline) else "search_unavailable"
            baseline_ms=round((time.monotonic()-baseline_start)*1000,3)
            start=time.monotonic(); plan=plan_query(query)
            if plan["search"]:
                jobs=[lambda kind=kind:fetch(kind)] if kind!="race" else [lambda:fetch("invalid"),lambda:fetch("valid")]
                value=race_search(jobs); status=value["status"]; reason=value.get("search_reason")
            else: status,reason="local",None
            rows.append({"fixture_id":f"synthetic-{index+1:02d}","scenario":kind,"triggered":plan["search"],"status":status,"reason":reason,"latency_ms":round((time.monotonic()-start)*1000,3),"baseline_latency_ms":baseline_ms,"baseline_status":baseline_status,"comparison":"different provider count" if kind=="race" else "paired same provider delay; timeout may change availability"})
        triggered=[r for r in rows if r["triggered"]]
        success=[r for r in triggered if r["status"]=="ok"]
        value={"kind":"loopback_synthetic_fixture_not_live_provider_or_model_benchmark","captured_at":datetime.now(timezone.utc).isoformat(),"baseline":"3f921263f7474b6f5679d4031cb3145fa9a97194","foreground_budget_ms":SEARCH_SECONDS*1000,"max_workers":MAX_WORKERS,"fixture_count":len(rows),"search_triggered":len(triggered),"search_trigger_fraction":len(triggered)/len(rows),"triggered_latency":summarize(triggered),"baseline_triggered_latency":summarize([dict(r,latency_ms=r["baseline_latency_ms"]) for r in triggered]),"paired_single_provider_fast_latency":summarize([r for r in triggered if r["scenario"]!="race"]),"paired_single_provider_baseline_latency":summarize([dict(r,latency_ms=r["baseline_latency_ms"]) for r in triggered if r["scenario"]!="race"]),"successful_search_latency":summarize(success),"timeout_count":sum(r["reason"]=="deadline" for r in triggered),"live_provider_latency":"unverified; loopback-only scope","rows":rows}
        args.output.write_text(json.dumps(value,indent=2)+"\n",encoding="utf-8")
        print(json.dumps(value,indent=2))
    finally:
        server.shutdown(); server.server_close(); thread.join(1)


if __name__=="__main__": main()
