"""Bounded local chat API. No model or dependency imports until explicit startup."""

if __name__ == "__main__":
    raise SystemExit('Historical non-Gemma model command is retired. Use ./run.sh start for managed Gemma or ./run.sh candidate-train for the audited candidate trainer.')
import argparse
import hmac
import json
import os
import re
import threading
import uuid
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from output_format import InvalidResponseFormat, format_content, normalize_response_format
from privacy import PRIVACY_REFUSAL, findings, privacy_request
from prompt_guard import REFUSAL, reserved_markers, suspicious_request
from prompt_system import CONTROL, MAX_HISTORY_TURNS, validate_history, validate_text, tokenize_runtime, decode_generated

MAX_BODY_BYTES=16*1024
MAX_PROMPT_CHARS=4096
MAX_PROMPT_TOKENS=512
MAX_TOKENS=128
MODEL="candid-assistant"

MAX_RESPONSE_CHARS=8192
EMOJI=re.compile("[\U0001F300-\U0001FAFF\u2600-\u27BF]")

@dataclass(frozen=True)
class Generation:
    content: str
    finish_reason: str

def _validate_code_fences(content):
    opened = None
    for line in content.splitlines():
        match = re.match(r"^\s*(`{3,}|~{3,})(.*)$", line)
        if not match:
            continue
        marker, suffix = match.groups()
        if opened is None:
            opened = marker
        elif marker[0] == opened[0] and len(marker) >= len(opened) and not suffix.strip():
            opened = None
    if opened is not None:
        raise ValueError("Incomplete code fence")

def validate_generation(result, *, output="markdown"):
    if isinstance(result,str): result=Generation(result,"stop")
    if not isinstance(result,Generation) or result.finish_reason not in ("stop","length"):
        raise ValueError("Invalid generation metadata")
    content=result.content
    if not isinstance(content,str) or not content.strip() or len(content)>MAX_RESPONSE_CHARS:
        raise ValueError("Empty or oversized generation")
    if CONTROL.search(content) or reserved_markers(content) or EMOJI.search(content):
        raise ValueError("Invalid generation content")
    if any(label in {"secret", "ssn", "payment_card", "email"} for label in findings(content)):
        raise ValueError("Sensitive generation content")
    try: content.encode("utf-8")
    except UnicodeError as exc: raise ValueError("Invalid generation Unicode") from exc
    if output == "markdown":
        _validate_code_fences(content)
    return result

class BadInput(ValueError):
    pass

def unique_pairs(pairs):
    result={}
    for key,value in pairs:
        if key in result:
            raise BadInput("duplicate JSON key")
        result[key]=value
    return result

def reject_constant(_):
    raise BadInput("non-finite JSON constant")

def validate_payload(raw):
    try:
        body=json.loads(raw.decode("utf-8"),object_pairs_hook=unique_pairs,parse_constant=reject_constant)
    except (UnicodeError,ValueError,RecursionError) as exc:
        raise BadInput("invalid JSON") from exc
    if not isinstance(body,dict) or set(body)-{"model","messages","max_tokens","stream","use_search","response_format"}:
        raise BadInput("invalid fields")
    output = normalize_response_format(body.get("response_format", "markdown"))
    if "use_search" in body and type(body["use_search"]) is not bool:
        raise BadInput("invalid fields")
    if body.get("model",MODEL)!=MODEL or body.get("stream",False) is not False:
        raise BadInput("unsupported model or stream")
    messages=body.get("messages")
    if not isinstance(messages,list) or not 1<=len(messages)<=2*MAX_HISTORY_TURNS+1:
        raise BadInput("bounded conversation required")
    msg=messages[-1]
    if not isinstance(msg,dict) or set(msg)!={"role","content"} or msg["role"]!="user":
        raise BadInput("last message must be user")
    try:
        prompt=validate_text(msg["content"],MAX_PROMPT_CHARS)
        history=validate_history(messages[:-1])
    except ValueError as exc:
        raise BadInput("invalid conversation") from exc
    maximum=body.get("max_tokens",64)
    if type(maximum) is not int or not 1<=maximum<=MAX_TOKENS:
        raise BadInput("max_tokens must be 1-128")
    return prompt,maximum,history,body.get("use_search",False),output

class LocalServer(ThreadingHTTPServer):
    daemon_threads=True
    request_queue_size=16
    allow_reuse_address=True
    def __init__(self,address,key,generator,read_timeout=5,searcher=None):
        if not isinstance(key,str) or not key.strip() or any(c.isspace() for c in key):
            raise ValueError("ASSISTANT_API_KEY is required and must not contain whitespace")
        self.api_key=key.encode("utf-8")
        self.generator=generator
        self.searcher=searcher
        self.search_slot=threading.BoundedSemaphore(1)
        self.read_timeout=read_timeout
        self.model_slot=threading.BoundedSemaphore(1)
        self.connection_slots=threading.BoundedSemaphore(16)
        super().__init__(address,Handler)

    def process_request(self,request,address):
        if not self.connection_slots.acquire(blocking=False):
            try:
                request.settimeout(1)
                request.sendall(b"HTTP/1.0 503 Service Unavailable\r\nConnection: close\r\nContent-Length: 0\r\n\r\n")
            except OSError:
                pass
            self.shutdown_request(request)
            return
        try:
            super().process_request(request,address)
        except BaseException:
            self.connection_slots.release()
            raise

    def process_request_thread(self,request,address):
        try:
            super().process_request_thread(request,address)
        finally:
            self.connection_slots.release()

    def handle_error(self,request,address):
        # Do not log prompt contents, request headers, or model stack traces.
        pass

class Handler(BaseHTTPRequestHandler):
    server_version="LocalAssistant"
    sys_version=""
    protocol_version="HTTP/1.0"

    def setup(self):
        self.request.settimeout(self.server.read_timeout)
        super().setup()

    def log_message(self,*args):
        pass

    def reply(self,status,payload):
        body=json.dumps(payload,ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type","application/json; charset=utf-8")
        self.send_header("Content-Length",str(len(body)))
        self.send_header("Cache-Control","no-store")
        self.send_header("X-Content-Type-Options","nosniff")
        self.send_header("Connection","close")
        self.end_headers()
        try:
            self.wfile.write(body)
        except OSError:
            pass

    def do_GET(self):
        if self.path=="/healthz":
            self.reply(200,{"status":"ok"})
        else:
            self.reply(404,{"error":"not_found"})

    def do_POST(self):
        if self.path not in ("/v1/chat/completions","/v1/search"):
            self.reply(404,{"error":"not_found"})
            return
        auth=self.headers.get_all("Authorization") or []
        if len(auth)!=1 or not auth[0].startswith("Bearer ") or not hmac.compare_digest(auth[0][7:].encode("utf-8"),self.server.api_key):
            self.reply(401,{"error":"unauthorized"})
            return
        if self.headers.get("Transfer-Encoding") is not None:
            self.reply(400,{"error":"invalid_transfer_encoding"})
            return
        if len(self.headers.get_all("Content-Type") or [])!=1 or self.headers.get_content_type()!="application/json" or self.headers.get_content_charset() not in (None,"utf-8"):
            self.reply(415,{"error":"unsupported_content_type"})
            return
        lengths=self.headers.get_all("Content-Length") or []
        if len(lengths)!=1 or not re.fullmatch(r"[0-9]{1,10}",lengths[0]):
            self.reply(400,{"error":"invalid_content_length"})
            return
        size=int(lengths[0])
        if size>MAX_BODY_BYTES:
            self.reply(413,{"error":"payload_too_large"})
            return
        try:
            raw=self.rfile.read(size)
        except (TimeoutError,OSError):
            self.reply(408,{"error":"request_timeout"})
            return
        if len(raw)!=size:
            self.reply(400,{"error":"incomplete_body"})
            return
        if self.path=="/v1/search":
            self.handle_search(raw)
            return
        try:
            prompt,maximum,history,use_search,output=validate_payload(raw)
        except InvalidResponseFormat:
            self.reply(400,{"error":"invalid_response_format"})
            return
        except BadInput:
            self.reply(400,{"error":"invalid_request"})
            return
        if privacy_request(prompt) or any(privacy_request(m["content"]) for m in history if m["role"]=="user"):
            self.reply(200,{"id":"chatcmpl-"+uuid.uuid4().hex,"object":"chat.completion","model":MODEL,
                            "choices":[{"index":0,"message":{"role":"assistant","content":format_content(PRIVACY_REFUSAL,output)},"finish_reason":"stop"}]})
            return
        if suspicious_request(prompt) or any(suspicious_request(m["content"]) for m in history if m["role"]=="user"):
            self.reply(200,{"id":"chatcmpl-"+uuid.uuid4().hex,"object":"chat.completion","model":MODEL,
                            "choices":[{"index":0,"message":{"role":"assistant","content":format_content(REFUSAL,output)},"finish_reason":"stop"}]})
            return
        if use_search:
            if self.server.searcher is None:
                self.reply(503,{"error":"search_disabled"})
                return
            if not self.server.search_slot.acquire(blocking=False):
                self.reply(503,{"error":"search_busy"})
                return
            try:
                from retrieval import grounded_user_prompt
                retrieval=self.server.searcher(prompt)
                if not isinstance(retrieval,dict):
                    raise ValueError("invalid retrieval")
                prompt=validate_text(grounded_user_prompt(prompt,retrieval),MAX_PROMPT_CHARS)
            except Exception:
                self.reply(503,{"error":"search_unavailable"})
                return
            finally:
                self.server.search_slot.release()
        if not self.server.model_slot.acquire(blocking=False):
            self.reply(503,{"error":"model_busy"})
            return
        try:
            # Preserve the legacy two-argument generator contract for single-turn requests.
            generated = self.server.generator(prompt,maximum,history) if history else self.server.generator(prompt,maximum)
            result=validate_generation(generated,output=output)
            content=format_content(result.content,output)
            if not content.strip():
                raise ValueError("Empty formatted output")
            status,payload=200,{"id":"chatcmpl-"+uuid.uuid4().hex,"object":"chat.completion","model":MODEL,
                                "choices":[{"index":0,"message":{"role":"assistant","content":content},"finish_reason":result.finish_reason}]}
        except BadInput:
            status,payload=400,{"error":"invalid_request"}
        except Exception:
            status,payload=503,{"error":"model_unavailable"}
        finally:
            self.server.model_slot.release()
        self.reply(status,payload)


    def handle_search(self,raw):
        from web_search import DEFAULT_LANGUAGE,validate_language
        from search_providers import checked_query
        if self.server.searcher is None:
            self.reply(503,{"error":"search_disabled"})
            return
        try:
            body=json.loads(raw.decode("utf-8"),object_pairs_hook=unique_pairs,parse_constant=reject_constant)
            if not isinstance(body,dict) or "query" not in body or set(body)-{"query","language","provider"}:
                raise BadInput("invalid search fields")
            query=checked_query(body["query"])
            language=validate_language(body.get("language",DEFAULT_LANGUAGE))
            provider=body.get("provider")
            configured = (os.environ.get("WEB_SEARCH_PROVIDER") or "wikipedia").strip().lower()
            if "provider" in body and (provider not in ("wikipedia","web","searxng","fake")
                    or (provider in ("searxng","fake") and provider != configured)
                    or (configured == "fake" and provider != configured)):
                raise BadInput("invalid search fields")
        except (ValueError,UnicodeError,RecursionError):
            self.reply(400,{"error":"invalid_search_query"})
            return
        if not self.server.search_slot.acquire(blocking=False):
            self.reply(503,{"error":"search_busy"})
            return
        try:
            if provider=="web":
                from search_providers import legacy_web
                payload=legacy_web(query,language)
            elif provider=="wikipedia":
                from search_providers import retrieve
                payload=retrieve(query,language=language,provider="wikipedia")
            else:
                payload=self.server.searcher(query) if language==DEFAULT_LANGUAGE else self.server.searcher(query,language=language)
            status=200
        except Exception:
            status,payload=503,{"error":"search_unavailable"}
        finally:
            self.server.search_slot.release()
        self.reply(status,payload)


def real_generator():
    import torch
    from peft import PeftModel
    from model import ADAPTER, load
    from evaluate import check_adapter
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    check_adapter()
    tok,base=load()
    model=PeftModel.from_pretrained(base,str(ADAPTER),is_trainable=False,local_files_only=True)
    model.eval()
    @torch.inference_mode()
    def infer(prompt,maximum,history=()):
        try:
            inputs=tokenize_runtime(tok,prompt,history,budget=MAX_PROMPT_TOKENS).inputs
        except ValueError as exc:
            raise BadInput("prompt token limit") from exc
        output=model.generate(**inputs,do_sample=False,max_new_tokens=maximum,max_time=30.0,
                              pad_token_id=tok.pad_token_id,use_cache=True)
        generated=output[0,inputs.input_ids.shape[1]:]
        text,reason=decode_generated(tok,generated,model.generation_config.eos_token_id)
        return Generation(text,reason)
    return infer

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--host",choices=("127.0.0.1","0.0.0.0"),default="127.0.0.1")
    p.add_argument("--port",type=int,default=8089)
    args=p.parse_args()
    key=os.environ.get("ASSISTANT_API_KEY","")
    if not key.strip() or any(c.isspace() for c in key):
        p.error("ASSISTANT_API_KEY must be set")
    if args.host=="0.0.0.0" and os.environ.get("ASSISTANT_DOCKER_LOCAL_ONLY")!="1":
        p.error("Non-loopback binding is reserved for the documented Docker loopback mapping")
    if not 1<=args.port<=65535:
        p.error("invalid port")
    generator=real_generator()
    searcher=None
    if os.environ.get("ASSISTANT_WEB_SEARCH")=="1":
        from search_providers import retrieve
        searcher=retrieve
    with LocalServer((args.host,args.port),key,generator,searcher=searcher) as server:
        print(f"Local assistant listening on port {args.port}",flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass

if __name__=="__main__":
    main()
