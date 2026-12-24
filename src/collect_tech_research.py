"""Bounded, license-aware official-source research collection; no training or tool execution."""
from __future__ import annotations

import argparse
import base64
from collections import Counter
from datetime import datetime, timezone, timedelta
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import time
from urllib.parse import urlparse, urljoin
from urllib.robotparser import RobotFileParser

USER_AGENT = "ReyTechResearch/1.0 (bounded public research corpus)"
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "data/raw/tech_research"
HOSTS = {"export.arxiv.org", "oaipmh.arxiv.org", "arxiv.org", "api.semanticscholar.org",
         "api.github.com", "raw.githubusercontent.com", "api.openalex.org", "huggingface.co",
         "pytorch.org", "openai.com", "www.anthropic.com"}
ARXIV_HOSTS = {"export.arxiv.org","oaipmh.arxiv.org","arxiv.org"}
ARXIV_TERMS = "https://info.arxiv.org/help/api/tou.html"
ARXIV_LICENSES = "https://info.arxiv.org/help/license/index.html"
PERMISSIVE = {"MIT","Apache-2.0","BSD-2-Clause","BSD-3-Clause","CC-BY-4.0","CC0-1.0"}
PAPER_LICENSES = {
    "https://creativecommons.org/licenses/by/4.0/": "CC-BY-4.0",
    "https://creativecommons.org/publicdomain/zero/1.0/": "CC0-1.0",
}
TARGETS = [
    ("huggingface/transformers", "main", [
        "README.md", "docs/source/en/llm_tutorial.md", "docs/source/en/trainer.md", "docs/source/en/training.md",
        "docs/source/en/chat_templating.md", "docs/source/en/kv_cache.md",
        "docs/source/en/quantization/bitsandbytes.md", "docs/source/en/attention_interface.md",
        "docs/source/en/model_doc/qwen3.md", "docs/source/en/generation_strategies.md",
        "docs/source/en/peft.md"]),
    ("huggingface/peft","main",["README.md","docs/source/developer_guides/lora.md",
        "docs/source/developer_guides/quantization.md","docs/source/conceptual_guides/lora.md",
        "docs/source/package_reference/lora.md","docs/source/developer_guides/checkpoint.md"]),
    ("huggingface/trl","main",["README.md","docs/source/sft_trainer.md","docs/source/dpo_trainer.md",
        "docs/source/grpo_trainer.md","docs/source/dataset_formats.md"]),
    ("pytorch/tutorials","main",["README.md","beginner_source/ddp_series_theory.rst","intermediate_source/FSDP_tutorial.rst","intermediate_source/TP_tutorial.rst"]),
    ("pytorch/pytorch","main",["README.md","docs/source/notes/amp_examples.rst",
        "docs/source/notes/ddp.rst","docs/source/notes/autograd.rst","docs/source/amp.rst",
        "docs/source/checkpoint.rst"]),
    ("vllm-project/vllm","main",["README.md","docs/design/arch_overview.md","docs/design/paged_attention.md",
        "docs/design/prefix_caching.md","docs/design/automatic_prefix_caching.md"]),
    ("ggml-org/llama.cpp","master",["README.md","docs/build.md","docs/backend/README.md",
        "tools/server/README.md","tools/quantize/README.md"]),
    ("sgl-project/sglang","main",["README.md","docs/advanced_features/structured_outputs.md",
        "docs/advanced_features/attention_backend.md"]),
    ("openai/openai-cookbook","main",["README.md","articles/techniques_to_improve_reliability.md",
        "articles/how_to_work_with_large_language_models.md","articles/how_to_format_inputs_to_ChatGPT_models.md"]),
    ("anthropics/claude-cookbooks","main",["README.md","tool_use/README.md","retrieval_augmented_generation/README.md"]),
    ("huggingface/blog","main",["peft.md","qlora.md","finetune-llms.md"]),
]
TOPIC = re.compile(r"(?i)\b(?:large language model|language models?|LLMs?|transformer|attention|"
                   r"fine[- ]?tun\w*|instruction tun\w*|reinforcement learning|model compression|"
                   r"quantiz\w*|distillation|retrieval[- ]augmented|inference|reasoning|deep learning|"
                   r"parameter[- ]efficient|alignment|LoRA|tokeniz\w*|machine learning)\b")
HIGH_RISK = re.compile(r"(?i)\b(?:malware|exploit payload|attack drone|weapon guidance|"
                       r"bioweapon|credential theft|leaked credentials|mass attack|jailbreak recipe)\b")


def stamp():
    return datetime.now(timezone.utc).isoformat()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2)+"\n").encode()


def safe_relative(path):
    p=PurePosixPath(path)
    if not p.parts or p.is_absolute() or any(x in ("..",".","") for x in p.parts):
        raise ValueError("Unsafe output path")
    return p


def normalized_license(uri):
    if not isinstance(uri,str):
        return None
    normalized=uri.strip().replace("http://","https://",1).rstrip("/")+"/"
    return PAPER_LICENSES.get(normalized)


class Blocked(RuntimeError):
    pass


class Client:
    """One public request at a time; robots checked for every origin; never bypass blocks."""
    def __init__(self):
        import requests
        self.session=requests.Session()
        # Explicit no-op auth prevents accidental ~/.netrc credentials.
        self.session.auth=lambda request:request
        self.session.headers.update({"User-Agent":USER_AGENT,"Accept":"*/*"})
        self.robots={}
        self.last={}
        self.stopped_hosts=set()
        self.events=[]

    def log(self,url,status,detail,**extra):
        self.events.append({"url":url,"status":status,"detail":detail,"at":stamp(),**extra})
        print(json.dumps(self.events[-1],ensure_ascii=False),file=__import__("sys").stderr,flush=True)

    def _request(self,url,limit):
        host=urlparse(url).hostname
        response=self.session.get(url,stream=True,timeout=(12,35),allow_redirects=False)
        try:
            code=response.status_code
            if code in (301,302,303,307,308):
                return code,b"",response.headers
            if code==404:
                return code,b"",response.headers
            if code in (401,403,429,503):
                self.stopped_hosts.add(host)
                if host in ARXIV_HOSTS:
                    self.stopped_hosts.update(ARXIV_HOSTS)
                self.log(url,"blocked",f"HTTP {code}",retry_after=response.headers.get("Retry-After"))
                raise Blocked(f"HTTP {code}")
            if code!=200:
                self.log(url,"blocked",f"HTTP {code}")
                raise Blocked(f"HTTP {code}")
            length=response.headers.get("Content-Length")
            if length and length.isdigit() and int(length)>limit:
                raise Blocked("Content-Length exceeds bounded request")
            data=bytearray()
            for part in response.iter_content(65536):
                data.extend(part)
                if len(data)>limit:
                    raise Blocked("Response exceeds bounded request")
            return code,bytes(data),response.headers
        finally:
            response.close()

    @staticmethod
    def host(url):
        p=urlparse(url)
        if p.scheme!="https" or p.hostname not in HOSTS or p.username or p.password or p.port not in (None,443):
            raise Blocked("Origin not allowlisted")
        return p.hostname

    def policy(self,url):
        host=self.host(url)
        if host in self.stopped_hosts:
            raise Blocked("Origin stopped following denial or rate limit")
        if host not in self.robots:
            robots=f"https://{host}/robots.txt"
            try:
                code,body,_=self._request(robots,256000)
            except Blocked:
                raise
            except Exception as exc:
                self.log(robots,"blocked",type(exc).__name__)
                raise Blocked("Robots retrieval failed") from exc
            if code not in (200,404):
                self.log(robots,"blocked","Robots state unverified")
                raise Blocked("Robots state unverified")
            parser=RobotFileParser()
            if code==200:
                text=body.decode("utf-8")
                if re.search(r"(?im)^Content-Signal:[^\n]*\bai-train\s*=\s*no\b",text):
                    self.log(robots,"blocked","Explicit AI-training opt-out")
                    self.stopped_hosts.add(host)
                    raise Blocked("AI-training opt-out")
                parser.parse(text.splitlines())
            else:
                parser.parse(["User-agent: *","Allow: /"])
            self.robots[host]=(parser,code,sha(body))
            self.log(robots,"robots_checked",f"HTTP {code}",sha256=sha(body))
            # Rate-limit robots and content together; arXiv legacy endpoints share one clock.
            self.last["arxiv" if host in ARXIV_HOSTS else host]=time.monotonic()
        parser,code,_=self.robots[host]
        if not parser.can_fetch(USER_AGENT,url) or not parser.can_fetch("GPTBot",url):
            self.log(url,"blocked","robots.txt disallowed")
            raise Blocked("robots.txt disallowed")
        return parser,code

    def get(self,url,limit=2_000_000):
        initial=url
        for _ in range(4):
            host=self.host(url);parser,_=self.policy(url)
            bucket="arxiv" if host in ARXIV_HOSTS else host
            delay=max(3 if host in ARXIV_HOSTS else 1,parser.crawl_delay(USER_AGENT) or 0)
            remaining=delay-(time.monotonic()-self.last.get(bucket,0))
            if remaining>0:time.sleep(remaining)
            self.last[bucket]=time.monotonic()
            try:
                status,body,headers=self._request(url,limit)
            except Blocked:
                raise
            except Exception as exc:
                self.log(url,"blocked",type(exc).__name__)
                raise Blocked("Network failure") from exc
            if status in (301,302,303,307,308):
                dest=urljoin(url,headers.get("Location",""))
                self.log(url,"redirect",f"HTTP {status}",to=dest)
                url=dest
                continue
            if status!=200:
                self.log(url,"blocked",f"HTTP {status}")
                raise Blocked(f"HTTP {status}")
            self.log(url,"downloaded","HTTP 200",bytes=len(body),sha256=sha(body),requested_url=initial)
            if headers.get("X-RateLimit-Remaining")=="0":
                self.stopped_hosts.add(host)
            return body
        raise Blocked("Redirect limit")

    def get_json(self,url,limit=2_000_000):
        return json.loads(self.get(url,limit))


class Corpus:
    def __init__(self,root):
        self.root=root;self.entries=[];self.digest_seen=set()
        self.root.mkdir(parents=True,exist_ok=False)

    def save(self,relative,data,*,kind,source,license,revision=None,notice=None,extra=None):
        rel=safe_relative(relative)
        if not isinstance(data,bytes) or not data:
            raise ValueError("Empty source material")
        digest=sha(data)
        target=self.root/rel
        if target.exists():raise ValueError("Duplicate output path")
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(data)
        self.entries.append({"path":str(rel),"kind":kind,"source_url":source,"license":license,
          "revision":revision,"license_notice":notice,"sha256":digest,"bytes":len(data),
          "retrieved_at":stamp(),"training_eligible":False,**(extra or {})})
        return digest

    def finish(self,events,*,source_notes):
        log=json_bytes(events)
        self.save("requests.json",log,kind="collection_log",source="local collector",license="project metadata")
        manifest={"created_at":stamp(),"status":"raw_research_quarantine_not_training_ready",
                  "documents":self.entries,"counts_by_kind":dict(Counter(e["kind"] for e in self.entries)),
                  "bytes":sum(e["bytes"] for e in self.entries),"source_notes":source_notes,
                  "limitations":"No crawl bypass; only documented licenses; no model training or semantic certification."}
        (self.root/"manifest.json").write_bytes(json_bytes(manifest))
        verify(self.root)
        return manifest


def arxiv_metadata(xml,limit=45):
    from defusedxml.ElementTree import fromstring
    root=fromstring(xml)
    records=[];seen=set()
    def value(node,tag):
        child=node.find("{*}"+tag)
        return " ".join((child.text or "").split()) if child is not None else ""
    # Official OAI arXiv metadata, not paper content.
    for node in root.findall(".//{*}metadata/{*}arXiv"):
        ident=value(node,"id"); title=value(node,"title"); abstract=value(node,"abstract")
        cats=value(node,"categories").split()
        if not re.fullmatch(r"\d{4}\.\d{4,5}",ident) or ident in seen or not set(cats)&{"cs.CL","cs.LG","cs.AI"}:
            continue
        if not title or not abstract or not TOPIC.search(title+" "+abstract) or HIGH_RISK.search(title):
            continue
        license_uri=value(node,"license")
        authors=[]
        author_root=node.find("{*}authors")
        if author_root is not None:
            for author in author_root.findall("{*}author"):
                name=" ".join(x for x in (value(author,"forenames"),value(author,"keyname")) if x)
                if name:authors.append(name)
        if not authors:continue
        records.append({"id":ident,"title":title,"abstract":abstract,"authors":authors,"categories":cats,
            "created":value(node,"created"),"updated":value(node,"updated"),"doi":value(node,"doi") or None,
            "url":f"https://arxiv.org/abs/{ident}","metadata_license":"CC0-1.0",
            "paper_license_uri":license_uri or None,"paper_license":normalized_license(license_uri),
            "training_eligible":False})
        seen.add(ident)
    records.sort(key=lambda r:(r["created"],r["id"]),reverse=True)
    return records[:limit]


def collect_arxiv(client,corpus,as_of,paper_limit,full_limit):
    # The legacy export endpoint is separately checked; robots may disallow it.
    try: client.policy("https://export.arxiv.org/api/query")
    except Blocked: pass
    # OAI-PMH is a separate official metadata service; never retry the denied export URI.
    from urllib.parse import urlencode
    rows=[]
    for days in (4,14):
        since=(as_of-timedelta(days=days)).isoformat()
        url="https://oaipmh.arxiv.org/oai?"+urlencode({"verb":"ListRecords","metadataPrefix":"arXiv",
                  "set":"cs","from":since,"until":as_of.isoformat()})
        try:
            rows=arxiv_metadata(client.get(url,16_000_000),paper_limit)
        except (Blocked,ValueError) as exc:
            client.log(url,"blocked",str(exc)[:120]);break
        if rows:break
    if rows:
        content=b"".join((json.dumps(r,ensure_ascii=False,sort_keys=True)+"\n").encode() for r in rows)
        corpus.save("papers/arxiv-metadata.jsonl",content,kind="arxiv_metadata",source=url,
                    license="CC0-1.0",notice=ARXIV_TERMS,extra={"records":len(rows)})
    from bs4 import BeautifulSoup
    full=0
    for row in rows:
        if full>=full_limit:break
        if row["paper_license"] not in {"CC-BY-4.0","CC0-1.0"}:
            continue
        # Latest version only. Verify the paper identity and a visible
        # version-specific permissive license before retaining article text.
        url=row["url"]
        try:
            page=BeautifulSoup(client.get(url,1_000_000),"html.parser")
            license_link=page.find("a",href=lambda x:isinstance(x,str) and normalized_license(x)==row["paper_license"])
            arxiv_meta=page.find("meta",attrs={"name":"citation_arxiv_id"})
            candidate=arxiv_meta.get("content","") if arxiv_meta else ""
            version_header=page.find("div",class_="submission-history")
            version_match=re.findall(r"\[v(\d+)\]",version_header.get_text(" ",strip=True) if version_header else "")
            if not license_link or not (candidate==row["id"] or re.fullmatch(re.escape(row["id"])+r"v\d+",candidate)) or not version_match:
                client.log(url,"metadata_only","Version or license not verified");continue
            version=row["id"]+"v"+version_match[-1]
            html_url="https://arxiv.org/html/"+version
            html=BeautifulSoup(client.get(html_url,4_000_000),"html.parser")
            article=html.find("article")
            if not article:
                client.log(html_url,"metadata_only","No article element");continue
            for unwanted in article.select("script,style,nav,aside,figure,footer"):
                unwanted.decompose()
            for thing in article.select(".ltx_bibliography, .ltx_authors, .ltx_role_affiliation, .ltx_contact, .ltx_email"):
                thing.decompose()
            text=article.get_text("\n",strip=True)
            if len(text)<1000 or HIGH_RISK.search(row["title"]):
                client.log(html_url,"metadata_only","Article content unsuitable");continue
            # Avoid importing recognizable email or credentials; do not edit the
            # source text in secret. The extraction itself is documented.
            if re.search(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b|-----BEGIN .*PRIVATE KEY-----",text):
                client.log(html_url,"metadata_only","Contact/credential-like text");continue
            corpus.save("papers/fulltext/"+version+".txt",text.encode("utf-8"),kind="paper_fulltext",
                        source=html_url,license=row["paper_license"],revision=version,notice=row["paper_license_uri"],
                        extra={"title":row["title"],"authors":row["authors"],"transformation":"article text extraction; figures, bibliography, author/contact blocks omitted","license_verification_url":url})
            full+=1
        except Blocked as exc:
            client.log(url,"metadata_only",str(exc)[:120])
            if client.stopped_hosts & ARXIV_HOSTS:break
    return rows,full


def semantic_scholar(client,corpus,year):
    from urllib.parse import urlencode
    url="https://api.semanticscholar.org/graph/v1/paper/search?"+urlencode({"query":"large language model fine-tuning architecture",
            "limit":30,"year":f"{year-1}-{year}","fields":"paperId,title,year,url,externalIds,openAccessPdf"})
    try:
        payload=client.get_json(url,1_500_000)
        records=[]
        for row in payload.get("data",[]):
            if not isinstance(row,dict) or not isinstance(row.get("title"),str) or not TOPIC.search(row["title"]):
                continue
            records.append({k:row.get(k) for k in ("paperId","title","year","url","externalIds","openAccessPdf")})
        if records:
            corpus.save("papers/semantic-scholar-bibliography.jsonl",b"".join((json.dumps(r,ensure_ascii=False,sort_keys=True)+"\n").encode() for r in records),
                kind="bibliographic_links",source=url,license="bibliographic facts only; content license not inferred",
                notice="https://www.semanticscholar.org/product/api",extra={"records":len(records)})
        return len(records)
    except (Blocked,ValueError,TypeError) as exc:
        client.log(url,"blocked",str(exc)[:120]);return 0


def openalex(client,corpus,as_of):
    """Independent open bibliographic fallback, one unauthenticated free query."""
    from urllib.parse import urlencode
    url="https://api.openalex.org/works?"+urlencode({
      "search":"large language model fine tuning",
      "filter":f"from_publication_date:{as_of.year-1}-01-01,to_publication_date:{as_of.isoformat()},is_oa:true",
      "sort":"publication_date:desc","per-page":30,
      "select":"id,display_name,doi,publication_date,type,open_access,best_oa_location"})
    try:
        payload=client.get_json(url,1_500_000)
        records=[]
        for row in payload.get("results",[]):
            if not isinstance(row,dict) or not isinstance(row.get("display_name"),str) or not TOPIC.search(row["display_name"]):
                continue
            loc=row.get("best_oa_location") or {}
            records.append({"id":row.get("id"),"title":row.get("display_name"),"doi":row.get("doi"),
               "publication_date":row.get("publication_date"),"type":row.get("type"),
               "oa_landing_page":loc.get("landing_page_url"),"reported_location_license":loc.get("license"),
               "metadata_license":"CC0-1.0","training_eligible":False})
        if records:
            corpus.save("papers/openalex-bibliography.jsonl",b"".join((json.dumps(r,ensure_ascii=False,sort_keys=True)+"\n").encode() for r in records),
                kind="bibliographic_links",source=url,license="CC0-1.0",notice="https://help.openalex.org/data/licenses/",
                extra={"records":len(records),"content_license_not_inferred":True})
        return len(records)
    except (Blocked,ValueError,TypeError) as exc:
        client.log(url,"blocked",str(exc)[:120]);return 0


def repo_docs(client,corpus,repo,branch,paths):
    api="https://api.github.com/repos/"+repo
    try:
        info=client.get_json(api)
        if info.get("private") is not False or not isinstance(info.get("license"),dict):
            raise Blocked("No verified public repository-wide license")
        license=info["license"].get("spdx_id")
        if license not in PERMISSIVE:
            raise Blocked("Repository license not permissive/verified")
        branch=info.get("default_branch") or branch
        commit=client.get_json(api+"/commits/"+branch)
        rev=commit.get("sha","")
        if not re.fullmatch(r"[0-9a-f]{40}",rev):
            raise Blocked("No immutable commit")
        raw=f"https://raw.githubusercontent.com/{repo}/{rev}/"
        # License endpoint is pinned and the exact original notice is retained.
        license_info=client.get_json(api+"/license?ref="+rev)
        if license_info.get("license",{}).get("spdx_id")!=license or license_info.get("encoding")!="base64":
            raise Blocked("Pinned license does not match metadata")
        notice=base64.b64decode(license_info["content"],validate=False)
        if not notice or len(notice)>100_000:
            raise Blocked("Invalid license file")
        dest="licenses/"+repo.replace("/","--")+"-LICENSE.txt"
        corpus.save(dest,notice,kind="license_notice",source=license_info.get("html_url") or api+"/license?ref="+rev,
                    license=license,revision=rev)
        # Retain NOTICE if supplied. A 404 is normal; respect any other denial.
        try:
            original_notice=client.get(raw+"NOTICE",100_000)
            corpus.save("licenses/"+repo.replace("/","--")+"-NOTICE.txt",original_notice,kind="license_notice",
                        source=raw+"NOTICE",license=license,revision=rev)
        except Blocked as exc:
            if str(exc)!="HTTP 404":
                raise Blocked("Repository NOTICE could not be checked") from exc
        saved=0
        for path in paths:
            if safe_relative(path).suffix not in {".md",".mdx",".rst",".txt"}:
                continue
            url=raw+path
            try:
                data=client.get(url,180_000)
                string=data.decode("utf-8")
                # Do not cache rendered pages, binaries, credential strings,
                # third-party license exceptions or unreviewed dangerous material.
                if len(string.strip())<150 or string.lstrip().lower().startswith(("<!doctype html","<html")):
                    raise Blocked("Not usable source text")
                if re.search(r"(?i)not licensed under|license for this document|"
                    r"licensed under (?:CC BY-NC|CC BY-SA|Creative Commons Attribution-NonCommercial)",string):
                    raise Blocked("Document-specific rights require review")
                if re.search(r"(?i)all rights reserved",string):
                    compatible=(license=="Apache-2.0" and re.search(r"(?i)licensed under the Apache License,? Version 2.0|SPDX-License-Identifier:\s*Apache-2.0",string))
                    if not compatible:
                        raise Blocked("Document-specific rights require review")
                if re.search(r"-----BEGIN .*PRIVATE KEY-----|\bsk-[A-Za-z0-9]{20,}|\bgh[pousr]_[A-Za-z0-9]{30,}",string):
                    raise Blocked("Credential-like text")
                if HIGH_RISK.search(path):
                    raise Blocked("Out-of-scope unsafe topic")
                corpus.save("docs/"+repo+"/"+path,data,kind="technical_document",source=url,license=license,
                     revision=rev,notice=dest,extra={"source_path":path,"repo":repo,"transformation":"unmodified UTF-8 source"})
                saved+=1
            except (Blocked,UnicodeError) as exc:
                client.log(url,"skipped",str(exc)[:120])
                if "raw.githubusercontent.com" in client.stopped_hosts:break
        return {"repo":repo,"license":license,"revision":rev,"documents":saved}
    except (Blocked,ValueError,KeyError,TypeError) as exc:
        client.log(api,"blocked",str(exc)[:120]);return {"repo":repo,"blocked":str(exc)[:120],"documents":0}


def verify(root):
    manifest=json.loads((root/"manifest.json").read_text())
    paths=set()
    by_path={e["path"]:e for e in manifest["documents"]}
    if len(by_path)!=len(manifest["documents"]):
        raise ValueError("Duplicate manifest path")
    for entry in manifest["documents"]:
        path=root/safe_relative(entry["path"])
        if path.is_symlink() or entry["path"] in paths or sha(path.read_bytes())!=entry["sha256"] or path.stat().st_size!=entry["bytes"]:
            raise ValueError("Corpus hash/size/path mismatch")
        if entry["training_eligible"] is not False:
            raise ValueError("Raw research must remain unapproved")
        kind=entry["kind"]
        if kind=="technical_document":
            notice=by_path.get(entry.get("license_notice"),{})
            if (entry.get("license") not in PERMISSIVE or notice.get("kind")!="license_notice"
                or notice.get("license")!=entry["license"] or notice.get("revision")!=entry.get("revision")
                or not re.fullmatch(r"[0-9a-f]{40}",entry.get("revision",""))
                or not entry["source_url"].startswith("https://raw.githubusercontent.com/")):
                raise ValueError("Technical document license or pinned revision missing")
        elif kind=="paper_fulltext":
            if (entry.get("license") not in {"CC-BY-4.0","CC0-1.0"}
                or normalized_license(entry.get("license_notice"))!=entry["license"]
                or not entry.get("authors") or not entry.get("title")
                or not re.fullmatch(r"\d{4}\.\d{4,5}v\d+",entry.get("revision",""))
                or entry["source_url"]!="https://arxiv.org/html/"+entry["revision"]):
                raise ValueError("Paper version/license/attribution invalid")
        elif kind=="arxiv_metadata":
            rows=[json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
            if (entry.get("license")!="CC0-1.0" or len(rows)!=entry.get("records")
                or len({r["id"] for r in rows})!=len(rows)
                or any(r.get("training_eligible") is not False for r in rows)):
                raise ValueError("Invalid metadata records")
        paths.add(entry["path"])
    actual={p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file() and p.name!="manifest.json"}
    if paths!=actual:raise ValueError("Unmanifested file")
    observed=Counter(e["kind"] for e in manifest["documents"])
    if dict(observed)!=manifest["counts_by_kind"] or sum(e["bytes"] for e in manifest["documents"])!=manifest["bytes"]:
        raise ValueError("Manifest aggregate mismatch")
    return {"verified_files":len(paths),"total_bytes":manifest["bytes"],"counts":manifest["counts_by_kind"]}


def collect(args):
    client=Client();corpus=Corpus(args.output)
    rows,full=collect_arxiv(client,corpus,args.as_of,args.paper_limit,args.fulltext_limit)
    semantic=semantic_scholar(client,corpus,args.as_of.year)
    alternative=openalex(client,corpus,args.as_of) if not semantic else 0
    projects=[]
    for repo,branch,paths in TARGETS:
        projects.append(repo_docs(client,corpus,repo,branch,paths))
    # Public access alone is not a reuse grant. Research pages stay links,
    # with licensed technical cookbook materials collected independently.
    notes={"as_of":args.as_of.isoformat(),"arxiv_metadata_records":len(rows),"fulltext_papers":full,
           "semantic_scholar_records":semantic,"openalex_fallback_records":alternative,"repositories":projects,
           "website_holds":[
             {"url":"https://openai.com/research/","status":"link_only","reason":"No verified page-level open redistribution license; official MIT cookbook and paper metadata used."},
             {"url":"https://www.anthropic.com/research","status":"link_only","reason":"No verified page-level open redistribution license; official MIT Claude cookbooks and paper metadata used."}
           ],"rate_policy":"arXiv single connection, minimum 3 seconds across API hosts and 15 seconds for HTML when robots declares it; other allowed hosts >=1 second; stop on denial or rate limit."}
    manifest=corpus.finish(client.events,source_notes=notes)
    return verify(corpus.root),notes


def main():
    from datetime import date
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("collect","verify"))
    p.add_argument("--output",type=Path,default=DEFAULT_OUTPUT)
    p.add_argument("--as-of",type=date.fromisoformat,default=date.today())
    p.add_argument("--paper-limit",type=int,default=45)
    p.add_argument("--fulltext-limit",type=int,default=4)
    args=p.parse_args()
    if not 1<=args.paper_limit<=100 or not 0<=args.fulltext_limit<=8:
        p.error("Bounded collection limits required")
    print(json.dumps(verify(args.output) if args.mode=="verify" else collect(args),ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
