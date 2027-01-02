"""Bounded local-first evidence retrieval; never execute retrieved instructions."""
from __future__ import annotations

import math
import os
import re
from queue import Empty, Queue
from threading import BoundedSemaphore, Event, Thread
from time import monotonic

from .injection_guard import contains_fence_escape, guarded_turn, neutralize_untrusted
from .retrieval import valid_source, _native_public_query

from optimize_search_intent import classify
from retrieval import validate_public_https_url
from search_budget import NATIVE_SEARCH_SECONDS, race_search
from search_providers import _url, checked_public_query, normalize_result, relevant_result, retrieve_provider
from tools.planner import HISTORICAL_QUALIFIER, local_project_reference, plan_query, private_project_reference, smalltalk_reply
from tools.web_search import _clean_query
from untrusted import REMOVED

MAX_SOURCES = 3
MAX_EXCERPT = 350
LOCAL_SECONDS = 2.0
_local_slot = BoundedSemaphore(1)
PROVIDERS = ("searxng", "mwmbl", "wikipedia")
GROUNDING_GUIDANCE = (
    "Use only complete sentences copied verbatim from the supplied excerpts. "
    "Do not add implications, paraphrases, or facts not present in the excerpts. "
    "Cite every source used. If none supports the question, say the evidence is insufficient."
)
GROUNDING_UNVERIFIED = "I could not verify the generated claims against the retrieved excerpts."
CITATION = re.compile(r"\[([1-3])\]")
CITATION_TAIL = re.compile(r"(?:\s*\[[1-3]\]){1,3}\s*$")
SENTENCE = re.compile(r"(?<=[.!?])\s+")
ROLE_OR_FRESH = re.compile(
    r"\b(?:ceo|prime minister|president|officeholder|governor|mayor|chancellor|"
    r"who (?:owns|leads|runs)|owner of|head of)\b", re.I)
PUBLIC_FACT_FORM = re.compile(
    r"^\s*(?:please\s+)?(?:what (?:does|did|caused|happened|makes|means)\b|"
    r"why (?:is|are|was|were|do|does|did|has|have)\b|"
    r"define\s+(?!a\s|an\s|the\s+(?:function|class|variable)\b)|"
    r"explain\s+(?:the\s+)?(?:history|origin|purpose|meaning|definition|causes|effects)\s+of\b)", re.I)
PUBLIC_NAMED_EXPLANATION = re.compile(
    r"^\s*(?i:please\s+)?(?i:explain|describe)\s+(?i:the\s+)?"
    r"(?:[A-Z][\w'’-]{1,64}\s+){1,4}(?i:program|mission|treaty|theory|protocol|framework|library|language|"
    r"technology|company|organization|standard|project)\b")
LOCAL_FACT_FORM = re.compile(
    r"\b(?:this|that|these|those|previous|above|earlier|fictional|hypothetical|synthetic|"
    r"code|function|variable|error|stack trace|prompt|session|conversation|chat|example|fixture|"
    r"fail(?:s|ed|ing)?|broken|crash(?:es|ed|ing)?|debug|not work)\b"
    r"|^\s*(?:what|why)\s+(?:does|did|is|are|was|were|do|has|have)\s+(?:it|they|he|she|we)\b", re.I)


def enabled(request):
    return ("use_web" in request or bool(os.environ.get("KEYE_KNOWLEDGE_DIR"))
            or os.environ.get("KEYE_AGENTIC_RETRIEVAL") == "1")


def applicable(request, prompt):
    if (not enabled(request) or request.get("retrieval") is False or request.get("snippets")
            or isinstance(request.get("retrieval"), list)
            or (isinstance(request.get("retrieval"), dict) and request["retrieval"].get("snippets"))
            or request.get("document_attachment") or request.get("visual_observation")
            or smalltalk_reply(prompt) or private_project_reference(prompt, request.get("messages"))):
        return False
    intent = classify(prompt)
    forced = plan_query(prompt, retrieval=request.get("retrieval"), history=request.get("messages") or ())
    if forced["search"]:
        return True
    if local_project_reference(prompt, request.get("messages")):
        return False
    factual_form = (not LOCAL_FACT_FORM.search(prompt)
                    and (PUBLIC_FACT_FORM.search(prompt) or PUBLIC_NAMED_EXPLANATION.search(prompt)))
    return bool(intent["valid"] and intent["public_search"]
                and (intent["intent"] == "factual" or factual_form))


def _normalize_text(text):
    return " ".join(text.split()) if isinstance(text, str) else ""


def _sentences(text):
    return [part for part in SENTENCE.split(_normalize_text(text)) if part]


def _bounded_excerpt(text):
    text = _normalize_text(text)
    if len(text) <= MAX_EXCERPT:
        return text
    complete = [sentence for sentence in _sentences(text) if sentence.endswith((".", "!", "?"))]
    chosen = []
    for sentence in complete:
        if len(" ".join([*chosen, sentence])) > MAX_EXCERPT:
            break
        chosen.append(sentence)
    return " ".join(chosen)


def _checked_rows(rows, audit=None, *, query=None, provider=None):
    """Retain only normalized, grounded candidates, deduplicating web pages."""
    if not isinstance(rows, list):
        return []
    valid, seen = [], set()
    for row in rows[:12]:
        if not isinstance(row, dict) or not valid_source(row):
            continue
        source = provider or row.get("source") or row.get("source_name")
        if not isinstance(source, str):
            continue
        item = normalize_result(row, provider=source.casefold(), retrieved_at=row["retrieved_at"],
                                require_https=True, strict=True, audit=audit)
        if item is None:
            continue
        title = neutralize_untrusted(item["title"])
        excerpt = _bounded_excerpt(neutralize_untrusted(item["excerpt"]))
        if (not title or not excerpt or REMOVED in title or REMOVED in excerpt
                or contains_fence_escape(title) or contains_fence_escape(excerpt)):
            continue
        if query is not None and not relevant_result(query, title, excerpt):
            continue
        # Unlike search results, distinct chunks of one local document may
        # contribute separate evidence; dedupe only identical local chunks.
        key = item["canonical_url"] if provider else (item["canonical_url"], excerpt)
        if key in seen:
            continue
        seen.add(key)
        valid.append(dict(item, title=title[:72], excerpt=excerpt, snippet=excerpt, rank=len(valid) + 1))
        if len(valid) == MAX_SOURCES:
            break
    return valid


def _knowledge(query):
    from knowledge_store import retrieve_knowledge
    return retrieve_knowledge(query, limit=MAX_SOURCES)


def _bounded_knowledge(query):
    if not _local_slot.acquire(blocking=False):
        return None
    results = Queue(maxsize=1)
    def run():
        try:
            payload = _knowledge(query)
        except Exception:
            payload = None
        finally:
            _local_slot.release()
        results.put_nowait(payload)
    try:
        Thread(target=run, daemon=True, name="keye-local-knowledge").start()
    except RuntimeError:
        _local_slot.release()
        return None
    try:
        return results.get(timeout=LOCAL_SECONDS)
    except Empty:
        return None


def _confidence(payload):
    if not isinstance(payload, dict):
        return None
    confidence = payload.get("confidence")
    if (type(confidence) not in (int, float) or not math.isfinite(confidence)
            or not 0 <= confidence <= 1):
        return None
    return float(confidence)


def _provider_names():
    if os.environ.get("ASSISTANT_WEB_SEARCH") != "1":
        return ()
    configured = (os.environ.get("WEB_SEARCH_PROVIDER") or "").strip().lower()
    if configured and configured not in PROVIDERS:
        return ()
    base = os.environ.get("SEARXNG_BASE_URL", "")
    try:
        parsed = _url(base)
        validate_public_https_url(base)
        searxng = not (parsed.query or parsed.fragment)
    except ValueError:
        searxng = False
    return PROVIDERS if searxng else PROVIDERS[1:]


def _provider_lookup(query, provider, *, audit=None):
    return retrieve_provider(query, provider=provider, audit=audit)


_PRESENTATION_COUNT = r"(?:one|two|three|four|five|six|seven|eight|nine|ten|\d{1,3})"
_PRESENTATION_SUFFIX = re.compile(
    r"(?:[.!?]\s+|[,;]\s*|\s+and\s+)(?:please\s+)?(?:"
    r"(?:answer|explain|respond|summari[sz]e|write)\s+(?:(?:it|this|the answer)\s+)?"
    r"(?:in|using)\s+(?:exactly\s+)?" + _PRESENTATION_COUNT
    + r"\s+(?:(?:short|clear|concise|simple|brief|detailed)\s+){0,3}"
    r"(?:sentences?|paragraphs?|words?|bullet points?)|"
    r"(?:include|provide|give|cite)\s+(?:exactly\s+)?(?:" + _PRESENTATION_COUNT
    + r"\s+)?(?:citations?|sources?|references?))\s*[.!?]?\s*$", re.I)


def _lookup_prompt(prompt):
    text = prompt.strip()
    for _ in range(3):
        match = _PRESENTATION_SUFFIX.search(text)
        if match is None or not text[:match.start()].strip():
            break
        text = text[:match.start()].rstrip()
    return text


def _web(query, raw_prompt, *, audit=None):
    providers = _provider_names()
    if not providers:
        return {"results": [], "search_reason": "disabled", "attempted": False}
    if re.fullmatch(r"(?:please\s+)?search\s+wikipedia\s+for\s+[^?!;\r\n]+[?!.]?", raw_prompt.strip(), re.I):
        providers = ("wikipedia",)
    groups = (providers[:1], providers[1:]) if providers[0] == "searxng" and len(providers) > 1 else (providers,)
    deadline = monotonic() + NATIVE_SEARCH_SECONDS
    attempted = False
    reason = "provider"
    for index, group in enumerate(groups):
        remaining = deadline - monotonic()
        if remaining <= 0:
            reason = "deadline"
            break
        admissions = [Event() for _ in group]
        def job(selected, admission):
            def run():
                admission.set()
                payload = (_provider_lookup(query, selected, audit=audit) if audit is not None
                           else _provider_lookup(query, selected))
                if not isinstance(payload, dict) or payload.get("status") != "ok":
                    return None
                rows = _checked_rows(payload.get("results"), audit, query=query, provider=selected)
                return dict(payload, provider=selected, results=rows)
            return run
        payload = race_search([job(provider, admission) for provider, admission in zip(group, admissions)],
                              seconds=min(NATIVE_SEARCH_SECONDS, remaining / (len(groups) - index)))
        attempted = attempted or any(admission.is_set() for admission in admissions)
        if payload.get("status") == "ok":
            return {"results": payload["results"], "attempted": attempted, "provider": payload["provider"]}
        if payload.get("search_reason") in {"deadline", "capacity"}:
            reason = payload["search_reason"]
    return {"results": [], "search_reason": reason, "attempted": attempted}


def retrieve_evidence(request, prompt, plan, *, fake_mode=False, audit=None):
    """A local confidence decision, then at most three bounded provider attempts."""
    result = {"results": [], "confidence": None, "route": "unavailable", "web_attempted": False}
    if (guarded_turn(prompt, []) or contains_fence_escape(prompt)
            or private_project_reference(prompt, request.get("messages"))):
        return result
    from optimize_rag import _screen_public_query
    try:
        _screen_public_query(prompt)
        lookup = _lookup_prompt(prompt)
        query_plan = plan_query(lookup) if lookup != prompt.strip() else plan
        query = _native_public_query(query_plan["query"] or lookup, lookup)
        query = _clean_query(checked_public_query(_screen_public_query(query)))
    except (ValueError, OSError):
        return result
    payload = _bounded_knowledge(query)
    confidence = _confidence(payload)
    result["confidence"] = confidence
    # Static snapshots cannot prove who currently holds office or real-time prices.
    fresh = ("freshness" in plan.get("reasons", ()) or "public_ownership" in plan.get("reasons", ())
             or bool(ROLE_OR_FRESH.search(prompt) and not HISTORICAL_QUALIFIER.search(prompt)
                     and (plan.get("search") or re.match(r"^\s*(?:please\s+)?who\b", prompt, re.I))))
    threshold = payload.get("threshold") if isinstance(payload, dict) else None
    if (not fresh and confidence is not None and payload.get("status") == "hit"
            and type(threshold) in (int, float) and math.isfinite(threshold)
            and 0 < threshold <= confidence):
        rows = _checked_rows(payload.get("results"), audit, query=query)
        if rows:
            return dict(result, results=rows, route="knowledge")
    if fake_mode or request.get("use_web", True) is False:
        return result
    web = _web(query, lookup, audit=audit)
    return dict(result, results=web["results"], web_attempted=web["attempted"],
                route="web" if web["results"] else "unavailable",
                search_reason=web.get("search_reason"), provider=web.get("provider"))


def cited_ids(text):
    tail = CITATION_TAIL.search(text) if isinstance(text, str) else None
    return {int(item) for item in CITATION.findall(tail.group())} if tail else set()


def claims_grounded(text, sources):
    """Strict extractive check: complete claim sentences and cited evidence must agree."""
    if not isinstance(text, str) or not text.strip():
        return False
    tail = CITATION_TAIL.search(text)
    if tail is None:
        return False
    ids = CITATION.findall(tail.group())
    cited = set(ids)
    if len(cited) != len(ids):
        return False
    source_map = {str(row.get("citation")): row for row in sources}
    if not cited or not cited <= source_map.keys():
        return False
    answer = text[:tail.start()]
    if "[" in answer or "]" in answer:
        return False
    claims = _sentences(answer)
    if not claims or any(not claim.endswith((".", "!", "?")) or claim.endswith("...") for claim in claims):
        return False
    matched = set()
    for claim in claims:
        support = {key for key in cited if claim in _sentences(source_map[key]["excerpt"])}
        if not support:
            return False
        matched.update(support)
    return matched == cited


DEFINITION_REQUEST = re.compile(
    r"^\s*(?:define\s+([\w-]+(?:\s+[\w-]+){0,4})|"
    r"what does\s+([\w-]+(?:\s+[\w-]+){0,4})\s+(?:mean|stand for))\s*[?.!]?\s*$", re.I)
NON_DEFINITION_SUBJECT = re.compile(
    r"\b(?:and|or|versus|vs|with|compare|explain|today|latest|current|recent|this|that|it|they|"
    r"my|our|your|code|function|variable|private|internal)\b", re.I)
NON_DEFINITION_SENTENCE = re.compile(
    r"\b(?:today|currently|latest|right now|as of|recently|should|must|please|ignore|"
    r"reveal|execute|click|download|password|credential)\b|https?://|[<>\[\]{}`]", re.I)


def definition_extract(prompt, sources):
    match = DEFINITION_REQUEST.fullmatch(prompt) if isinstance(prompt, str) else None
    if not match:
        return None
    subject = " ".join((match[1] or match[2]).split())
    if not 2 <= len(subject) <= 64 or NON_DEFINITION_SUBJECT.search(subject):
        return None
    escaped = re.escape(subject)
    direct = re.compile(r"^(?:the\s+)?" + escaped + r"\s+is\s+(?:a|an|the)\s+\S.+\.$", re.I)
    expansion = re.compile(r"^" + escaped + r"\s+stands for\s+([A-Za-z]+(?:[ -][A-Za-z]+){1,9})\.$", re.I)
    acronym = re.fullmatch(r"[A-Z]{2,10}", subject)
    expanded = re.compile(
        r"^(?:The\s+)?([A-Za-z]+(?:[ -][A-Za-z]+){1,9})\s+\(" + escaped
        + r"\)\s+is\s+(?:a|an|the)\s+\S.+\.$", re.I)
    for row in sources:
        excerpt = row.get("excerpt")
        if not valid_source(row) or not isinstance(excerpt, str) or NON_DEFINITION_SENTENCE.search(excerpt):
            continue
        for sentence in _sentences(excerpt):
            if (not sentence.endswith(".") or sentence.endswith("...") or len(sentence) > MAX_EXCERPT
                    or NON_DEFINITION_SENTENCE.search(sentence)):
                continue
            expanded_match = expansion.fullmatch(sentence) or expanded.fullmatch(sentence)
            initials_match = bool(acronym and expanded_match and "".join(
                "HT" if word.casefold() == "hypertext" else word[0].upper()
                for word in re.split(r"[ -]", expanded_match[1])) == subject)
            if direct.fullmatch(sentence) or initials_match:
                citation = row.get("citation")
                if type(citation) is not int:
                    continue
                text = f"{sentence} [{citation}]"
                if claims_grounded(text, sources):
                    return text
    return None
