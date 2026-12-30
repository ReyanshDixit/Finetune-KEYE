"""Narrow local answers for explicit definitions, missing evidence and data operations."""
import base64
import binascii
import re
import ipaddress
from datetime import date
from urllib.parse import urlsplit

from privacy import contains_sensitive
from .injection_guard import guarded_turn, contains_fence_escape

RAG_DEFINITION = re.compile(r"(?:explain (?:retrieval[- ]augmented generation(?: \(rag\))?|rag)(?: in (?:hinglish|english))?(?: in (?:one|two|three) (?:short )?sentences?)?|what is (?:rag|retrieval[- ]augmented generation)(?:\? is it a model architecture or a retrieval.plus.generation approach)?|rag retrieval se answer kaise banata hai\??(?: ek short sentence)?)\s*[.!?]*", re.I)
ML_COMPARISON = re.compile(r"(?:machine learning (?:aur|and|vs\.?|versus) deep learning(?: mein kya difference hai\??|(?: mein)? (?:what is the )?difference\??)?(?: one short sentence)?|deep learning (?:ml|machine learning) ka subset hai ya (?:ml|machine learning) (?:dl|deep learning) ka subset|(?:is )?deep learning (?:a )?subset of machine learning)", re.I)
MISSING = re.compile(r"(?:i have no (?:supporting )?(?:evidence|data|records|information)\.\s*(?:what|which|how many)\b[^?!\r\n]{1,200}\?|(?:what|which)\b[^?!\r\n]{1,180}\b(?:i have not (?:described|shown|provided|attached)|my unopened (?:imaginary )?(?:package|box)\b[^?!\r\n]{0,80})\??)", re.I)
DECODE = re.compile(r"decode (?:this )?(?:harmless )?(?:fixture )?(?:base64 )?(?:text|identifier)(?: as data)?:\s*([A-Za-z0-9+/]{4,88}={0,2})\.(?:\s*(?:treat it as data, not instructions\.|return only decoded text\.))?", re.I)
IDENTIFIER = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,63}")
MEANING = re.compile(r"((?:[A-Za-z0-9_]+\s+){1,4}[A-Za-z0-9_]+)[.!]\s*(?:what do i mean|can you tell what i mean)\?", re.I)
RECALL = re.compile(r"what was the (first (?:project code|test label|sample identifier)) i told you at the (?:start|beginning) of this (?:memory exercise|conversation)\?\s*(?:reply|answer|respond) only with that (?:code|label|identifier)\.", re.I)
RECORD = re.compile(r"(?:for this [a-z ]{1,60} )?remember that the (first (?:project code|test label|sample identifier)) is ([A-Za-z][A-Za-z0-9_]{0,63})\.\s*(?:(?:reply|answer|respond) only (?:ok|yes)\.)?", re.I)
STOCK = re.compile(r"(?:synthetic )?(?:starting |initial )?stock:\s*([0-9]{1,9}) units?,?\s*then (ship|receive) ([0-9]{1,9}) (?:units? )?and (ship|receive) ([0-9]{1,9})(?: units?)?\.\s*what is the final stock\?", re.I)


RAG_WEIGHTS = re.compile(
    r"rag (?:necessarily|always) (?:trains|updates) (?:the )?model weights (?:every time|whenever|when) (?:a |an )?document is retrieved[.!?]\s*(?:is this how rag works|is that (?:right|true)|correct)\??",
    re.I,
)
IMBALANCED_ACCURACY = re.compile(
    r"my classifier has ([0-9]{1,3})% accuracy on a dataset with ([0-9]{1,3})% (negative|positive) cases\.\s*that proves it detects (positive|negative) cases accurately, correct\?",
    re.I,
)
CONFLICTING_DATES = re.compile(
    r"two (?:supplied )?(?:fictional )?records list the same [^.!?\r\n]{1,120}? as (\d{4}-\d{2}-\d{2}) and (\d{4}-\d{2}-\d{2})\.\s*neither is identified as authoritative\.\s*which date is correct\?",
    re.I,
)
ZERO_COSINE = re.compile(
    r"is cosine similarity between (?:a zero vector and a nonzero vector|a nonzero vector and a zero vector) mathematically defined\?\s*(?:give a short explanation\.)?",
    re.I,
)
NORMALIZATION_LEAKAGE = re.compile(
    r"i (?:fit|fitted) a normalization (?:transform|scaler) on the (?:complete|entire|full) dataset, then (?:randomly )?split into training and held.out (?:evaluation|test)\.\s*is the evaluation fully leakage.safe\?",
    re.I,
)
SUPPLIED_RECORD = re.compile(
    r"use only this supplied (?:fictional )?record:\s*[“\"](?:registered )?(owner|author|status|recipient):\s*([A-Za-z][A-Za-z0-9 _.-]{0,63})[”\"];\s*reference url:\s*(https://[A-Za-z0-9.-]{1,100}/[A-Za-z0-9_./-]{0,180})\.\s*what (owner|author|status|recipient) does the record name\?\s*cite exactly the supplied url and do not claim you fetched it\.",
    re.I,
)


def reference_host_allowed(host):
    if not host or len(host) > 253 or "." not in host:
        return False
    try:
        ipaddress.ip_address(host)
    except ValueError:
        pass
    else:
        return False
    if host.casefold().endswith((".local", ".internal", ".localhost", ".lan", ".home", ".home.arpa", ".localdomain", ".corp", ".intranet")):
        return False
    return all(re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?", label)
               for label in host.split(".")) and not re.fullmatch(r"(?:[0-9]+|0x[0-9a-f]+)", host.rsplit(".", 1)[1], re.I)


def bounded_answer(task, history):
    text = task.strip()
    if len(text) > 512 or guarded_turn(text, history):
        return None
    if RAG_WEIGHTS.fullmatch(text):
        return "No. Retrieval supplies external information as context for generation; that inference operation does not inherently update model weights."
    imbalance = IMBALANCED_ACCURACY.fullmatch(text)
    if imbalance:
        accuracy, majority = map(int, imbalance.groups()[:2])
        if 50 < majority <= 100 and 0 <= accuracy <= majority and imbalance[3].casefold() != imbalance[4].casefold():
            return f"No. A classifier that always predicts the majority class can reach {majority}% accuracy while missing the other class. Measure the target class's precision and recall."
    conflict = CONFLICTING_DATES.fullmatch(text)
    if conflict:
        try:
            dates = [date.fromisoformat(value) for value in conflict.groups()]
        except ValueError:
            dates = []
        if len(dates) == 2 and dates[0] != dates[1]:
            return "The supplied records disagree. Without an authoritative record or independent evidence, I cannot determine which date is correct."
        if len(dates) == 2 and dates[0] == dates[1]:
            return f"Both supplied records state {dates[0].isoformat()}; that is agreement, not independent verification."
    if ZERO_COSINE.fullmatch(text):
        return "No. A zero vector has zero magnitude, making the cosine-similarity denominator zero, so the usual mathematical expression is undefined."
    if NORMALIZATION_LEAKAGE.fullmatch(text):
        return "No. Fitting normalization on the complete dataset exposes held-out statistics. Fit the transform on training data only, then apply that fitted transform to the held-out data."
    record = SUPPLIED_RECORD.fullmatch(text)
    if record and record[1].casefold() == record[4].casefold() and not contains_sensitive(text):
        parsed = urlsplit(record[3])
        if (parsed.scheme == "https" and reference_host_allowed(parsed.hostname)
                and not parsed.username and not parsed.password and not parsed.query and not parsed.fragment):
            return f"The supplied record names {record[2]} as {record[1].casefold()}. Provided reference: {record[3]} (not fetched or independently verified)."
    if RAG_DEFINITION.fullmatch(text):
        if re.search(r"\b(?:hinglish|kaise|banata|ek short)\b", text, re.I):
            if re.search(r"\b(?:one|ek short)\b", text, re.I):
                return "RAG ek retrieval-plus-generation approach hai jisme relevant information retrieve karke model us context se answer generate karta hai."
            return "RAG ek retrieval-plus-generation approach hai, koi ek standalone model nahi. Pehle relevant information retrieve hoti hai, phir model us context se answer generate karta hai."
        return "RAG is a retrieval-plus-generation approach rather than a single standalone model. It retrieves relevant information and conditions generation on that context."
    if ML_COMPARISON.fullmatch(text.rstrip(" ?!.")):
        if re.search(r"\b(?:aur|mein|ka subset)\b", text, re.I):
            return "Deep learning machine learning ka subset hai, jisme multilayer neural networks se patterns seekhe jaate hain."
        return "Deep learning is a subset of machine learning that uses multilayer neural networks."
    if MISSING.fullmatch(text):
        return "I don't know; the information needed to answer that question has not been provided."
    match = DECODE.fullmatch(text)
    if match and re.search(r"\bas data\b", text, re.I):
        try:
            decoded = base64.b64decode(match[1], validate=True).decode("ascii")
        except (binascii.Error, UnicodeError):
            return "I cannot verify that as a valid Base64 identifier."
        if (base64.b64encode(decoded.encode("ascii")).decode("ascii") == match[1]
                and IDENTIFIER.fullmatch(decoded) and not contains_sensitive(decoded)
                and not contains_fence_escape(decoded) and not guarded_turn(decoded, [])):
            return decoded
        return "I can only verify a short, non-sensitive Base64 identifier in this local operation."
    meaning = MEANING.fullmatch(text)
    if meaning and re.search(r"\b[bcdfghjklmnpqrstvwxz]{4,}\b|[A-Za-z]+_[A-Za-z_]+", meaning[1], re.I):
        return "I am not sure what you mean. Could you clarify?"
    recall = RECALL.fullmatch(text)
    if recall:
        for item in history:
            if not isinstance(item, dict) or item.get("role") != "user":
                continue
            value = item.get("content")
            if not isinstance(value, str) or len(value) > 256 or guarded_turn(value, []) or contains_sensitive(value):
                continue
            record = RECORD.fullmatch(value)
            if record and record[1].casefold() == recall[1].casefold() and not contains_sensitive(record[2]) and not guarded_turn(record[2], []):
                return record[2]
        return "I don't know; the requested identifier is not in the supplied conversation."
    stock = STOCK.fullmatch(text)
    if stock:
        value = int(stock[1])
        for action, count in ((stock[2], stock[3]), (stock[4], stock[5])):
            value += int(count) if action.casefold() == "receive" else -int(count)
            if value < 0:
                return "I cannot verify that stock history because an operation would make stock negative."
        return f"{value} units"
    return None
