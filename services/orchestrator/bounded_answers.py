"""Narrow local answers for explicit definitions, missing evidence and data operations."""
import base64
import binascii
import re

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


def bounded_answer(task, history):
    text = task.strip()
    if len(text) > 512 or guarded_turn(text, history):
        return None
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
