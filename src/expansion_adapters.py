"""Strict staging adapters for reasoning, source-grounded QA and mock tool traces."""
import ast
import html
import json
import re
from urllib.parse import urlparse


def thoughts(row):
    conv = row.get("conversations")
    if not isinstance(conv,list) or len(conv)!=2 or any(not isinstance(x,dict) for x in conv):
        raise ValueError("schema")
    if conv[0].get("from") not in {"user","human"} or conv[1].get("from") not in {"assistant","gpt"}:
        raise ValueError("schema")
    text=conv[1].get("value","")
    if not isinstance(text,str):
        raise ValueError("schema")
    found=re.fullmatch(r"\s*<\|begin_of_thought\|>.*?<\|end_of_thought\|>\s*<\|begin_of_solution\|>(.*?)<\|end_of_solution\|>\s*",text,re.S)
    if not found:
        raise ValueError("schema")
    return [("user",conv[0].get("value")),("assistant",found.group(1))]


def grounded(row):
    """Use a single aligned annotated exact answer and a bounded source excerpt."""
    try:
        annotations=row["annotations"]
        if len(annotations["short_answers"])!=1:
            raise ValueError("schema")
        short=annotations["short_answers"][0]
        if len(short["text"])!=1 or len(short["start_token"])!=1 or len(short["end_token"])!=1:
            raise ValueError("schema")
        answer=short["text"][0]
        start,end=short["start_token"][0],short["end_token"][0]
        doc=row["document"]; tokens=doc["tokens"]["token"]; html_flags=doc["tokens"]["is_html"]
        if not (0<=start<end<=len(tokens)==len(html_flags)) or end-start>20:
            raise ValueError("schema")
        excerpt=" ".join(t for t,h in zip(tokens[max(0,start-35):min(len(tokens),end+35)],
                       html_flags[max(0,start-35):min(len(tokens),end+35)]) if not h)
        url=html.unescape(doc["url"])
        parsed=urlparse(url)
        if parsed.scheme!="https" or parsed.hostname!="en.wikipedia.org":
            raise ValueError("schema")
        if " ".join(answer.casefold().split()) not in " ".join(excerpt.casefold().split()):
            raise ValueError("schema")
        question=row["question"]["text"]; title=doc["title"]
        return [("user",f"Answer using only this archived source excerpt.\nSource: {title} ({url})\nExcerpt: {excerpt}\nQuestion: {question}"),
                ("assistant",f"{answer}\nSource: {url}")]
    except (KeyError,TypeError,IndexError,AttributeError):
        raise ValueError("schema") from None


def json_value(text):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Glaive sometimes uses single quotes around JSON arguments. Literal-only
        # parsing is safe; never evaluate source expressions or execute calls.
        try:
            return ast.literal_eval(text)
        except (ValueError,SyntaxError,TypeError,RecursionError):
            raise ValueError("schema") from None


def tool_trace(row, check_text):
    """Replay a structurally valid synthetic trace; does not invoke functions."""
    from jsonschema import Draft7Validator
    system=row.get("system"); chat=row.get("chat")
    if not isinstance(system,str) or not isinstance(chat,str) or len(system)>10000 or len(chat)>24000:
        raise ValueError("schema")
    pos=system.find("{")
    if pos<0:
        raise ValueError("schema")
    decoder=json.JSONDecoder()
    definitions={}
    while system[pos:].strip():
        try:
            spec,consumed=decoder.raw_decode(system[pos:].lstrip())
        except json.JSONDecodeError:
            raise ValueError("schema") from None
        pos += len(system[pos:])-len(system[pos:].lstrip())+consumed
        if not isinstance(spec,dict) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,63}",spec.get("name","")):
            raise ValueError("schema")
        schema=spec.get("parameters")
        if not isinstance(schema,dict) or schema.get("type")!="object" or "$ref" in json.dumps(schema):
            raise ValueError("schema")
        try:Draft7Validator.check_schema(schema)
        except Exception:raise ValueError("schema") from None
        if spec["name"] in definitions:
            raise ValueError("schema")
        # Schema/description are data, never copied to the privileged system prompt.
        check_text(json.dumps(spec,ensure_ascii=False),"user")
        definitions[spec["name"]]=spec
    pieces=re.split(r"(?m)^(USER|ASSISTANT|FUNCTION RESPONSE):\s*",chat)
    if pieces[0].strip() or len(pieces)<5 or len(pieces)%2!=1:
        raise ValueError("schema")
    messages=[];expected="USER";calls=0;pending=None
    for role,raw in zip(pieces[1::2],pieces[2::2]):
        text=raw.strip()
        if text.endswith("<|endoftext|>"):
            text=text[:-len("<|endoftext|>")].strip()
        if role!=expected:
            raise ValueError("schema")
        if role=="USER":
            messages.append({"role":"user","content":check_text(text,"user")})
            expected="ASSISTANT"
        elif role=="FUNCTION RESPONSE":
            obj=json_value(text)
            if not isinstance(obj,(dict,list)) or pending is None:
                raise ValueError("schema")
            content=json.dumps({"name":pending,"result":obj},ensure_ascii=False,sort_keys=True)
            messages.append({"role":"tool_response","content":check_text(content,"user")})
            expected="ASSISTANT";pending=None
        elif text.startswith("<functioncall>"):
            obj=json_value(text[len("<functioncall>"):].strip())
            if not isinstance(obj,dict) or set(obj)!={"name","arguments"} or obj["name"] not in definitions:
                raise ValueError("schema")
            arguments=obj["arguments"]
            if isinstance(arguments,str):
                arguments=json_value(arguments)
            if not isinstance(arguments,dict):
                raise ValueError("schema")
            if not Draft7Validator(definitions[obj["name"]]["parameters"]).is_valid(arguments):
                raise ValueError("schema")
            content=json.dumps({"name":obj["name"],"arguments":arguments},ensure_ascii=False,sort_keys=True)
            messages.append({"role":"tool_call","content":check_text(content,"user")})
            pending=obj["name"];calls+=1;expected="FUNCTION RESPONSE"
        else:
            messages.append({"role":"assistant","content":check_text(text,"assistant")})
            expected="USER"
    if expected!="USER" or not calls or pending is not None:
        raise ValueError("schema")
    return messages,list(definitions.values())
