"""Bounded token windows for source retrieval; never split supervised chat pairs."""
from math import ceil

def token_windows(token_ids,budget,overlap=0,max_chunks=64):
    if type(budget) is not int or budget<1 or type(overlap) is not int or not 0<=overlap<budget:
        raise ValueError("Invalid chunk budget or overlap")
    if type(max_chunks) is not int or max_chunks<1:
        raise ValueError("Invalid chunk cap")
    total=len(token_ids)
    count=0 if total==0 else 1+ceil(max(0,total-budget)/(budget-overlap))
    if count>max_chunks:raise ValueError("Document exceeds bounded chunk limit")
    chunks=[]
    start=0
    while start<total:
        end=min(start+budget,total)
        chunks.append({"start_token":start,"end_token":end,"token_ids":token_ids[start:end]})
        if end==total:break
        start=end-overlap
    return chunks

def chunk_source(tokenizer,text,source_id,budget=128,overlap=16,max_chunks=64):
    if not isinstance(text,str) or not isinstance(source_id,str) or not source_id:
        raise ValueError("Source text and ID required")
    if len(text)>32768:raise ValueError("Source character cap exceeded")
    ids=tokenizer(text,add_special_tokens=False).input_ids
    return [{"source_id":source_id,"start_token":c["start_token"],"end_token":c["end_token"],
             "text":tokenizer.decode(c["token_ids"],skip_special_tokens=True)}
            for c in token_windows(ids,budget,overlap,max_chunks)]

def format_retrieved_evidence(tokenizer,result,budget=128,overlap=16,max_total_tokens=384):
    """Bound source-only display by token count, preserving attribution."""
    if max_total_tokens<budget:
        raise ValueError("Total evidence budget must fit at least one chunk")
    excerpts=[]
    remaining=max_total_tokens
    for source in result.get("sources",[]):
        for chunk in chunk_source(tokenizer,source["excerpt"],source["url"],budget,overlap,max_chunks=8):
            size=chunk["end_token"]-chunk["start_token"]
            if size>remaining:
                continue
            excerpts.append(f"{source['title']} (tokens {chunk['start_token']}-{chunk['end_token']}):\n{chunk['text']}\nSource: {chunk['source_id']}")
            remaining-=size
            if remaining==0:break
        if remaining==0:break
    if not excerpts:
        return "No source evidence within the token budget. No answer generated."
    return "Retrieved excerpts (unverified; not model-generated):\n\n"+"\n\n".join(excerpts)
