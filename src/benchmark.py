"""Measure greedy inference latency on identical prompts, not training-time throughput."""

if __name__ == "__main__":
    raise SystemExit('Historical non-Gemma model command is retired. Use ./run.sh start for managed Gemma or ./run.sh candidate-train for the audited candidate trainer.')
import json
import resource
import statistics
import time
import torch
from peft import PeftModel
from model import ADAPTER, ROOT, load, messages
from evaluate import check_adapter

PROMPTS = [
    "Explain why a test passing once does not guarantee a reliable deployment.",
    "How can I design an API that is secure?",
    "What is a compiler? Answer in one sentence.",
    "Can you verify a live stock price if you cannot browse?",
    "What information do you need to recommend a database?"
]

def p95(values):
    values=sorted(values)
    return values[max(0,(len(values)*95+99)//100-1)]

@torch.inference_mode()
def generate(model, tok, prompt):
    formatted=tok.apply_chat_template(messages(prompt),tokenize=False,add_generation_prompt=True)
    inputs=tok(formatted,return_tensors="pt",add_special_tokens=False)
    start=time.perf_counter()
    result=model.generate(**inputs,do_sample=False,max_new_tokens=64, pad_token_id=tok.pad_token_id,use_cache=True)
    elapsed=time.perf_counter()-start
    n=int(result.shape[1]-inputs.input_ids.shape[1])
    return {"latency_ms":elapsed*1000,"generated_tokens":n,"tokens_per_second":n/max(elapsed,1e-9)}

def run():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    check_adapter()
    tok,base=load()
    m=PeftModel.from_pretrained(base,str(ADAPTER),is_trainable=False,local_files_only=True)
    m.eval()
    report={}
    for mode in ("base","tuned"):
        def measure(prompt):
            if mode=="base":
                with m.disable_adapter():
                    return generate(m,tok,prompt)
            return generate(m,tok,prompt)
        measure("What is a data structure?")
        times=[measure(prompt) for prompt in PROMPTS]
        report[mode]={"runs":times,"p50_latency_ms":statistics.median(t["latency_ms"] for t in times),
                      "p95_latency_ms":p95([t["latency_ms"] for t in times]),"mean_tokens_per_second":statistics.mean(t["tokens_per_second"] for t in times)}
    report["peak_rss_mib_linux"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    report["threads"]=4
    report["note"]="Five prompts; single-process CPU, non-streaming, no external server/network. Peak RSS includes both base and adapter. p95 of five is effectively the maximum. No production throughput claim."
    (ROOT/"reports/benchmark.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2),flush=True)

if __name__=="__main__":
    run()
