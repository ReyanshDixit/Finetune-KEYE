"""Exploratory no-training ablation of prompt and repetition penalty."""
import json
import time
import torch
from multilingual import ROOT, SYSTEM, load_base
from diagnose_multilingual import CASES, MAX_NEW

TARGET = {
    "en-greeting": "Respond in English.",
    "hinglish-greeting": "Hinglish mein natural jawab do. Sawal repeat mat karo.",
    "hindi-greeting": "सरल हिंदी में सीधे जवाब दीजिए। सवाल न दोहराएँ।",
    "hinglish-followup": "Hinglish mein simple jawab do. Pichhli baat ka context rakho.",
    "hindi-followup": "हिंदी में सीधे नए नाम का जवाब दें। कोई जानकारी न गढ़ें।",
    "hindi-factual": "सरल हिंदी में सही तथ्य बताइए। नहीं जानते तो साफ़ कहिए।",
    "en-context": "Use only details explicitly shared. If unknown, say so.",
    "hinglish-uncertainty": "Hinglish mein jawab do. Jo information nahi mili, use invent mat karo.",
}
CONDITIONS = ("baseline","language_prompt","repetition_penalty")

def run():
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    tok,model=load_base();model.eval()
    eos=model.generation_config.eos_token_id
    eos_ids=set(eos if isinstance(eos,(tuple,list)) else [eos])
    out=[]
    for index,(case,history,prompt) in enumerate(CASES):
        order=CONDITIONS[index%3:]+CONDITIONS[:index%3]
        for condition in order:
            system=SYSTEM+(" "+TARGET[case] if condition=="language_prompt" else "")
            messages=[{"role":"system","content":system},*history,{"role":"user","content":prompt}]
            rendered=tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
            batch=tok(rendered,return_tensors="pt",add_special_tokens=False)
            start=time.perf_counter()
            with torch.inference_mode():
                result=model.generate(**batch,do_sample=False,max_new_tokens=MAX_NEW,max_time=40,
                    pad_token_id=tok.pad_token_id,use_cache=True,
                    repetition_penalty=1.12 if condition=="repetition_penalty" else 1.0)
            seconds=time.perf_counter()-start
            generated=result[0,batch.input_ids.shape[1]:].tolist()
            raw=tok.decode(generated,skip_special_tokens=True).strip()
            record={"case":case,"condition":condition,"prompt":prompt,"answer":raw,
                    "input_tokens":int(batch.input_ids.shape[1]),"new_tokens":len(generated),"seconds":seconds,
                    "tokens_per_second":len(generated)/max(seconds,.001),
                    "finish":"eos" if generated and generated[-1] in eos_ids else ("token_limit" if len(generated)>=MAX_NEW else "other_or_timeout"),
                    "exact_echo":raw.casefold().strip(" .?!")==prompt.casefold().strip(" .?!"),
                    "unicode_replacement":"\ufffd" in raw}
            out.append(record);print(json.dumps(record,ensure_ascii=False),flush=True)
    (ROOT/"reports/multilingual-generation-sweep.json").write_text(json.dumps({"records":out,"note":"Exploratory reused diagnostic cases; not independent confirmation. Base model only. No weights altered."},indent=2,ensure_ascii=False)+"\n")

if __name__=="__main__":run()
