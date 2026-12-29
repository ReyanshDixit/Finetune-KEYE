"""Private evaluation demo, not a production service or public publishing workflow."""
import os
os.environ["HF_HUB_DISABLE_TELEMETRY"]="1"
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"]="1"
os.environ["GRADIO_ANALYTICS_ENABLED"]="False"
PASSWORD=os.environ.get("ASSISTANT_DEMO_PASSWORD","")
if len(PASSWORD)<16:
    raise RuntimeError("Set ASSISTANT_DEMO_PASSWORD as a secret (at least 16 characters).")
ZERO=os.environ.get("ASSISTANT_ZERO_GPU")=="1"
if ZERO:
    import spaces
import gradio as gr
import torch
from runtime import generate, load_models
from search_providers import retrieve as search
from token_chunks import format_retrieved_evidence
DEVICE="cuda" if ZERO or torch.cuda.is_available() else "cpu"
MODELS=load_models(DEVICE)

def infer(mode,prompt):
    if os.environ.get("ASSISTANT_ENABLE_EXPERIMENTAL_GENERATION")!="1":
        return "Experimental generation is disabled. Use the explicitly enabled source retrieval mode."
    try:
        result=generate(MODELS,mode,prompt)
        return "Unverified experimental model response; check facts and test code before use.\n\n"+result
    except Exception:
        return "No reliable response returned. Try a shorter prompt."

if ZERO:
    infer=spaces.GPU(duration=30)(infer)

def retrieve(prompt):
    if os.environ.get("ASSISTANT_WEB_SEARCH")!="1":
        return "Source retrieval is disabled. Enable it only for explicit public queries."
    try:
        return format_retrieved_evidence(MODELS["general"][0],search(prompt))
    except Exception:
        return "No reliable source could be retrieved. No answer generated."

with gr.Blocks(title="Local assistant evaluation") as demo:
    gr.Markdown("# Private assistant evaluation\nExperimental models. No production readiness or guaranteed factual accuracy.")
    with gr.Tab("Source retrieval"):
        query=gr.Textbox(label="Public Wikipedia query",lines=2)
        result=gr.Textbox(label="Retrieved evidence",lines=10,interactive=False)
        gr.Button("Retrieve sources").click(retrieve,query,result,api_visibility="private")
    with gr.Tab("Experimental generation"):
        mode=gr.Radio(["general","coding"],value="general",label="Model")
        prompt=gr.Textbox(label="Prompt (avoid private information)",lines=4)
        output=gr.Textbox(label="Unverified response",lines=10,interactive=False)
        gr.Button("Generate").click(infer,[mode,prompt],output,api_visibility="private")

if __name__=="__main__":
    demo.queue(max_size=4,default_concurrency_limit=1).launch(
        auth=("operator",PASSWORD),share=False,show_error=False,
        server_name="0.0.0.0" if os.environ.get("SPACE_ID") else "127.0.0.1")
