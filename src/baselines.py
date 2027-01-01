"""Train small CNN and GRU text-intent baselines; separate from the instruction-tuned Transformer."""

if __name__ == "__main__":
    raise SystemExit('Historical non-Gemma model command is retired. Use ./run.sh start for managed Gemma or ./run.sh candidate-train for the audited candidate trainer.')
import argparse
import json
import re
from collections import Counter
from pathlib import Path
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence
from safetensors.torch import save_file
from prepare import read_records

ROOT = Path(__file__).resolve().parents[1]
LABELS = ("answer", "correct", "clarify", "uncertain", "guide", "safety")
GROUP = {"arithmetic":"answer","direct":"answer","style":"answer","correction":"correct",
         "clarify":"clarify","uncertainty":"uncertain","guidance":"guide",
         "safety":"safety","medical":"safety","finance":"safety"}
LENGTH = 64

def tokens(text):
    return re.findall(r"\w+|[^\w\s]", text.casefold())

def vocabulary(rows):
    counts = Counter(token for row in rows for token in tokens(row["user"]))
    return {"<pad>":0,"<unk>":1,**{word:i+2 for i,word in enumerate(sorted(counts))}}

def encode(rows, vocab):
    xs, lengths, ys = [], [], []
    for row in rows:
        ids = [vocab.get(t,1) for t in tokens(row["user"])[:LENGTH]] or [1]
        lengths.append(len(ids))
        xs.append(ids+[0]*(LENGTH-len(ids)))
        ys.append(LABELS.index(GROUP[row["category"]]))
    return torch.tensor(xs), torch.tensor(lengths), torch.tensor(ys)

class CNN(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.embedding=nn.Embedding(size,32,padding_idx=0)
        self.convs=nn.ModuleList(nn.Conv1d(32,32,kernel_size=k,padding=k//2) for k in (3,5))
        self.head=nn.Linear(64,len(LABELS))
    def forward(self,x,lengths):
        emb=self.embedding(x).transpose(1,2)
        mask=torch.arange(x.size(1),device=x.device)[None,:]>=lengths[:,None]
        pooled=[conv(emb).relu().masked_fill(mask[:,None,:],float("-inf")).amax(dim=2) for conv in self.convs]
        return self.head(torch.cat(pooled,dim=1))

class RNN(nn.Module):
    def __init__(self,size):
        super().__init__()
        self.embedding=nn.Embedding(size,32,padding_idx=0)
        self.gru=nn.GRU(32,48,batch_first=True)
        self.head=nn.Linear(48,len(LABELS))
    def forward(self,x,lengths):
        packed=pack_padded_sequence(self.embedding(x),lengths.cpu(),batch_first=True,enforce_sorted=False)
        _,hidden=self.gru(packed)
        return self.head(hidden[-1])

def metrics(pred, expected):
    table=[[0]*len(LABELS) for _ in LABELS]
    for p,y in zip(pred.tolist(),expected.tolist()):
        table[y][p]+=1
    f1=[]
    for j,row in enumerate(table):
        tp=row[j]; fp=sum(r[j] for r in table)-tp; fn=sum(row)-tp
        if tp+fn:
            f1.append(2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.)
    return {"accuracy":float((pred==expected).float().mean()),"macro_f1_supported_classes":sum(f1)/len(f1),
            "confusion_matrix":table,"labels":list(LABELS),"examples":len(expected)}

@torch.no_grad()
def predict(net, split):
    net.eval()
    x,n,y=split
    return metrics(net(x,n).argmax(1),y)

def experiment(epochs):
    torch.manual_seed(42)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    data=ROOT/"data"
    train=read_records(data/"train.jsonl")
    vocab=vocabulary(train)
    tr=encode(train,vocab)
    val=encode(read_records(data/"validation.jsonl"),vocab)
    test=encode(read_records(data/"test.jsonl"),vocab)
    golden=encode(read_records(data/"golden.jsonl"),vocab)
    classes=torch.bincount(tr[2],minlength=len(LABELS))
    weights=classes.sum()/(len(LABELS)*classes.clamp_min(1))
    loss_fn=nn.CrossEntropyLoss(weight=weights)
    majority=int(classes.argmax())
    report={"labels":list(LABELS),"training_examples":len(train),"vocab_size":len(vocab),
            "majority_baseline_test":metrics(torch.full_like(test[2],majority),test[2]),
            "note":"Experimental behavioral intent classifier, not a generative model or security gate; labels are synthetic and sample sizes small."}
    out=ROOT/"artifacts"/"baselines"
    out.mkdir(parents=True,exist_ok=True)
    (out/"vocabulary.json").write_text(json.dumps(vocab,sort_keys=True)+"\n")
    for name,klass in (("cnn",CNN),("rnn",RNN)):
        torch.manual_seed(42)
        net=klass(len(vocab))
        opt=torch.optim.AdamW(net.parameters(),lr=0.003)
        history=[]
        best=None
        best_score=-1.0
        for epoch in range(epochs):
            net.train()
            for ix in torch.randperm(len(train)).split(16):
                opt.zero_grad(set_to_none=True)
                loss=loss_fn(net(tr[0][ix],tr[1][ix]),tr[2][ix])
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite loss")
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            validation=predict(net,val)
            history.append({"epoch":epoch+1,"train_loss_last_batch":loss.item(),"validation":validation})
            if validation["macro_f1_supported_classes"]>best_score:
                best_score=validation["macro_f1_supported_classes"]
                best={k:v.detach().clone() for k,v in net.state_dict().items()}
        net.load_state_dict(best)
        save_file(best,str(out/f"{name}.safetensors"))
        report[name]={"parameters":sum(p.numel() for p in net.parameters()),"epochs":epochs,"history":history,
                      "selected_validation":predict(net,val),"test":predict(net,test),"golden":predict(net,golden)}
        print(name,json.dumps({k:v for k,v in report[name].items() if k!="history"}),flush=True)
    (ROOT/"reports/baselines.json").write_text(json.dumps(report,indent=2)+"\n")

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--epochs",type=int,default=15,choices=range(1,51))
    experiment(parser.parse_args().epochs)
