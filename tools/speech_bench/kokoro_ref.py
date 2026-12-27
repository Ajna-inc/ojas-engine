# Kokoro's own pipeline (KPipeline + KModel), text in, audio out, on the card.
import time,sys,statistics
T0=time.time()
import torch
from kokoro import KPipeline, KModel
d=sys.argv[1]; texts=sys.argv[2:]
m=KModel(repo_id="hexgrad/Kokoro-82M",config=f"{d}/config.json",model=f"{d}/kokoro-v1_0.pth").to("cuda").eval()
p=KPipeline(lang_code="a",repo_id="hexgrad/Kokoro-82M",model=m)
voice=f"{d}/voices/af_heart.pt"
def run(t):
    out=[]
    with torch.no_grad():
        for gs,ps,a in p(t,voice=voice,speed=1):
            out.append(a)
    torch.cuda.synchronize()
    return torch.cat(out).numel()/24000
for i,f in enumerate(texts):
    t=open(f).read().strip()
    t1=time.time(); sec=run(t); first=time.time()-t1
    if i==0: print(f"process start to first audio (imports+load+first call): {time.time()-T0:.2f} s",flush=True)
    ts=[]
    for _ in range(7):
        t1=time.time(); run(t); ts.append(time.time()-t1)
    med=statistics.median(ts)
    print(f"{f.split('/')[-1]}: {sec:.2f}s audio, first call {first:.3f}s, warm median {med*1000:.1f} ms = {sec/med:.0f}x real time (text to audio, G2P included)",flush=True)
