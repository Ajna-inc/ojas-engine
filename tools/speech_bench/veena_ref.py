# Veena's own README code (4-bit nf4 weights, transformers generate, SNAC decode).
import time,sys,statistics,torch
T0=time.time()
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from snac import SNAC
D="/media/vinay/Seagate Bac/ojas-models/tts"
q=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",bnb_4bit_compute_dtype=torch.bfloat16,bnb_4bit_use_double_quant=True)
model=AutoModelForCausalLM.from_pretrained(f"{D}/veena",quantization_config=q,device_map="auto",trust_remote_code=True)
tok=AutoTokenizer.from_pretrained(f"{D}/veena",trust_remote_code=True)
snac=SNAC.from_pretrained("hubertsiuzdak/snac_24khz").eval().cuda()
print(f"load {time.time()-T0:.1f} s, vram {torch.cuda.max_memory_allocated()/1e9:.2f} GB",flush=True)
S,E,H,EH,A,EA,BASE=128257,128258,128259,128260,128261,128262,128266
def decode(codes):
    codes=codes[:len(codes)//7*7]; l=[[],[],[]]
    for i in range(0,len(codes),7):
        f=codes[i:i+7]; o=lambda k:f[k]-(BASE+k*4096)
        l[0].append(o(0)); l[1]+=[o(1),o(4)]; l[2]+=[o(2),o(3),o(5),o(6)]
    with torch.no_grad(): return snac.decode([torch.tensor([x]).cuda() for x in l]).numel()/24000
def speak(text,speaker="kavya",temperature=0.4,top_p=0.9):
    p=tok.encode(f"<spk_{speaker}> {text}",add_special_tokens=False)
    ids=torch.tensor([[H,*p,EH,A,S]],device=model.device)
    mx=min(int(len(text)*1.3)*7+21,700)
    with torch.no_grad():
        o=model.generate(ids,max_new_tokens=mx,do_sample=True,temperature=temperature,top_p=top_p,repetition_penalty=1.05,eos_token_id=[E,EA],pad_token_id=tok.pad_token_id)
    g=o[0][ids.shape[1]:].tolist(); c=[t for t in g if BASE<=t<BASE+7*4096]
    sec=decode(c); torch.cuda.synchronize(); return sec,len(g)
for text in sys.argv[1:]:
    t1=time.time(); sec,n=speak(text); first=time.time()-t1
    ts=[];secs=[]
    for _ in range(3):
        t1=time.time(); s,n=speak(text); ts.append(time.time()-t1); secs.append(s)
    m=statistics.median(ts); s=statistics.median(secs)
    print(f"'{text[:24]}': first call {first:.2f}s; warm median {m:.2f}s for {s:.2f}s audio = {s/m:.2f}x real time, {n/m:.0f} tokens/s (README harness: no streaming, first sound only after the whole clip)",flush=True)
